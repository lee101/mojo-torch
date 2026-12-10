"""Comprehensive AOT training, reverse-mode autograd, AdamW/SGD, Online TTT, and benchmark tests."""
from __future__ import annotations

import copy
import statistics
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import mojo_torch

ATOL = 1e-4
RTOL = 1e-4


# ========================================================================= Models
class ResidualMLP(nn.Module):
    def __init__(self, d_in=24, d_hid=32, d_out=8):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln1 = nn.LayerNorm(d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.rms = nn.RMSNorm(d_hid)
        self.fc3 = nn.Linear(d_hid, d_hid, bias=False)
        self.head = nn.Linear(d_hid, d_out)

    def forward(self, x):
        h = F.gelu(self.ln1(self.fc1(x)))
        h = h + F.silu(self.fc2(h))
        h = h + F.gelu(self.rms(self.fc3(h)), approximate="tanh")
        return self.head(h)


class Conv1dNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1, groups=4)
        self.c3 = nn.Conv1d(16, 12, kernel_size=3, padding=2, dilation=2, bias=False)
        self.head = nn.Linear(12, 6)

    def forward(self, x):
        h = F.relu(self.c1(x))
        h = F.leaky_relu(self.c2(h), negative_slope=0.1)
        h = F.elu(self.c3(h), alpha=0.8)
        pooled = h.mean(dim=-1)
        return self.head(pooled)


class MaskedMHABlock(nn.Module):
    """Multi-head self-attention with learned additive bias, LayerNorm, Residual, and SwiGLU."""

    def __init__(self, d=32, heads=4):
        super().__init__()
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.bias_proj = nn.Linear(1, heads)
        self.ln2 = nn.LayerNorm(d)
        self.w_gate = nn.Linear(d, d * 2, bias=False)
        self.w_up = nn.Linear(d, d * 2, bias=False)
        self.w_down = nn.Linear(d * 2, d)

    def forward(self, x, rel_dist, attn_mask):
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.heads, self.hd).transpose(1, 2)
        learned_bias = self.bias_proj(rel_dist.unsqueeze(-1)).permute(0, 3, 1, 2)
        full_bias = learned_bias + attn_mask
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=full_bias)
        a = self.out_proj(a.transpose(1, 2).reshape(B, L, D))
        x = x + a
        u = self.ln2(x)
        return x + self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))


class TradingMoSE(nn.Module):
    """Mixture of Specialized Experts (4 experts + softmax router + SiLU + clamp + skip)."""

    def __init__(self, f_in=48, r_in=12, n_experts=4, d_hidden=64, h_out=8):
        super().__init__()
        self.n_experts = n_experts
        self.gate = nn.Sequential(nn.Linear(r_in, 32), nn.SiLU(), nn.Linear(32, n_experts))
        self.experts_fc1 = nn.ModuleList([nn.Linear(f_in, d_hidden) for _ in range(n_experts)])
        self.experts_ln = nn.ModuleList([nn.LayerNorm(d_hidden) for _ in range(n_experts)])
        self.experts_fc2 = nn.ModuleList([nn.Linear(d_hidden, h_out) for _ in range(n_experts)])
        self.skip = nn.Linear(f_in, h_out)

    def forward(self, x, regime):
        gates = F.softmax(self.gate(regime), dim=-1)  # [N, E]
        expert_outs = torch.stack(
            [
                fc2(F.silu(ln(fc1(x))))
                for fc1, ln, fc2 in zip(self.experts_fc1, self.experts_ln, self.experts_fc2)
            ],
            dim=1,
        )  # [N, E, H]
        mixed = torch.einsum("neh,ne->nh", expert_outs, gates) + self.skip(x)
        mixed = torch.clamp(mixed, -3.0, 3.0)
        top_expert = F.one_hot(gates.argmax(dim=-1), num_classes=self.n_experts).float()
        return mixed, gates, top_expert


class BackwardOpsZoo(nn.Module):
    """Exercises elementwise, trig, norm, reduce, var, log_softmax, slice, select, cat, expand, repeat, pad, embedding."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.w_scale = nn.Parameter(torch.randn(1, 8) * 0.5 + 1.0)
        self.w_bias = nn.Parameter(torch.randn(8) * 0.2)
        self.fc = nn.Linear(8, 8)

    def forward(self, x, idx, mask):
        # x: [4, 6, 8], idx: [4, 6], mask: [4, 6, 8] bool
        e = self.emb(idx)  # [4, 6, 8]
        h = self.fc(x) * self.w_scale + self.w_bias + e
        # Activations & unary math
        a1 = torch.sigmoid(h) + torch.tanh(h) + F.softplus(h)
        a2 = torch.sin(h) + torch.cos(h) + torch.sqrt(h.abs() + 0.5) + torch.rsqrt(h * h + 1.0)
        a3 = torch.exp(h.clamp(-2.0, 2.0)) * 0.1 + torch.log(h.abs() + 1.0)
        # Binary ops (div, maximum, minimum, pow) with broadcasting
        pos = h.abs() + 1.5
        b1 = (a1 / pos) + torch.maximum(a2, a3) - torch.minimum(h, self.w_scale)
        b2 = torch.pow(pos, 1.5) * 0.1
        # where + masked_fill
        w1 = torch.where(mask, b1, b2)
        mf = w1.masked_fill(~mask[:, :1, :], 0.25)
        # log_softmax + reduce (sum, mean, var)
        lsm = F.log_softmax(mf, dim=-1)
        v_stat = lsm.var(dim=-1, correction=1, keepdim=True)
        m_stat = lsm.mean(dim=1, keepdim=True)
        s_stat = lsm.sum(dim=1, keepdim=True) * 0.05
        # shape ops: slice, select, cat, expand, repeat, pad
        sl = mf[:, 1:5, :]  # [4, 4, 8]
        sel = mf[:, 0, :].unsqueeze(1)  # [4, 1, 8]
        cat_t = torch.cat([sl, sel, sel], dim=1)  # [4, 6, 8]
        exp_t = m_stat.expand(4, 6, 8)
        rep_t = sel.repeat(1, 6, 1)
        pad_t = F.pad(mf[:, :, :6], (1, 1), value=0.0)  # [4, 6, 8]
        return (cat_t + exp_t + rep_t + pad_t + v_stat + s_stat) * 0.2


# ========================================================================= Helpers
def _ref_cs_mae_ic(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None, beta: float) -> torch.Tensor:
    m = torch.ones_like(pred) if mask is None else mask.expand_as(pred)
    losses = []
    for b in range(pred.shape[0]):
        wb = m[b]
        W = wb.sum()
        if W <= 0:
            continue
        l1 = (wb * (pred[b] - target[b]).abs()).sum() / W
        if W >= 2 and beta != 0.0:
            mp = (wb * pred[b]).sum() / W
            my = (wb * target[b]).sum() / W
            dp, dy = pred[b] - mp, target[b] - my
            cov = (wb * dp * dy).sum()
            vp = (wb * dp * dp).sum()
            vy = (wb * dy * dy).sum()
            ic = cov / (torch.sqrt(vp + 1e-8) * torch.sqrt(vy + 1e-8))
            losses.append(l1 + beta * (1.0 - ic))
        else:
            losses.append(l1)
    return torch.stack(losses).mean()


def _pt_loss(pred: torch.Tensor, target: torch.Tensor, loss_name: str, beta: float = 1.0, mask: torch.Tensor | None = None) -> torch.Tensor:
    if loss_name == "mse":
        raw = (pred - target) ** 2
    elif loss_name == "smooth_l1":
        raw = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
    elif loss_name == "l1":
        raw = (pred - target).abs()
    elif loss_name == "bce_with_logits":
        raw = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    elif loss_name == "cross_entropy":
        raw = F.cross_entropy(pred, target.long(), reduction="none")
    elif loss_name == "cs_mae_ic":
        return _ref_cs_mae_ic(pred, target, mask, beta)
    else:
        raise ValueError(loss_name)
    if mask is None:
        return raw.mean()
    m = mask.expand_as(raw)
    return (raw * m).sum() / m.sum()


def _check_grad_parity(
    model: nn.Module,
    inputs: tuple,
    target: torch.Tensor,
    out_dir: Path,
    name: str,
    loss_name: str = "smooth_l1",
    loss_beta: float = 1.0,
    mask: torch.Tensor | None = None,
    dynamic_shapes=None,
    atol: float = ATOL,
) -> tuple[float, float]:
    model.eval()
    res = mojo_torch.export_trainable(model, inputs, out_dir, name=name, dynamic_shapes=dynamic_shapes)
    with res.load_trainable() as m:
        # 1. Inference forward parity
        outs_m = m.forward(*inputs)
        with torch.no_grad():
            ref = model(*inputs)
        if isinstance(ref, torch.Tensor):
            ref = (ref,)
        fwd_err = max(float(np.abs(o - r.numpy()).max()) for o, r in zip(outs_m, ref))
        assert fwd_err < atol, f"{name} forward err={fwd_err}"

        # 2. Gradient parity
        model.zero_grad()
        out_pt = model(*inputs)
        pred_pt = out_pt[0] if isinstance(out_pt, tuple) else out_pt
        loss_pt = _pt_loss(pred_pt, target, loss_name, beta=loss_beta, mask=mask)
        loss_pt.backward()

        loss_m = m.compute_grads(inputs, target, mask=mask, loss=loss_name, loss_beta=loss_beta)
        loss_err = abs(loss_m - float(loss_pt.item()))
        assert loss_err < atol, f"{name} ({loss_name}) loss err={loss_err}"

        grads_m = m.get_grads(as_dict=True)
        max_gerr = 0.0
        for pname, p in model.named_parameters():
            assert pname in grads_m, f"missing param grad {pname}"
            g_ref = np.zeros_like(p.detach().numpy()) if p.grad is None else p.grad.detach().numpy()
            err = float(np.abs(grads_m[pname] - g_ref).max())
            max_gerr = max(max_gerr, err)
            np.testing.assert_allclose(grads_m[pname], g_ref, atol=atol, rtol=RTOL, err_msg=f"{name}:{pname}")
    return loss_err, max_gerr


# ========================================================================= 1. Gradient Parity Tests
def test_mlp_gradient_parity_all_losses(tmp_path):
    """MLP (Linear+GELU+SiLU+Residual+LayerNorm+RMSNorm) across MSE, SmoothL1, L1, BCE, CE, CS_MAE_IC."""
    torch.manual_seed(101)
    model = ResidualMLP(d_in=24, d_hid=32, d_out=8)
    x = torch.randn(20, 24)
    y_reg = torch.randn(20, 8)
    y_bin = (torch.rand(20, 8) > 0.5).float()
    y_cls = torch.randint(0, 8, (20,))
    mask_2d = (torch.rand(20, 8) > 0.25).float()
    mask_1d = (torch.rand(20) > 0.2).float()

    res = mojo_torch.export_trainable(model, (x,), tmp_path / "mlp", name="mlp")
    max_errs = {}
    with res.load_trainable() as m:
        for loss_name, tgt, msk, beta in [
            ("mse", y_reg, None, 1.0),
            ("smooth_l1", y_reg, mask_2d, 0.5),
            ("l1", y_reg, None, 1.0),
            ("bce_with_logits", y_bin, mask_2d, 1.0),
            ("cross_entropy", y_cls, mask_1d, 1.0),
            ("cs_mae_ic", y_reg, mask_2d, 0.5),
        ]:
            model.zero_grad()
            loss_pt = _pt_loss(model(x), tgt, loss_name, beta=beta, mask=msk)
            loss_pt.backward()

            loss_m = m.compute_grads(x, tgt, mask=msk, loss=loss_name, loss_beta=beta)
            assert abs(loss_m - float(loss_pt.item())) < ATOL

            grads_m = m.get_grads(as_dict=True)
            gerr = 0.0
            for pname, p in model.named_parameters():
                err = float(np.abs(grads_m[pname] - p.grad.numpy()).max())
                gerr = max(gerr, err)
                np.testing.assert_allclose(grads_m[pname], p.grad.numpy(), atol=ATOL, rtol=RTOL)
            max_errs[loss_name] = gerr
    print(f"\n[MLP grad parity across 6 losses] max_abs_err={max_errs}")


def test_conv1d_gradient_parity(tmp_path):
    """Conv1d + Grouped/Strided Conv1d + Dilated Conv1d + ReLU/LeakyReLU/ELU + Linear."""
    torch.manual_seed(102)
    model = Conv1dNet()
    x = torch.randn(5, 8, 25)
    y = torch.randn(5, 6)
    lerr, gerr = _check_grad_parity(model, (x,), y, tmp_path / "conv1d", "conv1d", loss_name="smooth_l1", loss_beta=0.3)
    print(f"\n[Conv1dNet grad parity] loss_err={lerr:.2e} max_grad_err={gerr:.2e}")


def test_mha_sdpa_masked_gradient_parity(tmp_path):
    """Multi-Head Self-Attention (sdpa with learned additive mask + LayerNorm + Residual + SwiGLU)."""
    torch.manual_seed(103)
    B, L, D = 2, 10, 32
    model = MaskedMHABlock(d=D, heads=4)
    x = torch.randn(B, L, D)
    rel_dist = torch.randn(B, L, L) * 0.2
    attn_mask = torch.zeros(B, 1, L, L)
    attn_mask[0, 0, :, 8:] = -1e9
    attn_mask[1, 0, 0, :] = -1e9  # almost-masked / extreme negative bias
    y = torch.randn(B, L, D)
    lerr, gerr = _check_grad_parity(
        model, (x, rel_dist, attn_mask), y, tmp_path / "mha", "mha", loss_name="mse"
    )
    print(f"\n[MaskedMHABlock grad parity] loss_err={lerr:.2e} max_grad_err={gerr:.2e}")


def test_trading_mose_gradient_parity(tmp_path):
    """Full TradingMoSE (4 experts + softmax router + SiLU + clamp + global skip + SmoothL1)."""
    torch.manual_seed(104)
    model = TradingMoSE(f_in=48, r_in=12, n_experts=4, d_hidden=64, h_out=8)
    x = torch.randn(64, 48)
    regime = torch.randn(64, 12)
    target = torch.randn(64, 8)
    lerr, gerr = _check_grad_parity(
        model, (x, regime), target, tmp_path / "mose_grad", "mose_grad", loss_name="smooth_l1", loss_beta=0.5
    )
    print(f"\n[TradingMoSE grad parity] loss_err={lerr:.2e} max_grad_err={gerr:.2e}")


def test_backward_ops_zoo_gradient_parity(tmp_path):
    """Full backward VJP coverage for elementwise, trig, var, log_softmax, where, masked_fill, slice/cat/expand/repeat/pad/embedding."""
    torch.manual_seed(105)
    model = BackwardOpsZoo()
    x = torch.randn(4, 6, 8)
    idx = torch.randint(0, 16, (4, 6))
    mask = torch.rand(4, 6, 8) > 0.35
    target = torch.randn(4, 6, 8)
    lerr, gerr = _check_grad_parity(
        model, (x, idx, mask), target, tmp_path / "bwd_zoo", "bwd_zoo", loss_name="mse"
    )
    print(f"\n[BackwardOpsZoo grad parity] loss_err={lerr:.2e} max_grad_err={gerr:.2e}")


# ========================================================================= 2. Multi-Step AdamW & SGD Trajectory Parity
def test_adamw_and_sgd_10step_trajectory_parity(tmp_path):
    """10-step exact trajectory parity for AdamW + clip_grad_norm AND SGD (plain & Nesterov) vs PyTorch."""
    torch.manual_seed(201)
    base_model = TradingMoSE(f_in=32, r_in=8, n_experts=4, d_hidden=48, h_out=6)
    xs = [torch.randn(32, 32) for _ in range(10)]
    rs = [torch.randn(32, 8) for _ in range(10)]
    ys = [torch.randn(32, 6) for _ in range(10)]

    res = mojo_torch.export_trainable(base_model, (xs[0], rs[0]), tmp_path / "traj_mose", name="traj_mose")

    # A. 10-step AdamW + global L2 clip_grad_norm(0.5)
    pt_adamw = copy.deepcopy(base_model)
    opt_adamw = torch.optim.AdamW(pt_adamw.parameters(), lr=3e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.02)
    pt_losses, mj_losses = [], []
    with res.load_trainable() as m:
        for step in range(10):
            opt_adamw.zero_grad()
            pred_pt, _, _ = pt_adamw(xs[step], rs[step])
            l_pt = F.smooth_l1_loss(pred_pt, ys[step], beta=0.5)
            l_pt.backward()
            torch.nn.utils.clip_grad_norm_(pt_adamw.parameters(), max_norm=0.5)
            opt_adamw.step()
            pt_losses.append(float(l_pt.item()))

            l_mj = m.train_step(
                (xs[step], rs[step]), ys[step], loss="smooth_l1", loss_beta=0.5,
                optimizer="adamw", lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=0.02, clip_norm=0.5,
            )
            mj_losses.append(l_mj)

        w_mj = m.get_weights(as_dict=True)
        max_w_err_adamw = 0.0
        for pname, p in pt_adamw.named_parameters():
            err = float(np.abs(w_mj[pname] - p.detach().numpy()).max())
            max_w_err_adamw = max(max_w_err_adamw, err)
            np.testing.assert_allclose(w_mj[pname], p.detach().numpy(), atol=ATOL, rtol=RTOL, err_msg=f"AdamW:{pname}")
        max_l_err_adamw = max(abs(a - b) for a, b in zip(pt_losses, mj_losses))
        assert max_l_err_adamw < ATOL

        # B. 10-step SGD (momentum=0.9, wd=1e-2, clip=0.5, nesterov=False and True)
        sgd_errs = {}
        for nest in (False, True):
            pt_sgd = copy.deepcopy(base_model)
            opt_sgd = torch.optim.SGD(pt_sgd.parameters(), lr=2e-2, momentum=0.9, weight_decay=1e-2, nesterov=nest)
            m.set_weights(base_model.state_dict())
            m.reset_optim()
            for step in range(10):
                opt_sgd.zero_grad()
                pred_pt, _, _ = pt_sgd(xs[step], rs[step])
                l_pt = F.mse_loss(pred_pt, ys[step])
                l_pt.backward()
                torch.nn.utils.clip_grad_norm_(pt_sgd.parameters(), max_norm=0.5)
                opt_sgd.step()

                m.train_step(
                    (xs[step], rs[step]), ys[step], loss="mse",
                    optimizer="sgd", lr=2e-2, momentum=0.9, wd=1e-2, clip_norm=0.5, nesterov=nest,
                )
            w_mj = m.get_weights(as_dict=True)
            err_s = max(float(np.abs(w_mj[pn] - p.detach().numpy()).max()) for pn, p in pt_sgd.named_parameters())
            assert err_s < ATOL, f"SGD(nesterov={nest}) max_w_err={err_s}"
            sgd_errs[f"nesterov={nest}"] = err_s

    print(
        f"\n[10-step Trajectory Parity] AdamW max_weight_err={max_w_err_adamw:.2e} max_loss_err={max_l_err_adamw:.2e} | "
        f"SGD max_weight_err={sgd_errs}"
    )


# ========================================================================= 3. Online TTT Proximal Anchor Parity
def test_online_ttt_proximal_anchor_and_reset_base(tmp_path):
    """Snapshot base -> 3 epochs ttt_adapt(batch_size=32, n_rows=100, ttt_prox=0.02) -> parity + exact 0.0 reset_base."""
    torch.manual_seed(301)
    model = TradingMoSE(f_in=48, r_in=12, n_experts=4, d_hidden=64, h_out=8)
    # 100 rows with batch_size=32 tests 3 full batches (32,32,32) + 1 tail batch (4) with ZERO Python round-trips!
    x_adapt = torch.randn(100, 48)
    r_adapt = torch.randn(100, 12)
    y_adapt = torch.randn(100, 8)
    x_test = torch.randn(16, 48)
    r_test = torch.randn(16, 12)

    B_dim = torch.export.Dim("B", min=1, max=4096)
    res = mojo_torch.export_trainable(
        model, (x_adapt[:32], r_adapt[:32]), tmp_path / "ttt_mose", name="ttt_mose",
        dynamic_shapes=({0: B_dim}, {0: B_dim}),
    )

    # PyTorch reference TTT with exact proximal anchor 0.5 * ttt_prox * sum((p - p0)^2)
    pt_model = copy.deepcopy(model)
    base_params = {k: v.detach().clone() for k, v in pt_model.named_parameters()}
    with torch.no_grad():
        base_pred_pt = pt_model(x_test, r_test)[0].numpy()

    ttt_prox = 0.02
    lr = 2e-3
    wd = 1e-2
    clip_norm = 1.0
    batch_size = 32
    epochs = 3
    opt = torch.optim.AdamW(pt_model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    for _ in range(epochs):
        ep_losses = []
        for b0 in range(0, 100, batch_size):
            b1 = min(b0 + batch_size, 100)
            opt.zero_grad()
            pred, _, _ = pt_model(x_adapt[b0:b1], r_adapt[b0:b1])
            data_loss = F.smooth_l1_loss(pred, y_adapt[b0:b1], beta=0.5)
            prox_loss = sum(0.5 * ttt_prox * ((p - base_params[n]) ** 2).sum() for n, p in pt_model.named_parameters())
            total = data_loss + prox_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(pt_model.parameters(), max_norm=clip_norm)
            opt.step()
            ep_losses.append(float(total.item()))
        pt_last_loss = sum(ep_losses) / len(ep_losses)

    with torch.no_grad():
        adapted_pred_pt = pt_model(x_test, r_test)[0].numpy()

    with res.load_trainable() as m:
        base_w_orig = m.get_weights(as_dict=True)
        base_pred_mj = m.forward(x_test, r_test)[0]
        m.snapshot_base()

        mj_last_loss = m.ttt_adapt(
            (x_adapt, r_adapt), y_adapt,
            epochs=epochs, batch_size=batch_size, loss="smooth_l1", loss_beta=0.5,
            lr=lr, wd=wd, clip_norm=clip_norm, ttt_prox=ttt_prox,
        )
        adapted_w_mj = m.get_weights(as_dict=True)
        adapted_pred_mj = m.forward(x_test, r_test)[0]

        # Confirm weights actually moved during TTT
        moved = max(float(np.abs(adapted_w_mj[k] - base_w_orig[k]).max()) for k in base_w_orig)
        assert moved > 1e-3, f"TTT weights barely moved: {moved}"

        # Assert exact parity of adapted weights, predictions, and final epoch loss
        max_w_err = max(float(np.abs(adapted_w_mj[n] - p.detach().numpy()).max()) for n, p in pt_model.named_parameters())
        pred_err = float(np.abs(adapted_pred_mj - adapted_pred_pt).max())
        loss_err = abs(mj_last_loss - pt_last_loss)
        assert max_w_err < ATOL, f"TTT weight err={max_w_err}"
        assert pred_err < ATOL, f"TTT pred err={pred_err}"
        assert loss_err < ATOL, f"TTT loss err={loss_err}"

        # Verify reset_base() restores EXACT 0.0 diff!
        m.reset_base()
        restored_w = m.get_weights(as_dict=True)
        restored_pred = m.forward(x_test, r_test)[0]
        reset_w_diff = max(float(np.abs(restored_w[k] - base_w_orig[k]).max()) for k in base_w_orig)
        reset_pred_diff = float(np.abs(restored_pred - base_pred_mj).max())
        assert reset_w_diff == 0.0, f"reset_base weight diff={reset_w_diff}"
        assert reset_pred_diff == 0.0, f"reset_base pred diff={reset_pred_diff}"
        assert float(np.abs(restored_pred - base_pred_pt).max()) < ATOL

    print(
        f"\n[Online TTT 3ep prox=0.02] weight_err={max_w_err:.2e} pred_err={pred_err:.2e} "
        f"loss_err={loss_err:.2e} reset_base_diff={reset_w_diff:.1f}"
    )


# ========================================================================= 4. Custom d_out Backward (Sharpe Loss)
def test_custom_dout_sharpe_loss_backward_parity(tmp_path):
    """forward_train -> Python Sharpe loss d_out -> backward_custom -> optim_step matches PyTorch."""
    torch.manual_seed(401)
    model = ResidualMLP(d_in=16, d_hid=24, d_out=6)
    x = torch.randn(32, 16)
    future_ret = torch.randn(32, 6) * 0.02

    res = mojo_torch.export_trainable(model, (x,), tmp_path / "sharpe_mlp", name="sharpe_mlp")
    pt_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(pt_model.parameters(), lr=2e-3, weight_decay=1e-2)

    def sharpe_loss_and_grad(pred_np: np.ndarray, ret_np: np.ndarray) -> tuple[float, np.ndarray]:
        p = torch.tensor(pred_np, dtype=torch.float32, requires_grad=True)
        r = torch.tensor(ret_np, dtype=torch.float32)
        pnl = (torch.tanh(p) * r).sum(dim=-1)  # per-bar portfolio return [T]
        mu = pnl.mean()
        sd = torch.sqrt(((pnl - mu) ** 2).mean() + 1e-6)
        loss = -(mu / sd)
        loss.backward()
        return float(loss.item()), p.grad.numpy().copy()

    ret_np = future_ret.numpy()
    max_g_err = 0.0
    with res.load_trainable() as m:
        for _ in range(5):
            # PyTorch step
            opt.zero_grad()
            pred_pt = pt_model(x)
            pnl_pt = (torch.tanh(pred_pt) * future_ret).sum(dim=-1)
            mu_pt = pnl_pt.mean()
            sd_pt = torch.sqrt(((pnl_pt - mu_pt) ** 2).mean() + 1e-6)
            loss_pt = -(mu_pt / sd_pt)
            loss_pt.backward()

            # Mojo custom backward step
            m.zero_grad()
            pred_mj = m.forward_train(x)[0]
            _, d_out = sharpe_loss_and_grad(pred_mj, ret_np)
            m.backward_custom(d_out)

            grads_mj = m.get_grads(as_dict=True)
            for pname, p in pt_model.named_parameters():
                max_g_err = max(max_g_err, float(np.abs(grads_mj[pname] - p.grad.numpy()).max()))

            opt.step()
            m.optim_step(optimizer="adamw", lr=2e-3, wd=1e-2)

        w_mj = m.get_weights(as_dict=True)
        max_w_err = max(float(np.abs(w_mj[n] - p.detach().numpy()).max()) for n, p in pt_model.named_parameters())
        assert max_g_err < ATOL, f"Sharpe custom backward grad err={max_g_err}"
        assert max_w_err < ATOL, f"Sharpe custom backward 5-step weight err={max_w_err}"

    print(f"\n[Custom Sharpe d_out 5-step Parity] max_grad_err={max_g_err:.2e} max_weight_err={max_w_err:.2e}")


# ========================================================================= 5. Broadwell CPU Speed Benchmarks
def test_trading_mose_training_and_ttt_speed_benchmark(tmp_path):
    """Benchmark 200-step TradingMoSE training AND Online TTT (epochs=3,5) in Mojo vs PyTorch CPU."""
    torch.manual_seed(501)
    model = TradingMoSE(f_in=48, r_in=12, n_experts=4, d_hidden=64, h_out=8)
    x = torch.randn(64, 48)
    r = torch.randn(64, 12)
    y = torch.randn(64, 8)

    B_dim = torch.export.Dim("B", min=1, max=4096)
    res = mojo_torch.export_trainable(
        model, (x, r), tmp_path / "bench_mose", name="bench_mose",
        dynamic_shapes=({0: B_dim}, {0: B_dim}),
    )

    n_steps = 200

    # 1. Mojo 200-step training benchmark
    with res.load_trainable() as m:
        for _ in range(10):
            m.train_step((x, r), y, loss="smooth_l1", loss_beta=0.5, lr=1e-3, wd=1e-2, clip_norm=1.0)
        m.set_weights(model.state_dict())
        m.reset_optim()
        t0 = time.perf_counter_ns()
        for _ in range(n_steps):
            m.train_step((x, r), y, loss="smooth_l1", loss_beta=0.5, lr=1e-3, wd=1e-2, clip_norm=1.0)
        mj_train_ms = (time.perf_counter_ns() - t0) / 1e6

        # 2. Mojo Online TTT benchmark (256 rows, batch_size=64, epochs=3 and 5)
        x_ttt = torch.randn(256, 48)
        r_ttt = torch.randn(256, 12)
        y_ttt = torch.randn(256, 8)
        m.set_weights(model.state_dict())
        m.snapshot_base()
        # Warmup
        m.ttt_adapt((x_ttt, r_ttt), y_ttt, epochs=2, batch_size=64, loss="smooth_l1", loss_beta=0.5, lr=1e-3, ttt_prox=0.02, clip_norm=1.0)

        mj_ttt_ms = {}
        for ep in (3, 5):
            ts = []
            for _ in range(15):
                m.reset_base()
                t0 = time.perf_counter_ns()
                m.ttt_adapt(
                    (x_ttt, r_ttt), y_ttt, epochs=ep, batch_size=64,
                    loss="smooth_l1", loss_beta=0.5, lr=1e-3, wd=1e-2, clip_norm=1.0, ttt_prox=0.02,
                )
                ts.append((time.perf_counter_ns() - t0) / 1e6)
            mj_ttt_ms[ep] = float(statistics.median(ts))

    # PyTorch CPU benchmarks (1T and default threads)
    def bench_pt_train(threads: int) -> float:
        prev = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            pm = copy.deepcopy(model)
            opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, weight_decay=1e-2)
            for _ in range(10):
                opt.zero_grad()
                pred, _, _ = pm(x, r)
                F.smooth_l1_loss(pred, y, beta=0.5).backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt.step()
            t0 = time.perf_counter_ns()
            for _ in range(n_steps):
                opt.zero_grad()
                pred, _, _ = pm(x, r)
                F.smooth_l1_loss(pred, y, beta=0.5).backward()
                torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                opt.step()
            return (time.perf_counter_ns() - t0) / 1e6
        finally:
            torch.set_num_threads(prev)

    def bench_pt_ttt(threads: int, epochs: int) -> float:
        prev = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            pm = copy.deepcopy(model)
            base_sd = {k: v.detach().clone() for k, v in pm.named_parameters()}
            ts = []
            for rep in range(17):
                with torch.no_grad():
                    for k, p in pm.named_parameters():
                        p.copy_(base_sd[k])
                opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, weight_decay=1e-2)
                t0 = time.perf_counter_ns()
                for _ in range(epochs):
                    for b0 in range(0, 256, 64):
                        opt.zero_grad()
                        pred, _, _ = pm(x_ttt[b0:b0 + 64], r_ttt[b0:b0 + 64])
                        dl = F.smooth_l1_loss(pred, y_ttt[b0:b0 + 64], beta=0.5)
                        pl = sum(0.5 * 0.02 * ((p - base_sd[n]) ** 2).sum() for n, p in pm.named_parameters())
                        (dl + pl).backward()
                        torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                        opt.step()
                dt = (time.perf_counter_ns() - t0) / 1e6
                if rep >= 2:
                    ts.append(dt)
            return float(statistics.median(ts))
        finally:
            torch.set_num_threads(prev)

    pt1_train_ms = bench_pt_train(1)
    ptn_threads = torch.get_num_threads()
    ptn_train_ms = bench_pt_train(ptn_threads)
    pt1_ttt_3 = bench_pt_ttt(1, 3)
    ptn_ttt_3 = bench_pt_ttt(ptn_threads, 3)
    pt1_ttt_5 = bench_pt_ttt(1, 5)
    ptn_ttt_5 = bench_pt_ttt(ptn_threads, 5)

    print(
        f"\n[TradingMoSE 200-step Training (B=64)] "
        f"Mojo={mj_train_ms:.2f}ms ({mj_train_ms / n_steps:.3f}ms/step) | "
        f"PyTorch 1T={pt1_train_ms:.2f}ms ({pt1_train_ms / mj_train_ms:.2f}x) | "
        f"PyTorch {ptn_threads}T={ptn_train_ms:.2f}ms ({ptn_train_ms / mj_train_ms:.2f}x)"
    )
    print(
        f"[TradingMoSE Online TTT (N=256, B=64, prox=0.02)] "
        f"3ep: Mojo={mj_ttt_ms[3]:.2f}ms vs PT-1T={pt1_ttt_3:.2f}ms ({pt1_ttt_3 / mj_ttt_ms[3]:.2f}x), "
        f"PT-{ptn_threads}T={ptn_ttt_3:.2f}ms ({ptn_ttt_3 / mj_ttt_ms[3]:.2f}x) | "
        f"5ep: Mojo={mj_ttt_ms[5]:.2f}ms vs PT-1T={pt1_ttt_5:.2f}ms ({pt1_ttt_5 / mj_ttt_ms[5]:.2f}x), "
        f"PT-{ptn_threads}T={ptn_ttt_5:.2f}ms ({ptn_ttt_5 / mj_ttt_ms[5]:.2f}x)"
    )
    assert mj_train_ms > 0 and mj_ttt_ms[3] > 0 and mj_ttt_ms[5] > 0


def test_sliced_param_weights_and_x86_64_v3_portability(tmp_path):
    """Regression test: stacked 3D param weights sliced via select + x86-64-v3 ISA portability (0 AVX-512)."""
    import platform
    import re
    import shutil
    import subprocess

    class StackedMoSE(nn.Module):
        def __init__(self, f_dim=32, r_dim=8, n_exp=4, h_dim=24, o_dim=6):
            super().__init__()
            self.n_exp = n_exp
            self.w_gate = nn.Parameter(torch.randn(n_exp, r_dim) * 0.1)
            self.b_gate = nn.Parameter(torch.zeros(n_exp))
            self.w1 = nn.Parameter(torch.randn(n_exp, h_dim, f_dim) * 0.2)
            self.b1 = nn.Parameter(torch.zeros(n_exp, h_dim))
            self.w2 = nn.Parameter(torch.randn(n_exp, o_dim, h_dim) * 0.2)
            self.b2 = nn.Parameter(torch.zeros(n_exp, o_dim))
            self.w_skip = nn.Parameter(torch.randn(o_dim, f_dim) * 0.2)
            self.b_skip = nn.Parameter(torch.zeros(o_dim))

        def forward(self, x, r):
            ge = F.softmax(F.linear(r, self.w_gate, self.b_gate), dim=-1)
            y = F.linear(x, self.w_skip, self.b_skip)
            for e in range(self.n_exp):
                zh = torch.clamp(F.linear(x, self.w1[e], self.b1[e]), -20.0, 20.0)
                y = y + ge[:, e : e + 1] * F.linear(F.silu(zh), self.w2[e], self.b2[e])
            return y

    torch.manual_seed(601)
    model = StackedMoSE()
    x = torch.randn(32, 32)
    r = torch.randn(32, 8)
    y = torch.randn(32, 6)
    target_cpu = "x86-64-v3" if platform.machine() in ("x86_64", "AMD64") else None

    res = mojo_torch.export_trainable(model, (x, r), tmp_path / "stacked_mose", name="stacked_mose")
    so_path = res.build(shared_lib=True, main="c_api_train.mojo", target_cpu=target_cpu)
    assert so_path.exists()

    # Verify exact gradient parity when w1[e] is a non-leaf activation tensor sliced from a 3D parameter
    model.zero_grad()
    loss_pt = F.smooth_l1_loss(model(x, r), y, beta=0.5)
    loss_pt.backward()
    with res.load_trainable() as m:
        loss_m = m.compute_grads((x, r), y, loss="smooth_l1", loss_beta=0.5)
        assert abs(loss_m - float(loss_pt.item())) < ATOL
        grads_m = m.get_grads(as_dict=True)
        for pname, p in model.named_parameters():
            np.testing.assert_allclose(grads_m[pname], p.grad.numpy(), atol=ATOL, rtol=RTOL, err_msg=pname)

    # Confirm zero AVX-512 instructions when built with target_cpu="x86-64-v3"
    if target_cpu == "x86-64-v3" and shutil.which("objdump"):
        dis = subprocess.run(
            ["objdump", "-d", "--no-show-raw-insn", "-M", "intel", str(so_path)],
            capture_output=True, text=True, check=True,
        ).stdout
        avx512 = re.findall(r"\bzmm\d+\b|\bk[0-7]\b|\{k[0-7]\}|\bvpternlog|\bvpermt2", dis)
        assert len(avx512) == 0, f"Found {len(avx512)} AVX-512 tokens in x86-64-v3 build: {avx512[:10]}"
