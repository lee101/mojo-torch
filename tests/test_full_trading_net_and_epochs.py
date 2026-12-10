"""v0.3.0 Tests: Full CrossAssetMoSE1hNet, mt_train_epochs, LOSS_TRADING_V3, multi-handle parallelism & benchmarks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import math
import platform
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import mojo_torch
from mojo_torch import TrainableMojoModel, splitmix64_shuffle_indices

ATOL = 1e-4
RTOL = 1e-4


# ========================================================================= Models
class CrossAssetMoSE1hNet(nn.Module):
    """Full multi-block trading architecture exercising every trainable Mojo op:
      - Multi-scale causal 1h Conv1d encoder (k=1, 3, 5, groups=4, left-pad, max/mean/attn pooling)
      - RMSNorm + LayerNorm
      - Macro-regime FiLM (gamma, beta) modulation
      - Multi-Head Graph-Biased Masked SDPA (learned correlation & lead-lag bias + invalid-key mask)
      - Cross-asset graph message passing via 2-operand einsum
      - 4-Expert MoSE with softmax router, SwiGLU experts, and argmax/one_hot stop-grad
      - Softplus volatility/IQR calibration + Sigmoid fusion gate + 8-channel TradingV3 head
    """

    def __init__(
        self,
        f_cur: int = 16,
        c_1h: int = 6,
        f_macro: int = 8,
        d_1h: int = 16,
        d_model: int = 32,
        n_heads: int = 4,
        n_experts: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_experts = n_experts

        # 1. Input projection & RMSNorm
        self.cur_proj = nn.Linear(f_cur, d_model)
        self.cur_rms = nn.RMSNorm(d_model)

        # 2. Multi-scale causal 1h Conv1d encoder
        self.conv_in = nn.Conv1d(c_1h, d_1h, kernel_size=1)
        self.conv3 = nn.Conv1d(d_1h, d_1h, kernel_size=3, groups=4)
        self.conv5 = nn.Conv1d(d_1h, d_1h, kernel_size=5, groups=4)
        self.conv_mix = nn.Linear(d_1h * 2, d_1h)
        self.conv_ln = nn.LayerNorm(d_1h)
        self.conv_attn_pool = nn.Linear(d_1h, 1, bias=False)
        self.enc_proj = nn.Linear(d_1h * 4, d_model)
        self.enc_gate = nn.Linear(d_model * 2, d_model)

        # 3. Macro FiLM + Graph-Biased Masked MHA + Einsum message passing
        self.ln1 = nn.LayerNorm(d_model)
        self.film_net = nn.Sequential(
            nn.Linear(f_macro, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 4),
        )
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.rel_bias_proj = nn.Linear(2, n_heads, bias=False)
        self.attn_out = nn.Linear(d_model, d_model)
        self.msg_proj = nn.Linear(d_model, d_model, bias=False)

        # 4. 4-Expert MoSE (SwiGLU experts + softmax router)
        self.ln2 = nn.LayerNorm(d_model)
        self.router = nn.Linear(d_model + f_macro, n_experts)
        d_ff = d_model * 2
        self.exp_gate = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in range(n_experts)])
        self.exp_up = nn.ModuleList([nn.Linear(d_model, d_ff, bias=False) for _ in range(n_experts)])
        self.exp_down = nn.ModuleList([nn.Linear(d_ff, d_model, bias=False) for _ in range(n_experts)])

        # 5. Multi-head output (4 returns + 2 raw quantile offsets + 2 hazard logits = 8)
        self.out_ln = nn.LayerNorm(d_model)
        self.vol_scale = nn.Linear(d_model, 1)
        self.head = nn.Linear(d_model, 8)

    def forward(
        self,
        x_cur: torch.Tensor,
        x_1h: torch.Tensor,
        valid_mask: torch.Tensor,
        rel_bias: torch.Tensor,
        macro: torch.Tensor,
    ):
        # x_cur: (B, K, F_cur), x_1h: (B, K, L, C_1h), valid_mask: (B, K),
        # rel_bias: (B, K, K, 2), macro: (B, F_macro)
        B, K, L, C = x_1h.shape
        D = self.d_model

        # Base features
        h_base = F.silu(self.cur_rms(self.cur_proj(x_cur)))  # (B, K, D)

        # Multi-scale causal 1h Conv1d encoder
        x1 = x_1h.reshape(B * K, L, C).transpose(1, 2)  # (BK, C, L)
        h0 = F.gelu(self.conv_in(x1))
        c3 = self.conv3(F.pad(h0, (2, 0)))
        c5 = self.conv5(F.pad(h0, (4, 0)))
        cat1 = torch.cat([c3, c5], dim=1).transpose(1, 2)  # (BK, L, 2*d_1h)
        ht = self.conv_ln(h0.transpose(1, 2) + F.gelu(self.conv_mix(cat1)))  # (BK, L, d_1h)

        w_pool = F.softmax(self.conv_attn_pool(ht).squeeze(-1), dim=-1).unsqueeze(-1)
        h_att = (ht * w_pool).sum(dim=1)
        h_last = ht[:, -1, :]
        h_recent = ht[:, -4:, :].mean(dim=1)
        h_max = ht.max(dim=1).values
        summary = torch.cat([h_last, h_recent, h_att, h_max], dim=-1).reshape(B, K, -1)
        h1 = F.gelu(self.enc_proj(summary))
        fgate = torch.sigmoid(self.enc_gate(torch.cat([h_base, h1], dim=-1)))
        x = h_base + fgate * h1

        # Macro FiLM modulation
        fm = self.film_net(macro).reshape(B, 1, 4, D)
        g1, b1, g2, b2 = fm[:, :, 0, :], fm[:, :, 1, :], fm[:, :, 2, :], fm[:, :, 3, :]

        # Graph-Biased Masked Multi-Head Self-Attention
        h = self.ln1(x) * (1.0 + g1) + b1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.reshape(B, K, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(B, K, self.n_heads, self.d_head).transpose(1, 2)

        valid_bool = valid_mask > 0.5  # (B, K)
        gb = self.rel_bias_proj(rel_bias).permute(0, 3, 1, 2)  # (B, H, K, K)
        key_invalid = ~valid_bool.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, K)
        attn_bias = gb.masked_fill(key_invalid, -1e4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn = self.attn_out(attn.transpose(1, 2).reshape(B, K, D))

        # Cross-asset graph message passing via 2-operand einsum
        adj = rel_bias[:, :, :, 0] * valid_mask.unsqueeze(1)  # (B, K, K)
        msg = torch.einsum("bij,bjd->bid", adj, h) / float(K)
        x = x + attn + self.msg_proj(msg)

        # 4-Expert MoSE (SwiGLU experts + softmax router + stop-grad top-expert one_hot)
        u = self.ln2(x) * (1.0 + g2) + b2
        macro_exp = macro.unsqueeze(1).expand(B, K, macro.shape[-1])
        gate_probs = F.softmax(self.router(torch.cat([u, macro_exp], dim=-1)), dim=-1)  # (B, K, E)
        top_expert = F.one_hot(gate_probs.argmax(dim=-1), num_classes=self.n_experts).float()
        expert_outs = torch.stack(
            [
                wd(F.silu(wg(u)) * wu(u))
                for wg, wu, wd in zip(self.exp_gate, self.exp_up, self.exp_down)
            ],
            dim=2,
        )  # (B, K, E, D)
        mose_out = torch.einsum("bked,bke->bkd", expert_outs, gate_probs)
        x = x + mose_out
        x = torch.where(valid_bool.unsqueeze(-1), x, 0.0)

        # Output heads: softplus volatility calibration + 8-channel V3 prediction + auxiliary IQR & hazard
        h_out = self.out_ln(x)
        vscale = F.softplus(self.vol_scale(h_out)) * 0.1 + 0.9  # exercises softplus fwd + bwd on outputs[0]!
        raw8 = self.head(h_out)
        # Scale return channels smoothly by vscale and clamp logits safely
        out_ret = raw8[:, :, :4] * vscale
        out_q_raw = raw8[:, :, 4:6]
        out_sl_log = torch.clamp(raw8[:, :, 6:8], -12.0, 12.0)
        out8 = torch.cat([out_ret, out_q_raw, out_sl_log], dim=-1)

        iqr = F.softplus(out_q_raw[:, :, 0]) + F.softplus(out_q_raw[:, :, 1])
        hazard_prob = torch.sigmoid(out_sl_log)
        return out8, iqr, hazard_prob, top_expert


class CompactTradingMoSE(nn.Module):
    """4-expert MoSE for fast multi-epoch benchmarks & multi-handle concurrency tests."""

    def __init__(self, f_in: int = 48, r_in: int = 12, n_experts: int = 4, d_hidden: int = 64, h_out: int = 8) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.gate = nn.Sequential(nn.Linear(r_in, 32), nn.SiLU(), nn.Linear(32, n_experts))
        self.experts_fc1 = nn.ModuleList([nn.Linear(f_in, d_hidden) for _ in range(n_experts)])
        self.experts_ln = nn.ModuleList([nn.LayerNorm(d_hidden) for _ in range(n_experts)])
        self.experts_fc2 = nn.ModuleList([nn.Linear(d_hidden, h_out) for _ in range(n_experts)])
        self.skip = nn.Linear(f_in, h_out)

    def forward(self, x: torch.Tensor, regime: torch.Tensor):
        gates = F.softmax(self.gate(regime), dim=-1)
        expert_outs = torch.stack(
            [fc2(F.silu(ln(fc1(x)))) for fc1, ln, fc2 in zip(self.experts_fc1, self.experts_ln, self.experts_fc2)],
            dim=1,
        )
        mixed = torch.einsum("neh,ne->nh", expert_outs, gates) + self.skip(x)
        return torch.clamp(mixed, -3.0, 3.0)


# ========================================================================= PyTorch Reference Losses
def ref_trading_v3_loss(
    out: torch.Tensor,
    target6: torch.Tensor,
    valid: torch.Tensor | None = None,
    row_weights: torch.Tensor | None = None,
    w_mae: float = 0.35,
    w_quant: float = 0.25,
    w_stop: float = 0.20,
    w_ic: float = 0.55,
) -> torch.Tensor:
    """Exact PyTorch reference for LOSS_TRADING_V3 (matches fused CS-v3 objective)."""
    K = out.shape[-2]
    out_f = out.reshape(-1, K, 8)
    tgt_f = target6.reshape(-1, K, 6)
    M = out_f.shape[0]
    vf = torch.ones((M, K), dtype=out.dtype) if valid is None else (valid.reshape(M, K) != 0).to(out.dtype)
    if row_weights is None:
        rw = torch.ones((M, 1), dtype=out.dtype)
        tot_v = vf.sum().clamp(min=1.0)
        tot_rw = float(M)
    else:
        rw = row_weights.reshape(M, 1).to(out.dtype)
        tot_v = (vf * rw).sum()
        tot_rw = rw.sum()
        if float(tot_v.item()) <= 0.0 or float(tot_rw.item()) <= 0.0:
            return out_f.sum() * 0.0

    wh = (0.20, 0.35, 0.20, 0.25)
    p = out_f[:, :, :4]
    y = tgt_f[:, :, :4]
    d_lo_raw = out_f[:, :, 4]
    d_hi_raw = out_f[:, :, 5]
    sl_l_log = out_f[:, :, 6]
    sl_s_log = out_f[:, :, 7]
    sl_l_tgt = tgt_f[:, :, 4]
    sl_s_tgt = tgt_f[:, :, 5]

    # 1. Weighted 4-horizon MAE
    l1 = sum(w * ((p[:, :, h] - y[:, :, h]).abs() * vf * rw).sum() for h, w in enumerate(wh)) / tot_v

    # 2. Masked cross-sectional Pearson IC
    cnt = vf.sum(dim=1, keepdim=True).clamp(min=1.0)
    ic_per_row = torch.zeros((M,), dtype=out.dtype)
    for h, w in enumerate(wh):
        ph, yh = p[:, :, h], y[:, :, h]
        pm = (ph * vf).sum(dim=1, keepdim=True) / cnt
        tm = (yh * vf).sum(dim=1, keepdim=True) / cnt
        pc = (ph - pm) * vf
        tc = (yh - tm) * vf
        np_sq = (pc * pc).sum(dim=1).clamp(min=1e-6)
        nt_sq = (tc * tc).sum(dim=1).clamp(min=1e-6)
        ic_h = (pc * tc).sum(dim=1) / (torch.sqrt(np_sq) * torch.sqrt(nt_sq))
        ic_per_row = ic_per_row + w * ic_h
    ic_loss = -(w_ic * (ic_per_row * rw.squeeze(1)).sum() / tot_rw)

    # 3. Non-crossing Pinball q10/q90 around horizon 1
    q10 = p[:, :, 1] - F.softplus(d_lo_raw)
    q90 = p[:, :, 1] + F.softplus(d_hi_raw)
    err10 = y[:, :, 1] - q10
    err90 = y[:, :, 1] - q90
    pb10 = torch.maximum(0.10 * err10, -0.90 * err10)
    pb90 = torch.maximum(0.90 * err90, -0.10 * err90)
    quant = ((pb10 + pb90) * vf * rw).sum() / tot_v

    # 4. Stop-Hazard BCE
    bce_l = F.binary_cross_entropy_with_logits(sl_l_log, sl_l_tgt, reduction="none")
    bce_s = F.binary_cross_entropy_with_logits(sl_s_log, sl_s_tgt, reduction="none")
    stop = (0.5 * (bce_l + bce_s) * vf * rw).sum() / tot_v

    return w_mae * l1 + ic_loss + w_quant * quant + w_stop * stop


def _make_cross_asset_batch(B: int, K: int = 12, L: int = 12, f_cur: int = 16, c_1h: int = 6, f_macro: int = 8, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    x_cur = torch.randn(B, K, f_cur, generator=g)
    x_1h = torch.randn(B, K, L, c_1h, generator=g)
    valid = (torch.rand(B, K, generator=g) > 0.2).float()
    valid[:, :3] = 1.0  # guarantee >= 3 valid assets per cross-section
    rel_bias = torch.randn(B, K, K, 2, generator=g) * 0.25
    macro = torch.randn(B, f_macro, generator=g)
    y_ret = torch.randn(B, K, 4, generator=g) * 0.5
    y_sl = (torch.rand(B, K, 2, generator=g) > 0.7).float()
    target6 = torch.cat([y_ret, y_sl], dim=-1)
    return (x_cur, x_1h, valid, rel_bias, macro), target6, valid


def _check_no_avx512(so_path: Path) -> int:
    if platform.machine() not in ("x86_64", "AMD64") or not shutil.which("objdump"):
        return 0
    dis = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", "-M", "intel", str(so_path)],
        capture_output=True, text=True, check=True,
    ).stdout
    hits = re.findall(r"\bzmm\d+\b|\bk[0-7]\b|\{k[0-7]\}|\bvpternlog|\bvpermt2", dis)
    return len(hits)


# ========================================================================= 1. LOSS_TRADING_V3 Exact Parity
def test_loss_trading_v3_exact_parity(tmp_path):
    """Exact forward & backward (< 1e-5) parity for LOSS_TRADING_V3 (unmasked, masked, and row-weighted)."""
    torch.manual_seed(701)

    class IdentityHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(8))
            self.shift = nn.Parameter(torch.zeros(8))

        def forward(self, x):
            return x * self.scale + self.shift

    B, K = 6, 16
    x = torch.randn(B, K, 8)
    y_ret = torch.randn(B, K, 4) * 0.4
    y_sl = (torch.rand(B, K, 2) > 0.65).float()
    target6 = torch.cat([y_ret, y_sl], dim=-1)
    valid = (torch.rand(B, K) > 0.25).float()
    valid[:, :3] = 1.0
    valid[-1, :] = 0.0  # all-invalid cross-section edge case!

    # Recency weights exp(-ln(2) * age / hl)
    ages = torch.arange(B - 1, -1, -1, dtype=torch.float32)
    row_w = torch.exp(-math.log(2.0) * ages / 3.0)

    B_dim = torch.export.Dim("B", min=1, max=1024)
    model = IdentityHead()
    res = mojo_torch.export_trainable(
        model, (x,), tmp_path / "loss_v3", name="loss_v3",
        dynamic_shapes=({0: B_dim},),
        target_cpu="x86-64-v3" if platform.machine() in ("x86_64", "AMD64") else None,
    )

    with res.load_trainable() as m:
        # Case A: Unmasked & masked via compute_grads (single-step exact d_out -> param grad parity)
        for tag, msk, beta in [("unmasked", None, 0.55), ("masked", valid, 0.55), ("tuple_target_ic08", valid, 0.80)]:
            model.zero_grad()
            pred_pt = model(x)
            loss_pt = ref_trading_v3_loss(pred_pt, target6, valid=msk, w_ic=beta)
            loss_pt.backward()

            tgt_arg = (y_ret, y_sl) if tag == "tuple_target_ic08" else target6
            loss_mj = m.compute_grads(x, tgt_arg, mask=msk, loss="trading_v3", loss_beta=beta)
            loss_err = abs(loss_mj - float(loss_pt.item()))
            grads_mj = m.get_grads(as_dict=True)
            grad_err = max(
                float(np.abs(grads_mj[pn] - p.grad.numpy()).max())
                for pn, p in model.named_parameters()
            )
            assert loss_err < 1e-5, f"LOSS_TRADING_V3 ({tag}) loss_err={loss_err}"
            assert grad_err < 1e-5, f"LOSS_TRADING_V3 ({tag}) grad_err={grad_err}"

        # Case B: Recency row-weighted via train_epochs(epochs=1, batch_size=B, optimizer='none', seed=-1)
        model.zero_grad()
        pred_pt = model(x)
        loss_pt_rw = ref_trading_v3_loss(pred_pt, target6, valid=valid, row_weights=row_w, w_ic=0.55)
        loss_pt_rw.backward()

        losses_rw = m.train_epochs(
            x, target6, mask=valid, row_weights=row_w,
            batch_size=B, epochs=1, loss="trading_v3", loss_beta=0.55,
            optimizer="none", lr=0.0, weight_decay=0.0, clip_norm=0.0, seed=-1,
        )
        rw_loss_err = abs(float(losses_rw[0]) - float(loss_pt_rw.item()))
        grads_rw = m.get_grads(as_dict=True)
        rw_grad_err = max(
            float(np.abs(grads_rw[pn] - p.grad.numpy()).max())
            for pn, p in model.named_parameters()
        )
        assert rw_loss_err < 1e-5, f"LOSS_TRADING_V3 (row_weighted) loss_err={rw_loss_err}"
        assert rw_grad_err < 1e-5, f"LOSS_TRADING_V3 (row_weighted) grad_err={rw_grad_err}"

    print(f"\n[LOSS_TRADING_V3 parity] loss_err={loss_err:.2e} grad_err={grad_err:.2e} | row_weighted loss_err={rw_loss_err:.2e} grad_err={rw_grad_err:.2e}")


@pytest.fixture(scope="module")
def compiled_cross_asset_mose(tmp_path_factory):
    """Export and build CrossAssetMoSE1hNet once with x86-64-v3 for parity + benchmark tests."""
    torch.manual_seed(702)
    target_cpu = "x86-64-v3" if platform.machine() in ("x86_64", "AMD64") else None
    model = CrossAssetMoSE1hNet(f_cur=16, c_1h=6, f_macro=8, d_1h=16, d_model=32, n_heads=4, n_experts=4)
    inputs_ex, _, _ = _make_cross_asset_batch(B=4, K=12, L=12, seed=11)
    B_dim = torch.export.Dim("B", min=1, max=1024)
    out_dir = tmp_path_factory.mktemp("xasset_mose_1h")
    res = mojo_torch.export_trainable(
        model,
        inputs_ex,
        out_dir,
        name="xasset_mose_1h",
        dynamic_shapes=({0: B_dim}, {0: B_dim}, {0: B_dim}, {0: B_dim}, {0: B_dim}),
        target_cpu=target_cpu,
    )
    so_path = res.build(shared_lib=True, main="c_api_train.mojo")
    return model, res, so_path


# ========================================================================= 2. CrossAssetMoSE1hNet Full Parity + Cosine + Shuffle + x86-64-v3
def test_cross_asset_mose_1h_grad_and_epochs_parity(compiled_cross_asset_mose):
    """Export CrossAssetMoSE1hNet (x86-64-v3, dynamic B across 5 inputs), verify:
      - 0 AVX-512 instructions
      - Forward parity across all 4 heads & multiple dynamic batch sizes
      - Exact gradient parity (< 1e-4) under LOSS_TRADING_V3
      - 5-step & 10-step AdamW + CosineAnnealingLR + SplitMix64 shuffle + recency row_weights via mt_train_epochs (< 1e-4)!
    """
    base_model, res, so_path = compiled_cross_asset_mose
    model = copy.deepcopy(base_model)
    assert so_path.exists()
    avx512_cnt = _check_no_avx512(so_path)
    assert avx512_cnt == 0, f"Found {avx512_cnt} AVX-512 instructions in x86-64-v3 build!"

    # Full dataset of N=10 rows, batch_size=4 -> 3 batches/epoch (4, 4, 2) -> 2 epochs = 6 steps (or N=20, bs=4, 1 ep = 5 steps!)
    # Use N=20, batch_size=4, epochs=1 -> exact 5-step AdamW + Cosine LR + shuffle + recency weights!
    N_rows = 20
    batch_size = 4
    epochs = 2  # 10 total steps across 2 shuffled epochs!
    inputs_all, target6_all, valid_all = _make_cross_asset_batch(B=N_rows, K=12, L=12, seed=22)
    ages = torch.arange(N_rows - 1, -1, -1, dtype=torch.float32)
    row_w = torch.exp(-math.log(2.0) * ages / 10.0)

    with res.load_trainable() as m:
        # 1. Dynamic batch forward parity (B=3 and B=7)
        for b_test in (3, 7):
            inp_b = tuple(t[:b_test] for t in inputs_all)
            outs_mj = m.forward(*inp_b)
            with torch.no_grad():
                outs_pt = model(*inp_b)
            assert len(outs_mj) == len(outs_pt) == 4
            for k, (om, op) in enumerate(zip(outs_mj, outs_pt)):
                np.testing.assert_allclose(om, op.numpy(), atol=ATOL, rtol=RTOL, err_msg=f"fwd B={b_test} out[{k}]")

        # 2. Exact single-step gradient parity under LOSS_TRADING_V3
        inp_g = tuple(t[:5] for t in inputs_all)
        tgt_g = target6_all[:5]
        val_g = valid_all[:5]
        model.zero_grad()
        out_pt = model(*inp_g)[0]
        loss_pt = ref_trading_v3_loss(out_pt, tgt_g, valid=val_g, w_ic=0.55)
        loss_pt.backward()

        loss_mj = m.compute_grads(inp_g, tgt_g, mask=val_g, loss="trading_v3", loss_beta=0.55)
        loss_err = abs(loss_mj - float(loss_pt.item()))
        grads_mj = m.get_grads(as_dict=True)
        max_grad_err = 0.0
        for pname, p in model.named_parameters():
            g_ref = np.zeros_like(p.detach().numpy()) if p.grad is None else p.grad.detach().numpy()
            err = float(np.abs(grads_mj[pname] - g_ref).max())
            max_grad_err = max(max_grad_err, err)
            np.testing.assert_allclose(grads_mj[pname], g_ref, atol=ATOL, rtol=RTOL, err_msg=f"grad:{pname}")
        assert loss_err < ATOL, f"CrossAssetMoSE1hNet loss_err={loss_err}"
        assert max_grad_err < ATOL, f"CrossAssetMoSE1hNet max_grad_err={max_grad_err}"

        # 3. Multi-epoch AdamW + CosineAnnealingLR + SplitMix64 shuffle + recency row_weights parity!
        lr_init = 2e-3
        lr_min = 2e-4
        wd = 1e-2
        clip_norm = 1.0
        seed = 42

        # PyTorch reference matching exact SplitMix64 shuffle & CosineAnnealingLR(T_max=total_steps)
        pt_model = copy.deepcopy(model)
        steps_per_ep = (N_rows + batch_size - 1) // batch_size
        total_steps = epochs * steps_per_ep
        opt = torch.optim.AdamW(pt_model.parameters(), lr=lr_init, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr_min)
        perms = splitmix64_shuffle_indices(N_rows, epochs, seed)
        pt_ep_losses = []
        for ep in range(epochs):
            perm = perms[ep]
            ep_l = []
            for b0 in range(0, N_rows, batch_size):
                idx = perm[b0 : b0 + batch_size]
                ib = tuple(t[idx] for t in inputs_all)
                tb = target6_all[idx]
                vb = valid_all[idx]
                rb = row_w[idx]
                opt.zero_grad()
                pred = pt_model(*ib)[0]
                loss = ref_trading_v3_loss(pred, tb, valid=vb, row_weights=rb, w_ic=0.55)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pt_model.parameters(), max_norm=clip_norm)
                opt.step()
                sched.step()
                ep_l.append(float(loss.item()))
            pt_ep_losses.append(sum(ep_l) / len(ep_l))

        # Native Mojo single-call mt_train_epochs!
        m.set_weights(model.state_dict())
        m.reset_optim()
        mj_ep_losses = m.train_epochs(
            inputs_all, target6_all, mask=valid_all, row_weights=row_w,
            batch_size=batch_size, epochs=epochs, loss="trading_v3", loss_beta=0.55,
            optimizer="adamw", lr=lr_init, lr_min=lr_min, weight_decay=wd,
            clip_norm=clip_norm, ttt_prox=0.0, seed=seed, n_workers=1,
        )
        assert mj_ep_losses.shape == (epochs,) and mj_ep_losses.dtype == np.float32
        ep_loss_err = float(np.abs(mj_ep_losses - np.array(pt_ep_losses, dtype=np.float32)).max())
        w_mj = m.get_weights(as_dict=True)
        max_weight_err = 0.0
        for pname, p in pt_model.named_parameters():
            err = float(np.abs(w_mj[pname] - p.detach().numpy()).max())
            max_weight_err = max(max_weight_err, err)
            np.testing.assert_allclose(w_mj[pname], p.detach().numpy(), atol=ATOL, rtol=RTOL, err_msg=f"epochs:{pname}")
        assert ep_loss_err < ATOL, f"mt_train_epochs per-epoch loss err={ep_loss_err}"
        assert max_weight_err < ATOL, f"mt_train_epochs weight err={max_weight_err}"

    print(
        f"\n[CrossAssetMoSE1hNet x86-64-v3 (AVX-512={avx512_cnt})] "
        f"max_grad_err={max_grad_err:.2e} | {total_steps}-step cosine+shuffle+row_w "
        f"max_weight_err={max_weight_err:.2e} ep_loss_err={ep_loss_err:.2e}"
    )


# ========================================================================= 3. Sequential, Tail Batch, Cosine LR, Row Weights & Proximal Anchor
def test_train_epochs_sequential_and_row_weighted_parity(tmp_path):
    """Verify mt_train_epochs with seed=-1 (sequential zero-copy), tail batches, row_weights, ttt_prox, and SGD."""
    torch.manual_seed(703)
    model = CompactTradingMoSE(f_in=24, r_in=8, n_experts=4, d_hidden=32, h_out=6)
    N_rows = 50  # batch_size=16 -> 3 full + 1 tail batch of size 2 -> 4 steps/epoch
    batch_size = 16
    epochs = 3
    x = torch.randn(N_rows, 24)
    r = torch.randn(N_rows, 8)
    y = torch.randn(N_rows, 6)
    msk = (torch.rand(N_rows, 6) > 0.2).float()
    ages = torch.arange(N_rows - 1, -1, -1, dtype=torch.float32)
    rw = torch.exp(-math.log(2.0) * ages / 15.0)

    B_dim = torch.export.Dim("B", min=1, max=4096)
    res = mojo_torch.export_trainable(
        model, (x[:16], r[:16]), tmp_path / "mose_seq", name="mose_seq",
        dynamic_shapes=({0: B_dim}, {0: B_dim}),
    )

    # PyTorch reference: sequential (seed=-1), smooth_l1 + mask + row_weights + ttt_prox + cosine LR
    pt_m = copy.deepcopy(model)
    base_sd = {k: v.detach().clone() for k, v in pt_m.named_parameters()}
    steps_per_ep = (N_rows + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    lr_init, lr_min, wd, clip_norm, ttt_prox = 3e-3, 3e-4, 1e-2, 0.8, 0.015
    opt = torch.optim.AdamW(pt_m.parameters(), lr=lr_init, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr_min)
    pt_losses = []
    for _ in range(epochs):
        ep_l = []
        for b0 in range(0, N_rows, batch_size):
            b1 = min(b0 + batch_size, N_rows)
            opt.zero_grad()
            pred = pt_m(x[b0:b1], r[b0:b1])
            raw = F.smooth_l1_loss(pred, y[b0:b1], beta=0.5, reduction="none")
            w_eff = msk[b0:b1] * rw[b0:b1].unsqueeze(-1)
            dl = (raw * w_eff).sum() / w_eff.sum()
            pl = sum(0.5 * ttt_prox * ((p - base_sd[n]) ** 2).sum() for n, p in pt_m.named_parameters())
            (dl + pl).backward()
            torch.nn.utils.clip_grad_norm_(pt_m.parameters(), max_norm=clip_norm)
            opt.step()
            sched.step()
            ep_l.append(float((dl + pl).item()))
        pt_losses.append(sum(ep_l) / len(ep_l))

    with res.load_trainable() as m:
        m.snapshot_base()
        mj_losses = m.train_epochs(
            (x, r), y, mask=msk, row_weights=rw,
            batch_size=batch_size, epochs=epochs, loss="smooth_l1", loss_beta=0.5,
            optimizer="adamw", lr=lr_init, lr_min=lr_min, weight_decay=wd,
            clip_norm=clip_norm, ttt_prox=ttt_prox, seed=-1,
        )
        w_mj = m.get_weights(as_dict=True)
        max_w_err = max(float(np.abs(w_mj[n] - p.detach().numpy()).max()) for n, p in pt_m.named_parameters())
        max_l_err = float(np.abs(mj_losses - np.array(pt_losses, dtype=np.float32)).max())
        assert max_w_err < ATOL, f"sequential row_w+prox weight err={max_w_err}"
        assert max_l_err < ATOL, f"sequential row_w+prox loss err={max_l_err}"

    print(f"\n[mt_train_epochs sequential+row_w+prox+cosine] max_weight_err={max_w_err:.2e} max_loss_err={max_l_err:.2e}")


# ========================================================================= 4. Multi-Handle Independence & Thread Parallelism
def test_multi_handle_independence_and_parallel_threads(tmp_path):
    """Verify 2+ independent TrainableMojoModel handles from the SAME .so train different targets
    simultaneously across threads with ZERO state cross-talk (bit-for-bit identical to isolated runs)."""
    torch.manual_seed(704)
    model = CompactTradingMoSE(f_in=32, r_in=8, n_experts=4, d_hidden=48, h_out=6)
    x = torch.randn(96, 32)
    r = torch.randn(96, 8)
    y_a = torch.randn(96, 6) + 2.0
    y_b = torch.randn(96, 6) - 2.0
    x_eval = torch.randn(16, 32)
    r_eval = torch.randn(16, 8)

    B_dim = torch.export.Dim("B", min=1, max=4096)
    out_dir = tmp_path / "multi_handle"
    res = mojo_torch.export_trainable(
        model, (x[:32], r[:32]), out_dir, name="multi_handle",
        dynamic_shapes=({0: B_dim}, {0: B_dim}),
    )
    res.build(shared_lib=True, main="c_api_train.mojo")

    # 1. Isolated sequential baselines for task A and task B
    with res.load_trainable() as ref_a:
        loss_ref_a = ref_a.train_epochs(
            (x, r), y_a, batch_size=32, epochs=6, loss="smooth_l1", loss_beta=0.5,
            lr=3e-3, lr_min=3e-4, weight_decay=1e-2, clip_norm=1.0, seed=11,
        )
        w_ref_a = ref_a.get_weights(as_dict=True)
        pred_ref_a = ref_a.forward(x_eval, r_eval)[0]

    with TrainableMojoModel.from_dir(out_dir) as ref_b:
        loss_ref_b = ref_b.train_epochs(
            (x, r), y_b, batch_size=32, epochs=6, loss="smooth_l1", loss_beta=0.5,
            lr=5e-3, lr_min=5e-4, weight_decay=2e-2, clip_norm=1.0, seed=99,
        )
        w_ref_b = ref_b.get_weights(as_dict=True)
        pred_ref_b = ref_b.forward(x_eval, r_eval)[0]

    # Confirm tasks A and B diverged significantly
    ab_diff = max(float(np.abs(w_ref_a[k] - w_ref_b[k]).max()) for k in w_ref_a)
    assert ab_diff > 1e-2, f"Expected A and B to diverge, got {ab_diff}"

    # 2. Concurrent multi-threaded execution on cloned handles from the SAME loaded .so!
    with res.load_trainable() as root:
        h_a = root.clone_handle()
        h_b = root.clone_handle()
        root_w_before = root.get_weights(as_dict=True)

        def run_a():
            ls = h_a.train_epochs(
                (x, r), y_a, batch_size=32, epochs=6, loss="smooth_l1", loss_beta=0.5,
                lr=3e-3, lr_min=3e-4, weight_decay=1e-2, clip_norm=1.0, seed=11,
            )
            return ls, h_a.get_weights(as_dict=True), h_a.forward(x_eval, r_eval)[0]

        def run_b():
            ls = h_b.train_epochs(
                (x, r), y_b, batch_size=32, epochs=6, loss="smooth_l1", loss_beta=0.5,
                lr=5e-3, lr_min=5e-4, weight_decay=2e-2, clip_norm=1.0, seed=99,
            )
            return ls, h_b.get_weights(as_dict=True), h_b.forward(x_eval, r_eval)[0]

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(run_a)
            fb = pool.submit(run_b)
            loss_par_a, w_par_a, pred_par_a = fa.result()
            loss_par_b, w_par_b, pred_par_b = fb.result()

        # Root handle must remain completely untouched (exact 0.0 diff!)
        root_w_after = root.get_weights(as_dict=True)
        for k in root_w_before:
            assert float(np.abs(root_w_after[k] - root_w_before[k]).max()) == 0.0

        # Concurrent A and B must match isolated references bit-for-bit (0.0 diff!)
        assert np.array_equal(loss_par_a, loss_ref_a)
        assert np.array_equal(loss_par_b, loss_ref_b)
        assert np.array_equal(pred_par_a, pred_ref_a)
        assert np.array_equal(pred_par_b, pred_ref_b)
        for k in w_ref_a:
            assert np.array_equal(w_par_a[k], w_ref_a[k]), f"A cross-talk on {k}"
            assert np.array_equal(w_par_b[k], w_ref_b[k]), f"B cross-talk on {k}"

        h_a.close()
        h_b.close()

    print(f"\n[Multi-handle concurrent ThreadPool] A vs B divergence={ab_diff:.3e} | cross-talk=0.0 (bit-exact!)")


# ========================================================================= 5. Speed Benchmark: mt_train_epochs (10 epochs) vs PyTorch CPU 1T & NT
def test_mt_train_epochs_speed_benchmark(tmp_path, compiled_cross_asset_mose):
    """Benchmark 10-epoch mt_train_epochs (x86-64-v3) on CrossAssetMoSE1hNet and TradingMoSE vs PyTorch CPU 1T & NT."""
    target_cpu = "x86-64-v3" if platform.machine() in ("x86_64", "AMD64") else None
    default_threads = torch.get_num_threads()
    epochs = 10

    # --- Workload A: CompactTradingMoSE (N=512, bs=64 -> 80 steps over 10 epochs)
    torch.manual_seed(705)
    mose = CompactTradingMoSE(f_in=48, r_in=12, n_experts=4, d_hidden=64, h_out=8)
    x_m = torch.randn(512, 48)
    r_m = torch.randn(512, 12)
    y_m = torch.randn(512, 8)
    B_dim = torch.export.Dim("B", min=1, max=4096)
    res_mose = mojo_torch.export_trainable(
        mose, (x_m[:64], r_m[:64]), tmp_path / "bench_ep_mose", name="bench_ep_mose",
        dynamic_shapes=({0: B_dim}, {0: B_dim}),
        target_cpu=target_cpu,
    )
    res_mose.build(shared_lib=True, main="c_api_train.mojo")

    with res_mose.load_trainable() as m:
        # Warmup
        m.train_epochs((x_m, r_m), y_m, batch_size=64, epochs=2, loss="smooth_l1", loss_beta=0.5, lr=1e-3, lr_min=1e-4, seed=42)
        ts = []
        for _ in range(5):
            m.set_weights(mose.state_dict())
            m.reset_optim()
            t0 = time.perf_counter_ns()
            m.train_epochs(
                (x_m, r_m), y_m, batch_size=64, epochs=epochs, loss="smooth_l1", loss_beta=0.5,
                lr=1e-3, lr_min=1e-4, weight_decay=1e-2, clip_norm=1.0, seed=42,
            )
            ts.append((time.perf_counter_ns() - t0) / 1e6)
        mj_mose_ms = float(statistics.median(ts))

    def bench_pt_mose(threads: int) -> float:
        prev = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            perms = splitmix64_shuffle_indices(512, epochs, 42)
            n_reps = 4 if threads == 1 else 2
            ts_pt = []
            for rep in range(n_reps):
                pm = copy.deepcopy(mose)
                opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * 8, eta_min=1e-4)
                t0 = time.perf_counter_ns()
                for ep in range(epochs):
                    perm = perms[ep]
                    for b0 in range(0, 512, 64):
                        idx = perm[b0 : b0 + 64]
                        opt.zero_grad()
                        loss = F.smooth_l1_loss(pm(x_m[idx], r_m[idx]), y_m[idx], beta=0.5)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                        opt.step()
                        sched.step()
                dt = (time.perf_counter_ns() - t0) / 1e6
                if rep >= 1:
                    ts_pt.append(dt)
            return float(statistics.median(ts_pt))
        finally:
            torch.set_num_threads(prev)

    pt1_mose_ms = bench_pt_mose(1)
    ptn_mose_ms = bench_pt_mose(default_threads)

    # --- Workload B: CrossAssetMoSE1hNet (N=64, K=12, L=12, bs=16 -> 40 steps over 10 epochs, LOSS_TRADING_V3)
    xnet_base, res_xnet, _ = compiled_cross_asset_mose
    xnet = copy.deepcopy(xnet_base)
    inp_x, tgt_x, val_x = _make_cross_asset_batch(B=64, K=12, L=12, seed=77)

    with res_xnet.load_trainable() as m:
        m.train_epochs(inp_x, tgt_x, mask=val_x, batch_size=16, epochs=2, loss="trading_v3", loss_beta=0.55, lr=1e-3, lr_min=1e-4, seed=42)
        ts = []
        for _ in range(3):
            m.set_weights(xnet.state_dict())
            m.reset_optim()
            t0 = time.perf_counter_ns()
            m.train_epochs(
                inp_x, tgt_x, mask=val_x, batch_size=16, epochs=epochs,
                loss="trading_v3", loss_beta=0.55, lr=1e-3, lr_min=1e-4,
                weight_decay=1e-2, clip_norm=1.0, seed=42,
            )
            ts.append((time.perf_counter_ns() - t0) / 1e6)
        mj_xnet_ms = float(statistics.median(ts))

    def bench_pt_xnet(threads: int) -> float:
        prev = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            perms = splitmix64_shuffle_indices(64, epochs, 42)
            n_reps = 3 if threads == 1 else 2
            ts_pt = []
            for rep in range(n_reps):
                pm = copy.deepcopy(xnet)
                opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * 4, eta_min=1e-4)
                t0 = time.perf_counter_ns()
                for ep in range(epochs):
                    perm = perms[ep]
                    for b0 in range(0, 64, 16):
                        idx = perm[b0 : b0 + 16]
                        ib = tuple(t[idx] for t in inp_x)
                        opt.zero_grad()
                        loss = ref_trading_v3_loss(pm(*ib)[0], tgt_x[idx], valid=val_x[idx], w_ic=0.55)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                        opt.step()
                        sched.step()
                dt = (time.perf_counter_ns() - t0) / 1e6
                if rep >= 1:
                    ts_pt.append(dt)
            return float(statistics.median(ts_pt))
        finally:
            torch.set_num_threads(prev)

    pt1_xnet_ms = bench_pt_xnet(1)
    ptn_xnet_ms = bench_pt_xnet(default_threads)

    print(
        f"\n[mt_train_epochs 10ep TradingMoSE (N=512, B=64, smooth_l1)] "
        f"Mojo={mj_mose_ms:.2f}ms | PT-1T={pt1_mose_ms:.2f}ms ({pt1_mose_ms / mj_mose_ms:.2f}x) | "
        f"PT-{default_threads}T={ptn_mose_ms:.2f}ms ({ptn_mose_ms / mj_mose_ms:.2f}x)"
    )
    print(
        f"[mt_train_epochs 10ep CrossAssetMoSE1hNet (N=64, K=12, L=12, B=16, trading_v3)] "
        f"Mojo={mj_xnet_ms:.2f}ms | PT-1T={pt1_xnet_ms:.2f}ms ({pt1_xnet_ms / mj_xnet_ms:.2f}x) | "
        f"PT-{default_threads}T={ptn_xnet_ms:.2f}ms ({ptn_xnet_ms / mj_xnet_ms:.2f}x)"
    )
    assert mj_mose_ms > 0 and mj_xnet_ms > 0
