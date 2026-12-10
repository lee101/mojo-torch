#!/usr/bin/env python3
"""Standalone benchmark suite for mojo-torch v0.2.0 (C-ABI FFI inference, AOT training, Online TTT).

    CUDA_VISIBLE_DEVICES="" python3 benchmarks/bench_train_and_ffi.py [--iters 200] [--train-steps 200]
        [--target-cpu x86-64-v3] [--out benchmarks/results_v020.json]

Measures on CPU (zero external repo dependencies):
  (a) In-process zero-copy C-ABI `SharedLibModel` inference vs PyTorch CPU (1T and default NT)
  (b) `TrainableMojoModel` 200-step AdamW training loop (`train_step`) vs PyTorch CPU (1T and NT)
  (c) Multi-epoch Online TTT (`ttt_adapt`, proximal anchor `ttt_prox=0.02`) vs PyTorch CPU (1T and NT)

Also checks numerical parity against PyTorch for every benchmarked workload and optionally
verifies zero AVX-512 / non-x86-64-v3 instructions via `objdump -d` when targeting `x86-64-v3`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import mojo_torch  # noqa: E402
from models import ConvNet1d, GRUNet, MLP  # noqa: E402


# ========================================================================= Standalone Models
class MoSE4Net(nn.Module):
    """4-Expert Mixture of Specialized Experts (softmax router + SiLU + clamp + skip)."""

    def __init__(self, f_dim: int = 71, r_dim: int = 11, n_exp: int = 4, h_dim: int = 48, o_dim: int = 8) -> None:
        super().__init__()
        self.n_exp = n_exp
        self.w_gate = nn.Parameter(torch.randn(n_exp, r_dim) * 0.1)
        self.b_gate = nn.Parameter(torch.zeros(n_exp))
        self.w1 = nn.Parameter(torch.randn(n_exp, h_dim, f_dim) * (1.0 / math.sqrt(f_dim)))
        self.b1 = nn.Parameter(torch.zeros(n_exp, h_dim))
        self.w2 = nn.Parameter(torch.randn(n_exp, o_dim, h_dim) * (0.5 / math.sqrt(h_dim)))
        self.b2 = nn.Parameter(torch.zeros(n_exp, o_dim))
        self.w_skip = nn.Parameter(torch.randn(o_dim, f_dim) * (0.5 / math.sqrt(f_dim)))
        self.b_skip = nn.Parameter(torch.zeros(o_dim))

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        ge = F.softmax(F.linear(r, self.w_gate, self.b_gate), dim=-1)
        y = F.linear(x, self.w_skip, self.b_skip)
        for e in range(self.n_exp):
            zh = torch.clamp(F.linear(x, self.w1[e], self.b1[e]), -20.0, 20.0)
            he = F.silu(zh)
            ye = F.linear(he, self.w2[e], self.b2[e])
            y = y + ge[:, e : e + 1] * ye
        return y


class CrossAssetAlphaBlock(nn.Module):
    """Cross-asset transformer block: LayerNorm + masked SDPA + graph einsum + SwiGLU."""

    def __init__(self, d: int = 64, heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.graph_bias_proj = nn.Linear(1, heads)
        self.graph_msg_proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        d_ff = d * ffn_mult
        self.w_gate = nn.Linear(d, d_ff, bias=False)
        self.w_up = nn.Linear(d, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, N, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, N, self.heads, self.hd).transpose(1, 2)
        gb = self.graph_bias_proj(adj.unsqueeze(-1)).permute(0, 3, 1, 2)
        key_invalid = ~valid_mask.unsqueeze(1).unsqueeze(2)
        attn_bias = gb.masked_fill(key_invalid, float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn = self.out_proj(attn.transpose(1, 2).reshape(B, N, D))
        msg = torch.einsum("bij,sbjd->sbid", adj, h.unsqueeze(0)).squeeze(0)
        x = x + attn + self.graph_msg_proj(msg)
        u = self.ln2(x)
        out = x + self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))
        return torch.where(valid_mask.unsqueeze(-1), out, 0.0)


class ResidualMLP(nn.Module):
    def __init__(self, d_in: int = 48, d_hid: int = 64, d_out: int = 8) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hid)
        self.ln1 = nn.LayerNorm(d_hid)
        self.fc2 = nn.Linear(d_hid, d_hid)
        self.rms = nn.RMSNorm(d_hid)
        self.fc3 = nn.Linear(d_hid, d_hid, bias=False)
        self.head = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.ln1(self.fc1(x)))
        h = h + F.silu(self.fc2(h))
        h = h + F.gelu(self.rms(self.fc3(h)), approximate="tanh")
        return self.head(h)


class TrainConv1dNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(8, 16, kernel_size=3, padding=1)
        self.c2 = nn.Conv1d(16, 16, kernel_size=3, stride=2, padding=1, groups=4)
        self.c3 = nn.Conv1d(16, 12, kernel_size=3, padding=2, dilation=2, bias=False)
        self.head = nn.Linear(12, 6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.c1(x))
        h = F.leaky_relu(self.c2(h), negative_slope=0.1)
        h = F.elu(self.c3(h), alpha=0.8)
        return self.head(h.mean(dim=-1))


class MaskedMHABlock(nn.Module):
    def __init__(self, d: int = 32, heads: int = 4) -> None:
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

    def forward(self, x: torch.Tensor, rel_dist: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.heads, self.hd).transpose(1, 2)
        learned_bias = self.bias_proj(rel_dist.unsqueeze(-1)).permute(0, 3, 1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=learned_bias + attn_mask)
        a = self.out_proj(a.transpose(1, 2).reshape(B, L, D))
        x = x + a
        u = self.ln2(x)
        return x + self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))


# ========================================================================= Helpers
def _cpu_model_name() -> str:
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.lower().startswith("model name"):
                return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _mojo_version() -> str:
    try:
        r = subprocess.run([mojo_torch.find_mojo(), "--version"], capture_output=True, text=True, check=True)
        return r.stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"


def _check_no_avx512(so_path: Path) -> dict[str, Any]:
    """Disassemble shared lib and confirm zero AVX-512 (zmm / k-mask / evex) instructions."""
    if platform.machine() not in ("x86_64", "AMD64"):
        return {"checked": False, "reason": f"non-x86_64 ({platform.machine()})"}
    try:
        r = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-M", "intel", str(so_path)], capture_output=True, text=True, check=True)
    except Exception as e:
        return {"checked": False, "reason": str(e)}
    avx512_re = re.compile(r"\bzmm\d+\b|\bk[0-7]\b|\{k[0-7]\}|\bvpternlog|\bvpermt2")
    hits = [ln.strip() for ln in r.stdout.splitlines() if avx512_re.search(ln)]
    return {"checked": True, "avx512_count": len(hits), "pass": len(hits) == 0}


def _bench_pt_infer(model: nn.Module, inputs: tuple, iters: int, threads: int) -> dict[str, float]:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            for _ in range(15):
                model(*inputs)
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                model(*inputs)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
        return {"median_ms": float(statistics.median(ts)), "min_ms": float(min(ts))}
    finally:
        torch.set_num_threads(prev)


def _bench_pt_train(
    model: nn.Module,
    inputs: tuple,
    target: torch.Tensor,
    loss_name: str,
    loss_beta: float,
    steps: int,
    threads: int,
) -> tuple[float, dict[str, np.ndarray]]:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        pm = copy.deepcopy(model)
        opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
        # Warmup on a throwaway clone so returned weights reflect exact `steps` from init
        warm = copy.deepcopy(model)
        wopt = torch.optim.AdamW(warm.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(10):
            wopt.zero_grad()
            out = warm(*inputs)
            loss = F.smooth_l1_loss(out, target, beta=loss_beta) if loss_name == "smooth_l1" else F.mse_loss(out, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(warm.parameters(), 1.0)
            wopt.step()

        t0 = time.perf_counter_ns()
        for _ in range(steps):
            opt.zero_grad()
            out = pm(*inputs)
            loss = F.smooth_l1_loss(out, target, beta=loss_beta) if loss_name == "smooth_l1" else F.mse_loss(out, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
            opt.step()
        total_ms = (time.perf_counter_ns() - t0) / 1e6
        weights = {k: v.detach().numpy().copy() for k, v in pm.named_parameters()}
        return float(total_ms), weights
    finally:
        torch.set_num_threads(prev)


def _bench_pt_ttt(
    model: nn.Module,
    x_ttt: torch.Tensor,
    r_ttt: torch.Tensor,
    y_ttt: torch.Tensor,
    epochs: int,
    batch_size: int,
    ttt_prox: float,
    reps: int,
    threads: int,
) -> tuple[float, dict[str, np.ndarray]]:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        pm = copy.deepcopy(model)
        base_sd = {k: v.detach().clone() for k, v in pm.named_parameters()}
        n_rows = int(x_ttt.shape[0])
        ts = []
        for rep in range(reps + 2):
            with torch.no_grad():
                for k, p in pm.named_parameters():
                    p.copy_(base_sd[k])
            opt = torch.optim.AdamW(pm.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
            t0 = time.perf_counter_ns()
            for _ in range(epochs):
                for b0 in range(0, n_rows, batch_size):
                    b1 = min(b0 + batch_size, n_rows)
                    opt.zero_grad()
                    pred = pm(x_ttt[b0:b1], r_ttt[b0:b1])
                    dl = F.smooth_l1_loss(pred, y_ttt[b0:b1], beta=0.5)
                    pl = sum(0.5 * ttt_prox * ((p - base_sd[n]) ** 2).sum() for n, p in pm.named_parameters())
                    (dl + pl).backward()
                    torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
                    opt.step()
            dt = (time.perf_counter_ns() - t0) / 1e6
            if rep >= 2:
                ts.append(dt)
        weights = {k: v.detach().numpy().copy() for k, v in pm.named_parameters()}
        return float(statistics.median(ts)), weights
    finally:
        torch.set_num_threads(prev)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark mojo-torch v0.2.0 C-ABI inference, training & Online TTT")
    ap.add_argument("--iters", type=int, default=200, help="Inference timing iterations")
    ap.add_argument("--train-steps", type=int, default=200, help="Training loop steps")
    ap.add_argument("--ttt-reps", type=int, default=12, help="Online TTT median repetitions")
    ap.add_argument(
        "--target-cpu",
        default="x86-64-v3" if platform.machine() in ("x86_64", "AMD64") else "",
        help="Target CPU for mojo build (default: x86-64-v3 on x86_64, native if empty)",
    )
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results_v020.json"), help="Output JSON path")
    args = ap.parse_args()

    target_cpu = args.target_cpu.strip() or None
    default_threads = torch.get_num_threads()
    isa_summary: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="mt_v020_bench_") as td:
        tmp = Path(td)

        # ------------------------------------------------------------------ (a) C-ABI Inference
        infer_cases: list[tuple[str, str, nn.Module, tuple]] = []
        torch.manual_seed(10)
        infer_cases.append(("mlp_b1", "[1,64]", MLP().eval(), (torch.randn(1, 64),)))
        torch.manual_seed(11)
        infer_cases.append(("conv1d_kws", "[1,40,100]", ConvNet1d().eval(), (torch.randn(1, 40, 100),)))
        torch.manual_seed(12)
        infer_cases.append(("gru_b1", "[1,100,40]", GRUNet().eval(), (torch.randn(1, 100, 40),)))
        torch.manual_seed(13)
        infer_cases.append((
            "mose4_b64",
            "[64,71]+[64,11]",
            MoSE4Net(71, 11, 4, 48, 8).eval(),
            (torch.randn(64, 71), torch.randn(64, 11)),
        ))
        torch.manual_seed(14)
        valid_ca = torch.ones(2, 32, dtype=torch.bool)
        valid_ca[0, 28:] = False
        valid_ca[1, 30:] = False
        infer_cases.append((
            "cross_asset_block",
            "[2,32,64]",
            CrossAssetAlphaBlock(64, 4, 2).eval(),
            (torch.randn(2, 32, 64), torch.randn(2, 32, 32) * 0.1, valid_ca),
        ))

        infer_rows: list[dict[str, Any]] = []
        for name, shape_desc, model, inputs in infer_cases:
            res = mojo_torch.export(model, inputs, tmp / f"inf_{name}", name=name, emit_shared_lib=True)
            so = res.build(shared_lib=True, target_cpu=target_cpu)
            if name == "mose4_b64" and target_cpu == "x86-64-v3":
                isa_summary["infer_mose4_so"] = _check_no_avx512(so)
            with torch.no_grad():
                ref = model(*inputs)
            ref_t = (ref,) if isinstance(ref, torch.Tensor) else ref
            with res.load() as m:
                outs = m(*inputs)
                max_err = max(float(np.abs(o - r.numpy()).max()) for o, r in zip(outs, ref_t))
                mj = m.bench(*inputs, iters=args.iters, warmup=15)
            pt1 = _bench_pt_infer(model, inputs, args.iters, 1)
            ptn = _bench_pt_infer(model, inputs, args.iters, default_threads)
            best_pt = min(pt1["median_ms"], ptn["median_ms"])
            row = {
                "model": name,
                "input_shape": shape_desc,
                "params": int(res.manifest["parameters"]),
                "mojo_median_ms": mj["median_ms"],
                "mojo_min_ms": mj["min_ms"],
                "pt1_median_ms": pt1["median_ms"],
                "ptN_median_ms": ptn["median_ms"],
                "speedup_vs_pt1": pt1["median_ms"] / mj["median_ms"],
                "speedup_vs_ptN": ptn["median_ms"] / mj["median_ms"],
                "speedup_vs_best_pt": best_pt / mj["median_ms"],
                "max_abs_err": max_err,
            }
            infer_rows.append(row)
            print(f"[infer] {name}: Mojo={mj['median_ms']:.4f}ms | PT1={pt1['median_ms']:.4f}ms ({row['speedup_vs_pt1']:.2f}x) | PT{default_threads}={ptn['median_ms']:.4f}ms ({row['speedup_vs_ptN']:.2f}x) | err={max_err:.2e}", flush=True)

        # ------------------------------------------------------------------ (b) 200-step Training Loop
        train_cases: list[tuple[str, str, nn.Module, tuple, torch.Tensor, str, float]] = []
        torch.manual_seed(20)
        train_cases.append((
            "mose4_b64",
            "[64,71]+[64,11]",
            MoSE4Net(71, 11, 4, 48, 8),
            (torch.randn(64, 71), torch.randn(64, 11)),
            torch.randn(64, 8),
            "smooth_l1",
            0.5,
        ))
        torch.manual_seed(21)
        train_cases.append((
            "residual_mlp_b64",
            "[64,48]",
            ResidualMLP(48, 64, 8),
            (torch.randn(64, 48),),
            torch.randn(64, 8),
            "smooth_l1",
            0.5,
        ))
        torch.manual_seed(22)
        train_cases.append((
            "conv1d_net_b8",
            "[8,8,25]",
            TrainConv1dNet(),
            (torch.randn(8, 8, 25),),
            torch.randn(8, 6),
            "smooth_l1",
            0.3,
        ))
        torch.manual_seed(23)
        B_mha, L_mha, D_mha = 2, 16, 32
        am_mha = torch.zeros(B_mha, 1, L_mha, L_mha)
        am_mha[0, 0, :, 12:] = -1e9
        train_cases.append((
            "masked_mha_b2",
            "[2,16,32]",
            MaskedMHABlock(D_mha, 4),
            (torch.randn(B_mha, L_mha, D_mha), torch.randn(B_mha, L_mha, L_mha) * 0.2, am_mha),
            torch.randn(B_mha, L_mha, D_mha),
            "mse",
            1.0,
        ))

        train_rows: list[dict[str, Any]] = []
        for name, shape_desc, model, inputs, target, loss_name, loss_beta in train_cases:
            res = mojo_torch.export_trainable(model, inputs, tmp / f"tr_{name}", name=f"tr_{name}")
            so = res.build(shared_lib=True, main="c_api_train.mojo", target_cpu=target_cpu)
            if name == "mose4_b64" and target_cpu == "x86-64-v3":
                isa_summary["train_mose4_so"] = _check_no_avx512(so)
            with res.load_trainable() as m:
                # Warmup
                for _ in range(10):
                    m.train_step(inputs, target, loss=loss_name, loss_beta=loss_beta, lr=1e-3, wd=1e-2, clip_norm=1.0)
                m.set_weights(model.state_dict())
                m.reset_optim()
                t0 = time.perf_counter_ns()
                for _ in range(args.train_steps):
                    m.train_step(inputs, target, loss=loss_name, loss_beta=loss_beta, lr=1e-3, wd=1e-2, clip_norm=1.0)
                mj_total_ms = (time.perf_counter_ns() - t0) / 1e6
                w_mj = m.get_weights(as_dict=True)

            pt1_total_ms, w_pt1 = _bench_pt_train(model, inputs, target, loss_name, loss_beta, args.train_steps, 1)
            ptn_total_ms, _ = _bench_pt_train(model, inputs, target, loss_name, loss_beta, args.train_steps, default_threads)
            max_w_err = max(float(np.abs(w_mj[k] - w_pt1[k]).max()) for k in w_pt1)
            best_pt = min(pt1_total_ms, ptn_total_ms)
            row = {
                "model": name,
                "input_shape": shape_desc,
                "params": int(res.manifest["parameters"]),
                "loss": loss_name,
                "steps": args.train_steps,
                "mojo_total_ms": mj_total_ms,
                "mojo_step_ms": mj_total_ms / args.train_steps,
                "pt1_total_ms": pt1_total_ms,
                "ptN_total_ms": ptn_total_ms,
                "speedup_vs_pt1": pt1_total_ms / mj_total_ms,
                "speedup_vs_ptN": ptn_total_ms / mj_total_ms,
                "speedup_vs_best_pt": best_pt / mj_total_ms,
                "max_weight_err": max_w_err,
            }
            train_rows.append(row)
            print(
                f"[train {args.train_steps} steps] {name}: Mojo={mj_total_ms:.2f}ms ({row['mojo_step_ms']:.3f}ms/step) | "
                f"PT1={pt1_total_ms:.2f}ms ({row['speedup_vs_pt1']:.2f}x) | "
                f"PT{default_threads}={ptn_total_ms:.2f}ms ({row['speedup_vs_ptN']:.2f}x) | w_err={max_w_err:.2e}",
                flush=True,
            )

        # ------------------------------------------------------------------ (c) Multi-Epoch Online TTT
        torch.manual_seed(30)
        mose_ttt = MoSE4Net(71, 11, 4, 48, 8)
        x_ttt = torch.randn(256, 71)
        r_ttt = torch.randn(256, 11)
        y_ttt = torch.randn(256, 8)
        x_eval = torch.randn(64, 71)
        r_eval = torch.randn(64, 11)
        B_dim = torch.export.Dim("B", min=1, max=4096)
        res_ttt = mojo_torch.export_trainable(
            mose_ttt,
            (x_ttt[:64], r_ttt[:64]),
            tmp / "ttt_mose4",
            name="ttt_mose4",
            dynamic_shapes=({0: B_dim}, {0: B_dim}),
        )
        res_ttt.build(shared_lib=True, main="c_api_train.mojo", target_cpu=target_cpu)

        ttt_rows: list[dict[str, Any]] = []
        with res_ttt.load_trainable() as m:
            m.snapshot_base()
            # Warmup
            m.ttt_adapt((x_ttt, r_ttt), y_ttt, epochs=2, batch_size=64, loss="smooth_l1", loss_beta=0.5, lr=1e-3, wd=1e-2, clip_norm=1.0, ttt_prox=0.02)
            for ep in (2, 3, 5):
                ts = []
                for _ in range(args.ttt_reps):
                    m.reset_base()
                    t0 = time.perf_counter_ns()
                    m.ttt_adapt(
                        (x_ttt, r_ttt),
                        y_ttt,
                        epochs=ep,
                        batch_size=64,
                        loss="smooth_l1",
                        loss_beta=0.5,
                        lr=1e-3,
                        wd=1e-2,
                        clip_norm=1.0,
                        ttt_prox=0.02,
                    )
                    ts.append((time.perf_counter_ns() - t0) / 1e6)
                mj_med = float(statistics.median(ts))
                w_mj = m.get_weights(as_dict=True)
                pred_mj = m.forward(x_eval, r_eval)[0]

                pt1_med, w_pt1 = _bench_pt_ttt(mose_ttt, x_ttt, r_ttt, y_ttt, ep, 64, 0.02, args.ttt_reps, 1)
                ptn_med, _ = _bench_pt_ttt(mose_ttt, x_ttt, r_ttt, y_ttt, ep, 64, 0.02, args.ttt_reps, default_threads)

                pm_eval = copy.deepcopy(mose_ttt)
                with torch.no_grad():
                    for k, p in pm_eval.named_parameters():
                        p.copy_(torch.from_numpy(w_pt1[k]))
                    pred_pt = pm_eval(x_eval, r_eval).numpy()

                max_w_err = max(float(np.abs(w_mj[k] - w_pt1[k]).max()) for k in w_pt1)
                max_p_err = float(np.abs(pred_mj - pred_pt).max())
                best_pt = min(pt1_med, ptn_med)
                row = {
                    "model": "mose4_ttt",
                    "rows": 256,
                    "batch_size": 64,
                    "epochs": ep,
                    "ttt_prox": 0.02,
                    "mojo_median_ms": mj_med,
                    "pt1_median_ms": pt1_med,
                    "ptN_median_ms": ptn_med,
                    "speedup_vs_pt1": pt1_med / mj_med,
                    "speedup_vs_ptN": ptn_med / mj_med,
                    "speedup_vs_best_pt": best_pt / mj_med,
                    "max_weight_err": max_w_err,
                    "max_pred_err": max_p_err,
                }
                ttt_rows.append(row)
                print(
                    f"[ttt N=256 bs=64 ep={ep} prox=0.02] Mojo={mj_med:.3f}ms | "
                    f"PT1={pt1_med:.3f}ms ({row['speedup_vs_pt1']:.2f}x) | "
                    f"PT{default_threads}={ptn_med:.3f}ms ({row['speedup_vs_ptN']:.2f}x) | "
                    f"w_err={max_w_err:.2e} pred_err={max_p_err:.2e}",
                    flush=True,
                )

    meta = {
        "version": mojo_torch.__version__,
        "cpu": _cpu_model_name(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mojo": _mojo_version(),
        "target_cpu": target_cpu or "native",
        "torch_threads_default": default_threads,
        "iters": args.iters,
        "train_steps": args.train_steps,
        "ttt_reps": args.ttt_reps,
        "isa_check": isa_summary,
    }
    payload = {
        "meta": meta,
        "inference_c_abi": infer_rows,
        "training_200steps": train_rows,
        "online_ttt": ttt_rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # Print crisp Markdown tables
    print("\n### (a) In-Process C-ABI Inference (`SharedLibModel`)")
    print(f"| model | input | params | Mojo C-ABI median (min) | PyTorch 1T | PyTorch {default_threads}T | speedup vs PT 1T | speedup vs PT {default_threads}T | max abs err |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in infer_rows:
        print(
            f"| {r['model']} | `{r['input_shape']}` | {r['params']:,} | "
            f"{r['mojo_median_ms']:.4f} ({r['mojo_min_ms']:.4f}) ms | "
            f"{r['pt1_median_ms']:.4f} ms | {r['ptN_median_ms']:.4f} ms | "
            f"**{r['speedup_vs_pt1']:.1f}x** | **{r['speedup_vs_ptN']:.1f}x** | {r['max_abs_err']:.2e} |"
        )

    print(f"\n### (b) AOT Native Training (`TrainableMojoModel`, {args.train_steps} AdamW steps + grad clip)")
    print(f"| model | input | params | loss | Mojo {args.train_steps}-step (per step) | PyTorch 1T | PyTorch {default_threads}T | speedup vs PT 1T | speedup vs PT {default_threads}T | max weight err |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for r in train_rows:
        print(
            f"| {r['model']} | `{r['input_shape']}` | {r['params']:,} | `{r['loss']}` | "
            f"{r['mojo_total_ms']:.2f} ms ({r['mojo_step_ms']:.3f} ms) | "
            f"{r['pt1_total_ms']:.2f} ms | {r['ptN_total_ms']:.2f} ms | "
            f"**{r['speedup_vs_pt1']:.1f}x** | **{r['speedup_vs_ptN']:.1f}x** | {r['max_weight_err']:.2e} |"
        )

    print("\n### (c) Zero-Python-Roundtrip Online TTT (`mt_ttt_adapt`, N=256, batch_size=64, ttt_prox=0.02)")
    print(f"| epochs | Mojo `ttt_adapt` median | PyTorch 1T median | PyTorch {default_threads}T median | speedup vs PT 1T | speedup vs PT {default_threads}T | max weight err | max pred err |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ttt_rows:
        print(
            f"| {r['epochs']} | {r['mojo_median_ms']:.3f} ms | {r['pt1_median_ms']:.3f} ms | "
            f"{r['ptN_median_ms']:.3f} ms | **{r['speedup_vs_pt1']:.1f}x** | **{r['speedup_vs_ptN']:.1f}x** | "
            f"{r['max_weight_err']:.2e} | {r['max_pred_err']:.2e} |"
        )


if __name__ == "__main__":
    main()
