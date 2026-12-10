"""Comprehensive tests for AVX2 GEMM (NN/NT/TN), trading ops, and zero-copy C-ABI shared libs."""
from __future__ import annotations

import ctypes
import os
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
from mojo_torch.oplib import LIB_DIR
from mojo_torch.runtime import SharedLibModel, build, find_mojo

ATOL = 1e-4
RTOL = 1e-4


def _torch_bench_ms(model: nn.Module, inputs: tuple, iters: int = 200, threads: int = 1) -> dict:
    prev = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with torch.inference_mode():
            for _ in range(10):
                model(*inputs)
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                model(*inputs)
                ts.append((time.perf_counter_ns() - t0) / 1e6)
        return {
            "mean_ms": float(sum(ts) / len(ts)),
            "median_ms": float(statistics.median(ts)),
            "min_ms": float(min(ts)),
        }
    finally:
        torch.set_num_threads(prev)


def _check_shared(model: nn.Module, inputs: tuple, out_dir: Path, name: str, atol: float = ATOL, **export_kw):
    model.eval()
    with torch.no_grad():
        ref = model(*inputs)
    if isinstance(ref, torch.Tensor):
        ref = (ref,)
    res = mojo_torch.export(model, inputs, out_dir, name=name, emit_shared_lib=True, **export_kw)
    res.build(shared_lib=True)
    with res.load() as m:
        outs = m(*inputs)
    assert len(outs) == len(ref)
    errs = []
    for o, r in zip(outs, ref):
        rn = r.detach().cpu().to(torch.float32).numpy()
        assert o.shape == rn.shape, (o.shape, rn.shape)
        assert not np.isnan(o).any(), f"NaN in output for {name}"
        np.testing.assert_allclose(o, rn, atol=atol, rtol=RTOL)
        errs.append(float(np.abs(o - rn).max()) if rn.size else 0.0)
    return res, errs


# ========================================================================= 1. GEMM NN/NT/TN & Tensor.view_external
_GEMM_HARNESS_MOJO = """
from tensor import Tensor, FPtr, shp
from ops.linear import gemm_nn_into, gemm_nt_into, gemm_tn_into

@export("test_gemm_nn")
def test_gemm_nn(
    a_addr: Int, b_addr: Int, c_addr: Int,
    M: Int, N: Int, K: Int, accum: Int, n_workers: Int
) abi("C") -> Int32:
    gemm_nn_into(
        FPtr(unsafe_from_address=a_addr), K,
        FPtr(unsafe_from_address=b_addr), N,
        FPtr(unsafe_from_address=c_addr), N,
        M, N, K, accum != 0, n_workers
    )
    return 0

@export("test_gemm_nt")
def test_gemm_nt(
    a_addr: Int, b_addr: Int, c_addr: Int,
    M: Int, N: Int, K: Int, accum: Int, n_workers: Int
) abi("C") -> Int32:
    gemm_nt_into(
        FPtr(unsafe_from_address=a_addr), K,
        FPtr(unsafe_from_address=b_addr), K,
        FPtr(unsafe_from_address=c_addr), N,
        M, N, K, accum != 0, n_workers
    )
    return 0

@export("test_gemm_tn")
def test_gemm_tn(
    a_addr: Int, b_addr: Int, c_addr: Int,
    M: Int, N: Int, K: Int, accum: Int, n_workers: Int
) abi("C") -> Int32:
    gemm_tn_into(
        FPtr(unsafe_from_address=a_addr), M,
        FPtr(unsafe_from_address=b_addr), N,
        FPtr(unsafe_from_address=c_addr), N,
        M, N, K, accum != 0, n_workers
    )
    return 0

@export("test_view_external")
def test_view_external(src_addr: Int, dst_addr: Int, rows: Int, cols: Int) abi("C") -> Int32:
    var v = Tensor.view_external(src_addr, shp(rows * cols))
    var v2 = v^.reshaped(shp(rows, cols))
    if v2.owned:
        return -10
    var cpy = v2.copy()
    if not cpy.owned:
        return -11
    var dst = FPtr(unsafe_from_address=dst_addr)
    for i in range(rows * cols):
        dst[unsafe_offset=i] = cpy.get(i) * 2.0
    _ = v2^
    _ = cpy^
    return 0
"""


def test_gemm_nn_nt_tn_and_view_external(tmp_path):
    """Exact parity for gemm_nn, gemm_nt, gemm_tn across small/large/odd shapes, accum, and threads."""
    harness = tmp_path / "gemm_harness.mojo"
    harness.write_text(_GEMM_HARNESS_MOJO)
    so_path = build(
        tmp_path,
        name="gemm_harness",
        main="gemm_harness.mojo",
        extra=("-I", str(LIB_DIR)),
        shared_lib=True,
    )
    lib = ctypes.CDLL(str(so_path))
    i64, i32 = ctypes.c_int64, ctypes.c_int32
    for fn_name in ("test_gemm_nn", "test_gemm_nt", "test_gemm_tn"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [i64, i64, i64, i64, i64, i64, i64, i64]
        fn.restype = i32
    lib.test_view_external.argtypes = [i64, i64, i64, i64]
    lib.test_view_external.restype = i32

    # 1. Non-owning Tensor.view_external + reshaped + copy lifecycle test
    src = np.arange(24, dtype=np.float32) + 1.5
    dst = np.zeros(24, dtype=np.float32)
    rc = lib.test_view_external(src.ctypes.data, dst.ctypes.data, 4, 6)
    assert rc == 0
    np.testing.assert_allclose(dst, src * 2.0, atol=0.0)
    # Touch src again after Mojo dropped the non-owning view to verify caller buffer is intact
    assert float(src.sum()) == pytest.approx(float((np.arange(24, dtype=np.float32) + 1.5).sum()))

    # 2. GEMM NN, NT, TN across small, odd, K-blocked, and multi-threaded shapes
    shapes = [
        # (M, K, N, n_workers)
        (1, 71, 8, 1),
        (1, 256, 48, 1),
        (1, 300, 128, 1),
        (4, 71, 8, 1),
        (4, 256, 96, 1),
        (7, 71, 48, 1),
        (7, 300, 96, 1),
        (8, 7, 7, 1),
        (34, 71, 48, 1),
        (34, 256, 96, 1),
        (34, 300, 128, 1),
        (128, 71, 48, 1),
        (128, 256, 96, 1),
        (128, 300, 128, 1),
        (300, 71, 48, 1),
        (300, 256, 96, 1),
        (300, 300, 128, 1),
        # Large parallel shape: 2 * 256 * 256 * 256 = 33.5M >= 16M
        (256, 256, 256, 4),
        (260, 260, 130, 4),
    ]

    rng = np.random.default_rng(42)
    max_err = {"nn": 0.0, "nt": 0.0, "tn": 0.0}

    for M, K, N, nw in shapes:
        scale = np.float32(1.0 / np.sqrt(K))
        for accum in (0, 1):
            c0 = (rng.standard_normal((M, N)) * 0.5).astype(np.float32) if accum else np.zeros((M, N), dtype=np.float32)

            # NN: A[M, K] @ B[K, N]
            a_nn = (rng.standard_normal((M, K)) * scale).astype(np.float32)
            b_nn = (rng.standard_normal((K, N)) * scale).astype(np.float32)
            c_nn = c0.copy()
            assert lib.test_gemm_nn(a_nn.ctypes.data, b_nn.ctypes.data, c_nn.ctypes.data, M, N, K, accum, nw) == 0
            ref_nn = (c0 if accum else 0.0) + (torch.from_numpy(a_nn) @ torch.from_numpy(b_nn)).numpy()
            err_nn = float(np.abs(c_nn - ref_nn).max())
            max_err["nn"] = max(max_err["nn"], err_nn)
            np.testing.assert_allclose(c_nn, ref_nn, atol=ATOL, rtol=RTOL, err_msg=f"NN ({M},{K},{N}) accum={accum} nw={nw}")

            # NT: A[M, K] @ B[N, K]^T
            a_nt = (rng.standard_normal((M, K)) * scale).astype(np.float32)
            b_nt = (rng.standard_normal((N, K)) * scale).astype(np.float32)
            c_nt = c0.copy()
            assert lib.test_gemm_nt(a_nt.ctypes.data, b_nt.ctypes.data, c_nt.ctypes.data, M, N, K, accum, nw) == 0
            ref_nt = (c0 if accum else 0.0) + (torch.from_numpy(a_nt) @ torch.from_numpy(b_nt).t()).numpy()
            err_nt = float(np.abs(c_nt - ref_nt).max())
            max_err["nt"] = max(max_err["nt"], err_nt)
            np.testing.assert_allclose(c_nt, ref_nt, atol=ATOL, rtol=RTOL, err_msg=f"NT ({M},{K},{N}) accum={accum} nw={nw}")

            # TN: A[K, M]^T @ B[K, N]
            a_tn = (rng.standard_normal((K, M)) * scale).astype(np.float32)
            b_tn = (rng.standard_normal((K, N)) * scale).astype(np.float32)
            c_tn = c0.copy()
            assert lib.test_gemm_tn(a_tn.ctypes.data, b_tn.ctypes.data, c_tn.ctypes.data, M, N, K, accum, nw) == 0
            ref_tn = (c0 if accum else 0.0) + (torch.from_numpy(a_tn).t() @ torch.from_numpy(b_tn)).numpy()
            err_tn = float(np.abs(c_tn - ref_tn).max())
            max_err["tn"] = max(max_err["tn"], err_tn)
            np.testing.assert_allclose(c_tn, ref_tn, atol=ATOL, rtol=RTOL, err_msg=f"TN ({M},{K},{N}) accum={accum} nw={nw}")

    print(f"GEMM max_abs_err across {len(shapes) * 2} cases: {max_err}")


# ========================================================================= 2. SDPA masks & all-masked row
class SDPAMaskSuite(nn.Module):
    def __init__(self, L=6, S=8):
        super().__init__()
        cm = torch.ones(L, S, dtype=torch.bool)
        cm[0, 4:] = False
        cm[2, :] = False  # all-masked row in constant bool mask
        self.register_buffer("const_bool_mask", cm)

    def forward(self, q, k, v, mask_4d, mask_2d, bool_mask, neginf_mask):
        o_4d = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_4d)
        o_2d = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_2d)
        o_bool = F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask)
        o_neginf = F.scaled_dot_product_attention(q, k, v, attn_mask=neginf_mask)
        o_cbool = F.scaled_dot_product_attention(q, k, v, attn_mask=self.const_bool_mask)
        o_causal = F.scaled_dot_product_attention(q, q, q, is_causal=True)
        return o_4d, o_2d, o_bool, o_neginf, o_cbool, o_causal


def test_sdpa_masks_and_all_masked_row(tmp_path):
    torch.manual_seed(1)
    B, H, L, S, E = 2, 4, 6, 8, 16
    q = torch.randn(B, H, L, E)
    k = torch.randn(B, H, S, E)
    v = torch.randn(B, H, S, E)
    mask_4d = torch.randn(B, H, L, S) * 0.3
    mask_2d = torch.randn(L, S) * 0.3
    bool_mask = torch.ones(B, 1, L, S, dtype=torch.bool)
    bool_mask[0, 0, 1, :] = False  # all-masked row!
    bool_mask[1, 0, :, 5:] = False
    neginf_mask = torch.zeros(B, 1, L, S)
    neginf_mask[0, 0, 3, :] = float("-inf")  # all -inf row!
    neginf_mask[1, 0, 0, 2:] = float("-inf")

    _, errs = _check_shared(
        SDPAMaskSuite(L, S),
        (q, k, v, mask_4d, mask_2d, bool_mask, neginf_mask),
        tmp_path / "sdpa_suite",
        "sdpa_suite",
        atol=1e-5,
    )
    print(f"SDPA masks max_abs_err: {max(errs):.2e} per_out={[f'{e:.2e}' for e in errs]}")


# ========================================================================= 3. Trading Ops Zoo
class TradingOpsSuite(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_noaff = nn.LayerNorm(12, elementwise_affine=False)
        self.rms_noaff = nn.RMSNorm(12, elementwise_affine=False)
        self.rms_aff = nn.RMSNorm(12, elementwise_affine=True)

    def forward(self, x, y, mask, fill_val):
        # var_dims: unbiased, biased, multi-dim correction, non-last dim, non-contiguous, all-dim
        v1 = x.var(dim=-1, keepdim=True)
        v2 = x.var(dim=1, unbiased=False)
        v3 = x.var(dim=(0, 2), correction=0, keepdim=True)
        v4 = x.var()
        # lowering.py:622 fix (dims=None, keepdim=True) + rank-0 reduction guard
        s_kd = x.sum(dim=None, keepdim=True)
        m_kd = x.mean(dim=None, keepdim=True)
        r0 = x.sum().sum()
        # where + masked_fill (Scalar & Tensor) + logical_not & bitwise_not
        w1 = torch.where(mask, x, y)
        w2 = torch.where(mask[:, :1, :], x, 0.0)
        mf1 = x.masked_fill(~mask, -1e9)
        mf2 = x.masked_fill(torch.logical_not(mask[:, :, :1]), fill_val)
        # comparisons (.Scalar & .Tensor)
        cmps = (
            (x < 0.0).float()
            + (x <= y).float()
            + (x > 0.25).float()
            + (x >= y[:, :1, :]).float()
            + (x == x).float()
            + (x != 0.0).float()
        )
        # sin & cos
        trig = torch.sin(x) + torch.cos(y)
        # repeat (same rank & higher rank)
        rep1 = x.repeat(1, 2, 1)
        rep2 = x[0].repeat(2, 1, 2)
        # argmax & one_hot
        am_dim = x.argmax(dim=-1)
        am_kd = x.argmax(dim=1, keepdim=True)
        am_all = x.argmax()
        oh = F.one_hot(am_dim, num_classes=12).float()
        # vectorized non-affine layer_norm & rms_norm
        norms = self.ln_noaff(x) + self.rms_noaff(x) + self.rms_aff(y)
        return (
            v1, v2, v3, v4, s_kd, m_kd, r0,
            w1, w2, mf1, mf2, cmps, trig,
            rep1, rep2, am_dim, am_kd, am_all, oh, norms,
        )


def test_trading_ops_parity(tmp_path):
    torch.manual_seed(2)
    x = torch.randn(2, 5, 12)
    y = torch.randn(2, 5, 12)
    mask = torch.rand(2, 5, 12) > 0.4
    fill_val = torch.tensor(-7.5)
    _, errs = _check_shared(
        TradingOpsSuite(),
        (x, y, mask, fill_val),
        tmp_path / "trading_ops",
        "trading_ops",
    )
    print(f"TradingOpsSuite (20 outputs) max_abs_err: {max(errs):.2e}")


# ========================================================================= 4. Einsum Suite
class EinsumSuite(nn.Module):
    def forward(self, adj, adj_b1, h, q, k, experts, gates, x2d, w3d):
        # CrossAsset message passing: bij,sbjd->sbid
        e1 = torch.einsum("bij,sbjd->sbid", adj, h)
        # Batch-broadcast einsum: adj_b1 [1, N, N] with h [S, B, N, D]
        e2 = torch.einsum("bij,sbjd->sbid", adj_b1, h)
        # Attention scores: bhld,bhsd->bhls
        e3 = torch.einsum("bhld,bhsd->bhls", q, k)
        # MoSE expert combination: nke,nk->ne
        e4 = torch.einsum("nke,nk->ne", experts, gates)
        # Parallel experts (no batch dim -> mm): bti,eio->bteo
        e5 = torch.einsum("bti,eio->bteo", x2d, w3d)
        # Same-operand reuse (must not use-after-move): bik,bjk->bij
        e6 = torch.einsum("bik,bjk->bij", x2d, x2d)
        # 1-operand transpose & reduction
        e7 = torch.einsum("bij->bji", adj)
        e8 = torch.einsum("bij->bi", adj)
        return e1, e2, e3, e4, e5, e6, e7, e8


def test_einsum_parity(tmp_path):
    torch.manual_seed(3)
    B, S, N, D, H, L = 3, 2, 7, 11, 4, 5
    adj = torch.randn(B, N, N)
    adj_b1 = torch.randn(1, N, N)
    h = torch.randn(S, B, N, D)
    q = torch.randn(B, H, L, D)
    k = torch.randn(B, H, N, D)
    experts = torch.randn(9, 4, 8)
    gates = torch.softmax(torch.randn(9, 4), dim=-1)
    x2d = torch.randn(B, 5, 13)
    w3d = torch.randn(4, 13, 6)
    _, errs = _check_shared(
        EinsumSuite(),
        (adj, adj_b1, h, q, k, experts, gates, x2d, w3d),
        tmp_path / "einsum_suite",
        "einsum_suite",
    )
    print(f"EinsumSuite (8 patterns) max_abs_err: {max(errs):.2e}")


# ========================================================================= 5. TradingMoSE + Lifecycle + Bench
class TradingMoSE(nn.Module):
    """Mixture of Specialized Experts for cross-sectional alpha prediction."""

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
            [fc2(F.gelu(ln(fc1(x)))) for fc1, ln, fc2 in zip(self.experts_fc1, self.experts_ln, self.experts_fc2)],
            dim=1,
        )  # [N, E, H]
        mixed = torch.einsum("neh,ne->nh", expert_outs, gates) + self.skip(x)
        top_expert = F.one_hot(gates.argmax(dim=-1), num_classes=self.n_experts).float()
        return mixed, gates, top_expert


def test_trading_mose_shared_lib_and_bench(tmp_path):
    torch.manual_seed(10)
    model = TradingMoSE().eval()
    x = torch.randn(64, 48)
    regime = torch.randn(64, 12)
    inputs = (x, regime)

    with torch.no_grad():
        ref = model(*inputs)

    res = mojo_torch.export(model, inputs, tmp_path / "mose", name="mose", emit_shared_lib=True)
    so = res.build(shared_lib=True)
    assert so.exists() and so.name == "libmose.so"

    with res.load() as m:
        outs = m(*inputs)
        errs = [float(np.abs(o - r.numpy()).max()) for o, r in zip(outs, ref)]
        assert max(errs) < 1e-5, f"TradingMoSE max_abs_err={max(errs)}"
        for o, r in zip(outs, ref):
            np.testing.assert_allclose(o, r.numpy(), atol=1e-5, rtol=1e-5)

        # Test get_weights / set_weights round-trip (via PyTorch state_dict AND raw list)
        orig_w = m.get_weights()
        assert len(orig_w) == len(res.manifest["weights"])

        torch.manual_seed(99)
        model2 = TradingMoSE().eval()
        with torch.no_grad():
            ref2 = model2(*inputs)
        m.set_weights(model2.state_dict())
        outs2 = m(*inputs)
        err2 = max(float(np.abs(o - r.numpy()).max()) for o, r in zip(outs2, ref2))
        assert err2 < 1e-5, f"TradingMoSE after set_weights(state_dict) err={err2}"

        # Restore original weights via flat list
        m.set_weights(orig_w)
        outs_restored = m(*inputs)
        err_restored = max(float(np.abs(o - r.numpy()).max()) for o, r in zip(outs_restored, ref))
        assert err_restored < 1e-5

        # Benchmark in-process C-ABI vs PyTorch CPU
        mj_b = m.bench(*inputs, iters=200)
        pt1_b = _torch_bench_ms(model, inputs, iters=200, threads=1)
        ptn_b = _torch_bench_ms(model, inputs, iters=200, threads=torch.get_num_threads())
        print(
            f"\n[TradingMoSE 64x48->8] max_abs_err={max(errs):.2e} | "
            f"Mojo C-ABI median={mj_b['median_ms']:.4f}ms (min={mj_b['min_ms']:.4f}ms) | "
            f"PyTorch 1T median={pt1_b['median_ms']:.4f}ms | "
            f"PyTorch {torch.get_num_threads()}T median={ptn_b['median_ms']:.4f}ms"
        )

    # Verify closed handle guard
    with pytest.raises(RuntimeError, match="closed"):
        m(*inputs)

    # Verify mt_create_from_ptrs directly via SharedLibModel(..., weights=...)
    with SharedLibModel(so, res.manifest, weights=model.state_dict()) as m_ptrs:
        outs_p = m_ptrs(*inputs)
        err_p = max(float(np.abs(o - r.numpy()).max()) for o, r in zip(outs_p, ref))
        assert err_p < 1e-5


# ========================================================================= 6. CrossAsset Attention + GraphBias + LN + SwiGLU
class CrossAssetAlphaBlock(nn.Module):
    """Cross-asset transformer block with per-head graph bias, valid-asset mask, graph einsum, and SwiGLU."""

    def __init__(self, d=64, heads=4, ffn_mult=2):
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

    def forward(self, x, adj, valid_mask):
        # x: [B, N, D], adj: [B, N, N], valid_mask: [B, N] bool
        B, N, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, N, self.heads, self.hd).transpose(1, 2)
        v = v.view(B, N, self.heads, self.hd).transpose(1, 2)

        # Learned per-head graph bias [B, H, N, N] + key validity mask
        gb = self.graph_bias_proj(adj.unsqueeze(-1)).permute(0, 3, 1, 2)
        key_invalid = ~valid_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, N]
        attn_bias = gb.masked_fill(key_invalid, float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn = self.out_proj(attn.transpose(1, 2).reshape(B, N, D))

        # Cross-asset graph message passing via 2-operand einsum
        msg = torch.einsum("bij,sbjd->sbid", adj, h.unsqueeze(0)).squeeze(0)
        x = x + attn + self.graph_msg_proj(msg)

        # SwiGLU FFN + residual + mask out inactive assets
        u = self.ln2(x)
        ffn = self.w_down(F.silu(self.w_gate(u)) * self.w_up(u))
        out = x + ffn
        return torch.where(valid_mask.unsqueeze(-1), out, 0.0)


def test_cross_asset_attention_block_shared_lib_and_bench(tmp_path):
    torch.manual_seed(20)
    B, N, D = 2, 32, 64
    model = CrossAssetAlphaBlock(d=D, heads=4, ffn_mult=2).eval()
    x = torch.randn(B, N, D)
    adj = torch.randn(B, N, N) * 0.1
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[0, 28:] = False
    valid[1, 30:] = False
    inputs = (x, adj, valid)

    with torch.no_grad():
        ref = model(*inputs)

    res = mojo_torch.export(model, inputs, tmp_path / "cross_asset", name="cross_asset", emit_shared_lib=True)
    res.build(shared_lib=True)

    with res.load() as m:
        outs = m(*inputs)
        err = float(np.abs(outs[0] - ref.numpy()).max())
        assert err < 1e-5, f"CrossAssetAlphaBlock max_abs_err={err}"
        np.testing.assert_allclose(outs[0], ref.numpy(), atol=1e-5, rtol=1e-5)

        mj_b = m.bench(*inputs, iters=200)
        pt1_b = _torch_bench_ms(model, inputs, iters=200, threads=1)
        ptn_b = _torch_bench_ms(model, inputs, iters=200, threads=torch.get_num_threads())
        print(
            f"\n[CrossAssetBlock 2x32x64] max_abs_err={err:.2e} | "
            f"Mojo C-ABI median={mj_b['median_ms']:.4f}ms (min={mj_b['min_ms']:.4f}ms) | "
            f"PyTorch 1T median={pt1_b['median_ms']:.4f}ms | "
            f"PyTorch {torch.get_num_threads()}T median={ptn_b['median_ms']:.4f}ms"
        )


# ========================================================================= 7. Dynamic Shapes C-ABI + Standalone Build Check
def test_shared_lib_dynamic_shapes_and_standalone_build(tmp_path):
    torch.manual_seed(30)

    class DynNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 24)
            self.ln = nn.LayerNorm(24)
            self.fc2 = nn.Linear(24, 6)

        def forward(self, x):
            return self.fc2(F.silu(self.ln(self.fc1(x))))

    model = DynNet().eval()
    T = torch.export.Dim("T", min=2, max=256)
    out_dir = tmp_path / "dyn_so"
    res = mojo_torch.export(
        model, (torch.randn(1, 10, 16),), out_dir, name="dyn_so",
        dynamic_shapes=({1: T},), emit_shared_lib=True,
    )
    with res.load() as m:
        for t in (5, 19, 77):
            x = torch.randn(1, t, 16)
            with torch.no_grad():
                ref = model(x).numpy()
            out = m(x)[0]
            assert out.shape == ref.shape
            np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)

    # Also verify standalone `mojo build -O3 --num-threads=1 -I out_dir main.mojo` works
    # WITHOUT passing `-I <prefix>/lib/mojo`.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    mojo_bin = find_mojo()
    pref = Path(mojo_bin).resolve().parent.parent
    if "MODULAR_HOME" not in env and (pref / "share" / "max").is_dir():
        env["MODULAR_HOME"] = str(pref / "share" / "max")
    exe = out_dir / "standalone_cli"
    r = subprocess.run(
        [mojo_bin, "build", "-O3", "--num-threads=1", "-I", str(out_dir), str(out_dir / "main.mojo"), "-o", str(exe)],
        capture_output=True, text=True, cwd=out_dir, env=env,
    )
    assert r.returncode == 0, f"standalone mojo build failed:\n{r.stdout}\n{r.stderr}"
    assert exe.exists()
