"""AOT Trainable PyTorch -> Mojo Exporter & Zero-Copy In-Process Runtime.

Generates a self-contained Mojo training project containing:
  - `model.mojo`: `TrainableModel` with native PyTorch weight layouts (`W[out, in]`),
    `forward_infer` (zero cache overhead), `forward_train` (minimal `ForwardCache`),
    reverse-mode `backward`, exact PyTorch AdamW/SGD, global L2 clipping, and
    Online TTT proximal anchor (`snapshot_base` / `reset_base`).
  - `c_api_train.mojo`: zero-copy C-ABI shared library exports including single-call
    `mt_train_step` and zero-Python-roundtrip multi-epoch `mt_ttt_adapt`.
  - `TrainableMojoModel`: ergonomic Python wrapper returned by `res.load_trainable()`.
"""
from __future__ import annotations

import ctypes
import json
import math
import operator
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.export.graph_signature import InputKind
from torch.fx import Node

from . import oplib
from .exporter import ExportResult, capture
from .lowering import (
    CREATION_OPS,
    SKIP_OPS,
    UnsupportedOp,
    _conv_padding,
    _expand as _expand_list,
    _parse_einsum,
    arg,
    blit,
    flit,
    norm_dim,
)
from .runtime import _MT_ABI_VERSION, _MT_MAX_RANK, _to_np
from .weights import write_inputs, write_tensors

aten = torch.ops.aten

LOSS_IDS: dict[str, int] = {
    "mse": 0,
    "smooth_l1": 1,
    "huber": 1,
    "l1": 2,
    "mae": 2,
    "bce_with_logits": 3,
    "bce": 3,
    "cross_entropy": 4,
    "ce": 4,
    "cs_mae_ic": 5,
    "cs_l1_ic": 5,
    "trading_v3": 6,
    "cs_v3": 6,
    "multi_head_quantile_hazard": 6,
}

OPT_IDS: dict[str, int] = {
    "none": -1,
    "adamw": 0,
    "sgd": 1,
    "sgd_nesterov": 2,
}

_ACT_SPEC: dict[Any, tuple[str, str, str]] = {
    aten.relu.default: ("relu", "relu", "BACT_RELU"),
    aten.silu.default: ("silu", "silu", "BACT_SILU"),
    aten.mish.default: ("silu", "mish", "BACT_MISH"),
    aten.tanh.default: ("tanh_", "tanh_", "BACT_TANH"),
    aten.sigmoid.default: ("sigmoid", "sigmoid", "BACT_SIGMOID"),
    aten.hardsigmoid.default: ("hardswish", "hardsigmoid", "BACT_HARDSIGMOID"),
    aten.hardswish.default: ("hardswish", "hardswish", "BACT_HARDSWISH"),
    aten.softplus.default: ("softplus", "softplus", "BACT_SOFTPLUS"),
}

_UM_SPEC: dict[Any, tuple[str, str]] = {
    aten.neg.default: ("UM_NEG", "BUM_NEG"),
    aten.exp.default: ("UM_EXP", "BUM_EXP"),
    aten.log.default: ("UM_LOG", "BUM_LOG"),
    aten.sqrt.default: ("UM_SQRT", "BUM_SQRT"),
    aten.rsqrt.default: ("UM_RSQRT", "BUM_RSQRT"),
    aten.abs.default: ("UM_ABS", "BUM_ABS"),
    aten.reciprocal.default: ("UM_RECIP", "BUM_RECIP"),
    aten.square.default: ("UM_SQUARE", "BUM_SQUARE"),
    aten.sin.default: ("UM_SIN", "BUM_SIN"),
    aten.cos.default: ("UM_COS", "BUM_COS"),
}

_SC_TO_BSC: dict[str, str] = {
    "SC_ADD": "BSC_ADD",
    "SC_MUL": "BSC_MUL",
    "SC_RSUB": "BSC_RSUB",
    "SC_DIV": "BSC_DIV",
    "SC_RDIV": "BSC_RDIV",
    "SC_POW": "BSC_POW",
    "SC_SUB": "BSC_SUB",
}

_NON_DIFF_OPS = {
    "cmp_scalar",
    "cmp_tensor",
    "logical_not",
    "logical_and",
    "logical_or",
    "bool_to_attn_mask",
    "argmax_all",
    "argmax_dim",
    "one_hot",
    "zeros",
    "ones",
    "full",
    "scalar_tensor",
    "detach",
    "batch_norm_eval",
}

_VREF_RE = re.compile(r"\{v(\d+)\}")


def _resolve_expr(tmpl: str, env: dict[int, str]) -> str:
    return _VREF_RE.sub(lambda m: env[int(m.group(1))], tmpl)


@dataclass
class TVal:
    vid: int
    kind: str  # "input", "param", "const", "act"
    shape: list[Any]
    dtype: torch.dtype = torch.float32
    source: str = ""
    slot_idx: int = -1  # input/param/const index
    tensor: torch.Tensor | None = None
    prod_op: int | None = None
    requires_grad: bool = False


@dataclass
class TOp:
    op_id: int
    kind: str
    inputs: list[int]
    out: int
    attrs: dict[str, Any] = field(default_factory=dict)
    differentiable: bool = True


class _TrainIRBuilder:
    """Lowers an FX aten graph into primitive differentiable TOps without folding parameters."""

    def __init__(self) -> None:
        self.vals: list[TVal] = []
        self.ops: list[TOp] = []
        self.inputs: list[int] = []
        self.params: list[int] = []
        self.consts: list[int] = []
        self.used_blocks: set[str] = {"gemm", "gemm_nt", "gemm_tn", "permute", "slice"}
        self.used_aten: dict[str, int] = {}

        self.node_env: dict[Node, Any] = {}  # Node -> vid | list[vid | None] | str (symint)
        self.const_vals: dict[Node, torch.Tensor] = {}  # ONLY buffers & constants (NEVER params!)
        self.const_names: dict[Node, str] = {}
        self.derived_consts: dict[tuple[Any, str], int] = {}
        self.sym_exprs: dict[Any, str] = {}

    def use(self, *blocks: str) -> None:
        self.used_blocks.update(blocks)

    def add_input(self, node: Node) -> int:
        val = node.meta["val"]
        vid = len(self.vals)
        idx = len(self.inputs)
        tv = TVal(vid, "input", list(val.shape), val.dtype, source=node.name, slot_idx=idx, requires_grad=False)
        self.vals.append(tv)
        self.inputs.append(vid)
        for d, s in enumerate(val.shape):
            if not isinstance(s, int):
                expr = s.node.expr
                if expr not in self.sym_exprs:
                    self.sym_exprs[expr] = f"{{v{vid}}}.dim({d})"
        self.node_env[node] = vid
        return vid

    def add_param(self, node: Node, target: str, t: torch.Tensor) -> int:
        vid = len(self.vals)
        idx = len(self.params)
        ct = t.detach().to(torch.float32).contiguous().cpu()
        tv = TVal(vid, "param", list(ct.shape), torch.float32, source=target, slot_idx=idx, tensor=ct, requires_grad=True)
        self.vals.append(tv)
        self.params.append(vid)
        self.node_env[node] = vid
        return vid

    def add_const_tensor(self, t: torch.Tensor, source: str, orig_dtype: torch.dtype | None = None) -> int:
        vid = len(self.vals)
        idx = len(self.consts)
        dt = orig_dtype if orig_dtype is not None else t.dtype
        ct = t.detach().to(torch.float32).contiguous().cpu()
        tv = TVal(vid, "const", list(ct.shape), dt, source=source, slot_idx=idx, tensor=ct, requires_grad=False)
        self.vals.append(tv)
        self.consts.append(vid)
        return vid

    def emit_op(
        self,
        kind: str,
        inputs: list[int],
        shape: list[Any],
        attrs: dict[str, Any] | None = None,
        dtype: torch.dtype = torch.float32,
        differentiable: bool | None = None,
    ) -> int:
        vid = len(self.vals)
        op_id = len(self.ops)
        diff = (kind not in _NON_DIFF_OPS) if differentiable is None else differentiable
        req_grad = diff and any(self.vals[i].requires_grad for i in inputs)
        tv = TVal(vid, "act", list(shape), dtype, prod_op=op_id, requires_grad=req_grad)
        self.vals.append(tv)
        self.ops.append(TOp(op_id, kind, list(inputs), vid, attrs or {}, diff))
        return vid

    def tensor(self, a: Any) -> int:
        if isinstance(a, int):
            return a
        if isinstance(a, Node):
            if a not in self.node_env and a in self.const_vals:
                t = self.const_vals[a]
                self.node_env[a] = self.add_const_tensor(
                    t, self.const_names.get(a, f"const:{a.name}"), orig_dtype=t.dtype
                )
            v = self.node_env[a]
            if not isinstance(v, int):
                raise UnsupportedOp(f"expected tensor vid for {a}, got {v!r}")
            return v
        raise UnsupportedOp(f"expected tensor node, got {a!r}")

    def is_const_node(self, a: Any) -> bool:
        return isinstance(a, Node) and a in self.const_vals

    def meta_shape(self, n: Node) -> list[Any]:
        v = n.meta.get("val")
        if v is None:
            raise UnsupportedOp(f"node {n} has no shape metadata")
        return list(v.shape)

    def meta_dtype(self, n: Node) -> torch.dtype:
        v = n.meta.get("val")
        return v.dtype if v is not None else torch.float32

    def meta_rank(self, n: Node) -> int:
        return len(self.meta_shape(n))

    def sym_to_mojo(self, e) -> str:
        import sympy

        if e in self.sym_exprs:
            return self.sym_exprs[e]
        if isinstance(e, sympy.Integer):
            return str(int(e))
        if isinstance(e, sympy.Add):
            return "(" + " + ".join(self.sym_to_mojo(a) for a in e.args) + ")"
        if isinstance(e, sympy.Mul):
            return "(" + " * ".join(self.sym_to_mojo(a) for a in e.args) + ")"
        if type(e).__name__ == "FloorDiv":
            return f"({self.sym_to_mojo(e.args[0])} // {self.sym_to_mojo(e.args[1])})"
        raise UnsupportedOp(f"symbolic expression {e} not supported in trainable export")

    def int_expr(self, v: Any) -> str:
        if isinstance(v, Node):
            v = self.node_env[v]
        if isinstance(v, bool):
            return "True" if v else "False"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            return v
        if isinstance(v, torch.SymInt):
            return self.sym_to_mojo(v.node.expr)
        raise UnsupportedOp(f"cannot render int {v!r}")

    def shape_lit(self, dims: Sequence[Any]) -> str:
        return "shp(" + ", ".join(self.int_expr(d) for d in dims) + ")"

    def lower_node(self, n: Node) -> Any:
        t = n.target
        # --- Linear algebra ---
        if t == aten.linear.default:
            x = self.tensor(n.args[0])
            w = self.tensor(n.args[1])
            b_node = arg(n, 2, "bias")
            if b_node is None:
                return self.emit_op("linear_pt", [x, w], self.meta_shape(n), {"has_bias": False})
            return self.emit_op("linear_pt", [x, w, self.tensor(b_node)], self.meta_shape(n), {"has_bias": True})

        if t == aten.mm.default:
            return self.emit_op("mm", [self.tensor(n.args[0]), self.tensor(n.args[1])], self.meta_shape(n))

        if t == aten.addmm.default:
            bias_n, a_n, b_n = n.args[:3]
            beta = n.kwargs.get("beta", 1)
            alpha = n.kwargs.get("alpha", 1)
            a_v, b_v, bias_v = self.tensor(a_n), self.tensor(b_n), self.tensor(bias_n)
            p_sh = [self.vals[a_v].shape[0], self.vals[b_v].shape[1]]
            p = self.emit_op("mm", [a_v, b_v], p_sh)
            if alpha != 1:
                self.use("scalar")
                p = self.emit_op("scalar_op", [p], p_sh, {"sc": "SC_MUL", "bsc": "BSC_MUL", "s": float(alpha)})
            if beta != 1:
                self.use("scalar")
                bias_v = self.emit_op("scalar_op", [bias_v], self.vals[bias_v].shape, {"sc": "SC_MUL", "bsc": "BSC_MUL", "s": float(beta)})
            self.use("binary")
            return self.emit_op("binary", [bias_v, p], self.meta_shape(n), {"op": "add"})

        if t == aten.bmm.default:
            return self.emit_op("bmm", [self.tensor(n.args[0]), self.tensor(n.args[1])], self.meta_shape(n))

        if t == aten.matmul.default:
            return self._lower_matmul(n)

        if t == aten.einsum.default:
            return self._lower_einsum(n)

        # --- Convolution ---
        if t in (aten.conv1d.default, aten.conv1d.padding, aten.convolution.default):
            if t == aten.convolution.default:
                x_n, w_n, b_n, stride, padding, dilation, transposed, _op, groups = n.args
                if transposed:
                    raise UnsupportedOp("transposed convolution not supported in trainable export")
                nd = self.meta_rank(w_n) - 2
            else:
                x_n, w_n = n.args[0], n.args[1]
                b_n = arg(n, 2, "bias")
                stride = arg(n, 3, "stride", 1)
                padding = arg(n, 4, "padding", 0)
                dilation = arg(n, 5, "dilation", 1)
                groups = arg(n, 6, "groups", 1)
                nd = 1
            if nd != 1:
                raise UnsupportedOp(f"trainable export currently supports conv1d, got conv{nd}d")
            ws = self.meta_shape(w_n)
            k = [int(d) for d in ws[2:]]
            st = _expand_list(stride, 1)
            dl = _expand_list(dilation, 1)
            pd = _conv_padding(padding, k, dl, 1)
            self.use("conv1d")
            ins = [self.tensor(x_n), self.tensor(w_n)]
            if b_n is not None:
                ins.append(self.tensor(b_n))
            return self.emit_op(
                "conv1d",
                ins,
                self.meta_shape(n),
                {
                    "has_bias": b_n is not None,
                    "stride": int(st[0]),
                    "padding": int(pd[0]),
                    "dilation": int(dl[0]),
                    "groups": int(groups),
                },
            )

        # --- Activations ---
        if t in _ACT_SPEC:
            if t == aten.softplus.default:
                beta_sp = float(arg(n, 1, "beta", 1))
                thresh_sp = float(arg(n, 2, "threshold", 20))
                if beta_sp <= 0.0 or thresh_sp != 20.0:
                    raise UnsupportedOp("softplus with beta <= 0 or threshold != 20")
                self.use("softplus")
                xv = self.tensor(n.args[0])
                if beta_sp != 1.0:
                    self.use("scalar")
                    z = self.emit_op("scalar_op", [xv], self.meta_shape(n), {"sc": "SC_MUL", "bsc": "BSC_MUL", "s": beta_sp})
                    sp = self.emit_op("act", [z], self.meta_shape(n), {"fn": "softplus", "bact": "BACT_SOFTPLUS", "param": 0.0})
                    return self.emit_op("scalar_op", [sp], self.meta_shape(n), {"sc": "SC_DIV", "bsc": "BSC_DIV", "s": beta_sp})
                return self.emit_op("act", [xv], self.meta_shape(n), {"fn": "softplus", "bact": "BACT_SOFTPLUS", "param": 0.0})
            blk, fn, bact = _ACT_SPEC[t]
            self.use(blk)
            return self.emit_op("act", [self.tensor(n.args[0])], self.meta_shape(n), {"fn": fn, "bact": bact, "param": 0.0})

        if t == aten.gelu.default:
            self.use("gelu")
            approx = arg(n, 1, "approximate", "none")
            fn = "gelu_tanh" if approx == "tanh" else "gelu"
            bact = "BACT_GELU_TANH" if approx == "tanh" else "BACT_GELU"
            return self.emit_op("act", [self.tensor(n.args[0])], self.meta_shape(n), {"fn": fn, "bact": bact, "param": 0.0})

        if t == aten.elu.default:
            alpha = float(arg(n, 1, "alpha", 1.0))
            if arg(n, 2, "scale", 1.0) != 1 or arg(n, 3, "input_scale", 1.0) != 1:
                raise UnsupportedOp("elu with scale/input_scale")
            self.use("elu")
            return self.emit_op("act", [self.tensor(n.args[0])], self.meta_shape(n), {"fn": "elu", "bact": "BACT_ELU", "param": alpha})

        if t == aten.leaky_relu.default:
            slope = float(arg(n, 1, "negative_slope", 0.01))
            self.use("leaky_relu")
            return self.emit_op("act", [self.tensor(n.args[0])], self.meta_shape(n), {"fn": "leaky_relu", "bact": "BACT_LEAKY_RELU", "param": slope})

        if t == aten.hardtanh.default:
            self.use("clamp")
            lo = flit(arg(n, 1, "min_val", -1.0))
            hi = flit(arg(n, 2, "max_val", 1.0))
            return self.emit_op("clamp", [self.tensor(n.args[0])], self.meta_shape(n), {"lo": lo, "hi": hi})

        if t == aten.relu6.default:
            self.use("clamp")
            return self.emit_op("clamp", [self.tensor(n.args[0])], self.meta_shape(n), {"lo": "0.0", "hi": "6.0"})

        if t == aten.clamp.default:
            self.use("clamp")
            lo = arg(n, 1, "min")
            hi = arg(n, 2, "max")
            return self.emit_op(
                "clamp",
                [self.tensor(n.args[0])],
                self.meta_shape(n),
                {"lo": flit(lo) if lo is not None else "Float32.MIN", "hi": flit(hi) if hi is not None else "Float32.MAX"},
            )

        if t == aten.clamp_min.default:
            self.use("clamp")
            return self.emit_op("clamp", [self.tensor(n.args[0])], self.meta_shape(n), {"lo": flit(n.args[1]), "hi": "Float32.MAX"})

        if t == aten.clamp_max.default:
            self.use("clamp")
            return self.emit_op("clamp", [self.tensor(n.args[0])], self.meta_shape(n), {"lo": "Float32.MIN", "hi": flit(n.args[1])})

        # --- Softmax ---
        if t in (aten.softmax.int, aten._softmax.default):
            self.use("softmax")
            return self.emit_op("softmax", [self.tensor(n.args[0])], self.meta_shape(n), {"dim": int(n.args[1])})

        if t in (aten.log_softmax.int, aten._log_softmax.default):
            self.use("softmax")
            return self.emit_op("log_softmax", [self.tensor(n.args[0])], self.meta_shape(n), {"dim": int(n.args[1])})

        # --- Normalization ---
        if t in (aten.layer_norm.default, aten.native_layer_norm.default):
            x_n, shape = n.args[0], n.args[1]
            w_n = arg(n, 2, "weight")
            b_n = arg(n, 3, "bias")
            eps = float(arg(n, 4, "eps", 1e-5))
            D = 1
            for d in shape:
                D *= int(d)
            self.use("layer_norm")
            xv = self.tensor(x_n)
            if w_n is None and b_n is None:
                ins = [xv]
                has_aff, hw, hb = False, False, False
            else:
                wv = self.tensor(w_n) if w_n is not None else self.add_const_tensor(torch.ones(D), "ln_ones")
                bv = self.tensor(b_n) if b_n is not None else self.add_const_tensor(torch.zeros(D), "ln_zeros")
                ins = [xv, wv, bv]
                has_aff, hw, hb = True, (w_n is not None), (b_n is not None)
            out_sh = self.meta_shape(n) if t == aten.layer_norm.default else list(n.meta["val"][0].shape)
            r = self.emit_op(
                "layer_norm",
                ins,
                out_sh,
                {"D": D, "has_affine": has_aff, "has_weight": hw, "has_bias": hb, "eps": eps},
            )
            return [r, None, None] if t == aten.native_layer_norm.default else r

        if t == aten.rms_norm.default:
            x_n, shape = n.args[0], n.args[1]
            w_n = arg(n, 2, "weight")
            eps = arg(n, 3, "eps")
            if eps is None:
                eps = float(torch.finfo(torch.float32).eps)
            D = 1
            for d in shape:
                D *= int(d)
            self.use("rms_norm")
            xv = self.tensor(x_n)
            ins = [xv] if w_n is None else [xv, self.tensor(w_n)]
            return self.emit_op("rms_norm", ins, self.meta_shape(n), {"D": D, "has_weight": w_n is not None, "eps": float(eps)})

        if t in (aten.batch_norm.default, aten._native_batch_norm_legit_no_training.default):
            if t == aten.batch_norm.default:
                x_n, w_n, b_n, rm_n, rv_n, training, _mom, eps = n.args[:8]
                if training:
                    raise UnsupportedOp("batch_norm in training mode")
                out_sh = self.meta_shape(n)
            else:
                x_n, w_n, b_n, rm_n, rv_n, _mom, eps = n.args[:7]
                out_sh = list(n.meta["val"][0].shape)
            self.use("batch_norm")
            xv = self.tensor(x_n)
            aff = w_n is not None
            wv = self.tensor(w_n) if aff else xv
            bv = self.tensor(b_n) if b_n is not None else (self.add_const_tensor(torch.zeros(self.meta_shape(rm_n)[0]), "bn_zeros") if aff else xv)
            r = self.emit_op(
                "batch_norm_eval",
                [xv, wv, bv, self.tensor(rm_n), self.tensor(rv_n)],
                out_sh,
                {"has_affine": aff, "eps": float(eps)},
                differentiable=False,
            )
            return [r, None, None] if t != aten.batch_norm.default else r

        # --- SDPA ---
        if t == aten.scaled_dot_product_attention.default:
            q_n, k_n, v_n = n.args[:3]
            mask_n = arg(n, 3, "attn_mask")
            dropout = arg(n, 4, "dropout_p", 0.0)
            causal = bool(arg(n, 5, "is_causal", False))
            scale = n.kwargs.get("scale", arg(n, 6, "scale"))
            if dropout:
                raise UnsupportedOp("sdpa dropout")
            if n.kwargs.get("enable_gqa", False):
                raise UnsupportedOp("sdpa enable_gqa")
            E = int(self.meta_shape(q_n)[-1])
            if scale is None:
                scale = 1.0 / math.sqrt(E)
            self.use("sdpa")
            qv, kv, vv = self.tensor(q_n), self.tensor(k_n), self.tensor(v_n)
            if mask_n is None:
                return self.emit_op("sdpa", [qv, kv, vv], self.meta_shape(n), {"has_mask": False, "scale": float(scale), "is_causal": causal})
            mask_val = mask_n.meta.get("val") if isinstance(mask_n, Node) else None
            is_bool = mask_val is not None and mask_val.dtype == torch.bool
            if is_bool:
                if self.is_const_node(mask_n):
                    key = (mask_n, "_attn")
                    if key not in self.derived_consts:
                        mt = self.const_vals[mask_n]
                        self.derived_consts[key] = self.add_const_tensor(
                            torch.where(mt.bool(), 0.0, float("-inf")),
                            f"{self.const_names.get(mask_n, mask_n.name)}_attn",
                        )
                    mv = self.derived_consts[key]
                else:
                    mv = self.emit_op("bool_to_attn_mask", [self.tensor(mask_n)], self.meta_shape(mask_n), differentiable=False)
            else:
                mv = self.tensor(mask_n)
            return self.emit_op("sdpa", [qv, kv, vv, mv], self.meta_shape(n), {"has_mask": True, "scale": float(scale), "is_causal": causal})

        # --- Binary / Scalar elementwise ---
        if t in (aten.add.Tensor, aten.add.Scalar):
            return self._lower_binary(n, "add", "SC_ADD", "SC_ADD")
        if t in (aten.sub.Tensor, aten.sub.Scalar):
            return self._lower_binary(n, "sub", "SC_RSUB", "SC_SUB")
        if t in (aten.mul.Tensor, aten.mul.Scalar):
            return self._lower_binary(n, "mul", "SC_MUL", "SC_MUL")
        if t == aten.maximum.default:
            return self._lower_binary(n, "maximum", None, None)
        if t == aten.minimum.default:
            return self._lower_binary(n, "minimum", None, None)
        if t in (aten.pow.Tensor_Scalar, aten.pow.Tensor_Tensor):
            return self._lower_binary(n, "pow_t", None, "SC_POW")
        if t in (aten.div.Tensor, aten.div.Scalar, aten.div.Tensor_mode):
            mode = n.kwargs.get("rounding_mode", arg(n, 2, "rounding_mode") if t == aten.div.Tensor_mode else None)
            if mode is not None:
                raise UnsupportedOp("div with rounding_mode")
            a, b = n.args[0], n.args[1]
            if not isinstance(a, Node):
                self.use("scalar")
                return self.emit_op("scalar_op", [self.tensor(b)], self.meta_shape(n), {"sc": "SC_RDIV", "bsc": "BSC_RDIV", "s": float(a)})
            if not isinstance(b, Node):
                self.use("scalar")
                return self.emit_op("scalar_op", [self.tensor(a)], self.meta_shape(n), {"sc": "SC_DIV", "bsc": "BSC_DIV", "s": float(b)})
            self.use("binary")
            return self.emit_op("binary", [self.tensor(a), self.tensor(b)], self.meta_shape(n), {"op": "div"})

        if t in (aten.rsub.Scalar, aten.rsub.Tensor):
            x_n, other = n.args[0], n.args[1]
            alpha = n.kwargs.get("alpha", 1)
            xv = self.tensor(x_n)
            if alpha != 1:
                self.use("scalar")
                xv = self.emit_op("scalar_op", [xv], self.vals[xv].shape, {"sc": "SC_MUL", "bsc": "BSC_MUL", "s": float(alpha)})
            if not isinstance(other, Node):
                self.use("scalar")
                return self.emit_op("scalar_op", [xv], self.meta_shape(n), {"sc": "SC_RSUB", "bsc": "BSC_RSUB", "s": float(other)})
            self.use("binary")
            return self.emit_op("binary", [self.tensor(other), xv], self.meta_shape(n), {"op": "sub"})

        # --- Unary math ---
        if t in _UM_SPEC:
            um, bum = _UM_SPEC[t]
            self.use("unary_math")
            return self.emit_op("unary_math", [self.tensor(n.args[0])], self.meta_shape(n), {"um": um, "bum": bum})

        # --- Comparisons & logical ---
        cmp_map = {
            aten.lt.Scalar: "CMP_LT", aten.lt.Tensor: "CMP_LT",
            aten.le.Scalar: "CMP_LE", aten.le.Tensor: "CMP_LE",
            aten.gt.Scalar: "CMP_GT", aten.gt.Tensor: "CMP_GT",
            aten.ge.Scalar: "CMP_GE", aten.ge.Tensor: "CMP_GE",
            aten.eq.Scalar: "CMP_EQ", aten.eq.Tensor: "CMP_EQ",
            aten.ne.Scalar: "CMP_NE", aten.ne.Tensor: "CMP_NE",
        }
        if t in cmp_map:
            self.use("compare")
            a, b = n.args[0], n.args[1]
            if isinstance(b, Node):
                return self.emit_op("cmp_tensor", [self.tensor(a), self.tensor(b)], self.meta_shape(n), {"code": cmp_map[t]}, dtype=torch.bool, differentiable=False)
            return self.emit_op("cmp_scalar", [self.tensor(a)], self.meta_shape(n), {"code": cmp_map[t], "s": float(b)}, dtype=torch.bool, differentiable=False)

        if t in (aten.bitwise_not.default, aten.logical_not.default):
            self.use("logical_not")
            return self.emit_op("logical_not", [self.tensor(n.args[0])], self.meta_shape(n), dtype=torch.bool, differentiable=False)
        if t in (aten.bitwise_and.Tensor, aten.logical_and.default):
            self.use("logical_bin")
            return self.emit_op("logical_and", [self.tensor(n.args[0]), self.tensor(n.args[1])], self.meta_shape(n), dtype=torch.bool, differentiable=False)
        if t in (aten.bitwise_or.Tensor, aten.logical_or.default):
            self.use("logical_bin")
            return self.emit_op("logical_or", [self.tensor(n.args[0]), self.tensor(n.args[1])], self.meta_shape(n), dtype=torch.bool, differentiable=False)

        # --- Where & masked_fill ---
        if t in (aten.where.self, aten.where.ScalarOther, aten.where.ScalarSelf, aten.where.Scalar):
            cond_n, x_n, y_n = n.args[:3]
            self.use("where_op")
            cv = self.tensor(cond_n)
            xv = self.tensor(x_n) if isinstance(x_n, Node) else self.emit_op("full", [], [], {"shape_expr": "shp()", "val": float(x_n)}, differentiable=False)
            yv = self.tensor(y_n) if isinstance(y_n, Node) else self.emit_op("full", [], [], {"shape_expr": "shp()", "val": float(y_n)}, differentiable=False)
            return self.emit_op("where", [cv, xv, yv], self.meta_shape(n))

        if t == aten.masked_fill.Scalar:
            self.use("masked_fill")
            return self.emit_op("masked_fill_scalar", [self.tensor(n.args[0]), self.tensor(n.args[1])], self.meta_shape(n), {"val": float(n.args[2])})

        if t == aten.masked_fill.Tensor:
            self.use("masked_fill")
            return self.emit_op("masked_fill_tensor", [self.tensor(n.args[0]), self.tensor(n.args[1]), self.tensor(n.args[2])], self.meta_shape(n))

        # --- Reductions ---
        if t in (aten.sum.dim_IntList, aten.sum.default, aten.mean.dim, aten.mean.default, aten.amax.default, aten.amin.default):
            x_n = n.args[0]
            dims = arg(n, 1, "dim")
            keep = bool(arg(n, 2, "keepdim", False))
            if t in (aten.mean.default, aten.sum.default):
                dims, keep = [], False
            elif dims is None:
                dims = []
            if isinstance(dims, int):
                dims = [dims]
            dims = [int(d) for d in dims]
            self.use("reduce")
            kind = (
                "reduce_sum" if t in (aten.sum.dim_IntList, aten.sum.default)
                else "reduce_mean" if t in (aten.mean.dim, aten.mean.default)
                else "amax_dims" if t == aten.amax.default
                else "amin_dims"
            )
            attrs_r: dict[str, Any] = {"dims": dims, "keepdim": keep}
            if kind in ("amax_dims", "amin_dims"):
                attrs_r["first_only"] = False
            return self.emit_op(kind, [self.tensor(x_n)], self.meta_shape(n), attrs_r)

        if t in (aten.var.dim, aten.var.correction, aten.var.default, aten.std.dim, aten.std.correction, aten.std.default):
            is_std = t in (aten.std.dim, aten.std.correction, aten.std.default)
            x_n = n.args[0]
            if t in (aten.var.default, aten.std.default):
                dims, corr, keep = [], (1.0 if arg(n, 1, "unbiased", True) else 0.0), False
            elif t in (aten.var.dim, aten.std.dim):
                dims = arg(n, 1, "dim")
                corr = 1.0 if arg(n, 2, "unbiased", True) else 0.0
                keep = bool(arg(n, 3, "keepdim", False))
            else:
                dims = arg(n, 1, "dim")
                corr = n.kwargs.get("correction", arg(n, 2, "correction", 1))
                corr = 1.0 if corr is None else float(corr)
                keep = bool(n.kwargs.get("keepdim", arg(n, 3, "keepdim", False)))
            if dims is None:
                dims = []
            elif isinstance(dims, int):
                dims = [dims]
            dims = [int(d) for d in dims]
            self.use("var_dims")
            vv = self.emit_op("var_dims", [self.tensor(x_n)], self.meta_shape(n), {"dims": dims, "correction": float(corr), "keepdim": keep})
            if is_std:
                self.use("unary_math")
                return self.emit_op("unary_math", [vv], self.meta_shape(n), {"um": "UM_SQRT", "bum": "BUM_SQRT"})
            return vv

        if t == aten.argmax.default:
            self.use("argmax")
            dim = arg(n, 1, "dim", None)
            keep = bool(arg(n, 2, "keepdim", False))
            if dim is None:
                return self.emit_op("argmax_all", [self.tensor(n.args[0])], self.meta_shape(n), differentiable=False)
            return self.emit_op("argmax_dim", [self.tensor(n.args[0])], self.meta_shape(n), {"dim": int(dim), "keepdim": keep}, differentiable=False)

        if t == aten.max.dim:
            self.use("reduce")
            dim = int(n.args[1])
            keep = bool(arg(n, 2, "keepdim", False))
            xv = self.tensor(n.args[0])
            r = self.emit_op(
                "amax_dims",
                [xv],
                list(n.meta["val"][0].shape),
                {"dims": [dim], "keepdim": keep, "first_only": True},
            )
            need_idx = any(
                u.op == "call_function" and u.target is operator.getitem and len(u.args) >= 2 and u.args[1] == 1
                for u in n.users
            )
            if need_idx:
                self.use("argmax")
                idx_v = self.emit_op("argmax_dim", [xv], list(n.meta["val"][1].shape), {"dim": dim, "keepdim": keep}, differentiable=False)
                return [r, idx_v]
            return [r, None]

        if t == aten.min.dim:
            self.use("reduce")
            dim = int(n.args[1])
            keep = bool(arg(n, 2, "keepdim", False))
            xv = self.tensor(n.args[0])
            r = self.emit_op(
                "amin_dims",
                [xv],
                list(n.meta["val"][0].shape),
                {"dims": [dim], "keepdim": keep, "first_only": True},
            )
            return [r, None]

        # --- Shape ops ---
        if t in (aten.view.default, aten.reshape.default, aten._unsafe_view.default):
            xv = self.tensor(n.args[0])
            sh_arg = n.args[1] if not isinstance(n.args[1], Node) else self.meta_shape(n)
            self.use("reshape")
            return self.emit_op("reshape", [xv], self.meta_shape(n), {"shape_expr": self.shape_lit(sh_arg)})

        if t == aten.unsqueeze.default:
            xv = self.tensor(n.args[0])
            d = int(n.args[1])
            self.use("reshape")
            return self.emit_op("reshape", [xv], self.meta_shape(n), {"shape_expr": f"unsqueeze_shape({{v{xv}}}.shape, {d})"})

        if t in (aten.squeeze.dim, aten.squeeze.default):
            xv = self.tensor(n.args[0])
            self.use("reshape")
            if t == aten.squeeze.dim:
                d = int(n.args[1])
                se = f"squeeze_shape({{v{xv}}}.shape, {d})"
            else:
                se = f"squeeze_all_shape({{v{xv}}}.shape)"
            return self.emit_op("reshape", [xv], self.meta_shape(n), {"shape_expr": se})

        if t == aten.flatten.using_ints:
            xv = self.tensor(n.args[0])
            sd = int(arg(n, 1, "start_dim", 0))
            ed = int(arg(n, 2, "end_dim", -1))
            self.use("reshape")
            return self.emit_op("reshape", [xv], self.meta_shape(n), {"shape_expr": f"flatten_shape({{v{xv}}}.shape, {sd}, {ed})"})

        if t in (aten.unflatten.int, aten.squeeze.dims) or (hasattr(aten, "view_as") and t == aten.view_as.default):
            xv = self.tensor(n.args[0])
            self.use("reshape")
            return self.emit_op("reshape", [xv], self.meta_shape(n), {"shape_expr": self.shape_lit(self.meta_shape(n))})

        if t == aten.permute.default:
            self.use("permute")
            return self.emit_op("permute", [self.tensor(n.args[0])], self.meta_shape(n), {"perm": [int(d) for d in n.args[1]]})

        if t == aten.transpose.int:
            self.use("permute")
            return self.emit_op("transpose", [self.tensor(n.args[0])], self.meta_shape(n), {"d0": int(n.args[1]), "d1": int(n.args[2])})

        if t in (aten.t.default, aten.numpy_T.default):
            xv = self.tensor(n.args[0])
            if self.meta_rank(n.args[0]) < 2:
                return xv
            self.use("permute")
            return self.emit_op("transpose", [xv], self.meta_shape(n), {"d0": 0, "d1": 1})

        if t in (aten.detach.default, aten.detach_.default):
            xv = self.tensor(n.args[0])
            return self.emit_op("detach", [xv], self.meta_shape(n), differentiable=False)

        if t in (aten._to_copy.default, aten.to.dtype):
            xv = self.tensor(n.args[0])
            dt = self.meta_dtype(n)
            if not dt.is_floating_point:
                return self.emit_op("detach", [xv], self.meta_shape(n), dtype=dt, differentiable=False)
            return xv

        if t in (
            aten.clone.default, aten.contiguous.default, aten.alias.default,
            aten.dropout.default, aten.lift_fresh_copy.default,
            aten.feature_dropout.default, aten.alpha_dropout.default,
        ):
            return self.tensor(n.args[0])

        if t == aten.select.int:
            self.use("slice")
            return self.emit_op("select", [self.tensor(n.args[0])], self.meta_shape(n), {"dim": int(n.args[1]), "index": self.int_expr(n.args[2])})

        if t == aten.slice.Tensor:
            x_n = n.args[0]
            dim = int(arg(n, 1, "dim", 0))
            start = arg(n, 2, "start", None)
            end = arg(n, 3, "end", None)
            step = int(arg(n, 4, "step", 1))
            start = 0 if start is None else start
            end = sys.maxsize if end is None else end
            if end == sys.maxsize and start == 0 and step == 1:
                return self.tensor(x_n)
            self.use("slice")
            end_v = min(end, 2**62) if isinstance(end, int) else end
            return self.emit_op(
                "slice_dim",
                [self.tensor(x_n)],
                self.meta_shape(n),
                {"dim": dim, "start": self.int_expr(start), "end": self.int_expr(end_v), "step": step},
            )

        if t == aten.narrow.default:
            x_n, dim, start, length = n.args
            self.use("slice")
            st = self.int_expr(start)
            ln = self.int_expr(length)
            return self.emit_op("slice_dim", [self.tensor(x_n)], self.meta_shape(n), {"dim": int(dim), "start": st, "end": f"({st} + {ln})", "step": 1})

        if t == aten.cat.default:
            tensors = [self.tensor(x) for x in n.args[0] if self.meta_shape(x) != [0]]
            dim = int(arg(n, 1, "dim", 0))
            self.use("cat")
            return self.emit_op("cat", tensors, self.meta_shape(n), {"dim": dim})

        if t == aten.stack.default:
            tensors = [self.tensor(x) for x in n.args[0]]
            dim = int(arg(n, 1, "dim", 0))
            self.use("cat", "reshape")
            return self.emit_op("stack", tensors, self.meta_shape(n), {"dim": dim})

        if t in (aten.split.Tensor, aten.split_with_sizes.default, aten.chunk.default):
            x_n = n.args[0]
            xv = self.tensor(x_n)
            self.use("slice")
            outs = []
            off = 0
            vals = n.meta["val"]
            dim = norm_dim(int(arg(n, 2, "dim", 0)), self.meta_rank(x_n))
            for v in vals:
                sz = int(v.shape[dim])
                outs.append(self.emit_op("slice_dim", [xv], list(v.shape), {"dim": dim, "start": str(off), "end": str(off + sz), "step": 1}))
                off += sz
            return outs

        if t == aten.unbind.int:
            x_n = n.args[0]
            xv = self.tensor(x_n)
            dim = int(arg(n, 1, "dim", 0))
            self.use("slice")
            d = norm_dim(dim, self.meta_rank(x_n))
            count = int(self.meta_shape(x_n)[d])
            out_sh = [s for i, s in enumerate(self.meta_shape(x_n)) if i != d]
            return [self.emit_op("select", [xv], out_sh, {"dim": dim, "index": str(i)}) for i in range(count)]

        if t == aten.expand.default:
            self.use("expand")
            return self.emit_op("expand", [self.tensor(n.args[0])], self.meta_shape(n), {"shape_expr": self.shape_lit(n.args[1])})

        if t == aten.repeat.default:
            self.use("repeat")
            reps = [self.int_expr(r) for r in n.args[1]]
            return self.emit_op("repeat", [self.tensor(n.args[0])], self.meta_shape(n), {"repeats": reps})

        if t == aten.one_hot.default:
            nc = arg(n, 1, "num_classes", -1)
            if not isinstance(nc, int) or nc <= 0:
                nc = self.meta_shape(n)[-1]
            self.use("one_hot")
            return self.emit_op("one_hot", [self.tensor(n.args[0])], self.meta_shape(n), {"num_classes": self.int_expr(nc)}, differentiable=False)

        if t in (aten.constant_pad_nd.default, aten.pad.default):
            if t == aten.pad.default:
                mode = arg(n, 2, "mode", "constant")
                if mode != "constant":
                    raise UnsupportedOp(f"pad mode {mode}")
                val = float(arg(n, 3, "value", None) or 0.0)
            else:
                val = float(arg(n, 2, "value", 0.0))
            self.use("pad")
            return self.emit_op("pad", [self.tensor(n.args[0])], self.meta_shape(n), {"pads": [int(p) for p in n.args[1]], "val": val})

        if t == aten.embedding.default:
            self.use("embedding")
            return self.emit_op("embedding", [self.tensor(n.args[0]), self.tensor(n.args[1])], self.meta_shape(n))

        # --- Creation ---
        if t in (aten.zeros.default, aten.new_zeros.default, aten.zeros_like.default):
            return self.emit_op("zeros", [], self.meta_shape(n), {"shape_expr": self.shape_lit(self.meta_shape(n))}, differentiable=False)
        if t in (aten.ones.default, aten.new_ones.default, aten.ones_like.default):
            return self.emit_op("ones", [], self.meta_shape(n), {"shape_expr": self.shape_lit(self.meta_shape(n))}, differentiable=False)
        if t in (aten.full.default, aten.new_full.default, aten.full_like.default):
            v = n.args[1] if t != aten.new_full.default else n.args[2]
            return self.emit_op("full", [], self.meta_shape(n), {"shape_expr": self.shape_lit(self.meta_shape(n)), "val": float(v)}, differentiable=False)
        if t == aten.scalar_tensor.default:
            return self.emit_op("scalar_tensor", [], [], {"shape_expr": "shp()", "val": float(n.args[0])}, differentiable=False)

        # --- Symbolic ints ---
        if t == aten.sym_size.int:
            xv = self.tensor(n.args[0])
            return f"{{v{xv}}}.dim({int(n.args[1])})"

        if t in (operator.mul, operator.add, operator.sub, operator.floordiv):
            sym = {operator.mul: "*", operator.add: "+", operator.sub: "-", operator.floordiv: "//"}[t]
            a_e = self.int_expr(n.args[0])
            b_e = self.int_expr(n.args[1])
            return f"({a_e} {sym} {b_e})"

        raise UnsupportedOp(f"no trainable Mojo lowering for {t} (node {n.name})")

    def _lower_binary(self, n: Node, op_name: str, sc_lhs: str | None, sc_rhs: str | None) -> int:
        a, b = n.args[0], n.args[1]
        alpha = n.kwargs.get("alpha", 1)
        if alpha != 1:
            if op_name not in ("add", "sub"):
                raise UnsupportedOp("alpha")
            if isinstance(b, Node):
                bv = self.tensor(b)
                self.use("scalar")
                b_val: Any = self.emit_op("scalar_op", [bv], self.vals[bv].shape, {"sc": "SC_MUL", "bsc": "BSC_MUL", "s": float(alpha)})
            else:
                b_val = b * alpha
        else:
            b_val = self.tensor(b) if isinstance(b, Node) else b
        if not isinstance(a, Node):
            if sc_lhs is None:
                raise UnsupportedOp(f"{op_name} with scalar lhs")
            self.use("scalar")
            return self.emit_op("scalar_op", [b_val], self.meta_shape(n), {"sc": sc_lhs, "bsc": _SC_TO_BSC[sc_lhs], "s": float(a)})
        av = self.tensor(a)
        if not isinstance(b_val, int):
            if op_name == "pow_t" and b_val == 2:
                self.use("unary_math")
                return self.emit_op("unary_math", [av], self.meta_shape(n), {"um": "UM_SQUARE", "bum": "BUM_SQUARE"})
            if sc_rhs is None:
                raise UnsupportedOp(f"{op_name} with scalar rhs")
            self.use("scalar")
            return self.emit_op("scalar_op", [av], self.meta_shape(n), {"sc": sc_rhs, "bsc": _SC_TO_BSC[sc_rhs], "s": float(b_val)})
        self.use("binary")
        return self.emit_op("binary", [av, b_val], self.meta_shape(n), {"op": op_name})

    def _lower_matmul(self, n: Node) -> int:
        a_n, b_n = n.args
        ra, rb = self.meta_rank(a_n), self.meta_rank(b_n)
        av, bv = self.tensor(a_n), self.tensor(b_n)
        out_sh = self.meta_shape(n)
        if ra == 2 and rb == 2:
            return self.emit_op("mm", [av, bv], out_sh)
        if rb == 2:
            self.use("reshape")
            a2 = self.emit_op("reshape", [av], [-1, self.vals[av].shape[-1]], {"shape_expr": f"shp(-1, {{v{av}}}.dim(-1))"})
            y2 = self.emit_op("mm", [a2, bv], [-1, self.vals[bv].shape[1]])
            return self.emit_op("reshape", [y2], out_sh, {"shape_expr": self.shape_lit(out_sh)})
        if rb == 1:
            self.use("reshape")
            b2 = self.emit_op("reshape", [bv], [self.vals[bv].shape[0], 1], {"shape_expr": f"shp({{v{bv}}}.dim(0), 1)"})
            a2 = self.emit_op("reshape", [av], [-1, self.vals[av].shape[-1]], {"shape_expr": f"shp(-1, {{v{av}}}.dim(-1))"})
            y2 = self.emit_op("mm", [a2, b2], [-1, 1])
            return self.emit_op("reshape", [y2], out_sh, {"shape_expr": self.shape_lit(out_sh)})
        if ra == 1:
            self.use("reshape")
            a2 = self.emit_op("reshape", [av], [1, self.vals[av].shape[0]], {"shape_expr": f"shp(1, {{v{av}}}.dim(0))"})
            y = self.emit_op("bmm", [a2, bv], list(self.vals[bv].shape[:-2]) + [1, self.vals[bv].shape[-1]])
            return self.emit_op("reshape", [y], out_sh, {"shape_expr": self.shape_lit(out_sh)})
        batch = out_sh[:-2]
        sa, sb = self.vals[av].shape, self.vals[bv].shape
        if list(sa[:-2]) != list(batch):
            self.use("expand")
            av = self.emit_op("expand", [av], list(batch) + list(sa[-2:]), {"shape_expr": self.shape_lit(list(batch) + list(sa[-2:]))})
        if list(sb[:-2]) != list(batch):
            self.use("expand")
            bv = self.emit_op("expand", [bv], list(batch) + list(sb[-2:]), {"shape_expr": self.shape_lit(list(batch) + list(sb[-2:]))})
        return self.emit_op("bmm", [av, bv], out_sh)

    def _lower_einsum(self, n: Node) -> int:
        eq = n.args[0]
        tensors = list(n.args[1])
        if len(tensors) not in (1, 2):
            raise UnsupportedOp(f"einsum supports 1 or 2 operands, got {len(tensors)} ({eq!r})")
        ranks = [self.meta_rank(t) for t in tensors]
        in_subs, out_sub = _parse_einsum(eq, ranks)

        if len(tensors) == 1:
            sub0 = in_subs[0]
            if len(set(sub0)) != len(sub0):
                raise UnsupportedOp(f"einsum diagonal/trace not supported: {eq!r}")
            cur = self.tensor(tensors[0])
            sh = list(self.vals[cur].shape)
            red_dims = [i for i, c in enumerate(sub0) if c not in out_sub]
            if red_dims:
                self.use("reduce")
                sh = [d for i, d in enumerate(sh) if i not in red_dims]
                cur = self.emit_op("reduce_sum", [cur], sh, {"dims": red_dims, "keepdim": False})
                sub0 = [c for c in sub0 if c in out_sub]
            if sub0 != out_sub:
                perm = [sub0.index(c) for c in out_sub]
                self.use("permute")
                sh = [sh[p] for p in perm]
                cur = self.emit_op("permute", [cur], sh, {"perm": perm})
            return cur

        sub_a, sub_b = in_subs[0], in_subs[1]
        if len(set(sub_a)) != len(sub_a) or len(set(sub_b)) != len(sub_b):
            raise UnsupportedOp(f"einsum repeated axis within single operand not supported: {eq!r}")

        av, bv = self.tensor(tensors[0]), self.tensor(tensors[1])
        sa, sb = list(self.vals[av].shape), list(self.vals[bv].shape)

        red_a = [i for i, c in enumerate(sub_a) if c not in sub_b and c not in out_sub]
        if red_a:
            self.use("reduce")
            sa = [d for i, d in enumerate(sa) if i not in red_a]
            av = self.emit_op("reduce_sum", [av], sa, {"dims": red_a, "keepdim": False})
            sub_a = [c for i, c in enumerate(sub_a) if i not in red_a]
        red_b = [i for i, c in enumerate(sub_b) if c not in sub_a and c not in out_sub]
        if red_b:
            self.use("reduce")
            sb = [d for i, d in enumerate(sb) if i not in red_b]
            bv = self.emit_op("reduce_sum", [bv], sb, {"dims": red_b, "keepdim": False})
            sub_b = [c for i, c in enumerate(sub_b) if i not in red_b]

        set_a, set_b, set_out = set(sub_a), set(sub_b), set(out_sub)
        batch = [c for c in sub_a if c in set_b and c in set_out]
        contract = [c for c in sub_a if c in set_b and c not in set_out]
        free_a = [c for c in sub_a if c not in set_b]
        free_b = [c for c in sub_b if c not in set_a]
        if set_out != set(batch) | set(free_a) | set(free_b):
            raise UnsupportedOp(f"invalid einsum output axes in {eq!r}")

        order_a = batch + free_a + contract
        order_b = batch + contract + free_b
        if sub_a != order_a:
            perm_a = [sub_a.index(c) for c in order_a]
            self.use("permute")
            sa = [sa[p] for p in perm_a]
            av = self.emit_op("permute", [av], sa, {"perm": perm_a})
            sub_a = order_a
        if sub_b != order_b:
            perm_b = [sub_b.index(c) for c in order_b]
            self.use("permute")
            sb = [sb[p] for p in perm_b]
            bv = self.emit_op("permute", [bv], sb, {"perm": perm_b})
            sub_b = order_b

        # Runtime dim expressions derived directly from av/bv so batch dim is ALWAYS dynamic!
        dim_a_meta = {c: d for c, d in zip(sub_a, sa)}
        dim_b_meta = {c: d for c, d in zip(sub_b, sb)}
        dim_a_expr = {c: f"{{v{av}}}.dim({i})" for i, c in enumerate(sub_a)}
        dim_b_expr = {c: f"{{v{bv}}}.dim({i})" for i, c in enumerate(sub_b)}

        shared_meta: dict[str, Any] = {}
        shared_expr: dict[str, str] = {}
        for c in batch + contract:
            da, db = dim_a_meta[c], dim_b_meta[c]
            if isinstance(da, int) and da == 1:
                shared_meta[c] = db
                shared_expr[c] = dim_b_expr[c]
            else:
                shared_meta[c] = da
                shared_expr[c] = dim_a_expr[c]

        target_a_meta = [shared_meta[c] for c in batch] + [dim_a_meta[c] for c in free_a] + [shared_meta[c] for c in contract]
        target_a_expr = [shared_expr[c] for c in batch] + [dim_a_expr[c] for c in free_a] + [shared_expr[c] for c in contract]
        if [dim_a_meta[c] for c in order_a] != target_a_meta:
            self.use("expand")
            av = self.emit_op("expand", [av], target_a_meta, {"shape_expr": "shp(" + ", ".join(target_a_expr) + ")"})

        target_b_meta = [shared_meta[c] for c in batch] + [shared_meta[c] for c in contract] + [dim_b_meta[c] for c in free_b]
        target_b_expr = [shared_expr[c] for c in batch] + [shared_expr[c] for c in contract] + [dim_b_expr[c] for c in free_b]
        if [dim_b_meta[c] for c in order_b] != target_b_meta:
            self.use("expand")
            bv = self.emit_op("expand", [bv], target_b_meta, {"shape_expr": "shp(" + ", ".join(target_b_expr) + ")"})

        def _mul_expr(es: list[str]) -> str:
            if not es:
                return "1"
            return es[0] if len(es) == 1 else "(" + " * ".join(es) + ")"

        def _mul_meta(ds: list[Any]) -> Any:
            p: Any = 1
            for d in ds:
                p = p * d
            return p

        # Re-anchor dim expressions to the post-expand av/bv
        a_dim_e = {c: f"{{v{av}}}.dim({i})" for i, c in enumerate(order_a)}
        b_dim_e = {c: f"{{v{bv}}}.dim({i})" for i, c in enumerate(order_b)}
        fa_e = _mul_expr([a_dim_e[c] for c in free_a])
        fb_e = _mul_expr([b_dim_e[c] for c in free_b])
        k_e = _mul_expr([a_dim_e[c] for c in contract])
        fa_m = _mul_meta([dim_a_meta[c] for c in free_a])
        fb_m = _mul_meta([dim_b_meta[c] for c in free_b])
        k_m = _mul_meta([shared_meta[c] for c in contract])

        self.use("reshape")
        if not batch:
            a2 = self.emit_op("reshape", [av], [fa_m, k_m], {"shape_expr": f"shp({fa_e}, {k_e})"})
            b2 = self.emit_op("reshape", [bv], [k_m, fb_m], {"shape_expr": f"shp({k_e}, {fb_e})"})
            y = self.emit_op("mm", [a2, b2], [fa_m, fb_m])
        else:
            b_e = _mul_expr([a_dim_e[c] for c in batch])
            b_m = _mul_meta([shared_meta[c] for c in batch])
            a3 = self.emit_op("reshape", [av], [b_m, fa_m, k_m], {"shape_expr": f"shp({b_e}, {fa_e}, {k_e})"})
            b3 = self.emit_op("reshape", [bv], [b_m, k_m, fb_m], {"shape_expr": f"shp({b_e}, {k_e}, {fb_e})"})
            y = self.emit_op("bmm", [a3, b3], [b_m, fa_m, fb_m])

        cur_order = batch + free_a + free_b
        cur_dims_meta = [shared_meta[c] for c in batch] + [dim_a_meta[c] for c in free_a] + [dim_b_meta[c] for c in free_b]
        cur_dims_expr = [a_dim_e[c] for c in batch] + [a_dim_e[c] for c in free_a] + [b_dim_e[c] for c in free_b]
        y = self.emit_op("reshape", [y], cur_dims_meta, {"shape_expr": "shp(" + ", ".join(cur_dims_expr) + ")"})
        if cur_order != out_sub:
            perm = [cur_order.index(c) for c in out_sub]
            self.use("permute")
            y = self.emit_op("permute", [y], [cur_dims_meta[p] for p in perm], {"perm": perm})
        return y


def _fold_non_param_constants(ep, ir: _TrainIRBuilder) -> None:
    """Fold ONLY nodes depending strictly on buffers/constants (NEVER trainable parameters!)."""
    for n in ep.graph_module.graph.nodes:
        if n.op != "call_function" or n in ir.const_vals:
            continue
        if n.target in CREATION_OPS or n.target in SKIP_OPS:
            continue
        ins = n.all_input_nodes
        if not ins or not all(i in ir.const_vals for i in ins):
            continue
        args = torch.fx.node.map_arg(n.args, lambda a: ir.const_vals[a])
        kwargs = torch.fx.node.map_arg(n.kwargs, lambda a: ir.const_vals[a])
        try:
            with torch.no_grad():
                v = n.target(*args, **kwargs)
        except Exception:
            continue
        if isinstance(v, torch.Tensor) and (v.is_floating_point() or v.dtype in (torch.int64, torch.int32, torch.bool)):
            ir.const_vals[n] = v


# ============================================================ Mojo codegen
def _analyze_backward(ir: _TrainIRBuilder, output_vids: list[int]):
    """Compute active backward ops, minimal ForwardCache tensors/shapes, and active grad activations."""
    # Backward reachability from differentiable outputs
    need_grad_val: set[int] = set()
    for ov in output_vids:
        if ir.vals[ov].requires_grad:
            need_grad_val.add(ov)

    active_ops: list[int] = []
    for op in reversed(ir.ops):
        if op.out in need_grad_val and op.differentiable:
            active_ops.append(op.op_id)
            for iv in op.inputs:
                if ir.vals[iv].requires_grad:
                    need_grad_val.add(iv)
    active_ops.reverse()

    # Determine minimal tensors and shapes needed in ForwardCache
    cached_tensors: set[int] = set()  # vid of kind in ("input", "act")
    cached_shapes: set[int] = set()   # vid of kind in ("input", "act") not in cached_tensors
    ln_ops: list[int] = []
    rms_ops: list[int] = []
    sdpa_ops: list[int] = []

    def need_tensor(vid: int) -> None:
        if ir.vals[vid].kind in ("input", "act"):
            cached_tensors.add(vid)

    def need_shape(vid: int) -> None:
        if ir.vals[vid].kind in ("input", "act"):
            cached_shapes.add(vid)

    for op_id in active_ops:
        op = ir.ops[op_id]
        k = op.kind
        ins = op.inputs
        if k == "linear_pt":
            need_tensor(ins[1])
            if ir.vals[ins[1]].requires_grad:
                need_tensor(ins[0])
            if ir.vals[ins[0]].requires_grad:
                need_shape(ins[0])
        elif k in ("mm", "bmm"):
            if ir.vals[ins[0]].requires_grad:
                need_tensor(ins[1])
                need_shape(ins[0])
            if ir.vals[ins[1]].requires_grad:
                need_tensor(ins[0])
                need_shape(ins[1])
        elif k == "conv1d":
            need_tensor(ins[1])
            if ir.vals[ins[1]].requires_grad:
                need_tensor(ins[0])
            if ir.vals[ins[0]].requires_grad:
                need_shape(ins[0])
        elif k == "layer_norm":
            ln_ops.append(op_id)
            need_tensor(ins[0])
            if op.attrs["has_affine"]:
                need_tensor(ins[1])
        elif k == "rms_norm":
            rms_ops.append(op_id)
            need_tensor(ins[0])
            if op.attrs["has_weight"]:
                need_tensor(ins[1])
        elif k in ("softmax", "log_softmax"):
            need_tensor(op.out)
            need_shape(ins[0])
        elif k == "sdpa":
            sdpa_ops.append(op_id)
            need_tensor(ins[0])
            need_tensor(ins[1])
            need_tensor(ins[2])
            if op.attrs["has_mask"] and ir.vals[ins[3]].requires_grad:
                need_shape(ins[3])
        elif k in ("act", "clamp"):
            need_tensor(ins[0])
        elif k == "binary":
            bop = op.attrs["op"]
            if bop in ("add", "sub"):
                for iv in ins:
                    if ir.vals[iv].requires_grad:
                        need_shape(iv)
            else:
                # mul, div, pow_t, maximum, minimum
                if bop == "mul":
                    if ir.vals[ins[0]].requires_grad:
                        need_tensor(ins[1])
                        need_shape(ins[0])
                    if ir.vals[ins[1]].requires_grad:
                        need_tensor(ins[0])
                        need_shape(ins[1])
                else:
                    need_tensor(ins[0])
                    need_tensor(ins[1])
        elif k == "scalar_op":
            if op.attrs["bsc"] in ("BSC_RDIV", "BSC_POW"):
                need_tensor(ins[0])
            else:
                need_shape(ins[0])
        elif k == "unary_math":
            if op.attrs["bum"] != "BUM_NEG":
                need_tensor(ins[0])
            else:
                need_shape(ins[0])
        elif k == "where":
            need_tensor(ins[0])
            if ir.vals[ins[1]].requires_grad:
                need_shape(ins[1])
            if ir.vals[ins[2]].requires_grad:
                need_shape(ins[2])
        elif k in ("masked_fill_scalar", "masked_fill_tensor"):
            need_tensor(ins[1])
            need_shape(ins[0])
        elif k in ("reduce_sum", "reduce_mean"):
            need_shape(ins[0])
        elif k in ("amax_dims", "amin_dims"):
            need_tensor(ins[0])
            need_tensor(op.out)
        elif k == "var_dims":
            need_tensor(ins[0])
        elif k in ("reshape", "permute", "transpose", "slice_dim", "select", "expand", "repeat", "pad"):
            need_shape(ins[0])
        elif k == "cat":
            for iv in ins:
                need_shape(iv)
        elif k == "stack":
            for iv in ins:
                if ir.vals[iv].requires_grad:
                    need_shape(iv)
        elif k == "embedding":
            need_tensor(ins[1])

    # Every act vid in need_grad_val also needs its shape to allocate gv{vid}
    for vid in need_grad_val:
        if ir.vals[vid].kind == "act":
            need_shape(vid)

    # Dynamic int expressions used in slice_dim / select / repeat backward
    dyn_ints: list[tuple[int, str, str]] = []  # (op_id, key, expr_tmpl)
    for op_id in active_ops:
        op = ir.ops[op_id]
        if op.kind == "slice_dim":
            for key in ("start", "end"):
                if _VREF_RE.search(op.attrs[key]):
                    dyn_ints.append((op_id, key, op.attrs[key]))
        elif op.kind == "select":
            if _VREF_RE.search(op.attrs["index"]):
                dyn_ints.append((op_id, "index", op.attrs["index"]))
        elif op.kind == "repeat":
            for ri, re_expr in enumerate(op.attrs["repeats"]):
                if _VREF_RE.search(re_expr):
                    dyn_ints.append((op_id, f"rep_{ri}", re_expr))

    cached_shapes -= cached_tensors
    return {
        "need_grad_val": need_grad_val,
        "active_ops": active_ops,
        "cached_tensors": sorted(cached_tensors),
        "cached_shapes": sorted(cached_shapes),
        "ln_ops": ln_ops,
        "rms_ops": rms_ops,
        "sdpa_ops": sdpa_ops,
        "dyn_ints": dyn_ints,
    }


def _emit_forward_op(
    op: TOp,
    ir: _TrainIRBuilder,
    env: dict[int, str],
    out_target: str,  # e.g. "var v5 =" or "var _tmp5 ="
    is_train: bool,
    ln_slot: dict[int, int],
    rms_slot: dict[int, int],
    sdpa_slot: dict[int, int],
    lines: list[str],
) -> None:
    k = op.kind
    ins = [env[i] for i in op.inputs]
    a = op.attrs
    if k == "linear_pt":
        if a["has_bias"]:
            lines.append(f"{out_target} linear_fwd_pt({ins[0]}, {ins[1]}, {ins[2]}, True, n_workers)")
        else:
            lines.append(f"{out_target} linear_fwd_pt({ins[0]}, {ins[1]}, {ins[1]}, False, n_workers)")
    elif k == "mm":
        lines.append(f"{out_target} mm_w({ins[0]}, {ins[1]}, n_workers)")
    elif k == "bmm":
        lines.append(f"{out_target} bmm_w({ins[0]}, {ins[1]}, n_workers)")
    elif k == "conv1d":
        b_expr = ins[2] if a["has_bias"] else ins[1]
        lines.append(
            f"{out_target} conv1d({ins[0]}, {ins[1]}, {b_expr}, {blit(a['has_bias'])}, "
            f"{a['stride']}, {a['padding']}, {a['dilation']}, {a['groups']})"
        )
    elif k == "layer_norm":
        w_e = ins[1] if a["has_affine"] else ins[0]
        b_e = ins[2] if a["has_affine"] else ins[0]
        if is_train and op.op_id in ln_slot:
            idx_ln = ln_slot[op.op_id]
            lines.append(
                f"{out_target} layer_norm_train_into({ins[0]}, {a['D']}, {w_e}, {b_e}, "
                f"{blit(a['has_affine'])}, {flit(a['eps'])}, self.cache.ln_mean[{idx_ln}], self.cache.ln_rstd[{idx_ln}])"
            )
        else:
            lines.append(
                f"{out_target} layer_norm({ins[0]}, {a['D']}, {w_e}, {b_e}, {blit(a['has_affine'])}, {flit(a['eps'])})"
            )
    elif k == "rms_norm":
        w_e = ins[1] if a["has_weight"] else ins[0]
        if is_train and op.op_id in rms_slot:
            idx_rms = rms_slot[op.op_id]
            lines.append(
                f"{out_target} rms_norm_train_into({ins[0]}, {a['D']}, {w_e}, "
                f"{blit(a['has_weight'])}, {flit(a['eps'])}, self.cache.rms_r[{idx_rms}])"
            )
        else:
            lines.append(f"{out_target} rms_norm({ins[0]}, {a['D']}, {w_e}, {blit(a['has_weight'])}, {flit(a['eps'])})")
    elif k == "batch_norm_eval":
        lines.append(
            f"{out_target} batch_norm({ins[0]}, {ins[1]}, {ins[2]}, {ins[3]}, {ins[4]}, {blit(a['has_affine'])}, {flit(a['eps'])})"
        )
    elif k == "softmax":
        lines.append(f"{out_target} softmax({ins[0]}, {a['dim']})")
    elif k == "log_softmax":
        lines.append(f"{out_target} log_softmax({ins[0]}, {a['dim']})")
    elif k == "sdpa":
        if is_train and op.op_id in sdpa_slot:
            idx_sd = sdpa_slot[op.op_id]
            m_e = ins[3] if a["has_mask"] else ins[0]
            lines.append(
                f"{out_target} sdpa_train_into({ins[0]}, {ins[1]}, {ins[2]}, {m_e}, "
                f"{blit(a['has_mask'])}, {flit(a['scale'])}, {blit(a['is_causal'])}, self.cache.sdpa_p[{idx_sd}], n_workers)"
            )
        else:
            if a["has_mask"]:
                lines.append(f"{out_target} sdpa_masked({ins[0]}, {ins[1]}, {ins[2]}, {ins[3]}, {flit(a['scale'])}, {blit(a['is_causal'])})")
            else:
                lines.append(f"{out_target} sdpa({ins[0]}, {ins[1]}, {ins[2]}, {flit(a['scale'])}, {blit(a['is_causal'])})")
    elif k == "act":
        fn = a["fn"]
        if fn in ("elu", "leaky_relu"):
            lines.append(f"{out_target} {fn}({ins[0]}, {flit(a['param'])})")
        else:
            lines.append(f"{out_target} {fn}({ins[0]})")
    elif k == "clamp":
        lines.append(f"{out_target} clamp({ins[0]}, {a['lo']}, {a['hi']})")
    elif k == "binary":
        lines.append(f"{out_target} {a['op']}({ins[0]}, {ins[1]})")
    elif k == "scalar_op":
        lines.append(f"{out_target} scalar_op[{a['sc']}]({ins[0]}, {flit(a['s'])})")
    elif k == "unary_math":
        lines.append(f"{out_target} unary_math[{a['um']}]({ins[0]})")
    elif k == "cmp_scalar":
        lines.append(f"{out_target} cmp_scalar[{a['code']}]({ins[0]}, {flit(a['s'])})")
    elif k == "cmp_tensor":
        lines.append(f"{out_target} cmp_tensor[{a['code']}]({ins[0]}, {ins[1]})")
    elif k == "logical_not":
        lines.append(f"{out_target} logical_not({ins[0]})")
    elif k == "logical_and":
        lines.append(f"{out_target} logical_and({ins[0]}, {ins[1]})")
    elif k == "logical_or":
        lines.append(f"{out_target} logical_or({ins[0]}, {ins[1]})")
    elif k == "bool_to_attn_mask":
        lines.append(f"{out_target} bool_to_attn_mask({ins[0]})")
    elif k == "where":
        lines.append(f"{out_target} where_op({ins[0]}, {ins[1]}, {ins[2]})")
    elif k == "masked_fill_scalar":
        lines.append(f"{out_target} masked_fill_scalar({ins[0]}, {ins[1]}, {flit(a['val'])})")
    elif k == "masked_fill_tensor":
        lines.append(f"{out_target} masked_fill_tensor({ins[0]}, {ins[1]}, {ins[2]})")
    elif k in ("reduce_sum", "reduce_mean", "amax_dims", "amin_dims"):
        fn = {"reduce_sum": "sum_dims", "reduce_mean": "mean_dims", "amax_dims": "amax_dims", "amin_dims": "amin_dims"}[k]
        d_lit = "shp(" + ", ".join(str(d) for d in a["dims"]) + ")"
        lines.append(f"{out_target} {fn}({ins[0]}, {d_lit}, {blit(a['keepdim'])})")
    elif k == "var_dims":
        d_lit = "shp(" + ", ".join(str(d) for d in a["dims"]) + ")"
        lines.append(f"{out_target} var_dims({ins[0]}, {d_lit}, {flit(a['correction'])}, {blit(a['keepdim'])})")
    elif k == "argmax_all":
        lines.append(f"{out_target} argmax_all({ins[0]})")
    elif k == "argmax_dim":
        lines.append(f"{out_target} argmax_dim({ins[0]}, {a['dim']}, {blit(a['keepdim'])})")
    elif k == "reshape":
        se = _resolve_expr(a["shape_expr"], env)
        lines.append(f"{out_target} reshape({ins[0]}, {se})")
    elif k == "permute":
        p_lit = "shp(" + ", ".join(str(d) for d in a["perm"]) + ")"
        lines.append(f"{out_target} permute({ins[0]}, {p_lit})")
    elif k == "transpose":
        lines.append(f"{out_target} transpose({ins[0]}, {a['d0']}, {a['d1']})")
    elif k == "detach":
        lines.append(f"{out_target} {ins[0]}.copy()")
    elif k == "slice_dim":
        st = _resolve_expr(a["start"], env)
        en = _resolve_expr(a["end"], env)
        lines.append(f"{out_target} slice_dim({ins[0]}, {a['dim']}, {st}, {en}, {a['step']})")
    elif k == "select":
        idx = _resolve_expr(a["index"], env)
        lines.append(f"{out_target} select({ins[0]}, {a['dim']}, {idx})")
    elif k == "cat":
        d = a["dim"]
        tot_e = " + ".join(f"{t_e}.dim({d})" for t_e in ins)
        vn = f"_cat_{op.op_id}"
        lines.append(f"var {vn} = Tensor(cat_shape({ins[0]}.shape, {d}, {tot_e}))")
        lines.append(f"var _off_{op.op_id} = 0")
        for t_e in ins:
            lines.append(f"cat_into({vn}, {t_e}, {d}, _off_{op.op_id})")
            lines.append(f"_off_{op.op_id} += {t_e}.dim({d})")
        lines.append(f"{out_target} {vn}^")
    elif k == "stack":
        d = a["dim"]
        vn = f"_stk_{op.op_id}"
        lines.append(f"var {vn} = Tensor(stack_shape({ins[0]}.shape, {d}, {len(ins)}))")
        for idx_t, t_e in enumerate(ins):
            lines.append(f"var _st_{op.op_id}_{idx_t} = reshape({t_e}, unsqueeze_shape({t_e}.shape, {d}))")
            lines.append(f"cat_into({vn}, _st_{op.op_id}_{idx_t}, {d}, {idx_t})")
            lines.append(f"_ = _st_{op.op_id}_{idx_t}^")
        lines.append(f"{out_target} {vn}^")
    elif k == "expand":
        se = _resolve_expr(a["shape_expr"], env)
        lines.append(f"{out_target} expand({ins[0]}, {se})")
    elif k == "repeat":
        r_lit = "shp(" + ", ".join(_resolve_expr(r, env) for r in a["repeats"]) + ")"
        lines.append(f"{out_target} repeat({ins[0]}, {r_lit})")
    elif k == "one_hot":
        nc = _resolve_expr(a["num_classes"], env)
        lines.append(f"{out_target} one_hot({ins[0]}, {nc})")
    elif k == "pad":
        p_lit = "shp(" + ", ".join(str(p) for p in a["pads"]) + ")"
        lines.append(f"{out_target} constant_pad({ins[0]}, {p_lit}, {flit(a['val'])})")
    elif k == "embedding":
        lines.append(f"{out_target} embedding({ins[0]}, {ins[1]})")
    elif k == "zeros":
        se = _resolve_expr(a["shape_expr"], env)
        lines.append(f"{out_target} Tensor.zeros({se})")
    elif k == "ones":
        se = _resolve_expr(a["shape_expr"], env)
        lines.append(f"{out_target} Tensor.full({se}, 1.0)")
    elif k in ("full", "scalar_tensor"):
        se = _resolve_expr(a["shape_expr"], env)
        lines.append(f"{out_target} Tensor.full({se}, {flit(a['val'])})")
    else:
        raise UnsupportedOp(f"unknown IR op {k}")


def _render_trainable_model_mojo(
    model_name: str,
    ir: _TrainIRBuilder,
    output_vids: list[int],
    ops_syms: dict[str, list[str]],
) -> str:
    bwd = _analyze_backward(ir, output_vids)
    need_grad_val: set[int] = bwd["need_grad_val"]
    active_ops: list[int] = bwd["active_ops"]
    cached_tensors: list[int] = bwd["cached_tensors"]
    cached_shapes: list[int] = bwd["cached_shapes"]
    ln_ops: list[int] = bwd["ln_ops"]
    rms_ops: list[int] = bwd["rms_ops"]
    sdpa_ops: list[int] = bwd["sdpa_ops"]
    dyn_ints: list[tuple[int, str, str]] = bwd["dyn_ints"]

    cached_tensor_slot = {vid: i for i, vid in enumerate(cached_tensors)}
    cached_shape_slot = {vid: i for i, vid in enumerate(cached_shapes)}
    ln_slot = {oid: i for i, oid in enumerate(ln_ops)}
    rms_slot = {oid: i for i, oid in enumerate(rms_ops)}
    sdpa_slot = {oid: i for i, oid in enumerate(sdpa_ops)}
    dyn_int_slot = {(oid, key): i for i, (oid, key, _) in enumerate(dyn_ints)}
    dyn_int_map = {(oid, key): f"self.cache.dyn_ints[{i}]" for (oid, key), i in dyn_int_slot.items()}

    m: list[str] = [
        "# Generated by mojo-torch (trainable AOT export). Do not edit by hand.",
        f"# Source model: {model_name}",
        "from std.math import sqrt",
        "from std.memory import unsafe_memcpy",
        "from tensor import Tensor, FPtr, shp",
        "from tensor_io import TensorFile",
    ]
    for fam, ss in ops_syms.items():
        m.append(f"from ops.{fam} import {', '.join(ss)}")
    m.append("from train.ops_bwd import (")
    m.append("    zero_tensor, copy_into, add_into, sub_into, accum_grad, accum_neg_grad,")
    m.append("    reduce_grad_to_shape, linear_fwd_pt, linear_bwd, mm_w, mm_bwd, bmm_w, bmm_bwd,")
    m.append("    conv1d_bwd, layer_norm_train_into, layer_norm_bwd, rms_norm_train_into, rms_norm_bwd,")
    m.append("    softmax_bwd, log_softmax_bwd, sdpa_train_into, sdpa_bwd,")
    m.append("    act_bwd_into, clamp_bwd_into,")
    m.append("    BACT_RELU, BACT_GELU, BACT_GELU_TANH, BACT_SILU, BACT_TANH, BACT_SIGMOID,")
    m.append("    BACT_ELU, BACT_SOFTPLUS, BACT_HARDSIGMOID, BACT_HARDSWISH, BACT_MISH, BACT_LEAKY_RELU,")
    m.append("    add_bwd, sub_bwd, mul_bwd, div_bwd, pow_bwd, maximum_bwd, minimum_bwd,")
    m.append("    scalar_op_bwd_into, BSC_ADD, BSC_MUL, BSC_RSUB, BSC_DIV, BSC_RDIV, BSC_POW, BSC_SUB,")
    m.append("    unary_math_bwd_into, BUM_NEG, BUM_EXP, BUM_LOG, BUM_SQRT, BUM_RSQRT,")
    m.append("    BUM_ABS, BUM_SQUARE, BUM_RECIP, BUM_SIN, BUM_COS,")
    m.append("    where_bwd, masked_fill_bwd, masked_fill_val_bwd,")
    m.append("    sum_bwd, mean_bwd, var_dims_bwd, amax_bwd, amin_bwd,")
    m.append("    permute_bwd, transpose_bwd, slice_bwd_into, select_bwd_into,")
    m.append("    repeat_bwd, pad_bwd, embedding_bwd_into,")
    m.append("    unsqueeze_shape, squeeze_shape, squeeze_all_shape, flatten_shape, stack_shape, cat_shape,")
    m.append(")")
    m.append("from train.optim import (")
    m.append("    OPT_ADAMW, OPT_SGD, OPT_SGD_NESTEROV,")
    m.append("    add_ttt_prox_grad, grad_norm_sq_f64, scale_tensor_inplace, adamw_step, sgd_step,")
    m.append(")")
    m.append("")
    m.append("comptime TPtr = Pointer[Tensor, MutUntrackedOrigin]")
    m.append("")

    # --- ForwardCache struct (O(1) fields for fast compilation on large graphs!)
    m.append("struct ForwardCache(Movable):")
    m.append("    var tensors: List[Tensor]")
    m.append("    var shapes: List[List[Int]]")
    m.append("    var ln_mean: List[Tensor]")
    m.append("    var ln_rstd: List[Tensor]")
    m.append("    var rms_r: List[Tensor]")
    m.append("    var sdpa_p: List[Tensor]")
    m.append("    var dyn_ints: List[Int]")
    m.append("    var out_sh: List[List[Int]]")
    m.append("")
    m.append("    def __init__(out self):")
    m.append(f"        self.tensors = List[Tensor](capacity={len(cached_tensors)})")
    if cached_tensors:
        m.append(f"        for _ in range({len(cached_tensors)}):")
        m.append("            self.tensors.append(Tensor(shp(0)))")
    m.append(f"        self.shapes = List[List[Int]](capacity={len(cached_shapes)})")
    if cached_shapes:
        m.append(f"        for _ in range({len(cached_shapes)}):")
        m.append("            self.shapes.append(List[Int]())")
    m.append(f"        self.ln_mean = List[Tensor](capacity={len(ln_ops)})")
    m.append(f"        self.ln_rstd = List[Tensor](capacity={len(ln_ops)})")
    if ln_ops:
        m.append(f"        for _ in range({len(ln_ops)}):")
        m.append("            self.ln_mean.append(Tensor(shp(0)))")
        m.append("            self.ln_rstd.append(Tensor(shp(0)))")
    m.append(f"        self.rms_r = List[Tensor](capacity={len(rms_ops)})")
    if rms_ops:
        m.append(f"        for _ in range({len(rms_ops)}):")
        m.append("            self.rms_r.append(Tensor(shp(0)))")
    m.append(f"        self.sdpa_p = List[Tensor](capacity={len(sdpa_ops)})")
    if sdpa_ops:
        m.append(f"        for _ in range({len(sdpa_ops)}):")
        m.append("            self.sdpa_p.append(Tensor(shp(0)))")
    m.append(f"        self.dyn_ints = List[Int](length={len(dyn_ints)}, fill=0)")
    m.append(f"        self.out_sh = List[List[Int]](capacity={len(output_vids)})")
    if output_vids:
        m.append(f"        for _ in range({len(output_vids)}):")
        m.append("            self.out_sh.append(List[Int]())")
    m.append("")

    # --- TrainableModel struct (O(1) fields regardless of parameter count!)
    n_p = len(ir.params)
    n_c = len(ir.consts)
    m.append("struct TrainableModel(Movable):")
    m.append(f"    var params: List[Tensor]  # {n_p} trainable parameters")
    m.append("    var grads: List[Tensor]")
    m.append("    var m: List[Tensor]")
    m.append("    var v: List[Tensor]")
    m.append("    var base: List[Tensor]")
    m.append(f"    var consts: List[Tensor]  # {n_c} non-trainable buffers/constants")
    m.append("    var optim_step_count: Int")
    m.append("    var cache: ForwardCache")
    m.append("")

    m.append("    @staticmethod")
    m.append("    def _param_shapes() -> List[List[Int]]:")
    m.append(f"        var s = List[List[Int]](capacity={n_p})")
    for i, vid in enumerate(ir.params):
        tv = ir.vals[vid]
        sh_lit = ", ".join(str(int(d)) for d in tv.shape)
        m.append(f"        s.append(shp({sh_lit}))  # p{i}: {tv.source}")
    m.append("        return s^")
    m.append("")

    m.append("    @staticmethod")
    m.append("    def _const_shapes() -> List[List[Int]]:")
    m.append(f"        var s = List[List[Int]](capacity={n_c})")
    for i, vid in enumerate(ir.consts):
        tv = ir.vals[vid]
        sh_lit = ", ".join(str(int(d)) for d in tv.shape)
        m.append(f"        s.append(shp({sh_lit}))  # c{i}: {tv.source}")
    m.append("        return s^")
    m.append("")

    # __init__(weights_path)
    m.append("    def __init__(out self, weights_path: String) raises:")
    m.append(f"        self.params = List[Tensor](capacity={n_p})")
    m.append(f"        self.grads = List[Tensor](capacity={n_p})")
    m.append(f"        self.m = List[Tensor](capacity={n_p})")
    m.append(f"        self.v = List[Tensor](capacity={n_p})")
    m.append(f"        self.base = List[Tensor](capacity={n_p})")
    m.append(f"        self.consts = List[Tensor](capacity={n_c})")
    if n_p + n_c > 0:
        m.append("        var f = TensorFile(weights_path)")
    if n_p > 0:
        m.append("        var pshapes = TrainableModel._param_shapes()")
        m.append("        for i in range(len(pshapes)):")
        m.append("            var p = f.expect(pshapes[i])")
        m.append("            self.grads.append(Tensor.zeros(pshapes[i]))")
        m.append("            self.m.append(Tensor.zeros(pshapes[i]))")
        m.append("            self.v.append(Tensor.zeros(pshapes[i]))")
        m.append("            self.base.append(p.copy())")
        m.append("            self.params.append(p^)")
    if n_c > 0:
        m.append("        var cshapes = TrainableModel._const_shapes()")
        m.append("        for i in range(len(cshapes)):")
        m.append("            self.consts.append(f.expect(cshapes[i]))")
    m.append("        self.optim_step_count = 0")
    m.append("        self.cache = ForwardCache()")
    m.append("")

    # __init__(*, ptrs, numels)
    if n_p + n_c > 0:
        m.append("    def __init__(")
        m.append("        out self,")
        m.append("        *,")
        m.append("        ptrs: Pointer[Int64, MutUntrackedOrigin],")
        m.append("        numels: Pointer[Int64, MutUntrackedOrigin],")
        m.append("    ) raises:")
        m.append(f"        self.params = List[Tensor](capacity={n_p})")
        m.append(f"        self.grads = List[Tensor](capacity={n_p})")
        m.append(f"        self.m = List[Tensor](capacity={n_p})")
        m.append(f"        self.v = List[Tensor](capacity={n_p})")
        m.append(f"        self.base = List[Tensor](capacity={n_p})")
        m.append(f"        self.consts = List[Tensor](capacity={n_c})")
        m.append("        var w_idx = 0")
        if n_p > 0:
            m.append("        var pshapes = TrainableModel._param_shapes()")
            m.append("        for i in range(len(pshapes)):")
            m.append("            var p = Tensor(pshapes[i])")
            m.append("            if Int(numels[unsafe_offset=w_idx]) != p.numel:")
            m.append('                raise Error("param numel mismatch")')
            m.append("            if p.numel > 0:")
            m.append("                var pa = Int(ptrs[unsafe_offset=w_idx])")
            m.append("                if pa == 0:")
            m.append('                    raise Error("param null pointer")')
            m.append("                unsafe_memcpy(dest=p.data, src=FPtr(unsafe_from_address=pa), count=p.numel)")
            m.append("            self.grads.append(Tensor.zeros(pshapes[i]))")
            m.append("            self.m.append(Tensor.zeros(pshapes[i]))")
            m.append("            self.v.append(Tensor.zeros(pshapes[i]))")
            m.append("            self.base.append(p.copy())")
            m.append("            self.params.append(p^)")
            m.append("            w_idx += 1")
        if n_c > 0:
            m.append("        var cshapes = TrainableModel._const_shapes()")
            m.append("        for i in range(len(cshapes)):")
            m.append("            var c = Tensor(cshapes[i])")
            m.append("            if Int(numels[unsafe_offset=w_idx]) != c.numel:")
            m.append('                raise Error("const numel mismatch")')
            m.append("            if c.numel > 0:")
            m.append("                var ca = Int(ptrs[unsafe_offset=w_idx])")
            m.append("                if ca == 0:")
            m.append('                    raise Error("const null pointer")')
            m.append("                unsafe_memcpy(dest=c.data, src=FPtr(unsafe_from_address=ca), count=c.numel)")
            m.append("            self.consts.append(c^)")
            m.append("            w_idx += 1")
        m.append("        self.optim_step_count = 0")
        m.append("        self.cache = ForwardCache()")
        m.append("")

    # __init__(*, clone_from) for instant zero-disk-IO independent handles
    m.append("    def __init__(out self, *, clone_from: TrainableModel):")
    m.append(f"        self.params = List[Tensor](capacity={n_p})")
    m.append(f"        self.grads = List[Tensor](capacity={n_p})")
    m.append(f"        self.m = List[Tensor](capacity={n_p})")
    m.append(f"        self.v = List[Tensor](capacity={n_p})")
    m.append(f"        self.base = List[Tensor](capacity={n_p})")
    m.append(f"        self.consts = List[Tensor](capacity={n_c})")
    m.append("        for i in range(len(clone_from.params)):")
    m.append("            self.params.append(clone_from.params[i].copy())")
    m.append("            self.grads.append(Tensor.zeros(clone_from.params[i].shape))")
    m.append("            self.m.append(Tensor.zeros(clone_from.params[i].shape))")
    m.append("            self.v.append(Tensor.zeros(clone_from.params[i].shape))")
    m.append("            self.base.append(clone_from.base[i].copy())")
    m.append("        for i in range(len(clone_from.consts)):")
    m.append("            self.consts.append(clone_from.consts[i].copy())")
    m.append("        self.optim_step_count = 0")
    m.append("        self.cache = ForwardCache()")
    m.append("")

    # --- Lifecycle methods
    m.append("    @inline(.never)")
    m.append("    def zero_grad(mut self):")
    m.append("        for i in range(len(self.grads)):")
    m.append("            zero_tensor(self.grads[i])")
    m.append("")

    m.append("    @inline(.never)")
    m.append("    def reset_optim(mut self):")
    m.append("        for i in range(len(self.m)):")
    m.append("            zero_tensor(self.m[i])")
    m.append("            zero_tensor(self.v[i])")
    m.append("        self.optim_step_count = 0")
    m.append("")

    m.append("    @inline(.never)")
    m.append("    def snapshot_base(mut self):")
    m.append("        for i in range(len(self.params)):")
    m.append("            copy_into(self.base[i], self.params[i])")
    m.append("")

    m.append("    @inline(.never)")
    m.append("    def reset_base(mut self):")
    m.append("        for i in range(len(self.params)):")
    m.append("            copy_into(self.params[i], self.base[i])")
    m.append("            zero_tensor(self.grads[i])")
    m.append("            zero_tensor(self.m[i])")
    m.append("            zero_tensor(self.v[i])")
    m.append("        self.optim_step_count = 0")
    m.append("")

    # --- optim_step (ttt_prox -> clip_grad_norm -> AdamW / SGD) -> returns prox_loss
    m.append("    @inline(.never)")
    m.append("    def optim_step(")
    m.append("        mut self,")
    m.append("        opt_id: Int,")
    m.append("        lr: Float32,")
    m.append("        beta1: Float32,")
    m.append("        beta2: Float32,")
    m.append("        eps: Float32,")
    m.append("        wd: Float32,")
    m.append("        clip_norm: Float32,")
    m.append("        ttt_prox: Float32,")
    m.append("    ) -> Float32:")
    m.append("        var prox_loss: Float32 = 0.0")
    m.append("        var np = len(self.params)")
    m.append("        if np > 0:")
    m.append("            if ttt_prox > 0.0:")
    m.append("                for i in range(np):")
    m.append("                    prox_loss += add_ttt_prox_grad(self.params[i], self.grads[i], self.base[i], ttt_prox, False)")
    m.append("            if clip_norm > 0.0:")
    m.append("                var norm_sq: Float64 = 0.0")
    m.append("                for i in range(np):")
    m.append("                    norm_sq += grad_norm_sq_f64(self.grads[i])")
    m.append("                var total_norm = sqrt(norm_sq)")
    m.append("                var clip_coef = Float64(clip_norm) / (total_norm + 1e-6)")
    m.append("                if clip_coef < 1.0:")
    m.append("                    var sc = Float32(clip_coef)")
    m.append("                    for i in range(np):")
    m.append("                        scale_tensor_inplace(self.grads[i], sc)")
    m.append("            self.optim_step_count += 1")
    m.append("            var step = self.optim_step_count")
    m.append("            if opt_id == OPT_ADAMW:")
    m.append("                for i in range(np):")
    m.append("                    adamw_step(self.params[i], self.grads[i], self.m[i], self.v[i], step, lr, beta1, beta2, eps, wd)")
    m.append("            elif opt_id == OPT_SGD:")
    m.append("                for i in range(np):")
    m.append("                    sgd_step(self.params[i], self.grads[i], self.m[i], lr, beta1, wd, False)")
    m.append("            elif opt_id == OPT_SGD_NESTEROV:")
    m.append("                for i in range(np):")
    m.append("                    sgd_step(self.params[i], self.grads[i], self.m[i], lr, beta1, wd, True)")
    m.append("        return prox_loss")
    m.append("")

    # --- forward_infer (zero cache overhead)
    in_sig = ", ".join(f"x{i}: Tensor" for i in range(len(ir.inputs)))
    in_sig_nw = f"{in_sig}, n_workers: Int = 1" if in_sig else "n_workers: Int = 1"
    m.append("    @inline(.never)")
    m.append(f"    def forward_infer(self, {in_sig_nw}) -> List[Tensor]:")
    env_inf: dict[int, str] = {}
    for i, vid in enumerate(ir.inputs):
        env_inf[vid] = f"x{i}"
    for i, vid in enumerate(ir.params):
        env_inf[vid] = f"self.params[{i}]"
    for i, vid in enumerate(ir.consts):
        env_inf[vid] = f"self.consts[{i}]"
    inf_lines: list[str] = []
    for op in ir.ops:
        vname = f"v{op.out}"
        env_inf[op.out] = vname
        _emit_forward_op(op, ir, env_inf, f"var {vname} =", False, ln_slot, rms_slot, sdpa_slot, inf_lines)
    inf_lines.append("var outs = List[Tensor]()")
    out_counts: dict[int, int] = {}
    for ov in output_vids:
        out_counts[ov] = out_counts.get(ov, 0) + 1
    for ov in output_vids:
        if ir.vals[ov].kind == "act" and out_counts[ov] == 1:
            inf_lines.append(f"outs.append({env_inf[ov]}^)")
        else:
            inf_lines.append(f"outs.append({env_inf[ov]}.copy())")
    inf_lines.append("return outs^")
    for ln in inf_lines:
        m.append("        " + ln)
    m.append("")

    # --- forward_train (populates minimal ForwardCache)
    m.append("    @inline(.never)")
    m.append(f"    def forward_train(mut self, {in_sig_nw}) -> List[Tensor]:")
    env_tr: dict[int, str] = {}
    tr_lines: list[str] = []
    for i, vid in enumerate(ir.inputs):
        if vid in cached_tensor_slot:
            cs_i = cached_tensor_slot[vid]
            tr_lines.append(f"self.cache.tensors[{cs_i}] = x{i}.copy()")
            env_tr[vid] = f"self.cache.tensors[{cs_i}]"
        else:
            env_tr[vid] = f"x{i}"
            if vid in cached_shape_slot:
                tr_lines.append(f"self.cache.shapes[{cached_shape_slot[vid]}] = x{i}.shape.copy()")
    for i, vid in enumerate(ir.params):
        env_tr[vid] = f"self.params[{i}]"
    for i, vid in enumerate(ir.consts):
        env_tr[vid] = f"self.consts[{i}]"

    dyn_by_op: dict[int, list[tuple[str, str]]] = {}
    for oid, key, tmpl in dyn_ints:
        dyn_by_op.setdefault(oid, []).append((key, tmpl))

    for op in ir.ops:
        if op.op_id in dyn_by_op:
            for key, tmpl in dyn_by_op[op.op_id]:
                tr_lines.append(f"{dyn_int_map[(op.op_id, key)]} = {_resolve_expr(tmpl, env_tr)}")
        if op.out in cached_tensor_slot:
            cs_i = cached_tensor_slot[op.out]
            tmp = f"_t{op.out}"
            _emit_forward_op(op, ir, env_tr, f"var {tmp} =", True, ln_slot, rms_slot, sdpa_slot, tr_lines)
            tr_lines.append(f"self.cache.tensors[{cs_i}] = {tmp}^")
            env_tr[op.out] = f"self.cache.tensors[{cs_i}]"
        else:
            vname = f"v{op.out}"
            _emit_forward_op(op, ir, env_tr, f"var {vname} =", True, ln_slot, rms_slot, sdpa_slot, tr_lines)
            env_tr[op.out] = vname
            if op.out in cached_shape_slot:
                tr_lines.append(f"self.cache.shapes[{cached_shape_slot[op.out]}] = {vname}.shape.copy()")

    tr_lines.append("var outs = List[Tensor]()")
    for k, ov in enumerate(output_vids):
        tr_lines.append(f"self.cache.out_sh[{k}] = {env_tr[ov]}.shape.copy()")
        if ir.vals[ov].kind == "act" and ov not in cached_tensor_slot and out_counts[ov] == 1:
            tr_lines.append(f"outs.append({env_tr[ov]}^)")
        else:
            tr_lines.append(f"outs.append({env_tr[ov]}.copy())")
    tr_lines.append("return outs^")
    for ln in tr_lines:
        m.append("        " + ln)
    m.append("")

    # --- backward(mut self, d_outs: List[Tensor], n_workers: Int = 1)
    m.append("    @inline(.never)")
    m.append("    def backward(mut self, d_outs: List[Tensor], n_workers: Int = 1):")
    b_lines: list[str] = []

    grad_acts = sorted(vid for vid in need_grad_val if ir.vals[vid].kind == "act")
    grad_act_slot = {vid: i for i, vid in enumerate(grad_acts)}

    def val_expr(vid: int) -> str:
        tv = ir.vals[vid]
        if tv.kind == "param":
            return f"_pp[unsafe_offset={tv.slot_idx}]"
        if tv.kind == "const":
            return f"_cp[unsafe_offset={tv.slot_idx}]"
        return f"_ct[unsafe_offset={cached_tensor_slot[vid]}]"

    def shape_expr(vid: int) -> str:
        tv = ir.vals[vid]
        if tv.kind == "param":
            return f"_pp[unsafe_offset={tv.slot_idx}].shape"
        if tv.kind == "const":
            return f"_cp[unsafe_offset={tv.slot_idx}].shape"
        if vid in cached_tensor_slot:
            return f"_ct[unsafe_offset={cached_tensor_slot[vid]}].shape"
        return f"self.cache.shapes[{cached_shape_slot[vid]}]"

    def grad_expr(vid: int) -> str:
        tv = ir.vals[vid]
        if tv.kind == "param":
            return f"_gp[unsafe_offset={tv.slot_idx}]"
        return f"_gvp[unsafe_offset={grad_act_slot[vid]}]"

    if n_p > 0:
        b_lines.append("var _pp = TPtr(unsafe_from_address=Int(self.params.unsafe_ptr()))")
        b_lines.append("var _gp = TPtr(unsafe_from_address=Int(self.grads.unsafe_ptr()))")
    if n_c > 0:
        b_lines.append("var _cp = TPtr(unsafe_from_address=Int(self.consts.unsafe_ptr()))")
    if cached_tensors:
        b_lines.append("var _ct = TPtr(unsafe_from_address=Int(self.cache.tensors.unsafe_ptr()))")
    b_lines.append("var _d0 = Tensor(shp(0))")
    b_lines.append("var _d1 = Tensor(shp(0))")
    b_lines.append("var _d2 = Tensor(shp(0))")
    b_lines.append("var _d3 = Tensor(shp(0))")
    b_lines.append(f"var _gv = List[Tensor](capacity={len(grad_acts)})")
    for vid in grad_acts:
        b_lines.append(f"_gv.append(Tensor.zeros({shape_expr(vid)}))")
    if grad_acts:
        b_lines.append("var _gvp = TPtr(unsafe_from_address=Int(_gv.unsafe_ptr()))")

    for k, ov in enumerate(output_vids):
        if ov in need_grad_val:
            b_lines.append(f"if {k} < len(d_outs) and d_outs[{k}].numel > 0:")
            b_lines.append(f"    add_into({grad_expr(ov)}, d_outs[{k}])")

    def resolve_bwd_int(op_id: int, key: str, tmpl: str) -> str:
        if (op_id, key) in dyn_int_map:
            return dyn_int_map[(op_id, key)]
        return tmpl

    # Helper to safely allocate disjoint mut grad targets when two inputs alias the same vid
    def bind_mut_grads(vids: list[int], needs: list[bool], tag: str) -> tuple[list[str], list[str], list[str]]:
        dummies = ["_d0", "_d1", "_d2", "_d3"]
        pre: list[str] = []
        args_out: list[str] = []
        post: list[str] = []
        used_targets: set[str] = set()
        d_i = 0
        for idx_slot, (v, nd) in enumerate(zip(vids, needs)):
            if not nd:
                args_out.append(dummies[d_i])
                d_i += 1
                continue
            ge = grad_expr(v)
            if ge in used_targets:
                tmp = f"_dup_{tag}_{idx_slot}"
                pre.append(f"var {tmp} = Tensor.zeros({shape_expr(v)})")
                args_out.append(tmp)
                post.append(f"add_into({ge}, {tmp})")
                post.append(f"_ = {tmp}^")
            else:
                used_targets.add(ge)
                args_out.append(ge)
        return pre, args_out, post

    for op_id in reversed(active_ops):
        op = ir.ops[op_id]
        k = op.kind
        ins = op.inputs
        a = op.attrs
        dy = grad_expr(op.out)

        if k == "linear_pt":
            nd_x = ir.vals[ins[0]].requires_grad
            nd_w = ir.vals[ins[1]].requires_grad
            nd_b = a["has_bias"] and ir.vals[ins[2]].requires_grad
            vids = [ins[0], ins[1], ins[2] if a["has_bias"] else ins[1]]
            pre, gargs, post = bind_mut_grads(vids, [nd_x, nd_w, nd_b], f"lin_{op_id}")
            b_lines.extend(pre)
            xe = val_expr(ins[0]) if nd_w else dy  # only read x if nd_w
            we = val_expr(ins[1])
            b_lines.append(
                f"linear_bwd({xe}, {we}, {dy}, {blit(a['has_bias'])}, "
                f"{gargs[0]}, {gargs[1]}, {gargs[2]}, n_workers, {blit(nd_x)}, {blit(nd_w)}, {blit(nd_b)})"
            )
            b_lines.extend(post)
        elif k in ("mm", "bmm"):
            nd_a = ir.vals[ins[0]].requires_grad
            nd_b = ir.vals[ins[1]].requires_grad
            pre, gargs, post = bind_mut_grads([ins[0], ins[1]], [nd_a, nd_b], f"{k}_{op_id}")
            b_lines.extend(pre)
            ae = val_expr(ins[0]) if nd_b else dy
            be = val_expr(ins[1]) if nd_a else dy
            b_lines.append(f"{k}_bwd({ae}, {be}, {dy}, {gargs[0]}, {gargs[1]}, n_workers, {blit(nd_a)}, {blit(nd_b)})")
            b_lines.extend(post)
        elif k == "conv1d":
            nd_x = ir.vals[ins[0]].requires_grad
            nd_w = ir.vals[ins[1]].requires_grad
            nd_b = a["has_bias"] and ir.vals[ins[2]].requires_grad
            vids = [ins[0], ins[1], ins[2] if a["has_bias"] else ins[1]]
            pre, gargs, post = bind_mut_grads(vids, [nd_x, nd_w, nd_b], f"c1d_{op_id}")
            b_lines.extend(pre)
            xe = val_expr(ins[0]) if nd_w else dy
            b_lines.append(
                f"conv1d_bwd({xe}, {val_expr(ins[1])}, {dy}, "
                f"{a['stride']}, {a['padding']}, {a['dilation']}, {a['groups']}, {blit(a['has_bias'])}, "
                f"{gargs[0]}, {gargs[1]}, {gargs[2]}, {blit(nd_x)}, {blit(nd_w)}, {blit(nd_b)})"
            )
            b_lines.extend(post)
        elif k == "layer_norm":
            nd_x = ir.vals[ins[0]].requires_grad
            nd_w = a["has_weight"] and ir.vals[ins[1]].requires_grad
            nd_b = a["has_bias"] and ir.vals[ins[2]].requires_grad
            vids = [ins[0], ins[1] if a["has_affine"] else ins[0], ins[2] if a["has_affine"] else ins[0]]
            pre, gargs, post = bind_mut_grads(vids, [nd_x, nd_w, nd_b], f"ln_{op_id}")
            b_lines.extend(pre)
            we = val_expr(ins[1]) if a["has_affine"] else val_expr(ins[0])
            b_lines.append(
                f"layer_norm_bwd({val_expr(ins[0])}, self.cache.ln_mean[{ln_slot[op_id]}], self.cache.ln_rstd[{ln_slot[op_id]}], "
                f"{we}, {blit(a['has_affine'])}, {dy}, {gargs[0]}, {gargs[1]}, {gargs[2]}, "
                f"{blit(nd_x)}, {blit(nd_w)}, {blit(nd_b)})"
            )
            b_lines.extend(post)
        elif k == "rms_norm":
            nd_x = ir.vals[ins[0]].requires_grad
            nd_w = a["has_weight"] and ir.vals[ins[1]].requires_grad
            vids = [ins[0], ins[1] if a["has_weight"] else ins[0]]
            pre, gargs, post = bind_mut_grads(vids, [nd_x, nd_w], f"rms_{op_id}")
            b_lines.extend(pre)
            we = val_expr(ins[1]) if a["has_weight"] else val_expr(ins[0])
            b_lines.append(
                f"rms_norm_bwd({val_expr(ins[0])}, self.cache.rms_r[{rms_slot[op_id]}], {we}, {blit(a['has_weight'])}, "
                f"{dy}, {gargs[0]}, {gargs[1]}, {blit(nd_x)}, {blit(nd_w)})"
            )
            b_lines.extend(post)
        elif k == "softmax":
            b_lines.append(f"var _sb_{op_id} = softmax_bwd({val_expr(op.out)}, {dy}, {a['dim']})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _sb_{op_id})")
            b_lines.append(f"_ = _sb_{op_id}^")
        elif k == "log_softmax":
            b_lines.append(f"var _lsb_{op_id} = log_softmax_bwd({val_expr(op.out)}, {dy}, {a['dim']})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _lsb_{op_id})")
            b_lines.append(f"_ = _lsb_{op_id}^")
        elif k == "sdpa":
            nd_q = ir.vals[ins[0]].requires_grad
            nd_k = ir.vals[ins[1]].requires_grad
            nd_v = ir.vals[ins[2]].requires_grad
            nd_m = a["has_mask"] and ir.vals[ins[3]].requires_grad
            vids = [ins[0], ins[1], ins[2], ins[3] if a["has_mask"] else ins[0]]
            pre, gargs, post = bind_mut_grads(vids, [nd_q, nd_k, nd_v, nd_m], f"sdpa_{op_id}")
            b_lines.extend(pre)
            msh = shape_expr(ins[3]) if nd_m else "List[Int]()"
            b_lines.append(
                f"sdpa_bwd({val_expr(ins[0])}, {val_expr(ins[1])}, {val_expr(ins[2])}, self.cache.sdpa_p[{sdpa_slot[op_id]}], "
                f"{dy}, {flit(a['scale'])}, {blit(a['has_mask'])}, {msh}, "
                f"{gargs[0]}, {gargs[1]}, {gargs[2]}, {gargs[3]}, "
                f"{blit(nd_q)}, {blit(nd_k)}, {blit(nd_v)}, {blit(nd_m)}, n_workers)"
            )
            b_lines.extend(post)
        elif k == "act":
            b_lines.append(f"act_bwd_into[{a['bact']}]({grad_expr(ins[0])}, {val_expr(ins[0])}, {dy}, {flit(a['param'])})")
        elif k == "clamp":
            b_lines.append(f"clamp_bwd_into({grad_expr(ins[0])}, {val_expr(ins[0])}, {dy}, {a['lo']}, {a['hi']})")
        elif k == "binary":
            bop = a["op"]
            nd_a = ir.vals[ins[0]].requires_grad
            nd_b = ir.vals[ins[1]].requires_grad
            pre, gargs, post = bind_mut_grads([ins[0], ins[1]], [nd_a, nd_b], f"bin_{op_id}")
            b_lines.extend(pre)
            if bop == "add":
                b_lines.append(f"add_bwd({dy}, {gargs[0]}, {gargs[1]}, {blit(nd_a)}, {blit(nd_b)})")
            elif bop == "sub":
                b_lines.append(f"sub_bwd({dy}, {gargs[0]}, {gargs[1]}, {blit(nd_a)}, {blit(nd_b)})")
            elif bop == "mul":
                ae = val_expr(ins[0]) if nd_b else dy
                be = val_expr(ins[1]) if nd_a else dy
                b_lines.append(f"mul_bwd({ae}, {be}, {dy}, {gargs[0]}, {gargs[1]}, {blit(nd_a)}, {blit(nd_b)})")
            else:
                fn = {"div": "div_bwd", "pow_t": "pow_bwd", "maximum": "maximum_bwd", "minimum": "minimum_bwd"}[bop]
                b_lines.append(f"{fn}({val_expr(ins[0])}, {val_expr(ins[1])}, {dy}, {gargs[0]}, {gargs[1]}, {blit(nd_a)}, {blit(nd_b)})")
            b_lines.extend(post)
        elif k == "scalar_op":
            xe = val_expr(ins[0]) if a["bsc"] in ("BSC_RDIV", "BSC_POW") else dy
            b_lines.append(f"scalar_op_bwd_into[{a['bsc']}]({grad_expr(ins[0])}, {xe}, {dy}, {flit(a['s'])})")
        elif k == "unary_math":
            xe = val_expr(ins[0]) if a["bum"] != "BUM_NEG" else dy
            b_lines.append(f"unary_math_bwd_into[{a['bum']}]({grad_expr(ins[0])}, {xe}, {dy})")
        elif k == "where":
            nd_x = ir.vals[ins[1]].requires_grad
            nd_y = ir.vals[ins[2]].requires_grad
            pre, gargs, post = bind_mut_grads([ins[1], ins[2]], [nd_x, nd_y], f"wh_{op_id}")
            b_lines.extend(pre)
            b_lines.append(f"where_bwd({val_expr(ins[0])}, {dy}, {gargs[0]}, {gargs[1]}, {blit(nd_x)}, {blit(nd_y)})")
            b_lines.extend(post)
        elif k == "masked_fill_scalar":
            if ir.vals[ins[0]].requires_grad:
                b_lines.append(f"masked_fill_bwd({val_expr(ins[1])}, {dy}, {grad_expr(ins[0])})")
        elif k == "masked_fill_tensor":
            if ir.vals[ins[0]].requires_grad:
                b_lines.append(f"masked_fill_bwd({val_expr(ins[1])}, {dy}, {grad_expr(ins[0])})")
            if ir.vals[ins[2]].requires_grad:
                b_lines.append(f"masked_fill_val_bwd({val_expr(ins[1])}, {dy}, {grad_expr(ins[2])})")
        elif k == "reduce_sum":
            d_lit = "shp(" + ", ".join(str(d) for d in a["dims"]) + ")"
            b_lines.append(f"var _rb_{op_id} = sum_bwd({dy}, {shape_expr(ins[0])}, {d_lit}, {blit(a['keepdim'])})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _rb_{op_id})")
            b_lines.append(f"_ = _rb_{op_id}^")
        elif k == "reduce_mean":
            d_lit = "shp(" + ", ".join(str(d) for d in a["dims"]) + ")"
            b_lines.append(f"var _rb_{op_id} = mean_bwd({dy}, {shape_expr(ins[0])}, {d_lit}, {blit(a['keepdim'])})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _rb_{op_id})")
            b_lines.append(f"_ = _rb_{op_id}^")
        elif k == "var_dims":
            d_lit = "shp(" + ", ".join(str(d) for d in a["dims"]) + ")"
            b_lines.append(
                f"var _vb_{op_id} = var_dims_bwd({val_expr(ins[0])}, {dy}, {d_lit}, {flit(a['correction'])}, {blit(a['keepdim'])})"
            )
            b_lines.append(f"add_into({grad_expr(ins[0])}, _vb_{op_id})")
            b_lines.append(f"_ = _vb_{op_id}^")
        elif k in ("amax_dims", "amin_dims"):
            fn = "amax_bwd" if k == "amax_dims" else "amin_bwd"
            d_lit = "shp(" + ", ".join(str(d) for d in a["dims"]) + ")"
            b_lines.append(
                f"var _exb_{op_id} = {fn}({val_expr(ins[0])}, {val_expr(op.out)}, {dy}, {d_lit}, {blit(a['keepdim'])}, {blit(a.get('first_only', False))})"
            )
            b_lines.append(f"add_into({grad_expr(ins[0])}, _exb_{op_id})")
            b_lines.append(f"_ = _exb_{op_id}^")
        elif k == "reshape":
            b_lines.append(f"add_into({grad_expr(ins[0])}, {dy})")
        elif k == "permute":
            p_lit = "shp(" + ", ".join(str(d) for d in a["perm"]) + ")"
            b_lines.append(f"var _pb_{op_id} = permute_bwd({dy}, {p_lit})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _pb_{op_id})")
            b_lines.append(f"_ = _pb_{op_id}^")
        elif k == "transpose":
            b_lines.append(f"var _tb_{op_id} = transpose_bwd({dy}, {a['d0']}, {a['d1']})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _tb_{op_id})")
            b_lines.append(f"_ = _tb_{op_id}^")
        elif k == "slice_dim":
            st = resolve_bwd_int(op_id, "start", a["start"])
            en = resolve_bwd_int(op_id, "end", a["end"])
            b_lines.append(f"slice_bwd_into({grad_expr(ins[0])}, {dy}, {a['dim']}, {st}, {en}, {a['step']})")
        elif k == "select":
            idx = resolve_bwd_int(op_id, "index", a["index"])
            b_lines.append(f"select_bwd_into({grad_expr(ins[0])}, {dy}, {a['dim']}, {idx})")
        elif k == "cat":
            d = a["dim"]
            b_lines.append(f"var _boff_{op_id} = 0")
            for idx_t, iv in enumerate(ins):
                sh_e = shape_expr(iv)
                d_idx = str(d) if d >= 0 else f"len({sh_e}) + ({d})"
                b_lines.append(f"var _bsz_{op_id}_{idx_t} = {sh_e}[{d_idx}]")
                if ir.vals[iv].requires_grad:
                    b_lines.append(f"var _cb_{op_id}_{idx_t} = slice_dim({dy}, {d}, _boff_{op_id}, _boff_{op_id} + _bsz_{op_id}_{idx_t}, 1)")
                    b_lines.append(f"add_into({grad_expr(iv)}, _cb_{op_id}_{idx_t})")
                    b_lines.append(f"_ = _cb_{op_id}_{idx_t}^")
                b_lines.append(f"_boff_{op_id} += _bsz_{op_id}_{idx_t}")
        elif k == "stack":
            d = a["dim"]
            for idx_t, iv in enumerate(ins):
                if ir.vals[iv].requires_grad:
                    b_lines.append(f"var _stb_{op_id}_{idx_t} = select({dy}, {d}, {idx_t})")
                    b_lines.append(f"add_into({grad_expr(iv)}, _stb_{op_id}_{idx_t})")
                    b_lines.append(f"_ = _stb_{op_id}_{idx_t}^")
        elif k == "expand":
            b_lines.append(f"accum_grad({grad_expr(ins[0])}, {dy})")
        elif k == "repeat":
            reps_e = [resolve_bwd_int(op_id, f"rep_{ri}", re_expr) for ri, re_expr in enumerate(a["repeats"])]
            r_lit = "shp(" + ", ".join(reps_e) + ")"
            b_lines.append(f"var _repb_{op_id} = repeat_bwd({dy}, {shape_expr(ins[0])}, {r_lit})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _repb_{op_id})")
            b_lines.append(f"_ = _repb_{op_id}^")
        elif k == "pad":
            p_lit = "shp(" + ", ".join(str(p) for p in a["pads"]) + ")"
            b_lines.append(f"var _padb_{op_id} = pad_bwd({dy}, {shape_expr(ins[0])}, {p_lit})")
            b_lines.append(f"add_into({grad_expr(ins[0])}, _padb_{op_id})")
            b_lines.append(f"_ = _padb_{op_id}^")
        elif k == "embedding":
            if ir.vals[ins[0]].requires_grad:
                b_lines.append(f"embedding_bwd_into({grad_expr(ins[0])}, {val_expr(ins[1])}, {dy})")

    b_lines.append("_ = _gv^")
    b_lines.append("_ = _d0^")
    b_lines.append("_ = _d1^")
    b_lines.append("_ = _d2^")
    b_lines.append("_ = _d3^")
    for ln in b_lines:
        m.append("        " + ln)

    return "\n".join(m) + "\n"


def _render_c_api_train_mojo(ir: _TrainIRBuilder, output_vids: list[int]) -> str:
    n_in = len(ir.inputs)
    n_out = len(output_vids)
    n_p = len(ir.params)
    n_c = len(ir.consts)
    n_w = n_p + n_c

    def _build_inputs_snippet(indent: str = "    ") -> tuple[list[str], list[str]]:
        build_l: list[str] = []
        drop_l: list[str] = []
        if n_in > 0:
            build_l.append(f"{indent}if in_ptrs_addr == 0 or in_ranks_addr == 0:")
            build_l.append(f"{indent}    return -1")
            build_l.append(f"{indent}var in_ptrs = I64Ptr(unsafe_from_address=in_ptrs_addr)")
            build_l.append(f"{indent}var in_ranks = I64Ptr(unsafe_from_address=in_ranks_addr)")
            build_l.append(f"{indent}var shape_off = 0")
            for i in range(n_in):
                build_l.append(f"{indent}var rk_{i} = Int(in_ranks[unsafe_offset={i}])")
                build_l.append(f"{indent}if rk_{i} < 0:")
                build_l.append(f"{indent}    return -1")
                build_l.append(f"{indent}var sh_{i} = List[Int]()")
                build_l.append(f"{indent}if rk_{i} > 0:")
                build_l.append(f"{indent}    if in_shapes_addr == 0:")
                build_l.append(f"{indent}        return -1")
                build_l.append(f"{indent}    var in_shapes = I64Ptr(unsafe_from_address=in_shapes_addr)")
                build_l.append(f"{indent}    for d in range(rk_{i}):")
                build_l.append(f"{indent}        sh_{i}.append(Int(in_shapes[unsafe_offset=shape_off + d]))")
                build_l.append(f"{indent}    shape_off += rk_{i}")
                build_l.append(f"{indent}var addr_{i} = Int(in_ptrs[unsafe_offset={i}])")
                build_l.append(f"{indent}var x{i} = Tensor.view_external(addr_{i}, sh_{i})")
                build_l.append(f"{indent}if x{i}.numel > 0 and addr_{i} == 0:")
                build_l.append(f"{indent}    _ = x{i}^")
                build_l.append(f"{indent}    return -1")
                drop_l.append(f"{indent}_ = x{i}^")
        return build_l, drop_l

    in_build, in_drop = _build_inputs_snippet("    ")
    fwd_args = ", ".join(f"x{i}" for i in range(n_in))
    fwd_args_nw = f"{fwd_args}, n_workers" if fwd_args else "n_workers"

    # Backward custom d_outs construction
    bwd_custom_lines = [
        "    var d_outs = List[Tensor](capacity=MT_N_OUTPUTS)",
        "    for k in range(MT_N_OUTPUTS):",
        "        var da = Int(dptrs[unsafe_offset=k])",
        "        if da != 0:",
        "            d_outs.append(Tensor.view_external(da, mptr[].cache.out_sh[k]))",
        "        else:",
        "            d_outs.append(Tensor(shp(0)))",
    ]

    # TTT mini-batch input metadata & zero-copy slicing along dim 0
    ttt_meta = []
    ttt_slice = []
    ttt_drop = []
    if n_in > 0:
        ttt_meta.append("    if in_ptrs_addr == 0 or in_ranks_addr == 0:")
        ttt_meta.append("        return -1")
        ttt_meta.append("    var in_ptrs = I64Ptr(unsafe_from_address=in_ptrs_addr)")
        ttt_meta.append("    var in_ranks = I64Ptr(unsafe_from_address=in_ranks_addr)")
        ttt_meta.append("    var shape_off = 0")
        for i in range(n_in):
            ttt_meta.append(f"    var rk_{i} = Int(in_ranks[unsafe_offset={i}])")
            ttt_meta.append(f"    if rk_{i} < 0:")
            ttt_meta.append("        return -1")
            ttt_meta.append(f"    var sh_{i} = List[Int]()")
            ttt_meta.append(f"    var row_stride_{i} = 1")
            ttt_meta.append(f"    if rk_{i} > 0:")
            ttt_meta.append("        if in_shapes_addr == 0:")
            ttt_meta.append("            return -1")
            ttt_meta.append("        var in_shapes = I64Ptr(unsafe_from_address=in_shapes_addr)")
            ttt_meta.append(f"        for d in range(rk_{i}):")
            ttt_meta.append(f"            var dv = Int(in_shapes[unsafe_offset=shape_off + d])")
            ttt_meta.append(f"            sh_{i}.append(dv)")
            ttt_meta.append("            if d > 0:")
            ttt_meta.append(f"                row_stride_{i} *= dv")
            ttt_meta.append(f"        shape_off += rk_{i}")
            ttt_meta.append(f"    var addr_{i} = Int(in_ptrs[unsafe_offset={i}])")
            ttt_meta.append(f"    var slice_dim0_{i} = rk_{i} > 0 and sh_{i}[0] == n_rows")

            ttt_slice.append(f"            var bsh_{i} = sh_{i}.copy()")
            ttt_slice.append(f"            var baddr_{i} = addr_{i}")
            ttt_slice.append(f"            if slice_dim0_{i}:")
            ttt_slice.append(f"                bsh_{i}[0] = bs")
            ttt_slice.append(f"                baddr_{i} = addr_{i} + b0 * row_stride_{i} * 4")
            ttt_slice.append(f"            var xb{i} = Tensor.view_external(baddr_{i}, bsh_{i})")
            ttt_drop.append(f"            _ = xb{i}^")
    ttt_fwd_args = ", ".join(f"xb{i}" for i in range(n_in))
    ttt_fwd_args_nw = f"{ttt_fwd_args}, n_workers" if ttt_fwd_args else "n_workers"

    # Multi-epoch training gather buffers (zero-copy when seed < 0; single-alloc gather when seed >= 0)
    ep_alloc = []
    ep_batch = []
    ep_gbuf_drop = []
    for i in range(n_in):
        ep_alloc.append(
            f"    var gbuf_x{i} = Tensor(shp(bs_cfg * row_stride_{i})) if (do_shuffle and slice_dim0_{i} and row_stride_{i} > 0) else Tensor(shp(0))"
        )
        ep_batch.append(f"            var bsh_{i} = sh_{i}.copy()")
        ep_batch.append(f"            var baddr_{i} = addr_{i}")
        ep_batch.append(f"            if slice_dim0_{i}:")
        ep_batch.append(f"                bsh_{i}[0] = bs")
        ep_batch.append(f"                if do_shuffle:")
        ep_batch.append(f"                    if row_stride_{i} > 0:")
        ep_batch.append(f"                        for r_i in range(bs):")
        ep_batch.append(f"                            var src_row = perm[b0 + r_i]")
        ep_batch.append(f"                            unsafe_memcpy(")
        ep_batch.append(f"                                dest=gbuf_x{i}.data.unsafe_offset(r_i * row_stride_{i}),")
        ep_batch.append(f"                                src=FPtr(unsafe_from_address=addr_{i} + src_row * row_stride_{i} * 4),")
        ep_batch.append(f"                                count=row_stride_{i},")
        ep_batch.append(f"                            )")
        ep_batch.append(f"                    baddr_{i} = Int(gbuf_x{i}.data)")
        ep_batch.append(f"                else:")
        ep_batch.append(f"                    baddr_{i} = addr_{i} + b0 * row_stride_{i} * 4")
        ep_batch.append(f"            var xb{i} = Tensor.view_external(baddr_{i}, bsh_{i})")
        ep_gbuf_drop.append(f"    _ = gbuf_x{i}^")

    create_from_ptrs_body = (
        '''        var ptrs = I64Ptr(unsafe_from_address=weight_ptrs_addr)
        var numels = I64Ptr(unsafe_from_address=weight_numels_addr)
        var model = TrainableModel(ptrs=ptrs, numels=numels)'''
        if n_w > 0
        else '''        var model = TrainableModel("")'''
    )

    set_weights_body = (
        '''    if weight_ptrs_addr == 0 or weight_numels_addr == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    var ptrs = I64Ptr(unsafe_from_address=weight_ptrs_addr)
    var numels = I64Ptr(unsafe_from_address=weight_numels_addr)
    for i in range(MT_N_PARAMS):
        if Int(numels[unsafe_offset=i]) != mptr[].params[i].numel:
            return -3
        if mptr[].params[i].numel > 0 and Int(ptrs[unsafe_offset=i]) == 0:
            return -1
    for i in range(MT_N_PARAMS):
        if mptr[].params[i].numel > 0:
            unsafe_memcpy(
                dest=mptr[].params[i].data,
                src=FPtr(unsafe_from_address=Int(ptrs[unsafe_offset=i])),
                count=mptr[].params[i].numel,
            )
    return 0'''
        if n_p > 0
        else "    return 0"
    )

    get_weights_body = (
        '''    if weight_ptrs_addr == 0 or weight_numels_addr == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    var ptrs = I64Ptr(unsafe_from_address=weight_ptrs_addr)
    var numels = I64Ptr(unsafe_from_address=weight_numels_addr)
    for i in range(MT_N_PARAMS):
        if Int(numels[unsafe_offset=i]) != mptr[].params[i].numel:
            return -3
        if mptr[].params[i].numel > 0 and Int(ptrs[unsafe_offset=i]) == 0:
            return -1
    for i in range(MT_N_PARAMS):
        if mptr[].params[i].numel > 0:
            unsafe_memcpy(
                dest=FPtr(unsafe_from_address=Int(ptrs[unsafe_offset=i])),
                src=mptr[].params[i].data,
                count=mptr[].params[i].numel,
            )
    return 0'''
        if n_p > 0
        else "    return 0"
    )

    get_grads_body = (
        '''    if grad_ptrs_addr == 0 or grad_numels_addr == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    var ptrs = I64Ptr(unsafe_from_address=grad_ptrs_addr)
    var numels = I64Ptr(unsafe_from_address=grad_numels_addr)
    for i in range(MT_N_PARAMS):
        if Int(numels[unsafe_offset=i]) != mptr[].grads[i].numel:
            return -3
        if mptr[].grads[i].numel > 0 and Int(ptrs[unsafe_offset=i]) == 0:
            return -1
    for i in range(MT_N_PARAMS):
        if mptr[].grads[i].numel > 0:
            unsafe_memcpy(
                dest=FPtr(unsafe_from_address=Int(ptrs[unsafe_offset=i])),
                src=mptr[].grads[i].data,
                count=mptr[].grads[i].numel,
            )
    return 0'''
        if n_p > 0
        else "    return 0"
    )

    w_ptr_null_guard = (
        "    if weight_ptrs_addr == 0 or weight_numels_addr == 0:\n        return -1\n"
        if n_w > 0
        else ""
    )

    return f'''# Generated by mojo-torch: trainable zero-copy C-ABI shared-library bindings.
#
# Compile with:
#   mojo build -O3 --num-threads=1 --emit shared-lib -I . c_api_train.mojo -o lib<name>.so
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from tensor import Tensor, FPtr, shp
from train.losses import (
    compute_loss_and_grad_into,
    compute_loss_and_grad_weighted_into,
    LOSS_CROSS_ENTROPY,
    LOSS_TRADING_V3,
)
from train.optim import OPT_ADAMW, cosine_lr, shuffle_indices
from model import TrainableModel

comptime U8Ptr = Pointer[UInt8, MutUntrackedOrigin]
comptime I64Ptr = Pointer[Int64, MutUntrackedOrigin]
comptime ModelPtr = Pointer[TrainableModel, MutUntrackedOrigin]
comptime MT_MAX_RANK = {_MT_MAX_RANK}
comptime MT_N_INPUTS = {n_in}
comptime MT_N_OUTPUTS = {n_out}
comptime MT_N_PARAMS = {n_p}
comptime MT_N_WEIGHTS = {n_w}


@export("mt_abi_version")
def mt_abi_version() abi("C") -> Int32:
    return {_MT_ABI_VERSION}


@export("mt_has_training")
def mt_has_training() abi("C") -> Int32:
    return 1


@export("mt_create")
def mt_create(
    weights_path_addr: Int, weights_path_len: Int, handle_out_addr: Int
) abi("C") -> Int32:
    if (
        handle_out_addr == 0
        or weights_path_len < 0
        or (weights_path_len > 0 and weights_path_addr == 0)
    ):
        return -1
    try:
        var path = String("")
        if weights_path_len > 0:
            var bs = List[UInt8](length=weights_path_len, fill=0)
            unsafe_memcpy(
                dest=bs.unsafe_ptr(),
                src=U8Ptr(unsafe_from_address=weights_path_addr),
                count=weights_path_len,
            )
            path = String(unsafe_from_utf8=Span(bs))
            _ = bs^
        var model = TrainableModel(path)
        var ptr = unsafe_alloc[TrainableModel](1)
        ptr.unsafe_write(model^)
        var hout = I64Ptr(unsafe_from_address=handle_out_addr)
        hout[unsafe_offset=0] = Int64(Int(ptr))
        return 0
    except:
        return -2


@export("mt_create_from_ptrs")
def mt_create_from_ptrs(
    weight_ptrs_addr: Int,
    weight_numels_addr: Int,
    n_weights: Int,
    handle_out_addr: Int,
) abi("C") -> Int32:
    if handle_out_addr == 0 or n_weights != MT_N_WEIGHTS:
        return -1
{w_ptr_null_guard}    try:
{create_from_ptrs_body}
        var ptr = unsafe_alloc[TrainableModel](1)
        ptr.unsafe_write(model^)
        var hout = I64Ptr(unsafe_from_address=handle_out_addr)
        hout[unsafe_offset=0] = Int64(Int(ptr))
        return 0
    except:
        return -2


@export("mt_destroy")
def mt_destroy(handle: Int) abi("C") -> Int32:
    if handle == 0:
        return 0
    var ptr = ModelPtr(unsafe_from_address=handle)
    _ = ptr.unsafe_take_pointee()
    ptr.unsafe_free()
    return 0


@export("mt_clone")
def mt_clone(handle: Int, handle_out_addr: Int) abi("C") -> Int32:
    if handle == 0 or handle_out_addr == 0:
        return -1
    var src = ModelPtr(unsafe_from_address=handle)
    var cloned = TrainableModel(clone_from=src[])
    var ptr = unsafe_alloc[TrainableModel](1)
    ptr.unsafe_write(cloned^)
    var hout = I64Ptr(unsafe_from_address=handle_out_addr)
    hout[unsafe_offset=0] = Int64(Int(ptr))
    return 0


@export("mt_set_weights")
def mt_set_weights(
    handle: Int,
    weight_ptrs_addr: Int,
    weight_numels_addr: Int,
    n_weights: Int,
) abi("C") -> Int32:
    if handle == 0 or n_weights != MT_N_PARAMS:
        return -1
{set_weights_body}


@export("mt_get_weights")
def mt_get_weights(
    handle: Int,
    weight_ptrs_addr: Int,
    weight_numels_addr: Int,
    n_weights: Int,
) abi("C") -> Int32:
    if handle == 0 or n_weights != MT_N_PARAMS:
        return -1
{get_weights_body}


@export("mt_get_grads")
def mt_get_grads(
    handle: Int,
    grad_ptrs_addr: Int,
    grad_numels_addr: Int,
    n_params: Int,
) abi("C") -> Int32:
    if handle == 0 or n_params != MT_N_PARAMS:
        return -1
{get_grads_body}


@export("mt_zero_grad")
def mt_zero_grad(handle: Int) abi("C") -> Int32:
    if handle == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    mptr[].zero_grad()
    return 0


@export("mt_reset_optim")
def mt_reset_optim(handle: Int) abi("C") -> Int32:
    if handle == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    mptr[].reset_optim()
    return 0


@export("mt_snapshot_base")
def mt_snapshot_base(handle: Int) abi("C") -> Int32:
    if handle == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    mptr[].snapshot_base()
    return 0


@export("mt_reset_base")
def mt_reset_base(handle: Int) abi("C") -> Int32:
    if handle == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    mptr[].reset_base()
    return 0


def _copy_outs(
    outs: List[Tensor],
    out_ptrs_addr: Int,
    out_capacities_addr: Int,
    out_ranks_addr: Int,
    out_shapes_addr: Int,
) -> Int32:
    if len(outs) != MT_N_OUTPUTS:
        return -2
    if out_ranks_addr != 0:
        var oranks = I64Ptr(unsafe_from_address=out_ranks_addr)
        for k in range(MT_N_OUTPUTS):
            oranks[unsafe_offset=k] = Int64(outs[k].rank())
    if out_shapes_addr != 0:
        var oshapes = I64Ptr(unsafe_from_address=out_shapes_addr)
        for k in range(MT_N_OUTPUTS):
            var rk = min(outs[k].rank(), MT_MAX_RANK)
            for d in range(rk):
                oshapes[unsafe_offset=k * MT_MAX_RANK + d] = Int64(outs[k].shape[d])
    comptime if MT_N_OUTPUTS > 0:
        if out_ptrs_addr == 0 or out_capacities_addr == 0:
            return -1
        var optrs = I64Ptr(unsafe_from_address=out_ptrs_addr)
        var ocaps = I64Ptr(unsafe_from_address=out_capacities_addr)
        for k in range(MT_N_OUTPUTS):
            if Int(ocaps[unsafe_offset=k]) < outs[k].numel:
                return -4
        for k in range(MT_N_OUTPUTS):
            if outs[k].numel > 0:
                var dst_addr = Int(optrs[unsafe_offset=k])
                if dst_addr == 0:
                    return -1
                unsafe_memcpy(
                    dest=FPtr(unsafe_from_address=dst_addr),
                    src=outs[k].data,
                    count=outs[k].numel,
                )
    return 0


@export("mt_forward")
def mt_forward(
    handle: Int,
    in_ptrs_addr: Int,
    in_ranks_addr: Int,
    in_shapes_addr: Int,
    n_inputs: Int,
    out_ptrs_addr: Int,
    out_capacities_addr: Int,
    out_ranks_addr: Int,
    out_shapes_addr: Int,
    n_outputs: Int,
) abi("C") -> Int32:
    if handle == 0 or n_inputs != MT_N_INPUTS or n_outputs != MT_N_OUTPUTS:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
{chr(10).join(in_build)}
    var outs = mptr[].forward_infer({fwd_args})
{chr(10).join(in_drop)}
    var rc = _copy_outs(outs, out_ptrs_addr, out_capacities_addr, out_ranks_addr, out_shapes_addr)
    _ = outs^
    return rc


@export("mt_forward_train")
def mt_forward_train(
    handle: Int,
    in_ptrs_addr: Int,
    in_ranks_addr: Int,
    in_shapes_addr: Int,
    n_inputs: Int,
    out_ptrs_addr: Int,
    out_capacities_addr: Int,
    out_ranks_addr: Int,
    out_shapes_addr: Int,
    n_outputs: Int,
) abi("C") -> Int32:
    if handle == 0 or n_inputs != MT_N_INPUTS or n_outputs != MT_N_OUTPUTS:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
{chr(10).join(in_build)}
    var outs = mptr[].forward_train({fwd_args})
{chr(10).join(in_drop)}
    var rc = _copy_outs(outs, out_ptrs_addr, out_capacities_addr, out_ranks_addr, out_shapes_addr)
    _ = outs^
    return rc


@export("mt_backward_custom")
def mt_backward_custom(
    handle: Int, d_out_ptrs_addr: Int, n_workers: Int
) abi("C") -> Int32:
    if handle == 0 or d_out_ptrs_addr == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    var dptrs = I64Ptr(unsafe_from_address=d_out_ptrs_addr)
{chr(10).join(bwd_custom_lines)}
    mptr[].backward(d_outs, n_workers)
    _ = d_outs^
    return 0


@export("mt_optim_step")
def mt_optim_step(
    handle: Int,
    opt_id: Int,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    wd: Float32,
    clip_norm: Float32,
    ttt_prox: Float32,
) abi("C") -> Int32:
    if handle == 0:
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
    _ = mptr[].optim_step(opt_id, lr, beta1, beta2, eps, wd, clip_norm, ttt_prox)
    return 0


def _target_shape_for_loss(pred_shape: List[Int], loss_id: Int) -> List[Int]:
    if loss_id == LOSS_CROSS_ENTROPY and len(pred_shape) >= 1:
        var s = List[Int]()
        for i in range(len(pred_shape) - 1):
            s.append(pred_shape[i])
        return s^
    if loss_id == LOSS_TRADING_V3 and len(pred_shape) >= 2:
        var s = pred_shape.copy()
        s[len(s) - 1] = 6
        return s^
    return pred_shape.copy()


def _mask_shape_for_loss(pred_shape: List[Int], loss_id: Int) -> List[Int]:
    if (loss_id == LOSS_CROSS_ENTROPY or loss_id == LOSS_TRADING_V3) and len(pred_shape) >= 1:
        var s = List[Int]()
        for i in range(len(pred_shape) - 1):
            s.append(pred_shape[i])
        return s^
    return pred_shape.copy()


@export("mt_train_step")
def mt_train_step(
    handle: Int,
    in_ptrs_addr: Int,
    in_ranks_addr: Int,
    in_shapes_addr: Int,
    target_ptr_addr: Int,
    mask_ptr_addr: Int,
    has_mask: Int,
    loss_id: Int,
    loss_beta: Float32,
    opt_id: Int,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    wd: Float32,
    clip_norm: Float32,
    ttt_prox: Float32,
    out_loss_ptr_addr: Int,
    n_workers: Int,
) abi("C") -> Int32:
    if handle == 0 or target_ptr_addr == 0 or (has_mask != 0 and mask_ptr_addr == 0):
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
{chr(10).join(in_build)}
    mptr[].zero_grad()
    var outs = mptr[].forward_train({fwd_args_nw})
{chr(10).join(in_drop)}
    var tshape = _target_shape_for_loss(outs[0].shape, loss_id)
    var mshape = _mask_shape_for_loss(outs[0].shape, loss_id)
    var tgt = Tensor.view_external(target_ptr_addr, tshape)
    var msk = (
        Tensor.view_external(mask_ptr_addr, mshape)
        if has_mask != 0
        else Tensor(shp(0))
    )
    var d_out0 = Tensor(outs[0].shape)
    var data_loss = compute_loss_and_grad_into(outs[0], tgt, msk, has_mask != 0, loss_id, loss_beta, d_out0)
    var d_outs = List[Tensor]()
    d_outs.append(d_out0^)
    for _ in range(1, MT_N_OUTPUTS):
        d_outs.append(Tensor(shp(0)))
    _ = outs^
    _ = tgt^
    _ = msk^
    mptr[].backward(d_outs, n_workers)
    _ = d_outs^
    var prox_loss: Float32 = 0.0
    if opt_id >= 0:
        prox_loss = mptr[].optim_step(opt_id, lr, beta1, beta2, eps, wd, clip_norm, ttt_prox)
    if out_loss_ptr_addr != 0:
        FPtr(unsafe_from_address=out_loss_ptr_addr)[unsafe_offset=0] = data_loss + prox_loss
    return 0


@export("mt_ttt_adapt")
def mt_ttt_adapt(
    handle: Int,
    in_ptrs_addr: Int,
    in_ranks_addr: Int,
    in_shapes_addr: Int,
    target_ptr_addr: Int,
    mask_ptr_addr: Int,
    has_mask: Int,
    n_rows: Int,
    batch_size: Int,
    n_epochs: Int,
    loss_id: Int,
    loss_beta: Float32,
    lr: Float32,
    wd: Float32,
    clip_norm: Float32,
    ttt_prox: Float32,
    out_loss_ptr_addr: Int,
    n_workers: Int,
) abi("C") -> Int32:
    if (
        handle == 0
        or target_ptr_addr == 0
        or (has_mask != 0 and mask_ptr_addr == 0)
        or n_rows <= 0
        or n_epochs <= 0
    ):
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
{chr(10).join(ttt_meta)}
    var bs_cfg = batch_size if (batch_size > 0 and batch_size < n_rows) else n_rows
    var last_epoch_loss: Float64 = 0.0
    for _ in range(n_epochs):
        var ep_loss: Float64 = 0.0
        var n_batches = 0
        var b0 = 0
        while b0 < n_rows:
            var bs = min(bs_cfg, n_rows - b0)
{chr(10).join(ttt_slice)}
            mptr[].zero_grad()
            var outs = mptr[].forward_train({ttt_fwd_args_nw})
{chr(10).join(ttt_drop)}
            var tshape = _target_shape_for_loss(outs[0].shape, loss_id)
            var mshape = _mask_shape_for_loss(outs[0].shape, loss_id)
            var t_elems_per_row = 1
            for d in range(1, len(tshape)):
                t_elems_per_row *= tshape[d]
            var m_elems_per_row = 1
            for d in range(1, len(mshape)):
                m_elems_per_row *= mshape[d]
            var tgt_b = Tensor.view_external(
                target_ptr_addr + b0 * t_elems_per_row * 4, tshape
            )
            var msk_b = (
                Tensor.view_external(mask_ptr_addr + b0 * m_elems_per_row * 4, mshape)
                if has_mask != 0
                else Tensor(shp(0))
            )
            var d_out0 = Tensor(outs[0].shape)
            var data_loss = compute_loss_and_grad_into(
                outs[0], tgt_b, msk_b, has_mask != 0, loss_id, loss_beta, d_out0
            )
            var d_outs = List[Tensor]()
            d_outs.append(d_out0^)
            for _ in range(1, MT_N_OUTPUTS):
                d_outs.append(Tensor(shp(0)))
            _ = outs^
            _ = tgt_b^
            _ = msk_b^
            mptr[].backward(d_outs, n_workers)
            _ = d_outs^
            var prox_loss = mptr[].optim_step(
                OPT_ADAMW, lr, 0.9, 0.999, 1e-8, wd, clip_norm, ttt_prox
            )
            ep_loss += Float64(data_loss + prox_loss)
            n_batches += 1
            b0 += bs
        last_epoch_loss = ep_loss / Float64(max(n_batches, 1))
    if out_loss_ptr_addr != 0:
        FPtr(unsafe_from_address=out_loss_ptr_addr)[unsafe_offset=0] = Float32(last_epoch_loss)
    return 0


@export("mt_train_epochs")
def mt_train_epochs(
    handle: Int,
    in_ptrs_addr: Int,
    in_ranks_addr: Int,
    in_shapes_addr: Int,
    target_ptr_addr: Int,
    mask_ptr_addr: Int,
    has_mask: Int,
    row_weights_ptr_addr: Int,
    has_row_weights: Int,
    n_rows: Int,
    batch_size: Int,
    n_epochs: Int,
    loss_id: Int,
    loss_beta: Float32,
    opt_id: Int,
    lr_init: Float32,
    lr_min: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    wd: Float32,
    clip_norm: Float32,
    ttt_prox: Float32,
    seed: Int64,
    n_workers: Int,
    out_losses_per_epoch_ptr_addr: Int,
) abi("C") -> Int32:
    if (
        handle == 0
        or target_ptr_addr == 0
        or (has_mask != 0 and mask_ptr_addr == 0)
        or (has_row_weights != 0 and row_weights_ptr_addr == 0)
        or n_rows <= 0
        or n_epochs <= 0
    ):
        return -1
    var mptr = ModelPtr(unsafe_from_address=handle)
{chr(10).join(ttt_meta)}
    var bs_cfg = batch_size if (batch_size > 0 and batch_size < n_rows) else n_rows
    var steps_per_epoch = (n_rows + bs_cfg - 1) // bs_cfg
    var total_steps = n_epochs * steps_per_epoch
    var do_shuffle = seed >= 0
    var perm = List[Int]()
    var rng_state = UInt64(seed) if do_shuffle else UInt64(0)
    if do_shuffle:
        perm.reserve(n_rows)
        for i in range(n_rows):
            perm.append(i)
{chr(10).join(ep_alloc)}
    var gbuf_tgt = Tensor(shp(0))
    var gbuf_msk = Tensor(shp(0))
    var gbuf_rw = Tensor(shp(bs_cfg)) if (do_shuffle and has_row_weights != 0) else Tensor(shp(0))
    var global_step = 0

    for ep in range(n_epochs):
        if do_shuffle:
            shuffle_indices(perm, rng_state)
        var ep_loss: Float64 = 0.0
        var n_batches = 0
        var b0 = 0
        while b0 < n_rows:
            var bs = min(bs_cfg, n_rows - b0)
{chr(10).join(ep_batch)}
            mptr[].zero_grad()
            var outs = mptr[].forward_train({ttt_fwd_args_nw})
{chr(10).join(ttt_drop)}
            var tshape = _target_shape_for_loss(outs[0].shape, loss_id)
            var mshape = _mask_shape_for_loss(outs[0].shape, loss_id)
            var t_elems_per_row = 1
            for d in range(1, len(tshape)):
                t_elems_per_row *= tshape[d]
            var m_elems_per_row = 1
            for d in range(1, len(mshape)):
                m_elems_per_row *= mshape[d]

            var tgt_addr = target_ptr_addr + b0 * t_elems_per_row * 4
            var msk_addr = mask_ptr_addr + b0 * m_elems_per_row * 4
            var rw_addr = row_weights_ptr_addr + b0 * 4
            if do_shuffle:
                if t_elems_per_row > 0:
                    var need_t = bs_cfg * t_elems_per_row
                    if gbuf_tgt.numel < need_t:
                        gbuf_tgt = Tensor(shp(need_t))
                    for r_i in range(bs):
                        var src_row = perm[b0 + r_i]
                        unsafe_memcpy(
                            dest=gbuf_tgt.data.unsafe_offset(r_i * t_elems_per_row),
                            src=FPtr(unsafe_from_address=target_ptr_addr + src_row * t_elems_per_row * 4),
                            count=t_elems_per_row,
                        )
                tgt_addr = Int(gbuf_tgt.data)
                if has_mask != 0:
                    if m_elems_per_row > 0:
                        var need_m = bs_cfg * m_elems_per_row
                        if gbuf_msk.numel < need_m:
                            gbuf_msk = Tensor(shp(need_m))
                        for r_i in range(bs):
                            var src_row = perm[b0 + r_i]
                            unsafe_memcpy(
                                dest=gbuf_msk.data.unsafe_offset(r_i * m_elems_per_row),
                                src=FPtr(unsafe_from_address=mask_ptr_addr + src_row * m_elems_per_row * 4),
                                count=m_elems_per_row,
                            )
                    msk_addr = Int(gbuf_msk.data)
                if has_row_weights != 0:
                    var rwp_src = FPtr(unsafe_from_address=row_weights_ptr_addr)
                    for r_i in range(bs):
                        gbuf_rw.data[unsafe_offset=r_i] = rwp_src[unsafe_offset=perm[b0 + r_i]]
                    rw_addr = Int(gbuf_rw.data)

            var tgt_b = Tensor.view_external(tgt_addr, tshape)
            var msk_b = (
                Tensor.view_external(msk_addr, mshape)
                if has_mask != 0
                else Tensor(shp(0))
            )
            var rw_b = (
                Tensor.view_external(rw_addr, shp(bs))
                if has_row_weights != 0
                else Tensor(shp(0))
            )
            var d_out0 = Tensor(outs[0].shape)
            var data_loss = compute_loss_and_grad_weighted_into(
                outs[0],
                tgt_b,
                msk_b,
                has_mask != 0,
                rw_b,
                has_row_weights != 0,
                loss_id,
                loss_beta,
                d_out0,
            )
            var d_outs = List[Tensor]()
            d_outs.append(d_out0^)
            for _ in range(1, MT_N_OUTPUTS):
                d_outs.append(Tensor(shp(0)))
            _ = outs^
            _ = tgt_b^
            _ = msk_b^
            _ = rw_b^
            mptr[].backward(d_outs, n_workers)
            _ = d_outs^
            var step_lr = cosine_lr(global_step, total_steps, lr_init, lr_min)
            var prox_loss: Float32 = 0.0
            if opt_id >= 0:
                prox_loss = mptr[].optim_step(
                    opt_id, step_lr, beta1, beta2, eps, wd, clip_norm, ttt_prox
                )
            global_step += 1
            ep_loss += Float64(data_loss + prox_loss)
            n_batches += 1
            b0 += bs
        if out_losses_per_epoch_ptr_addr != 0:
            FPtr(unsafe_from_address=out_losses_per_epoch_ptr_addr)[unsafe_offset=ep] = Float32(
                ep_loss / Float64(max(n_batches, 1))
            )

{chr(10).join(ep_gbuf_drop)}
    _ = gbuf_tgt^
    _ = gbuf_msk^
    _ = gbuf_rw^
    _ = perm^
    return 0
'''


def export_trainable(
    model: torch.nn.Module,
    example_inputs: Sequence[torch.Tensor],
    out_dir: str | Path,
    name: str = "model",
    dynamic_shapes=None,
    strict: bool = False,
    target_cpu: str | None = None,
) -> ExportResult:
    """Export a PyTorch model to a self-contained AOT-compiled trainable Mojo project."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    example_inputs = tuple(example_inputs)
    ep = capture(model, example_inputs, dynamic_shapes, strict)
    gm = ep.graph_module
    graph = gm.graph
    graph.eliminate_dead_code()
    sig = ep.graph_signature

    ir = _TrainIRBuilder()
    state = dict(ep.state_dict)
    consts = dict(ep.constants)
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]
    for spec, node in zip(sig.input_specs, placeholders):
        if spec.kind == InputKind.USER_INPUT:
            ir.add_input(node)
        elif spec.kind == InputKind.PARAMETER:
            t = state.get(spec.target)
            if t is None:
                raise UnsupportedOp(f"missing parameter {spec.target}")
            ir.add_param(node, spec.target, t)
        elif spec.kind in (InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
            t = state.get(spec.target) if spec.target in state else consts.get(spec.target)
            if t is None:
                raise UnsupportedOp(f"missing constant/buffer {spec.target}")
            ir.const_vals[node] = t.detach()
            ir.const_names[node] = spec.target
        else:
            raise UnsupportedOp(f"unsupported input kind {spec.kind}")

    _fold_non_param_constants(ep, ir)

    for n in graph.nodes:
        if n.op in ("placeholder", "output"):
            continue
        if n in ir.const_vals:
            continue
        if n.op != "call_function":
            raise UnsupportedOp(f"unsupported node kind {n.op}")
        if n.target in SKIP_OPS:
            continue
        if n.target is operator.getitem:
            src = ir.node_env[n.args[0]]
            v = src[n.args[1]]
            if v is None:
                raise UnsupportedOp(f"output {n.args[1]} of {n.args[0].target} is not supported")
            ir.node_env[n] = v
            continue
        ir.node_env[n] = ir.lower_node(n)
        key = str(getattr(n.target, "__name__", n.target))
        ir.used_aten[key] = ir.used_aten.get(key, 0) + 1

    out_node = next(n for n in graph.nodes if n.op == "output")
    outs = out_node.args[0]
    if not isinstance(outs, (list, tuple)):
        outs = [outs]
    output_vids: list[int] = []
    output_specs: list[dict] = []
    for o in outs:
        if not isinstance(o, Node):
            raise UnsupportedOp("non-tensor model output")
        vid = ir.tensor(o)
        output_vids.append(vid)
        output_specs.append({"shape": [int(d) if isinstance(d, int) else None for d in o.meta["val"].shape]})

    input_specs = []
    for vid in ir.inputs:
        tv = ir.vals[vid]
        input_specs.append({
            "name": tv.source,
            "shape": [int(d) if isinstance(d, int) else None for d in tv.shape],
            "dtype": str(tv.dtype).replace("torch.", ""),
        })

    # Write pruned forward ops library + training runtime
    libinfo = oplib.write_project_lib(out_dir, ir.used_blocks)
    _, blocks = oplib.load_library()
    ops_syms = oplib.symbols_of(oplib.closure(ir.used_blocks, blocks), blocks)

    train_dst = out_dir / "train"
    if train_dst.exists():
        shutil.rmtree(train_dst)
    train_dst.mkdir(parents=True)
    for fname in ("__init__.mojo", "ops_bwd.mojo", "losses.mojo", "optim.mojo"):
        shutil.copy(oplib.LIB_DIR / "train" / fname, train_dst / fname)

    # Write weights.bin (params first, then buffers/consts)
    all_weight_vids = ir.params + ir.consts
    nbytes = write_tensors(
        out_dir / "weights.bin",
        [(ir.vals[vid].source, ir.vals[vid].tensor.numpy()) for vid in all_weight_vids],
    )

    (out_dir / "model.mojo").write_text(_render_trainable_model_mojo(type(model).__name__, ir, output_vids, ops_syms))
    (out_dir / "c_api_train.mojo").write_text(_render_c_api_train_mojo(ir, output_vids))

    param_specs = [
        {"field": f"p{i}", "source": ir.vals[vid].source, "shape": [int(d) for d in ir.vals[vid].shape], "trainable": True}
        for i, vid in enumerate(ir.params)
    ]
    const_specs = [
        {"field": f"c{i}", "source": ir.vals[vid].source, "shape": [int(d) for d in ir.vals[vid].shape], "trainable": False}
        for i, vid in enumerate(ir.consts)
    ]
    manifest = {
        "name": name,
        "model": type(model).__name__,
        "trainable": True,
        "emit_shared_lib": True,
        "target_cpu": target_cpu,
        "inputs": input_specs,
        "outputs": output_specs,
        "aten_ops": dict(sorted(ir.used_aten.items())),
        "op_blocks": libinfo["blocks"],
        "op_families": libinfo["families"],
        "op_source_lines": libinfo["op_source_lines"],
        "parameters": int(sum(ir.vals[vid].tensor.numel() for vid in ir.params)),
        "weights_file_bytes": nbytes,
        "params": param_specs,
        "buffers": const_specs,
        "weights": param_specs + const_specs,
        "torch_version": torch.__version__,
    }
    write_inputs(out_dir / "example_inputs.bin", [x.detach().cpu().to(torch.float32).numpy() for x in example_inputs])
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return ExportResult(out_dir, name, manifest)


# ============================================================ Python runtime
def _resolve_loss_id(loss: str | int) -> int:
    if isinstance(loss, int):
        return loss
    key = loss.strip().lower()
    if key not in LOSS_IDS:
        raise ValueError(f"unknown loss {loss!r}; choose from {sorted(LOSS_IDS)}")
    return LOSS_IDS[key]


def _resolve_opt_id(optimizer: str | int, nesterov: bool = False) -> int:
    if isinstance(optimizer, int):
        return optimizer
    key = optimizer.strip().lower()
    if key == "sgd" and nesterov:
        return OPT_IDS["sgd_nesterov"]
    if key not in OPT_IDS:
        raise ValueError(f"unknown optimizer {optimizer!r}; choose from {sorted(OPT_IDS)}")
    return OPT_IDS[key]


def splitmix64_shuffle_indices(n_rows: int, epochs: int, seed: int) -> list[list[int]]:
    """Return the exact per-epoch index permutations generated by Mojo's SplitMix64 Fisher-Yates."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    state = int(seed) & mask64
    perm = list(range(n_rows))
    out: list[list[int]] = []
    for _ in range(epochs):
        i = n_rows - 1
        while i > 0:
            state = (state + 0x9E3779B97F4A7C15) & mask64
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
            r = z ^ (z >> 31)
            j = r % (i + 1)
            perm[i], perm[j] = perm[j], perm[i]
            i -= 1
        out.append(list(perm))
    return out


class TrainableMojoModel:
    """In-process zero-copy C-ABI wrapper around a compiled trainable mojo-torch shared library."""

    def __init__(
        self,
        lib_path: str | Path,
        manifest: dict,
        weights_path: str | Path | None = None,
        weights: Sequence | dict | None = None,
        *,
        _lib: ctypes.CDLL | None = None,
        _handle: int = 0,
    ):
        self.lib_path = Path(lib_path).resolve()
        self.manifest = manifest
        self._handle: int = 0
        self._lib = _lib if _lib is not None else ctypes.CDLL(str(self.lib_path))
        if _lib is None:
            self._bind_symbols()

        abi = int(self._lib.mt_abi_version())
        if abi != _MT_ABI_VERSION:
            raise RuntimeError(f"incompatible C-ABI version {abi} (expected {_MT_ABI_VERSION})")
        if int(self._lib.mt_has_training()) != 1:
            raise RuntimeError(f"{self.lib_path} was not compiled with training support")

        self._input_specs: list[dict] = list(manifest.get("inputs", []))
        self._output_specs: list[dict] = list(manifest.get("outputs", []))
        self._param_specs: list[dict] = list(manifest.get("params", []))
        self._weight_specs: list[dict] = list(manifest.get("weights", []))
        self._n_inputs = len(self._input_specs)
        self._n_outputs = len(self._output_specs)
        self._n_params = len(self._param_specs)
        self._n_weights = len(self._weight_specs)

        self._static_out_shapes: list[tuple[int, ...] | None] = []
        self._dyn_caps: list[int] = []
        for ospec in self._output_specs:
            sh = ospec["shape"]
            if all(isinstance(d, int) for d in sh):
                tup = tuple(int(d) for d in sh)
                self._static_out_shapes.append(tup)
                self._dyn_caps.append(max(int(np.prod(tup)) if tup else 1, 1))
            else:
                self._static_out_shapes.append(None)
                self._dyn_caps.append(256)

        self._c_in_ptrs = (ctypes.c_int64 * max(self._n_inputs, 1))()
        self._c_in_ranks = (ctypes.c_int64 * max(self._n_inputs, 1))()
        self._c_out_ptrs = (ctypes.c_int64 * max(self._n_outputs, 1))()
        self._c_out_caps = (ctypes.c_int64 * max(self._n_outputs, 1))()
        self._c_out_ranks = (ctypes.c_int64 * max(self._n_outputs, 1))()
        self._c_out_shapes = (ctypes.c_int64 * max(self._n_outputs * _MT_MAX_RANK, 1))()
        self._c_loss = ctypes.c_float(0.0)

        if _handle:
            self._handle = int(_handle)
            return

        handle_out = ctypes.c_int64(0)
        if weights is not None:
            arrs = self._prepare_arrays(weights, self._weight_specs, allow_partial=False)
            w_ptrs = (ctypes.c_int64 * max(self._n_weights, 1))()
            w_numels = (ctypes.c_int64 * max(self._n_weights, 1))()
            for i, a in enumerate(arrs):
                w_ptrs[i] = int(a.ctypes.data)
                w_numels[i] = int(a.size)
            rc = int(
                self._lib.mt_create_from_ptrs(
                    ctypes.addressof(w_ptrs) if self._n_weights else 0,
                    ctypes.addressof(w_numels) if self._n_weights else 0,
                    self._n_weights,
                    ctypes.addressof(handle_out),
                )
            )
            _ = arrs
            if rc != 0:
                raise RuntimeError(f"mt_create_from_ptrs failed with code {rc}")
        else:
            if weights_path is None:
                default_w = self.lib_path.parent / "weights.bin"
                weights_path = default_w if default_w.exists() else ""
            wbytes = str(weights_path).encode("utf-8")
            wbuf = ctypes.create_string_buffer(wbytes, len(wbytes)) if wbytes else None
            waddr = ctypes.addressof(wbuf) if wbuf is not None else 0
            rc = int(self._lib.mt_create(waddr, len(wbytes), ctypes.addressof(handle_out)))
            _ = wbuf
            if rc != 0:
                raise RuntimeError(f"mt_create failed with code {rc} (weights_path={weights_path!r})")
        self._handle = int(handle_out.value)

    @classmethod
    def from_dir(
        cls,
        out_dir: str | Path,
        name: str | None = None,
        *,
        weights_path: str | Path | None = None,
        weights: Sequence | dict | None = None,
    ) -> "TrainableMojoModel":
        """Load a pre-compiled trainable shared library from an exported directory (worker-safe)."""
        from .runtime import shared_lib_filename

        d = Path(out_dir).resolve()
        manifest = json.loads((d / "manifest.json").read_text())
        lib_name = name if name is not None else manifest["name"]
        lp = d / shared_lib_filename(lib_name)
        wp = weights_path if weights_path is not None else (d / "weights.bin")
        return cls(lp, manifest, weights_path=wp, weights=weights)

    def clone_handle(
        self,
        *,
        weights: Sequence | dict | None = None,
        weights_path: str | Path | None = None,
    ) -> "TrainableMojoModel":
        """Create an independent handle sharing the loaded `.so` with zero shared mutable state.

        When `weights` and `weights_path` are omitted, clones current parameters, base snapshots,
        and constant buffers directly in native memory via `mt_clone` with zero disk I/O and fresh
        optimizer/grad/cache state (ideal for parallel walk-forward & hyperparameter sweeps).
        """
        self._ensure_open()
        if weights is not None or weights_path is not None:
            return TrainableMojoModel(
                self.lib_path, self.manifest, weights_path=weights_path, weights=weights, _lib=self._lib
            )
        handle_out = ctypes.c_int64(0)
        rc = int(self._lib.mt_clone(self._handle, ctypes.addressof(handle_out)))
        if rc != 0:
            raise RuntimeError(f"mt_clone failed with error code {rc}")
        return TrainableMojoModel(
            self.lib_path, self.manifest, _lib=self._lib, _handle=int(handle_out.value)
        )

    def _bind_symbols(self) -> None:
        i64, i32, f32 = ctypes.c_int64, ctypes.c_int32, ctypes.c_float
        lib = self._lib
        lib.mt_abi_version.argtypes = []
        lib.mt_abi_version.restype = i32
        lib.mt_has_training.argtypes = []
        lib.mt_has_training.restype = i32
        lib.mt_create.argtypes = [i64, i64, i64]
        lib.mt_create.restype = i32
        lib.mt_create_from_ptrs.argtypes = [i64, i64, i64, i64]
        lib.mt_create_from_ptrs.restype = i32
        lib.mt_destroy.argtypes = [i64]
        lib.mt_destroy.restype = i32
        lib.mt_clone.argtypes = [i64, i64]
        lib.mt_clone.restype = i32
        lib.mt_set_weights.argtypes = [i64, i64, i64, i64]
        lib.mt_set_weights.restype = i32
        lib.mt_get_weights.argtypes = [i64, i64, i64, i64]
        lib.mt_get_weights.restype = i32
        lib.mt_get_grads.argtypes = [i64, i64, i64, i64]
        lib.mt_get_grads.restype = i32
        lib.mt_zero_grad.argtypes = [i64]
        lib.mt_zero_grad.restype = i32
        lib.mt_reset_optim.argtypes = [i64]
        lib.mt_reset_optim.restype = i32
        lib.mt_snapshot_base.argtypes = [i64]
        lib.mt_snapshot_base.restype = i32
        lib.mt_reset_base.argtypes = [i64]
        lib.mt_reset_base.restype = i32
        lib.mt_forward.argtypes = [i64] * 10
        lib.mt_forward.restype = i32
        lib.mt_forward_train.argtypes = [i64] * 10
        lib.mt_forward_train.restype = i32
        lib.mt_backward_custom.argtypes = [i64, i64, i64]
        lib.mt_backward_custom.restype = i32
        lib.mt_optim_step.argtypes = [i64, i64, f32, f32, f32, f32, f32, f32, f32]
        lib.mt_optim_step.restype = i32
        lib.mt_train_step.argtypes = [
            i64, i64, i64, i64, i64, i64, i64, i64, f32, i64,
            f32, f32, f32, f32, f32, f32, f32, i64, i64,
        ]
        lib.mt_train_step.restype = i32
        lib.mt_ttt_adapt.argtypes = [
            i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
            i64, f32, f32, f32, f32, f32, i64, i64,
        ]
        lib.mt_ttt_adapt.restype = i32
        lib.mt_train_epochs.argtypes = [
            i64, i64, i64, i64, i64, i64, i64, i64, i64, i64,
            i64, i64, i64, f32, i64, f32, f32, f32, f32, f32,
            f32, f32, f32, i64, i64, i64,
        ]
        lib.mt_train_epochs.restype = i32

    def _ensure_open(self) -> None:
        if not self._handle:
            raise RuntimeError("TrainableMojoModel is closed")

    def close(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            self._lib.mt_destroy(h)

    def __enter__(self) -> "TrainableMojoModel":
        self._ensure_open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _norm_inputs(self, inputs: Any) -> tuple:
        if isinstance(inputs, (tuple, list)):
            return tuple(inputs)
        return (inputs,)

    def _pack_inputs(self, inputs: Sequence) -> tuple[list[np.ndarray], ctypes.Array]:
        if len(inputs) != self._n_inputs:
            raise ValueError(f"expected {self._n_inputs} inputs, got {len(inputs)}")
        arrs = [_to_np(x) for x in inputs]
        dims: list[int] = []
        for i, a in enumerate(arrs):
            self._c_in_ptrs[i] = int(a.ctypes.data)
            self._c_in_ranks[i] = int(a.ndim)
            dims.extend(int(d) for d in a.shape)
        c_shapes = (ctypes.c_int64 * max(len(dims), 1))(*dims) if dims else (ctypes.c_int64 * 1)(0)
        return arrs, c_shapes

    def _actual_output_shape(self, k: int) -> tuple[int, ...]:
        rk = int(self._c_out_ranks[k])
        base = k * _MT_MAX_RANK
        return tuple(int(self._c_out_shapes[base + d]) for d in range(rk))

    def _run_forward(self, fn, inputs: Sequence) -> list[np.ndarray]:
        self._ensure_open()
        in_arrs, c_in_shapes = self._pack_inputs(inputs)
        out_arrs: list[np.ndarray] = []
        for k in range(self._n_outputs):
            arr = np.empty((self._dyn_caps[k],), dtype=np.float32)
            out_arrs.append(arr)
            self._c_out_ptrs[k] = int(arr.ctypes.data)
            self._c_out_caps[k] = int(arr.size)

        in_ptrs_addr = ctypes.addressof(self._c_in_ptrs) if self._n_inputs else 0
        in_ranks_addr = ctypes.addressof(self._c_in_ranks) if self._n_inputs else 0
        in_shapes_addr = ctypes.addressof(c_in_shapes) if self._n_inputs else 0
        out_ptrs_addr = ctypes.addressof(self._c_out_ptrs) if self._n_outputs else 0
        out_caps_addr = ctypes.addressof(self._c_out_caps) if self._n_outputs else 0
        out_ranks_addr = ctypes.addressof(self._c_out_ranks) if self._n_outputs else 0
        out_shapes_addr = ctypes.addressof(self._c_out_shapes) if self._n_outputs else 0

        rc = int(
            fn(
                self._handle, in_ptrs_addr, in_ranks_addr, in_shapes_addr, self._n_inputs,
                out_ptrs_addr, out_caps_addr, out_ranks_addr, out_shapes_addr, self._n_outputs,
            )
        )
        if rc == -4:
            out_arrs = []
            for k in range(self._n_outputs):
                sh = self._actual_output_shape(k)
                arr = np.empty(sh, dtype=np.float32)
                self._dyn_caps[k] = max(int(arr.size), 1)
                out_arrs.append(arr)
                self._c_out_ptrs[k] = int(arr.ctypes.data)
                self._c_out_caps[k] = int(arr.size)
            rc = int(
                fn(
                    self._handle, in_ptrs_addr, in_ranks_addr, in_shapes_addr, self._n_inputs,
                    out_ptrs_addr, out_caps_addr, out_ranks_addr, out_shapes_addr, self._n_outputs,
                )
            )
        _ = (in_arrs, c_in_shapes)
        if rc != 0:
            raise RuntimeError(f"forward failed with error code {rc}")

        result: list[np.ndarray] = []
        for k, arr in enumerate(out_arrs):
            sh = self._actual_output_shape(k)
            n = int(np.prod(sh)) if sh else 1
            self._dyn_caps[k] = max(self._dyn_caps[k], n)
            if arr.shape == sh:
                result.append(arr)
            else:
                result.append(arr[:n].reshape(sh).copy())
        return result

    def forward(self, *inputs) -> list[np.ndarray]:
        return self._run_forward(self._lib.mt_forward, inputs)

    def __call__(self, *inputs) -> list[np.ndarray]:
        return self.forward(*inputs)

    def forward_train(self, *inputs) -> list[np.ndarray]:
        return self._run_forward(self._lib.mt_forward_train, inputs)

    def backward_custom(self, d_out, n_workers: int = 1) -> None:
        self._ensure_open()
        if isinstance(d_out, (list, tuple)):
            d_list = list(d_out)
        else:
            d_list = [d_out] + [None] * (self._n_outputs - 1)
        if len(d_list) != self._n_outputs:
            raise ValueError(f"expected {self._n_outputs} d_out entries, got {len(d_list)}")
        arrs = [_to_np(x) if x is not None else None for x in d_list]
        c_ptrs = (ctypes.c_int64 * max(self._n_outputs, 1))()
        for k, a in enumerate(arrs):
            c_ptrs[k] = int(a.ctypes.data) if a is not None else 0
        rc = int(self._lib.mt_backward_custom(self._handle, ctypes.addressof(c_ptrs), int(n_workers)))
        _ = arrs
        if rc != 0:
            raise RuntimeError(f"mt_backward_custom failed with error code {rc}")

    def zero_grad(self) -> None:
        self._ensure_open()
        rc = int(self._lib.mt_zero_grad(self._handle))
        if rc != 0:
            raise RuntimeError(f"mt_zero_grad failed with error code {rc}")

    def reset_optim(self) -> None:
        self._ensure_open()
        rc = int(self._lib.mt_reset_optim(self._handle))
        if rc != 0:
            raise RuntimeError(f"mt_reset_optim failed with error code {rc}")

    def snapshot_base(self) -> None:
        self._ensure_open()
        rc = int(self._lib.mt_snapshot_base(self._handle))
        if rc != 0:
            raise RuntimeError(f"mt_snapshot_base failed with error code {rc}")

    def reset_base(self) -> None:
        self._ensure_open()
        rc = int(self._lib.mt_reset_base(self._handle))
        if rc != 0:
            raise RuntimeError(f"mt_reset_base failed with error code {rc}")

    def optim_step(
        self,
        optimizer: str | int = "adamw",
        lr: float = 1e-3,
        beta1: float | None = None,
        beta2: float = 0.999,
        eps: float = 1e-8,
        wd: float = 0.0,
        clip_norm: float = 0.0,
        ttt_prox: float = 0.0,
        momentum: float | None = None,
        nesterov: bool = False,
    ) -> None:
        self._ensure_open()
        opt_id = _resolve_opt_id(optimizer, nesterov=nesterov)
        if opt_id in (OPT_IDS["sgd"], OPT_IDS["sgd_nesterov"]):
            b1 = float(momentum) if momentum is not None else (float(beta1) if beta1 is not None else 0.0)
        else:
            b1 = float(beta1) if beta1 is not None else 0.9
        rc = int(
            self._lib.mt_optim_step(
                self._handle, opt_id, float(lr), b1, float(beta2), float(eps),
                float(wd), float(clip_norm), float(ttt_prox),
            )
        )
        if rc != 0:
            raise RuntimeError(f"mt_optim_step failed with error code {rc}")

    def compute_grads(
        self,
        inputs,
        target,
        mask=None,
        loss: str | int = "mse",
        loss_beta: float = 1.0,
        n_workers: int = 1,
    ) -> float:
        """Execute zero_grad -> forward_train -> loss -> backward in one native call without stepping weights."""
        return self.train_step(
            inputs, target, mask=mask, loss=loss, loss_beta=loss_beta,
            optimizer=-1, lr=0.0, wd=0.0, clip_norm=0.0, ttt_prox=0.0, n_workers=n_workers,
        )

    def _prepare_target_and_mask(self, target, mask, loss_id: int) -> tuple[np.ndarray, np.ndarray | None]:
        if loss_id == LOSS_IDS["trading_v3"]:
            if isinstance(target, (tuple, list)) and len(target) == 2:
                y_ret = _to_np(target[0])
                y_sl = _to_np(target[1])
                tgt_arr = np.ascontiguousarray(np.concatenate([y_ret, y_sl], axis=-1), dtype=np.float32)
            else:
                tgt_arr = _to_np(target)
            if mask is None:
                return tgt_arr, None
            msk_raw = _to_np(mask)
            exp_mshape = tgt_arr.shape[:-1]
            if msk_raw.ndim == tgt_arr.ndim and msk_raw.shape[-1] == 1:
                msk_raw = msk_raw[..., 0]
            if msk_raw.shape != exp_mshape:
                msk_raw = np.ascontiguousarray(np.broadcast_to(msk_raw, exp_mshape), dtype=np.float32)
            else:
                msk_raw = np.ascontiguousarray(msk_raw, dtype=np.float32)
            return tgt_arr, msk_raw

        tgt_arr = _to_np(target)
        if mask is None:
            return tgt_arr, None
        msk_raw = _to_np(mask)
        if msk_raw.shape != tgt_arr.shape:
            msk_raw = np.ascontiguousarray(np.broadcast_to(msk_raw, tgt_arr.shape), dtype=np.float32)
        return tgt_arr, msk_raw

    def train_step(
        self,
        inputs,
        target,
        mask=None,
        loss: str | int = "smooth_l1",
        loss_beta: float = 1.0,
        optimizer: str | int = "adamw",
        lr: float = 1e-3,
        beta1: float | None = None,
        beta2: float = 0.999,
        eps: float = 1e-8,
        wd: float = 1e-2,
        clip_norm: float = 0.0,
        ttt_prox: float = 0.0,
        momentum: float | None = None,
        nesterov: bool = False,
        n_workers: int = 1,
    ) -> float:
        self._ensure_open()
        in_tuple = self._norm_inputs(inputs)
        in_arrs, c_in_shapes = self._pack_inputs(in_tuple)
        loss_id = _resolve_loss_id(loss)
        tgt_arr, msk_arr = self._prepare_target_and_mask(target, mask, loss_id)
        has_mask = msk_arr is not None

        opt_id = _resolve_opt_id(optimizer, nesterov=nesterov)
        if opt_id in (OPT_IDS["sgd"], OPT_IDS["sgd_nesterov"]):
            b1 = float(momentum) if momentum is not None else (float(beta1) if beta1 is not None else 0.0)
        else:
            b1 = float(beta1) if beta1 is not None else 0.9

        rc = int(
            self._lib.mt_train_step(
                self._handle,
                ctypes.addressof(self._c_in_ptrs) if self._n_inputs else 0,
                ctypes.addressof(self._c_in_ranks) if self._n_inputs else 0,
                ctypes.addressof(c_in_shapes) if self._n_inputs else 0,
                int(tgt_arr.ctypes.data),
                int(msk_arr.ctypes.data) if msk_arr is not None else 0,
                1 if has_mask else 0,
                loss_id,
                float(loss_beta),
                opt_id,
                float(lr),
                b1,
                float(beta2),
                float(eps),
                float(wd),
                float(clip_norm),
                float(ttt_prox),
                ctypes.addressof(self._c_loss),
                int(n_workers),
            )
        )
        _ = (in_arrs, c_in_shapes, tgt_arr, msk_arr)
        if rc != 0:
            raise RuntimeError(f"mt_train_step failed with error code {rc}")
        return float(self._c_loss.value)

    def ttt_adapt(
        self,
        inputs,
        target,
        mask=None,
        epochs: int = 2,
        batch_size: int = 64,
        loss: str | int = "smooth_l1",
        loss_beta: float = 1.0,
        lr: float = 1e-3,
        wd: float = 0.0,
        clip_norm: float = 0.0,
        ttt_prox: float = 0.02,
        reset_optim: bool = True,
        n_workers: int = 1,
    ) -> float:
        """Run an entire multi-epoch mini-batch online TTT adaptation loop inside native Mojo."""
        self._ensure_open()
        if reset_optim:
            self.reset_optim()
        in_tuple = self._norm_inputs(inputs)
        in_arrs, c_in_shapes = self._pack_inputs(in_tuple)
        loss_id = _resolve_loss_id(loss)
        tgt_arr, msk_arr = self._prepare_target_and_mask(target, mask, loss_id)
        n_rows = int(in_arrs[0].shape[0]) if in_arrs and in_arrs[0].ndim > 0 else int(tgt_arr.shape[0])
        has_mask = msk_arr is not None

        rc = int(
            self._lib.mt_ttt_adapt(
                self._handle,
                ctypes.addressof(self._c_in_ptrs) if self._n_inputs else 0,
                ctypes.addressof(self._c_in_ranks) if self._n_inputs else 0,
                ctypes.addressof(c_in_shapes) if self._n_inputs else 0,
                int(tgt_arr.ctypes.data),
                int(msk_arr.ctypes.data) if msk_arr is not None else 0,
                1 if has_mask else 0,
                n_rows,
                int(batch_size),
                int(epochs),
                loss_id,
                float(loss_beta),
                float(lr),
                float(wd),
                float(clip_norm),
                float(ttt_prox),
                ctypes.addressof(self._c_loss),
                int(n_workers),
            )
        )
        _ = (in_arrs, c_in_shapes, tgt_arr, msk_arr)
        if rc != 0:
            raise RuntimeError(f"mt_ttt_adapt failed with error code {rc}")
        return float(self._c_loss.value)

    def train_epochs(
        self,
        inputs,
        target,
        *,
        mask=None,
        row_weights=None,
        batch_size: int = 64,
        epochs: int = 10,
        loss: str | int = "smooth_l1",
        loss_beta: float = 0.5,
        optimizer: str | int = "adamw",
        lr: float = 1e-3,
        lr_min: float = -1.0,
        beta1: float | None = None,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        wd: float | None = None,
        clip_norm: float = 1.0,
        ttt_prox: float = 0.0,
        momentum: float | None = None,
        nesterov: bool = False,
        seed: int = 42,
        reset_optim: bool = False,
        n_workers: int = 1,
    ) -> np.ndarray:
        """Run an entire multi-epoch mini-batch training loop inside ONE native Mojo C-ABI call.

        Returns a float32 NumPy array of shape `(epochs,)` containing the per-epoch mean loss.
        - `seed >= 0`: deterministic per-epoch Fisher-Yates shuffle (SplitMix64).
        - `seed < 0`: sequential zero-copy mini-batch iteration.
        - `lr_min >= 0`: cosine annealing LR across all optimizer steps (matches PyTorch CosineAnnealingLR).
        - `row_weights`: optional 1D float32 sample-weight vector of length `n_rows`.
        """
        self._ensure_open()
        n_epochs = int(epochs)
        if n_epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")
        if reset_optim:
            self.reset_optim()

        in_tuple = self._norm_inputs(inputs)
        in_arrs, c_in_shapes = self._pack_inputs(in_tuple)
        loss_id = _resolve_loss_id(loss)
        tgt_arr, msk_arr = self._prepare_target_and_mask(target, mask, loss_id)
        n_rows = int(in_arrs[0].shape[0]) if in_arrs and in_arrs[0].ndim > 0 else int(tgt_arr.shape[0])
        if n_rows <= 0:
            raise ValueError(f"dataset must have positive n_rows, got {n_rows}")

        has_mask = msk_arr is not None
        if row_weights is not None:
            rw_arr = _to_np(row_weights).reshape(-1)
            if rw_arr.size != n_rows:
                raise ValueError(f"row_weights length {rw_arr.size} != n_rows {n_rows}")
            has_rw = True
        else:
            rw_arr = None
            has_rw = False

        opt_id = _resolve_opt_id(optimizer, nesterov=nesterov)
        if opt_id in (OPT_IDS["sgd"], OPT_IDS["sgd_nesterov"]):
            b1 = float(momentum) if momentum is not None else (float(beta1) if beta1 is not None else 0.0)
        else:
            b1 = float(beta1) if beta1 is not None else 0.9
        eff_wd = float(wd) if wd is not None else float(weight_decay)

        out_losses = np.empty((n_epochs,), dtype=np.float32)
        rc = int(
            self._lib.mt_train_epochs(
                self._handle,
                ctypes.addressof(self._c_in_ptrs) if self._n_inputs else 0,
                ctypes.addressof(self._c_in_ranks) if self._n_inputs else 0,
                ctypes.addressof(c_in_shapes) if self._n_inputs else 0,
                int(tgt_arr.ctypes.data),
                int(msk_arr.ctypes.data) if msk_arr is not None else 0,
                1 if has_mask else 0,
                int(rw_arr.ctypes.data) if rw_arr is not None else 0,
                1 if has_rw else 0,
                n_rows,
                int(batch_size),
                n_epochs,
                loss_id,
                float(loss_beta),
                opt_id,
                float(lr),
                float(lr_min),
                b1,
                float(beta2),
                float(eps),
                eff_wd,
                float(clip_norm),
                float(ttt_prox),
                int(seed),
                int(n_workers),
                int(out_losses.ctypes.data),
            )
        )
        _ = (in_arrs, c_in_shapes, tgt_arr, msk_arr, rw_arr)
        if rc != 0:
            raise RuntimeError(f"mt_train_epochs failed with error code {rc}")
        return out_losses

    def get_weights(self, as_dict: bool = False) -> list[np.ndarray] | dict[str, np.ndarray]:
        self._ensure_open()
        arrs = [np.empty(tuple(p["shape"]), dtype=np.float32) for p in self._param_specs]
        if self._n_params > 0:
            ptrs = (ctypes.c_int64 * self._n_params)()
            numels = (ctypes.c_int64 * self._n_params)()
            for i, a in enumerate(arrs):
                ptrs[i] = int(a.ctypes.data)
                numels[i] = int(a.size)
            rc = int(self._lib.mt_get_weights(self._handle, ctypes.addressof(ptrs), ctypes.addressof(numels), self._n_params))
            if rc != 0:
                raise RuntimeError(f"mt_get_weights failed with error code {rc}")
        if as_dict:
            return {p["source"]: a for p, a in zip(self._param_specs, arrs)}
        return arrs

    def get_grads(self, as_dict: bool = False) -> list[np.ndarray] | dict[str, np.ndarray]:
        self._ensure_open()
        arrs = [np.empty(tuple(p["shape"]), dtype=np.float32) for p in self._param_specs]
        if self._n_params > 0:
            ptrs = (ctypes.c_int64 * self._n_params)()
            numels = (ctypes.c_int64 * self._n_params)()
            for i, a in enumerate(arrs):
                ptrs[i] = int(a.ctypes.data)
                numels[i] = int(a.size)
            rc = int(self._lib.mt_get_grads(self._handle, ctypes.addressof(ptrs), ctypes.addressof(numels), self._n_params))
            if rc != 0:
                raise RuntimeError(f"mt_get_grads failed with error code {rc}")
        if as_dict:
            return {p["source"]: a for p, a in zip(self._param_specs, arrs)}
        return arrs

    def _prepare_arrays(self, weights: Sequence | dict, specs: list[dict], allow_partial: bool) -> list[np.ndarray]:
        if isinstance(weights, dict):
            base = self.get_weights() if (allow_partial and self._handle and specs is self._param_specs) else [None] * len(specs)
            out: list[np.ndarray] = []
            for i, spec in enumerate(specs):
                field_name = spec["field"]
                src = spec["source"]
                exp_shape = tuple(spec["shape"])
                if field_name in weights:
                    a = _to_np(weights[field_name])
                elif src in weights:
                    a = _to_np(weights[src])
                elif base[i] is not None:
                    a = base[i]
                else:
                    raise KeyError(f"missing weight {src!r} (field {field_name!r})")
                if a.size != (int(np.prod(exp_shape)) if exp_shape else 1):
                    raise ValueError(f"weight {src!r} numel mismatch: got {a.shape}, expected {exp_shape}")
                out.append(a)
            return out
        wlist = list(weights)
        if len(wlist) != len(specs):
            raise ValueError(f"expected {len(specs)} weights, got {len(wlist)}")
        out = []
        for spec, item in zip(specs, wlist):
            exp_shape = tuple(spec["shape"])
            a = _to_np(item)
            if a.size != (int(np.prod(exp_shape)) if exp_shape else 1):
                raise ValueError(f"weight {spec['source']!r} numel mismatch: got {a.shape}, expected {exp_shape}")
            out.append(a)
        return out

    def set_weights(self, weights: Sequence | dict) -> None:
        self._ensure_open()
        arrs = self._prepare_arrays(weights, self._param_specs, allow_partial=True)
        if self._n_params == 0:
            return
        ptrs = (ctypes.c_int64 * self._n_params)()
        numels = (ctypes.c_int64 * self._n_params)()
        for i, a in enumerate(arrs):
            ptrs[i] = int(a.ctypes.data)
            numels[i] = int(a.size)
        rc = int(self._lib.mt_set_weights(self._handle, ctypes.addressof(ptrs), ctypes.addressof(numels), self._n_params))
        _ = arrs
        if rc != 0:
            raise RuntimeError(f"mt_set_weights failed with error code {rc}")
