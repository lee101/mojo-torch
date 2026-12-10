"""Lower a torch.export graph (aten "training IR", functionalised) to Mojo.

Every supported aten op has a handler registered with ``@op(...)``. A handler
receives the :class:`Lowerer` and the fx ``Node``, emits Mojo statements with
``L.emit`` / ``L.assign`` and records which library blocks it needs with
``L.use``. It returns the Mojo expression (a variable name) holding the result,
or a list of names for tuple-producing ops (``operator.getitem`` picks one).

Values flowing through the graph are one of:
  * a tensor  -> a Mojo variable name (``v12``), ``self.w3`` for weights, or an
                 input argument (``x0``)
  * a SymInt  -> a Mojo ``Int`` expression (dynamic shapes)
  * a Python scalar / list -> rendered inline as a literal
"""
from __future__ import annotations

import math
import operator
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch.fx import Node

aten = torch.ops.aten

HANDLERS: dict[Any, Callable] = {}


def op(*targets):
    def deco(fn):
        for t in targets:
            HANDLERS[t] = fn
        return fn

    return deco


class UnsupportedOp(NotImplementedError):
    pass


@dataclass
class Weight:
    name: str  # Mojo field name (w0, w1, ...)
    source: str  # human readable origin, e.g. "fc1.weight^T"
    tensor: torch.Tensor
    embed: bool = False


@dataclass
class Lowerer:
    weights: list[Weight] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    used: set[str] = field(default_factory=set)
    used_ops: set[str] = field(default_factory=set)
    env: dict[Node, Any] = field(default_factory=dict)
    const_vals: dict[Node, torch.Tensor] = field(default_factory=dict)
    weight_names: dict[Node, str] = field(default_factory=dict)
    derived: dict[tuple, str] = field(default_factory=dict)
    local_vars: set[str] = field(default_factory=set)
    last_use: dict[str, int] = field(default_factory=dict)
    cur_index: int = 0
    counter: int = 0
    sym_exprs: dict[Any, str] = field(default_factory=dict)

    # ---------------------------------------------------------------- emit
    def use(self, *blocks: str) -> None:
        self.used.update(blocks)

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def fresh(self, prefix: str = "v") -> str:
        self.counter += 1
        return f"{prefix}{self.counter}"

    def assign(self, expr: str, prefix: str = "v") -> str:
        name = self.fresh(prefix)
        self.emit(f"var {name} = {expr}")
        self.local_vars.add(name)
        return name

    # ------------------------------------------------------------- values
    def val(self, a: Any) -> Any:
        """Resolve an fx argument to its Mojo value (name / literal / list)."""
        if isinstance(a, Node):
            if a not in self.env and a in self.const_vals:
                t = self.const_vals[a]
                self.env[a] = self.weight(t.to(torch.float32), self.weight_names.get(a, f"const:{a.name}"))
            if a not in self.env:
                raise KeyError(f"value for {a} not yet computed")
            return self.env[a]
        if isinstance(a, (list, tuple)):
            return [self.val(x) for x in a]
        return a

    def tensor(self, a: Any) -> str:
        v = self.val(a)
        if not isinstance(v, str):
            raise UnsupportedOp(f"expected a tensor value, got {v!r}")
        return v

    def is_const(self, a: Any) -> bool:
        return isinstance(a, Node) and a in self.const_vals

    def const(self, a: Node) -> torch.Tensor:
        return self.const_vals[a]

    def weight(self, t: torch.Tensor, source: str) -> str:
        name = f"w{len(self.weights)}"
        self.weights.append(Weight(name, source, t.detach().to(torch.float32).contiguous().cpu()))
        return f"self.{name}"

    def derived_weight(self, a: Node, kind: str, fn: Callable[[torch.Tensor], torch.Tensor]) -> str:
        """A weight transformed at export time (e.g. pre-transposed)."""
        key = (a, kind)
        if key not in self.derived:
            src = self.weight_names.get(a, a.name)
            self.derived[key] = self.weight(fn(self.const(a)), f"{src}{kind}")
        return self.derived[key]

    def can_move(self, name: str) -> bool:
        """True when `name` is a local temporary whose last use is this node."""
        return name in self.local_vars and self.last_use.get(name, -1) <= self.cur_index

    # ------------------------------------------------------------ helpers
    def int_expr(self, v: Any) -> str:
        if isinstance(v, Node):
            v = self.val(v)
        if isinstance(v, bool):
            return "True" if v else "False"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, str):
            return v
        if isinstance(v, torch.SymInt):
            return self.sym_to_mojo(v.node.expr)
        raise UnsupportedOp(f"cannot render int {v!r}")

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
        name = type(e).__name__
        if name == "FloorDiv":
            return f"({self.sym_to_mojo(e.args[0])} // {self.sym_to_mojo(e.args[1])})"
        raise UnsupportedOp(f"symbolic expression {e} not supported")

    def shape_lit(self, dims) -> str:
        return "shp(" + ", ".join(self.int_expr(d) for d in dims) + ")"

    def list_lit(self, xs) -> str:
        return "shp(" + ", ".join(self.int_expr(x) for x in xs) + ")"

    def meta_shape(self, n: Node) -> list:
        v = n.meta.get("val")
        if v is None:
            raise UnsupportedOp(f"node {n} has no shape metadata")
        return list(v.shape)

    def meta_rank(self, n: Node) -> int:
        return len(self.meta_shape(n))

    def static_shape(self, n: Node) -> list[int] | None:
        s = self.meta_shape(n)
        return [int(d) for d in s] if all(isinstance(d, int) for d in s) else None


def flit(x: float) -> str:
    """Float literal that round-trips float32 exactly (inf/nan supported)."""
    x = float(x)
    if math.isinf(x):
        return "Float32.MAX" if x > 0 else "Float32.MIN"
    if math.isnan(x):
        return "Float32.NAN"
    return repr(float(torch.tensor(x, dtype=torch.float32).item()))


def blit(b: bool) -> str:
    return "True" if b else "False"


def norm_dim(d: int, rank: int) -> int:
    return d + rank if d < 0 else d


def arg(node: Node, i: int, name: str, default=None):
    if len(node.args) > i:
        return node.args[i]
    return node.kwargs.get(name, default)


# =========================================================== linear algebra
@op(aten.linear.default)
def _linear(L: Lowerer, n: Node):
    x, w = n.args[0], n.args[1]
    b = arg(n, 2, "bias")
    xs = L.tensor(x)
    L.use("linear")
    if L.is_const(w):
        wt = L.derived_weight(w, "^T", lambda t: t.t().contiguous())
    else:
        L.use("permute")
        wt = L.assign(f"transpose({L.tensor(w)}, 0, 1)")
    if b is None:
        return L.assign(f"linear_nobias({xs}, {wt})")
    return L.assign(f"linear({xs}, {wt}, {L.tensor(b)})")


def _matmul_2d_rhs(L: Lowerer, a: str, b_node: Node) -> str:
    """a [..., K] @ b [K, N] using the linear kernel (b const or runtime)."""
    L.use("linear")
    return L.assign(f"linear_nobias({a}, {L.tensor(b_node)})")


@op(aten.mm.default)
def _mm(L, n):
    L.use("mm")
    return L.assign(f"mm({L.tensor(n.args[0])}, {L.tensor(n.args[1])})")


@op(aten.addmm.default)
def _addmm(L, n):
    bias, a, b = n.args[:3]
    beta = n.kwargs.get("beta", 1)
    alpha = n.kwargs.get("alpha", 1)
    if beta == 1 and alpha == 1 and L.meta_rank(bias) == 1:
        L.use("mm")
        return L.assign(f"addmm({L.tensor(bias)}, {L.tensor(a)}, {L.tensor(b)})")
    L.use("mm", "binary", "scalar")
    p = L.assign(f"mm({L.tensor(a)}, {L.tensor(b)})")
    if alpha != 1:
        p = L.assign(f"scalar_op[SC_MUL]({p}, {flit(alpha)})")
    bb = L.tensor(bias)
    if beta != 1:
        bb = L.assign(f"scalar_op[SC_MUL]({bb}, {flit(beta)})")
    return L.assign(f"add({bb}, {p})")


@op(aten.bmm.default)
def _bmm(L, n):
    L.use("bmm")
    return L.assign(f"bmm({L.tensor(n.args[0])}, {L.tensor(n.args[1])})")


@op(aten.matmul.default)
def _matmul(L, n):
    a, b = n.args
    ra, rb = L.meta_rank(a), L.meta_rank(b)
    A, B = L.tensor(a), L.tensor(b)
    if rb == 2:
        return _matmul_2d_rhs(L, A, b)
    if rb == 1:
        L.use("linear", "reshape")
        k = L.meta_shape(b)[0]
        b2 = L.assign(f"reshape({B}, shp({L.int_expr(k)}, 1))")
        y = L.assign(f"linear_nobias({A}, {b2})")
        return L.assign(f"{y}^.reshaped({L.shape_lit(L.meta_shape(n))})")
    if ra == 1:
        L.use("bmm", "reshape")
        a2 = L.assign(f"reshape({A}, shp(1, {L.int_expr(L.meta_shape(a)[0])}))")
        y = L.assign(f"bmm({a2}, {B})")
        return L.assign(f"{y}^.reshaped({L.shape_lit(L.meta_shape(n))})")
    # batched: broadcast batch dims explicitly
    L.use("bmm", "expand")
    out = L.meta_shape(n)
    batch = out[:-2]
    sa, sb = L.meta_shape(a), L.meta_shape(b)
    if list(sa[:-2]) != list(batch):
        A = L.assign(f"expand({A}, {L.shape_lit(list(batch) + list(sa[-2:]))})")
    if list(sb[:-2]) != list(batch):
        B = L.assign(f"expand({B}, {L.shape_lit(list(batch) + list(sb[-2:]))})")
    return L.assign(f"bmm({A}, {B})")


# ============================================================ convolutions
def _conv_padding(pad, k, dil, nd):
    if isinstance(pad, str):
        if pad == "valid":
            return [0] * nd
        if pad == "same":
            out = []
            for i in range(nd):
                total = dil[i] * (k[i] - 1)
                if total % 2:
                    raise UnsupportedOp("asymmetric 'same' padding")
                out.append(total // 2)
            return out
    pad = list(pad) if isinstance(pad, (list, tuple)) else [pad]
    return pad * nd if len(pad) == 1 else pad


def _expand(v, nd):
    v = list(v) if isinstance(v, (list, tuple)) else [v]
    return v * nd if len(v) == 1 else v


def _conv(L: Lowerer, x, w, b, stride, padding, dilation, groups, nd):
    ws = L.meta_shape(w)
    k = [int(d) for d in ws[2:]]
    stride = _expand(stride, nd)
    dilation = _expand(dilation, nd)
    padding = _conv_padding(padding, k, dilation, nd)
    X, W = L.tensor(x), L.tensor(w)
    if b is None:
        B, hb = W, "False"
    else:
        B, hb = L.tensor(b), "True"
    if nd == 1:
        L.use("conv1d")
        return L.assign(
            f"conv1d({X}, {W}, {B}, {hb}, {stride[0]}, {padding[0]}, {dilation[0]}, {groups})"
        )
    if nd == 2:
        L.use("conv2d")
        return L.assign(
            f"conv2d({X}, {W}, {B}, {hb}, {stride[0]}, {stride[1]}, {padding[0]}, "
            f"{padding[1]}, {dilation[0]}, {dilation[1]}, {groups})"
        )
    raise UnsupportedOp(f"conv{nd}d")


@op(aten.conv1d.default, aten.conv1d.padding)
def _conv1d(L, n):
    return _conv(L, n.args[0], n.args[1], arg(n, 2, "bias"), arg(n, 3, "stride", 1),
                 arg(n, 4, "padding", 0), arg(n, 5, "dilation", 1), arg(n, 6, "groups", 1), 1)


@op(aten.conv2d.default, aten.conv2d.padding)
def _conv2d(L, n):
    return _conv(L, n.args[0], n.args[1], arg(n, 2, "bias"), arg(n, 3, "stride", 1),
                 arg(n, 4, "padding", 0), arg(n, 5, "dilation", 1), arg(n, 6, "groups", 1), 2)


@op(aten.convolution.default)
def _convolution(L, n):
    x, w, b, stride, padding, dilation, transposed, _op, groups = n.args
    if transposed:
        raise UnsupportedOp("transposed convolution")
    return _conv(L, x, w, b, stride, padding, dilation, groups, L.meta_rank(w) - 2)


# ============================================================= activations
def _unary(block: str, fn: str):
    def h(L, n):
        L.use(block)
        return L.assign(f"{fn}({L.tensor(n.args[0])})")

    return h


HANDLERS[aten.relu.default] = _unary("relu", "relu")
HANDLERS[aten.silu.default] = _unary("silu", "silu")
HANDLERS[aten.mish.default] = _unary("silu", "mish")
HANDLERS[aten.tanh.default] = _unary("tanh_", "tanh_")
HANDLERS[aten.sigmoid.default] = _unary("sigmoid", "sigmoid")
HANDLERS[aten.hardsigmoid.default] = _unary("hardswish", "hardsigmoid")
HANDLERS[aten.hardswish.default] = _unary("hardswish", "hardswish")


@op(aten.gelu.default)
def _gelu(L, n):
    L.use("gelu")
    approx = arg(n, 1, "approximate", "none")
    fn = "gelu_tanh" if approx == "tanh" else "gelu"
    return L.assign(f"{fn}({L.tensor(n.args[0])})")


@op(aten.elu.default)
def _elu(L, n):
    alpha = arg(n, 1, "alpha", 1.0)
    scale = arg(n, 2, "scale", 1.0)
    in_scale = arg(n, 3, "input_scale", 1.0)
    if scale != 1 or in_scale != 1:
        raise UnsupportedOp("elu with scale/input_scale (selu)")
    L.use("elu")
    return L.assign(f"elu({L.tensor(n.args[0])}, {flit(alpha)})")


@op(aten.softplus.default)
def _softplus(L, n):
    if arg(n, 1, "beta", 1) != 1 or arg(n, 2, "threshold", 20) != 20:
        raise UnsupportedOp("softplus with beta != 1 or threshold != 20")
    L.use("softplus")
    return L.assign(f"softplus({L.tensor(n.args[0])})")


@op(aten.leaky_relu.default)
def _leaky(L, n):
    L.use("leaky_relu")
    return L.assign(f"leaky_relu({L.tensor(n.args[0])}, {flit(arg(n, 1, 'negative_slope', 0.01))})")


@op(aten.hardtanh.default)
def _hardtanh(L, n):
    L.use("clamp")
    return L.assign(f"clamp({L.tensor(n.args[0])}, {flit(arg(n, 1, 'min_val', -1.0))}, {flit(arg(n, 2, 'max_val', 1.0))})")


@op(aten.relu6.default)
def _relu6(L, n):
    L.use("clamp")
    return L.assign(f"clamp({L.tensor(n.args[0])}, 0.0, 6.0)")


@op(aten.clamp.default)
def _clamp(L, n):
    lo = arg(n, 1, "min")
    hi = arg(n, 2, "max")
    L.use("clamp")
    return L.assign(
        f"clamp({L.tensor(n.args[0])}, {flit(lo) if lo is not None else 'Float32.MIN'}, "
        f"{flit(hi) if hi is not None else 'Float32.MAX'})"
    )


@op(aten.clamp_min.default)
def _clamp_min(L, n):
    L.use("clamp")
    return L.assign(f"clamp({L.tensor(n.args[0])}, {flit(n.args[1])}, Float32.MAX)")


@op(aten.clamp_max.default)
def _clamp_max(L, n):
    L.use("clamp")
    return L.assign(f"clamp({L.tensor(n.args[0])}, Float32.MIN, {flit(n.args[1])})")


# ================================================================ softmax
@op(aten.softmax.int, aten._softmax.default)
def _softmax(L, n):
    L.use("softmax")
    return L.assign(f"softmax({L.tensor(n.args[0])}, {n.args[1]})")


@op(aten.log_softmax.int, aten._log_softmax.default)
def _log_softmax(L, n):
    L.use("softmax")
    return L.assign(f"log_softmax({L.tensor(n.args[0])}, {n.args[1]})")


# ========================================================== normalisation
@op(aten.layer_norm.default, aten.native_layer_norm.default)
def _layer_norm(L, n):
    x, shape = n.args[0], n.args[1]
    w = arg(n, 2, "weight")
    b = arg(n, 3, "bias")
    eps = arg(n, 4, "eps", 1e-5)
    D = 1
    for d in shape:
        D *= int(d)
    L.use("layer_norm")
    X = L.tensor(x)
    if w is None and b is None:
        r = L.assign(f"layer_norm({X}, {D}, {X}, {X}, False, {flit(eps)})")
    else:
        W = L.tensor(w) if w is not None else L.weight(torch.ones(D), "ones")
        B = L.tensor(b) if b is not None else L.weight(torch.zeros(D), "zeros")
        r = L.assign(f"layer_norm({X}, {D}, {W}, {B}, True, {flit(eps)})")
    if n.target == aten.native_layer_norm.default:
        return [r, None, None]
    return r


@op(aten.rms_norm.default)
def _rms_norm(L, n):
    x, shape = n.args[0], n.args[1]
    w = arg(n, 2, "weight")
    eps = arg(n, 3, "eps")
    if eps is None:
        eps = torch.finfo(torch.float32).eps
    D = 1
    for d in shape:
        D *= int(d)
    L.use("rms_norm")
    X = L.tensor(x)
    return L.assign(f"rms_norm({X}, {D}, {L.tensor(w) if w is not None else X}, {blit(w is not None)}, {flit(eps)})")


def _bn(L, x, w, b, rm, rv, eps):
    L.use("batch_norm")
    X = L.tensor(x)
    affine = w is not None
    W = L.tensor(w) if affine else X
    B = L.tensor(b) if b is not None else (L.weight(torch.zeros(L.meta_shape(rm)[0]), "zeros") if affine else X)
    return L.assign(f"batch_norm({X}, {W}, {B}, {L.tensor(rm)}, {L.tensor(rv)}, {blit(affine)}, {flit(eps)})")


@op(aten.batch_norm.default)
def _batch_norm(L, n):
    x, w, b, rm, rv, training, _mom, eps = n.args[:8]
    if training:
        raise UnsupportedOp("batch_norm in training mode (call model.eval())")
    return _bn(L, x, w, b, rm, rv, eps)


@op(aten._native_batch_norm_legit_no_training.default)
def _bn_legit(L, n):
    x, w, b, rm, rv, _mom, eps = n.args[:7]
    return [_bn(L, x, w, b, rm, rv, eps), None, None]


@op(aten.group_norm.default)
def _group_norm(L, n):
    x, groups = n.args[0], n.args[1]
    w = arg(n, 2, "weight")
    b = arg(n, 3, "bias")
    eps = arg(n, 4, "eps", 1e-5)
    L.use("group_norm")
    X = L.tensor(x)
    aff = w is not None
    return L.assign(
        f"group_norm({X}, {groups}, {L.tensor(w) if aff else X}, {L.tensor(b) if aff else X}, {blit(aff)}, {flit(eps)})"
    )


# ============================================================ elementwise
def _scalar(L, X, opname, s):
    L.use("scalar")
    return L.assign(f"scalar_op[{opname}]({X}, {flit(s)})")


def _binary_handler(fn: str, sc_lhs: str | None, sc_rhs: str | None):
    """fn(a, b) with broadcasting; python-scalar operands use scalar_op."""

    def h(L, n):
        a, b = n.args[0], n.args[1]
        alpha = n.kwargs.get("alpha", 1)
        if alpha != 1:
            if fn not in ("add", "sub"):
                raise UnsupportedOp("alpha")
            if isinstance(b, Node):
                b_val = _scalar(L, L.tensor(b), "SC_MUL", alpha)
            else:
                b_val = b * alpha
        else:
            b_val = L.tensor(b) if isinstance(b, Node) else b
        if not isinstance(a, Node):
            if sc_lhs is None:
                raise UnsupportedOp(f"{fn} with scalar lhs")
            return _scalar(L, b_val, sc_lhs, a)
        A = L.tensor(a)
        if not isinstance(b_val, str):
            if fn == "pow_t" and b_val == 2:
                L.use("unary_math")
                return L.assign(f"unary_math[UM_SQUARE]({A})")
            return _scalar(L, A, sc_rhs, b_val)
        L.use("binary")
        return L.assign(f"{fn}({A}, {b_val})")

    return h


HANDLERS[aten.add.Tensor] = HANDLERS[aten.add.Scalar] = _binary_handler("add", "SC_ADD", "SC_ADD")
HANDLERS[aten.sub.Tensor] = HANDLERS[aten.sub.Scalar] = _binary_handler("sub", "SC_RSUB", "SC_SUB")
HANDLERS[aten.mul.Tensor] = HANDLERS[aten.mul.Scalar] = _binary_handler("mul", "SC_MUL", "SC_MUL")
HANDLERS[aten.maximum.default] = _binary_handler("maximum", None, None)
HANDLERS[aten.minimum.default] = _binary_handler("minimum", None, None)
HANDLERS[aten.pow.Tensor_Scalar] = HANDLERS[aten.pow.Tensor_Tensor] = _binary_handler("pow_t", None, "SC_POW")


@op(aten.div.Tensor, aten.div.Scalar, aten.div.Tensor_mode)
def _div(L, n):
    mode = n.kwargs.get("rounding_mode", arg(n, 2, "rounding_mode") if n.target == aten.div.Tensor_mode else None)
    if mode is not None:
        raise UnsupportedOp("div with rounding_mode")
    a, b = n.args[0], n.args[1]
    if not isinstance(a, Node):
        return _scalar(L, L.tensor(b), "SC_RDIV", a)
    if not isinstance(b, Node):
        return _scalar(L, L.tensor(a), "SC_DIV", b)
    L.use("binary")
    return L.assign(f"div({L.tensor(a)}, {L.tensor(b)})")


@op(aten.rsub.Scalar, aten.rsub.Tensor)
def _rsub(L, n):
    x, other = n.args[0], n.args[1]
    alpha = n.kwargs.get("alpha", 1)
    X = L.tensor(x)
    if alpha != 1:
        X = _scalar(L, X, "SC_MUL", alpha)
    if not isinstance(other, Node):
        return _scalar(L, X, "SC_RSUB", other)
    L.use("binary")
    return L.assign(f"sub({L.tensor(other)}, {X})")


def _um(code):
    def h(L, n):
        L.use("unary_math")
        return L.assign(f"unary_math[{code}]({L.tensor(n.args[0])})")

    return h


HANDLERS[aten.neg.default] = _um("UM_NEG")
HANDLERS[aten.exp.default] = _um("UM_EXP")
HANDLERS[aten.log.default] = _um("UM_LOG")
HANDLERS[aten.sqrt.default] = _um("UM_SQRT")
HANDLERS[aten.rsqrt.default] = _um("UM_RSQRT")
HANDLERS[aten.abs.default] = _um("UM_ABS")
HANDLERS[aten.reciprocal.default] = _um("UM_RECIP")
HANDLERS[aten.square.default] = _um("UM_SQUARE")
HANDLERS[aten.sin.default] = _um("UM_SIN")
HANDLERS[aten.cos.default] = _um("UM_COS")


def _cmp_handler(code: str):
    def h(L, n):
        a, b = n.args[0], n.args[1]
        L.use("compare")
        if isinstance(b, Node):
            return L.assign(f"cmp_tensor[{code}]({L.tensor(a)}, {L.tensor(b)})")
        return L.assign(f"cmp_scalar[{code}]({L.tensor(a)}, {flit(b)})")

    return h


HANDLERS[aten.lt.Scalar] = HANDLERS[aten.lt.Tensor] = _cmp_handler("CMP_LT")
HANDLERS[aten.le.Scalar] = HANDLERS[aten.le.Tensor] = _cmp_handler("CMP_LE")
HANDLERS[aten.gt.Scalar] = HANDLERS[aten.gt.Tensor] = _cmp_handler("CMP_GT")
HANDLERS[aten.ge.Scalar] = HANDLERS[aten.ge.Tensor] = _cmp_handler("CMP_GE")
HANDLERS[aten.eq.Scalar] = HANDLERS[aten.eq.Tensor] = _cmp_handler("CMP_EQ")
HANDLERS[aten.ne.Scalar] = HANDLERS[aten.ne.Tensor] = _cmp_handler("CMP_NE")


@op(aten.bitwise_not.default, aten.logical_not.default)
def _logical_not(L, n):
    L.use("logical_not")
    return L.assign(f"logical_not({L.tensor(n.args[0])})")


@op(aten.bitwise_and.Tensor, aten.logical_and.default)
def _logical_and(L, n):
    L.use("logical_bin")
    return L.assign(f"logical_and({L.tensor(n.args[0])}, {L.tensor(n.args[1])})")


@op(aten.bitwise_or.Tensor, aten.logical_or.default)
def _logical_or(L, n):
    L.use("logical_bin")
    return L.assign(f"logical_or({L.tensor(n.args[0])}, {L.tensor(n.args[1])})")


@op(aten.where.self, aten.where.ScalarOther, aten.where.ScalarSelf, aten.where.Scalar)
def _where(L, n):
    cond, x, y = n.args[:3]
    L.use("where_op")
    X = L.tensor(x) if isinstance(x, Node) else L.assign(f"Tensor.full(shp(), {flit(x)})")
    Y = L.tensor(y) if isinstance(y, Node) else L.assign(f"Tensor.full(shp(), {flit(y)})")
    return L.assign(f"where_op({L.tensor(cond)}, {X}, {Y})")


@op(aten.masked_fill.Scalar)
def _masked_fill_scalar(L, n):
    x, mask, val = n.args[:3]
    L.use("masked_fill")
    return L.assign(f"masked_fill_scalar({L.tensor(x)}, {L.tensor(mask)}, {flit(val)})")


@op(aten.masked_fill.Tensor)
def _masked_fill_tensor(L, n):
    x, mask, val = n.args[:3]
    L.use("masked_fill")
    return L.assign(f"masked_fill_tensor({L.tensor(x)}, {L.tensor(mask)}, {L.tensor(val)})")


# ============================================================= reductions
def _reduce(fn):
    def h(L, n):
        x = n.args[0]
        dims = arg(n, 1, "dim")
        keep = arg(n, 2, "keepdim", False)
        if n.target in (aten.mean.default, aten.sum.default):
            dims, keep = [], False
        elif dims is None:
            dims = []
        if isinstance(dims, int):
            dims = [dims]
        L.use("reduce")
        return L.assign(f"{fn}({L.tensor(x)}, {L.list_lit(dims)}, {blit(bool(keep))})")

    return h


HANDLERS[aten.mean.dim] = HANDLERS[aten.mean.default] = _reduce("mean_dims")
HANDLERS[aten.sum.dim_IntList] = HANDLERS[aten.sum.default] = _reduce("sum_dims")
HANDLERS[aten.amax.default] = _reduce("amax_dims")
HANDLERS[aten.amin.default] = _reduce("amin_dims")


@op(aten.var.dim, aten.var.correction, aten.var.default)
def _var(L, n):
    x = n.args[0]
    if n.target == aten.var.default:
        dims = []
        unbiased = arg(n, 1, "unbiased", True)
        corr = 1.0 if unbiased else 0.0
        keep = False
    elif n.target == aten.var.dim:
        dims = arg(n, 1, "dim")
        unbiased = arg(n, 2, "unbiased", True)
        keep = arg(n, 3, "keepdim", False)
        corr = 1.0 if unbiased else 0.0
    else:  # aten.var.correction
        dims = arg(n, 1, "dim")
        corr = n.kwargs.get("correction", arg(n, 2, "correction", 1))
        if corr is None:
            corr = 1.0
        keep = n.kwargs.get("keepdim", arg(n, 3, "keepdim", False))
    if dims is None:
        dims = []
    elif isinstance(dims, int):
        dims = [dims]
    L.use("var_dims")
    return L.assign(f"var_dims({L.tensor(x)}, {L.list_lit(dims)}, {flit(float(corr))}, {blit(bool(keep))})")


@op(aten.std.dim, aten.std.correction, aten.std.default)
def _std(L, n):
    x = n.args[0]
    if n.target == aten.std.default:
        dims = []
        corr = 1.0 if arg(n, 1, "unbiased", True) else 0.0
        keep = False
    elif n.target == aten.std.dim:
        dims = arg(n, 1, "dim")
        corr = 1.0 if arg(n, 2, "unbiased", True) else 0.0
        keep = arg(n, 3, "keepdim", False)
    else:
        dims = arg(n, 1, "dim")
        corr = n.kwargs.get("correction", arg(n, 2, "correction", 1))
        if corr is None:
            corr = 1.0
        keep = n.kwargs.get("keepdim", arg(n, 3, "keepdim", False))
    if dims is None:
        dims = []
    elif isinstance(dims, int):
        dims = [dims]
    L.use("var_dims", "unary_math")
    v = L.assign(f"var_dims({L.tensor(x)}, {L.list_lit(dims)}, {flit(float(corr))}, {blit(bool(keep))})")
    return L.assign(f"unary_math[UM_SQRT]({v})")


@op(aten.argmax.default)
def _argmax(L, n):
    x = n.args[0]
    dim = arg(n, 1, "dim", None)
    keep = arg(n, 2, "keepdim", False)
    L.use("argmax")
    if dim is None:
        return L.assign(f"argmax_all({L.tensor(x)})")
    return L.assign(f"argmax_dim({L.tensor(x)}, {dim}, {blit(bool(keep))})")


@op(aten.max.dim)
def _max_dim(L, n):
    L.use("reduce")
    keep = arg(n, 2, "keepdim", False)
    return [L.assign(f"amax_dims({L.tensor(n.args[0])}, shp({n.args[1]}), {blit(bool(keep))})"), None]


# ================================================================== shape
def _reshape_to(L: Lowerer, X: str, shape_expr: str) -> str:
    if L.can_move(X):
        return L.assign(f"{X}^.reshaped({shape_expr})")
    L.use("reshape")
    return L.assign(f"reshape({X}, {shape_expr})")


@op(aten.view.default, aten.reshape.default, aten._unsafe_view.default)
def _view(L, n):
    return _reshape_to(L, L.tensor(n.args[0]), L.shape_lit(n.args[1] if not isinstance(n.args[1], Node) else L.meta_shape(n)))


def _reshape_meta(L, n):
    return _reshape_to(L, L.tensor(n.args[0]), L.shape_lit(L.meta_shape(n)))


for _t in (aten.flatten.using_ints, aten.unflatten.int, aten.squeeze.dim, aten.squeeze.dims,
           aten.squeeze.default, aten.unsqueeze.default, aten.view_as.default if hasattr(aten, "view_as") else None):
    if _t is not None:
        HANDLERS[_t] = _reshape_meta


@op(aten.permute.default)
def _permute(L, n):
    L.use("permute")
    return L.assign(f"permute({L.tensor(n.args[0])}, {L.list_lit(n.args[1])})")


@op(aten.transpose.int)
def _transpose(L, n):
    L.use("permute")
    return L.assign(f"transpose({L.tensor(n.args[0])}, {n.args[1]}, {n.args[2]})")


@op(aten.t.default, aten.numpy_T.default)
def _t(L, n):
    if L.meta_rank(n.args[0]) < 2:
        return L.tensor(n.args[0])
    L.use("permute")
    return L.assign(f"transpose({L.tensor(n.args[0])}, 0, 1)")


def _identity(L, n):
    return L.tensor(n.args[0])


for _t in (aten.clone.default, aten.contiguous.default, aten.alias.default, aten.detach.default,
           aten.dropout.default, aten.lift_fresh_copy.default, aten._to_copy.default,
           aten.to.dtype, aten.feature_dropout.default, aten.alpha_dropout.default):
    HANDLERS[_t] = _identity


@op(aten.select.int)
def _select(L, n):
    L.use("slice")
    return L.assign(f"select({L.tensor(n.args[0])}, {n.args[1]}, {L.int_expr(n.args[2])})")


@op(aten.slice.Tensor)
def _slice(L, n):
    x = n.args[0]
    dim = arg(n, 1, "dim", 0)
    start = arg(n, 2, "start", None)
    end = arg(n, 3, "end", None)
    step = arg(n, 4, "step", 1)
    start = 0 if start is None else start
    end = sys.maxsize if end is None else end
    if end == sys.maxsize and start == 0 and step == 1:
        return L.tensor(x)
    L.use("slice")
    return L.assign(
        f"slice_dim({L.tensor(x)}, {dim}, {L.int_expr(L.val(start))}, {L.int_expr(min(L.val(end), 2**62) if isinstance(L.val(end), int) else L.val(end))}, {step})"
    )


@op(aten.narrow.default)
def _narrow(L, n):
    x, dim, start, length = n.args
    L.use("slice")
    return L.assign(f"slice_dim({L.tensor(x)}, {dim}, {start}, {start} + {length}, 1)")


def _cat_values(L: Lowerer, n: Node, tensors, dim, stack=False):
    out_shape = L.meta_shape(n)
    rank = len(out_shape)
    d = norm_dim(dim, rank)
    L.use("cat")
    y = L.fresh()
    L.local_vars.add(y)
    L.emit(f"var {y} = Tensor({L.shape_lit(out_shape)})")
    off: Any = 0
    for t in tensors:
        T = L.tensor(t)
        if stack:
            L.use("reshape")
            ts = list(L.meta_shape(t))
            ts.insert(d, 1)
            T = _reshape_to(L, T, L.shape_lit(ts))
            size = 1
        else:
            size = L.meta_shape(t)[d]
        L.emit(f"cat_into({y}, {T}, {d}, {L.int_expr(off) if not isinstance(off, str) else off})")
        if isinstance(off, int) and isinstance(size, int):
            off = off + size
        else:
            off = f"({L.int_expr(off) if not isinstance(off, str) else off} + {L.int_expr(size)})"
    return y


@op(aten.cat.default)
def _cat(L, n):
    tensors = [t for t in n.args[0] if L.meta_shape(t) != [0]]
    return _cat_values(L, n, tensors, arg(n, 1, "dim", 0))


@op(aten.stack.default)
def _stack(L, n):
    return _cat_values(L, n, n.args[0], arg(n, 1, "dim", 0), stack=True)


@op(aten.split.Tensor, aten.split_with_sizes.default, aten.chunk.default)
def _split(L, n):
    x = n.args[0]
    L.use("slice")
    outs = []
    off = 0
    vals = n.meta["val"]
    dim = arg(n, 2, "dim", 0)
    d = norm_dim(dim, L.meta_rank(x))
    for v in vals:
        size = int(v.shape[d])
        outs.append(L.assign(f"slice_dim({L.tensor(x)}, {d}, {off}, {off + size}, 1)"))
        off += size
    return outs


@op(aten.unbind.int)
def _unbind(L, n):
    x = n.args[0]
    dim = arg(n, 1, "dim", 0)
    L.use("slice")
    count = int(L.meta_shape(x)[norm_dim(dim, L.meta_rank(x))])
    return [L.assign(f"select({L.tensor(x)}, {dim}, {i})") for i in range(count)]


@op(aten.expand.default)
def _expand_h(L, n):
    L.use("expand")
    return L.assign(f"expand({L.tensor(n.args[0])}, {L.shape_lit(n.args[1])})")


@op(aten.repeat.default)
def _repeat(L, n):
    L.use("repeat")
    return L.assign(f"repeat({L.tensor(n.args[0])}, {L.list_lit(n.args[1])})")


@op(aten.one_hot.default)
def _one_hot(L, n):
    x = n.args[0]
    nc = arg(n, 1, "num_classes", -1)
    if not isinstance(nc, int) or nc <= 0:
        nc = L.meta_shape(n)[-1]
    L.use("one_hot")
    return L.assign(f"one_hot({L.tensor(x)}, {L.int_expr(nc)})")


@op(aten.constant_pad_nd.default)
def _pad(L, n):
    x, pad = n.args[0], n.args[1]
    value = arg(n, 2, "value", 0.0)
    L.use("pad")
    return L.assign(f"constant_pad({L.tensor(x)}, {L.list_lit(pad)}, {flit(value)})")


@op(aten.pad.default)
def _pad2(L, n):
    mode = arg(n, 2, "mode", "constant")
    if mode != "constant":
        raise UnsupportedOp(f"pad mode {mode}")
    value = arg(n, 3, "value", None) or 0.0
    L.use("pad")
    return L.assign(f"constant_pad({L.tensor(n.args[0])}, {L.list_lit(n.args[1])}, {flit(value)})")


# ============================================================== embedding
@op(aten.embedding.default)
def _embedding(L, n):
    L.use("embedding")
    return L.assign(f"embedding({L.tensor(n.args[0])}, {L.tensor(n.args[1])})")


# ===================================================================== rnn
def _rnn(L: Lowerer, n: Node, kind: str):
    if kind == "gru":
        x, hx, params, has_bias, num_layers, _drop, train, bidir, batch_first = n.args
        h0, c0 = hx, None
    else:
        x, hxs, params, has_bias, num_layers, _drop, train, bidir, batch_first = n.args
        h0, c0 = hxs
    if train:
        raise UnsupportedOp("RNN in training mode")
    if not all(L.is_const(p) for p in params):
        raise UnsupportedOp("RNN weights must be constants")
    ndir = 2 if bidir else 1
    per = 4 if has_bias else 2
    xshape = L.meta_shape(x)
    batched = len(xshape) == 3
    L.use(kind, "permute", "cat")
    X = L.tensor(x)
    if not batched:
        L.use("reshape")
        X = L.assign(f"reshape({X}, {L.shape_lit([1] + list(xshape))})")
    elif not batch_first:
        X = L.assign(f"transpose({X}, 0, 1)")
    hshape = L.meta_shape(h0)
    H = int(hshape[-1])
    B = 1 if not batched else (xshape[0] if batch_first else xshape[1])
    T = xshape[0] if (not batched or not batch_first) else xshape[1]
    if not batched:
        T = xshape[0]
    H0 = L.tensor(h0)
    C0 = L.tensor(c0) if c0 is not None else None
    hn = L.fresh("hn")
    L.local_vars.add(hn)
    L.emit(f"var {hn} = Tensor({L.shape_lit([num_layers * ndir, B, H])})")
    cn = None
    if kind == "lstm":
        if len(params) // (num_layers * ndir) != per or (len(params) and L.meta_shape(params[1])[1] != H):
            raise UnsupportedOp("LSTM with proj_size")
        cn = L.fresh("cn")
        L.local_vars.add(cn)
        L.emit(f"var {cn} = Tensor({L.shape_lit([num_layers * ndir, B, H])})")
    inp = X
    for layer in range(num_layers):
        outs = []
        for d in range(ndir):
            base = (layer * ndir + d) * per
            wih = L.derived_weight(params[base], "^T", lambda t: t.t().contiguous())
            whh = L.derived_weight(params[base + 1], "^T", lambda t: t.t().contiguous())
            if has_bias:
                bih, bhh = L.tensor(params[base + 2]), L.tensor(params[base + 3])
            else:
                bih = bhh = wih
            off = f"{layer * ndir + d} * {L.int_expr(B)} * {H}"
            rev = blit(d == 1)
            if kind == "gru":
                outs.append(L.assign(
                    f"gru_layer({inp}, {H0}, {off}, {wih}, {whh}, {bih}, {bhh}, {blit(has_bias)}, {rev}, {hn}, {off})"))
            else:
                outs.append(L.assign(
                    f"lstm_layer({inp}, {H0}, {C0}, {off}, {wih}, {whh}, {bih}, {bhh}, {blit(has_bias)}, {rev}, {hn}, {cn})"))
        if ndir == 1:
            inp = outs[0]
        else:
            y = L.fresh()
            L.local_vars.add(y)
            L.emit(f"var {y} = Tensor({L.shape_lit([B, T, 2 * H])})")
            L.emit(f"cat_into({y}, {outs[0]}, 2, 0)")
            L.emit(f"cat_into({y}, {outs[1]}, 2, {H})")
            inp = y
    out = inp
    if not batched:
        L.use("reshape")
        out = L.assign(f"reshape({out}, {L.shape_lit([T, ndir * H])})")
        hn2 = L.assign(f"reshape({hn}, {L.shape_lit([num_layers * ndir, H])})")
        hn = hn2
        if cn is not None:
            cn = L.assign(f"reshape({cn}, {L.shape_lit([num_layers * ndir, H])})")
    elif not batch_first:
        out = L.assign(f"transpose({out}, 0, 1)")
    return [out, hn] if kind == "gru" else [out, hn, cn]


@op(aten.gru.input)
def _gru(L, n):
    return _rnn(L, n, "gru")


@op(aten.lstm.input)
def _lstm(L, n):
    return _rnn(L, n, "lstm")


# ================================================================= einsum
def _prod_expr(L: Lowerer, dims: list) -> str:
    if not dims:
        return "1"
    if all(isinstance(d, int) for d in dims):
        p = 1
        for d in dims:
            p *= int(d)
        return str(p)
    parts = [L.int_expr(d) for d in dims]
    return parts[0] if len(parts) == 1 else "(" + " * ".join(parts) + ")"


def _parse_einsum(eq: str, ranks: list[int]) -> tuple[list[list[str]], list[str]]:
    eq = eq.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1)
        explicit = True
    else:
        lhs, rhs = eq, ""
        explicit = False
    raw_ins = lhs.split(",")
    if len(raw_ins) != len(ranks):
        raise UnsupportedOp(f"einsum operand count mismatch: {eq!r} vs {len(ranks)} tensors")
    ell_nd = 0
    for s, rk in zip(raw_ins, ranks):
        if "..." in s:
            ell_nd = max(ell_nd, rk - (len(s) - 3))
    ell_labels = [f"__e{k}" for k in range(ell_nd)]

    def expand_sub(s: str, rk: int | None) -> list[str]:
        if "..." not in s:
            return list(s)
        pre, post = s.split("...", 1)
        n_here = ell_nd if rk is None else (rk - len(pre) - len(post))
        if n_here < 0:
            raise UnsupportedOp(f"einsum subscript {s!r} exceeds tensor rank {rk}")
        # Right-align ellipsis labels for NumPy/PyTorch batch broadcasting.
        return list(pre) + ell_labels[ell_nd - n_here :] + list(post)

    in_subs = [expand_sub(s, rk) for s, rk in zip(raw_ins, ranks)]
    if explicit:
        out_sub = expand_sub(rhs, None)
    else:
        counts: dict[str, int] = {}
        for sub in in_subs:
            for c in sub:
                counts[c] = counts.get(c, 0) + 1
        non_ell = sorted(c for c, cnt in counts.items() if cnt == 1 and c not in ell_labels)
        out_sub = list(ell_labels) + non_ell
    return in_subs, out_sub


@op(aten.einsum.default)
def _einsum(L: Lowerer, n: Node):
    eq = n.args[0]
    tensors = list(n.args[1])
    if len(tensors) not in (1, 2):
        raise UnsupportedOp(f"einsum supports 1 or 2 operands, got {len(tensors)} ({eq!r})")
    ranks = [L.meta_rank(t) for t in tensors]
    in_subs, out_sub = _parse_einsum(eq, ranks)

    if len(tensors) == 1:
        sub0 = in_subs[0]
        if len(set(sub0)) != len(sub0):
            raise UnsupportedOp(f"einsum diagonal/trace not supported: {eq!r}")
        cur = L.tensor(tensors[0])
        red_dims = [i for i, c in enumerate(sub0) if c not in out_sub]
        if red_dims:
            L.use("reduce")
            cur = L.assign(f"sum_dims({cur}, {L.list_lit(red_dims)}, False)")
            sub0 = [c for c in sub0 if c in out_sub]
        if sub0 != out_sub:
            perm = [sub0.index(c) for c in out_sub]
            L.use("permute")
            cur = L.assign(f"permute({cur}, {L.list_lit(perm)})")
        return cur

    sub_a, sub_b = in_subs[0], in_subs[1]
    if len(set(sub_a)) != len(sub_a) or len(set(sub_b)) != len(sub_b):
        raise UnsupportedOp(f"einsum repeated axis within single operand not supported: {eq!r}")

    A, B = L.tensor(tensors[0]), L.tensor(tensors[1])
    sa, sb = list(L.meta_shape(tensors[0])), list(L.meta_shape(tensors[1]))
    a_owned, b_owned = False, False

    # Reduce axes exclusive to one operand that do not appear in the output.
    red_a = [i for i, c in enumerate(sub_a) if c not in sub_b and c not in out_sub]
    if red_a:
        L.use("reduce")
        A = L.assign(f"sum_dims({A}, {L.list_lit(red_a)}, False)")
        sub_a = [c for i, c in enumerate(sub_a) if i not in red_a]
        sa = [d for i, d in enumerate(sa) if i not in red_a]
        a_owned = True
    red_b = [i for i, c in enumerate(sub_b) if c not in sub_a and c not in out_sub]
    if red_b:
        L.use("reduce")
        B = L.assign(f"sum_dims({B}, {L.list_lit(red_b)}, False)")
        sub_b = [c for i, c in enumerate(sub_b) if i not in red_b]
        sb = [d for i, d in enumerate(sb) if i not in red_b]
        b_owned = True

    set_a, set_b, set_out = set(sub_a), set(sub_b), set(out_sub)
    batch = [c for c in sub_a if c in set_b and c in set_out]
    contract = [c for c in sub_a if c in set_b and c not in set_out]
    free_a = [c for c in sub_a if c not in set_b]
    free_b = [c for c in sub_b if c not in set_a]

    if set_out != set(batch) | set(free_a) | set(free_b):
        raise UnsupportedOp(f"invalid einsum output axes in {eq!r}")

    dim_a = {c: d for c, d in zip(sub_a, sa)}
    dim_b = {c: d for c, d in zip(sub_b, sb)}

    order_a = batch + free_a + contract
    order_b = batch + contract + free_b
    if sub_a != order_a:
        L.use("permute")
        A = L.assign(f"permute({A}, {L.list_lit([sub_a.index(c) for c in order_a])})")
        a_owned = True
    if sub_b != order_b:
        L.use("permute")
        B = L.assign(f"permute({B}, {L.list_lit([sub_b.index(c) for c in order_b])})")
        b_owned = True

    # Broadcast any size-1 batch or contracted dims across operands.
    shared_dim: dict[str, Any] = {}
    for c in batch + contract:
        da, db = dim_a[c], dim_b[c]
        shared_dim[c] = db if (isinstance(da, int) and da == 1) else da

    target_a_dims = [shared_dim[c] for c in batch] + [dim_a[c] for c in free_a] + [shared_dim[c] for c in contract]
    cur_a_dims = [dim_a[c] for c in order_a]
    if cur_a_dims != target_a_dims:
        L.use("expand")
        A = L.assign(f"expand({A}, {L.shape_lit(target_a_dims)})")
        a_owned = True

    target_b_dims = [shared_dim[c] for c in batch] + [shared_dim[c] for c in contract] + [dim_b[c] for c in free_b]
    cur_b_dims = [dim_b[c] for c in order_b]
    if cur_b_dims != target_b_dims:
        L.use("expand")
        B = L.assign(f"expand({B}, {L.shape_lit(target_b_dims)})")
        b_owned = True

    fa_expr = _prod_expr(L, [dim_a[c] for c in free_a])
    fb_expr = _prod_expr(L, [dim_b[c] for c in free_b])
    k_expr = _prod_expr(L, [shared_dim[c] for c in contract])

    same_input = (A == B)

    def _rshp(var: str, owned: bool, shape_code: str) -> str:
        if owned:
            return L.assign(f"{var}^.reshaped({shape_code})")
        if same_input:
            L.use("reshape")
            return L.assign(f"reshape({var}, {shape_code})")
        return _reshape_to(L, var, shape_code)

    if not batch:
        A2 = _rshp(A, a_owned, f"shp({fa_expr}, {k_expr})")
        B2 = _rshp(B, b_owned, f"shp({k_expr}, {fb_expr})")
        L.use("mm")
        Y = L.assign(f"mm({A2}, {B2})")
    else:
        b_expr = _prod_expr(L, [shared_dim[c] for c in batch])
        A3 = _rshp(A, a_owned, f"shp({b_expr}, {fa_expr}, {k_expr})")
        B3 = _rshp(B, b_owned, f"shp({b_expr}, {k_expr}, {fb_expr})")
        L.use("bmm")
        Y = L.assign(f"bmm({A3}, {B3})")

    cur_order = batch + free_a + free_b
    cur_dims = [shared_dim[c] for c in batch] + [dim_a[c] for c in free_a] + [dim_b[c] for c in free_b]
    Y = L.assign(f"{Y}^.reshaped({L.shape_lit(cur_dims)})")
    if cur_order != out_sub:
        perm = [cur_order.index(c) for c in out_sub]
        L.use("permute")
        Y = L.assign(f"permute({Y}, {L.list_lit(perm)})")
    return Y


# =============================================================== attention
@op(aten.scaled_dot_product_attention.default)
def _sdpa(L, n):
    q, k, v = n.args[:3]
    mask = arg(n, 3, "attn_mask")
    dropout = arg(n, 4, "dropout_p", 0.0)
    causal = arg(n, 5, "is_causal", False)
    scale = n.kwargs.get("scale", arg(n, 6, "scale"))
    if dropout:
        raise UnsupportedOp("sdpa dropout")
    if n.kwargs.get("enable_gqa", False):
        raise UnsupportedOp("sdpa enable_gqa")
    E = int(L.meta_shape(q)[-1])
    if scale is None:
        scale = 1.0 / math.sqrt(E)
    L.use("sdpa")
    if mask is None:
        return L.assign(f"sdpa({L.tensor(q)}, {L.tensor(k)}, {L.tensor(v)}, {flit(scale)}, {blit(bool(causal))})")
    mask_val = mask.meta.get("val") if isinstance(mask, Node) else None
    is_bool = mask_val is not None and mask_val.dtype == torch.bool
    if is_bool:
        if L.is_const(mask):
            M = L.derived_weight(mask, "_attn", lambda t: torch.where(t.bool(), 0.0, float("-inf")))
        else:
            M = L.assign(f"bool_to_attn_mask({L.tensor(mask)})")
    else:
        M = L.tensor(mask)
    return L.assign(
        f"sdpa_masked({L.tensor(q)}, {L.tensor(k)}, {L.tensor(v)}, {M}, {flit(scale)}, {blit(bool(causal))})"
    )


# ================================================================ pooling
@op(aten.max_pool2d.default, aten.max_pool2d_with_indices.default)
def _maxpool2d(L, n):
    x, k = n.args[0], _expand(n.args[1], 2)
    s = _expand(arg(n, 2, "stride", []) or k, 2)
    p = _expand(arg(n, 3, "padding", 0), 2)
    dil = _expand(arg(n, 4, "dilation", 1), 2)
    if arg(n, 5, "ceil_mode", False) or dil != [1, 1]:
        raise UnsupportedOp("max_pool2d ceil_mode/dilation")
    L.use("pool2d")
    r = L.assign(f"max_pool2d({L.tensor(x)}, {k[0]}, {k[1]}, {s[0]}, {s[1]}, {p[0]}, {p[1]})")
    return [r, None] if n.target == aten.max_pool2d_with_indices.default else r


@op(aten.avg_pool2d.default)
def _avgpool2d(L, n):
    x, k = n.args[0], _expand(n.args[1], 2)
    s = _expand(arg(n, 2, "stride", []) or k, 2)
    p = _expand(arg(n, 3, "padding", 0), 2)
    if arg(n, 4, "ceil_mode", False) or arg(n, 6, "divisor_override") is not None:
        raise UnsupportedOp("avg_pool2d ceil_mode/divisor_override")
    cip = arg(n, 5, "count_include_pad", True)
    L.use("pool2d")
    return L.assign(f"avg_pool2d({L.tensor(x)}, {k[0]}, {k[1]}, {s[0]}, {s[1]}, {p[0]}, {p[1]}, {blit(cip)})")


@op(aten.max_pool1d.default)
def _maxpool1d(L, n):
    x, k = n.args[0], _expand(n.args[1], 1)[0]
    s = (_expand(arg(n, 2, "stride", []) or [k], 1))[0]
    p = _expand(arg(n, 3, "padding", 0), 1)[0]
    if arg(n, 5, "ceil_mode", False) or _expand(arg(n, 4, "dilation", 1), 1)[0] != 1:
        raise UnsupportedOp("max_pool1d ceil_mode/dilation")
    L.use("pool2d")
    return L.assign(f"max_pool1d({L.tensor(x)}, {k}, {s}, {p})")


@op(aten.avg_pool1d.default)
def _avgpool1d(L, n):
    x, k = n.args[0], _expand(n.args[1], 1)[0]
    s = (_expand(arg(n, 2, "stride", []) or [k], 1))[0]
    p = _expand(arg(n, 3, "padding", 0), 1)[0]
    if arg(n, 4, "ceil_mode", False):
        raise UnsupportedOp("avg_pool1d ceil_mode")
    L.use("pool2d")
    return L.assign(f"avg_pool1d({L.tensor(x)}, {k}, {s}, {p}, {blit(arg(n, 5, 'count_include_pad', True))})")


@op(aten.adaptive_avg_pool2d.default, aten._adaptive_avg_pool2d.default)
def _aap2d(L, n):
    o = _expand(n.args[1], 2)
    L.use("adaptive_avg_pool2d")
    return L.assign(f"adaptive_avg_pool2d({L.tensor(n.args[0])}, {o[0]}, {o[1]})")


@op(aten.adaptive_avg_pool1d.default)
def _aap1d(L, n):
    o = _expand(n.args[1], 1)[0]
    L.use("adaptive_avg_pool2d", "reshape")
    X = L.tensor(n.args[0])
    s = L.meta_shape(n.args[0])
    x4 = L.assign(f"reshape({X}, {L.shape_lit([s[0], s[1], 1, s[2]])})")
    y = L.assign(f"adaptive_avg_pool2d({x4}, 1, {o})")
    return L.assign(f"{y}^.reshaped({L.shape_lit(L.meta_shape(n))})")


# ================================================================ creation
@op(aten.zeros.default, aten.new_zeros.default, aten.zeros_like.default)
def _zeros(L, n):
    return L.assign(f"Tensor.zeros({L.shape_lit(L.meta_shape(n))})")


@op(aten.ones.default, aten.new_ones.default, aten.ones_like.default)
def _ones(L, n):
    return L.assign(f"Tensor.full({L.shape_lit(L.meta_shape(n))}, 1.0)")


@op(aten.full.default, aten.new_full.default, aten.full_like.default)
def _full(L, n):
    v = n.args[1] if n.target != aten.new_full.default else n.args[2]
    return L.assign(f"Tensor.full({L.shape_lit(L.meta_shape(n))}, {flit(v)})")


@op(aten.scalar_tensor.default)
def _scalar_tensor(L, n):
    return L.assign(f"Tensor.full(shp(), {flit(n.args[0])})")


CREATION_OPS = {
    aten.zeros.default, aten.ones.default, aten.full.default, aten.new_zeros.default,
    aten.new_ones.default, aten.new_full.default, aten.zeros_like.default,
    aten.ones_like.default, aten.full_like.default, aten.scalar_tensor.default,
}


# =========================================================== symbolic ints
@op(aten.sym_size.int)
def _sym_size(L, n):
    return f"{L.tensor(n.args[0])}.dim({n.args[1]})"


@op(operator.mul, operator.add, operator.sub, operator.floordiv)
def _sym_arith(L, n):
    sym = {operator.mul: "*", operator.add: "+", operator.sub: "-", operator.floordiv: "//"}[n.target]
    a, b = (L.int_expr(L.val(x)) for x in n.args)
    return f"({a} {sym} {b})"


SKIP_OPS = {
    aten._assert_scalar.default, aten.sym_constrain_range_for_size.default,
    aten._assert_tensor_metadata.default,
} | ({aten.sym_constrain_range.default} if hasattr(aten, "sym_constrain_range") else set())


# ======================================================= mojo_torch custom ops
from . import rnn_ops as _rnn_ops  # noqa: E402  (registers mojo_torch::rnn_layer)


@op(torch.ops.mojo_torch.rnn_layer.default)
def _rnn_layer(L, n):
    x, h0, c0, w_ih, w_hh, b_ih, b_hh, kind, reverse, has_bias = n.args
    if not (L.is_const(w_ih) and L.is_const(w_hh)):
        raise UnsupportedOp("RNN weights must be constants")
    B = L.meta_shape(x)[0]
    H = int(L.meta_shape(w_hh)[1])
    wih = L.derived_weight(w_ih, "^T", lambda t: t.t().contiguous())
    whh = L.derived_weight(w_hh, "^T", lambda t: t.t().contiguous())
    X, H0 = L.tensor(x), L.tensor(h0)
    if has_bias:
        bih, bhh = L.tensor(b_ih), L.tensor(b_hh)
    else:
        bih = bhh = wih
    hn = L.fresh("hn")
    L.local_vars.add(hn)
    L.emit(f"var {hn} = Tensor({L.shape_lit([B, H])})")
    if kind == _rnn_ops.GRU:
        L.use("gru")
        out = L.assign(f"gru_layer({X}, {H0}, 0, {wih}, {whh}, {bih}, {bhh}, {blit(has_bias)}, {blit(reverse)}, {hn}, 0)")
        return [out, hn, None]
    L.use("lstm")
    cn = L.fresh("cn")
    L.local_vars.add(cn)
    L.emit(f"var {cn} = Tensor({L.shape_lit([B, H])})")
    out = L.assign(f"lstm_layer({X}, {H0}, {L.tensor(c0)}, 0, {wih}, {whh}, {bih}, {bhh}, {blit(has_bias)}, {blit(reverse)}, {hn}, {cn})")
    return [out, hn, cn]
