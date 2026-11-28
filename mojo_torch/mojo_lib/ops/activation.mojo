# Pointwise activations (SIMD + vectorize).
from std.algorithm.functional import vectorize
from std.sys import simd_width_of
from std.math import exp, tanh, erf, log, log1p
from tensor import Tensor, FPtr

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op unary_map
comptime ACT_RELU = 0
comptime ACT_GELU = 1
comptime ACT_GELU_TANH = 2
comptime ACT_SILU = 3
comptime ACT_TANH = 4
comptime ACT_SIGMOID = 5
comptime ACT_ELU = 6
comptime ACT_SOFTPLUS = 7
comptime ACT_HARDSIGMOID = 8
comptime ACT_HARDSWISH = 9
comptime ACT_MISH = 10


@inline(.always)
def _act[OP: Int, w: Int](v: SIMD[F32, w], p: Float32) -> SIMD[F32, w]:
    comptime if OP == ACT_RELU:
        return max(v, SIMD[F32, w](0))
    elif OP == ACT_GELU:
        return 0.5 * v * (1.0 + erf(v * 0.7071067811865476))
    elif OP == ACT_GELU_TANH:
        return 0.5 * v * (1.0 + tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))
    elif OP == ACT_SILU:
        return v / (1.0 + exp(-v))
    elif OP == ACT_TANH:
        return tanh(v)
    elif OP == ACT_SIGMOID:
        return 1.0 / (1.0 + exp(-v))
    elif OP == ACT_ELU:
        return v.gt(0).select(v, SIMD[F32, w](p) * (exp(v) - 1.0))
    elif OP == ACT_SOFTPLUS:
        # PyTorch softplus with beta=1, threshold=20
        return v.gt(20).select(v, log1p(exp(v)))
    elif OP == ACT_HARDSIGMOID:
        return min(max(v / 6.0 + 0.5, SIMD[F32, w](0)), SIMD[F32, w](1))
    elif OP == ACT_HARDSWISH:
        return v * min(max(v + 3.0, SIMD[F32, w](0)), SIMD[F32, w](6)) / 6.0
    else:
        var sp = v.gt(20).select(v, log1p(exp(v)))
        return v * tanh(sp)


def unary_map[OP: Int](x: Tensor, p: Float32 = 0) -> Tensor:
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data
    var pp = p

    def body[width: Int](i: Int) {imm}:
        yp.unsafe_store(i, _act[OP, width](xp.unsafe_load[width=width](i), pp))

    vectorize[SW](x.numel, body)
    return y^


# @op relu deps=unary_map
def relu(x: Tensor) -> Tensor:
    return unary_map[ACT_RELU](x)


# @op gelu deps=unary_map
def gelu(x: Tensor) -> Tensor:
    return unary_map[ACT_GELU](x)


def gelu_tanh(x: Tensor) -> Tensor:
    return unary_map[ACT_GELU_TANH](x)


# @op silu deps=unary_map
def silu(x: Tensor) -> Tensor:
    return unary_map[ACT_SILU](x)


def mish(x: Tensor) -> Tensor:
    return unary_map[ACT_MISH](x)


# @op tanh_ deps=unary_map
def tanh_(x: Tensor) -> Tensor:
    return unary_map[ACT_TANH](x)


# @op sigmoid deps=unary_map
def sigmoid(x: Tensor) -> Tensor:
    return unary_map[ACT_SIGMOID](x)


# @op elu deps=unary_map
def elu(x: Tensor, alpha: Float32) -> Tensor:
    return unary_map[ACT_ELU](x, alpha)


# @op softplus deps=unary_map
def softplus(x: Tensor) -> Tensor:
    return unary_map[ACT_SOFTPLUS](x)


# @op hardswish deps=unary_map
def hardsigmoid(x: Tensor) -> Tensor:
    return unary_map[ACT_HARDSIGMOID](x)


def hardswish(x: Tensor) -> Tensor:
    return unary_map[ACT_HARDSWISH](x)


# @op leaky_relu
def leaky_relu(x: Tensor, slope_in: Float32) -> Tensor:
    var slope = slope_in
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        yp.unsafe_store(i, v.gt(0).select(v, v * slope))

    vectorize[SW](x.numel, body)
    return y^


# @op clamp
def clamp(x: Tensor, lo_in: Float32, hi_in: Float32) -> Tensor:
    """Also implements hardtanh / relu6. Use +-inf for a missing bound."""
    var lo = lo_in
    var hi = hi_in
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        yp.unsafe_store(
            i, min(max(v, SIMD[F32, width](lo)), SIMD[F32, width](hi))
        )

    vectorize[SW](x.numel, body)
    return y^
