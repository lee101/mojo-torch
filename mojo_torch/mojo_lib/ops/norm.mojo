# Normalisation layers (inference): layer_norm, rms_norm, batch_norm, group_norm.
from std.sys import simd_width_of
from std.math import sqrt
from tensor import Tensor, FPtr

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op layer_norm
def _row_stats(xp: FPtr, D: Int) -> Tuple[Float32, Float32]:
    """Two-pass mean / biased variance of a row."""
    var sv = SIMD[F32, SW](0)
    var j = 0
    while j + SW <= D:
        sv += xp.unsafe_load[width=SW](j)
        j += SW
    var s = sv.reduce_add()
    while j < D:
        s += xp[unsafe_offset=j]
        j += 1
    var mean = s / Float32(D)
    var vv = SIMD[F32, SW](0)
    j = 0
    while j + SW <= D:
        var c = xp.unsafe_load[width=SW](j) - mean
        vv += c * c
        j += SW
    var v = vv.reduce_add()
    while j < D:
        var c = xp[unsafe_offset=j] - mean
        v += c * c
        j += 1
    return (mean, v / Float32(D))


def layer_norm(
    x: Tensor, D: Int, w: Tensor, b: Tensor, has_affine: Bool, eps: Float32
) -> Tensor:
    """Normalise over the trailing D elements (prod of normalized_shape)."""
    var y = Tensor(x.shape)
    var rows = x.numel // D
    for r in range(rows):
        var xp = x.data.unsafe_offset(r * D)
        var yp = y.data.unsafe_offset(r * D)
        var st = _row_stats(xp, D)
        var mean = st[0]
        var rstd = 1.0 / sqrt(st[1] + eps)
        var j = 0
        if has_affine:
            while j + SW <= D:
                var v = (xp.unsafe_load[width=SW](j) - mean) * rstd
                yp.unsafe_store(
                    j,
                    v.fma(w.data.unsafe_load[width=SW](j), b.data.unsafe_load[width=SW](j)),
                )
                j += SW
            while j < D:
                yp[unsafe_offset=j] = (xp[unsafe_offset=j] - mean) * rstd * w.get(j) + b.get(j)
                j += 1
        else:
            var mv = SIMD[F32, SW](mean)
            var rv = SIMD[F32, SW](rstd)
            while j + SW <= D:
                yp.unsafe_store(j, (xp.unsafe_load[width=SW](j) - mv) * rv)
                j += SW
            while j < D:
                yp[unsafe_offset=j] = (xp[unsafe_offset=j] - mean) * rstd
                j += 1
    return y^


# @op rms_norm
def rms_norm(x: Tensor, D: Int, w: Tensor, has_weight: Bool, eps: Float32) -> Tensor:
    var y = Tensor(x.shape)
    var rows = x.numel // D
    for r in range(rows):
        var xp = x.data.unsafe_offset(r * D)
        var yp = y.data.unsafe_offset(r * D)
        var sv = SIMD[F32, SW](0)
        var j = 0
        while j + SW <= D:
            var v = xp.unsafe_load[width=SW](j)
            sv = v.fma(v, sv)
            j += SW
        var s = sv.reduce_add()
        while j < D:
            var v = xp[unsafe_offset=j]
            s += v * v
            j += 1
        var rr = 1.0 / sqrt(s / Float32(D) + eps)
        var rrv = SIMD[F32, SW](rr)
        j = 0
        if has_weight:
            while j + SW <= D:
                yp.unsafe_store(
                    j,
                    xp.unsafe_load[width=SW](j) * rrv * w.data.unsafe_load[width=SW](j),
                )
                j += SW
            while j < D:
                yp[unsafe_offset=j] = xp[unsafe_offset=j] * rr * w.get(j)
                j += 1
        else:
            while j + SW <= D:
                yp.unsafe_store(j, xp.unsafe_load[width=SW](j) * rrv)
                j += SW
            while j < D:
                yp[unsafe_offset=j] = xp[unsafe_offset=j] * rr
                j += 1
    return y^


# @op batch_norm
def batch_norm(
    x: Tensor,
    w: Tensor,
    b: Tensor,
    mean: Tensor,
    var_: Tensor,
    has_affine: Bool,
    eps: Float32,
) -> Tensor:
    """Inference batch norm over channel dim 1 of [N, C, *]."""
    var N = x.shape[0]
    var C = x.shape[1]
    var inner = x.numel // (N * C)
    var y = Tensor(x.shape)
    for c in range(C):
        var scale = 1.0 / sqrt(var_.get(c) + eps)
        var shift = -mean.get(c) * scale
        if has_affine:
            scale *= w.get(c)
            shift = shift * w.get(c) + b.get(c)
        for n in range(N):
            var xp = x.data.unsafe_offset((n * C + c) * inner)
            var yp = y.data.unsafe_offset((n * C + c) * inner)
            var j = 0
            while j + SW <= inner:
                yp.unsafe_store(
                    j,
                    xp.unsafe_load[width=SW](j).fma(SIMD[F32, SW](scale), SIMD[F32, SW](shift)),
                )
                j += SW
            while j < inner:
                yp[unsafe_offset=j] = xp[unsafe_offset=j] * scale + shift
                j += 1
    return y^


# @op group_norm deps=layer_norm
def group_norm(
    x: Tensor, groups: Int, w: Tensor, b: Tensor, has_affine: Bool, eps: Float32
) -> Tensor:
    var N = x.shape[0]
    var C = x.shape[1]
    var inner = x.numel // (N * C)
    var cg = C // groups
    var D = cg * inner
    var y = Tensor(x.shape)
    for n in range(N):
        for g in range(groups):
            var off = (n * C + g * cg) * inner
            var st = _row_stats(x.data.unsafe_offset(off), D)
            var rstd = 1.0 / sqrt(st[1] + eps)
            for c in range(cg):
                var ch = g * cg + c
                var sc = rstd
                var sh = -st[0] * rstd
                if has_affine:
                    sc *= w.get(ch)
                    sh = sh * w.get(ch) + b.get(ch)
                for j in range(inner):
                    var k = off + c * inner + j
                    y.data[unsafe_offset=k] = x.data[unsafe_offset=k] * sc + sh
    return y^
