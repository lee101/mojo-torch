# Reductions over one or more dims (sum, mean, amax, amin, var, argmax).
from std.algorithm.functional import vectorize
from std.sys import simd_width_of
from std.utils.numerics import nan
from tensor import Tensor, FPtr, norm_dim, shp

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op reduce deps=permute
comptime RED_SUM = 0
comptime RED_MEAN = 1
comptime RED_MAX = 2
comptime RED_MIN = 3


def _reduce_block[
    OP: Int
](x: FPtr, y: FPtr, outer: Int, red: Int, inner: Int):
    """x viewed as [outer, red, inner] -> y [outer, inner]."""
    for o in range(outer):
        var yo = y.unsafe_offset(o * inner)
        var xo = x.unsafe_offset(o * red * inner)
        if inner == 1:
            var accv = SIMD[F32, SW](0)
            var acc: Float32 = 0
            comptime if OP == RED_MAX:
                accv = SIMD[F32, SW](Float32.MIN)
                acc = Float32.MIN
            elif OP == RED_MIN:
                accv = SIMD[F32, SW](Float32.MAX)
                acc = Float32.MAX
            var r = 0
            while r + SW <= red:
                var v = xo.unsafe_load[width=SW](r)
                comptime if OP == RED_MAX:
                    accv = max(accv, v)
                elif OP == RED_MIN:
                    accv = min(accv, v)
                else:
                    accv += v
                r += SW
            comptime if OP == RED_MAX:
                acc = max(acc, accv.reduce_max())
            elif OP == RED_MIN:
                acc = min(acc, accv.reduce_min())
            else:
                acc = accv.reduce_add()
            while r < red:
                var v = xo[unsafe_offset=r]
                comptime if OP == RED_MAX:
                    acc = max(acc, v)
                elif OP == RED_MIN:
                    acc = min(acc, v)
                else:
                    acc += v
                r += 1
            comptime if OP == RED_MEAN:
                acc /= Float32(red)
            yo[unsafe_offset=0] = acc
        else:
            for i in range(inner):
                yo[unsafe_offset=i] = xo[unsafe_offset=i]
            for r in range(1, red):
                var xr = xo.unsafe_offset(r * inner)

                def body[width: Int](i: Int) {imm}:
                    var a = yo.unsafe_load[width=width](i)
                    var b = xr.unsafe_load[width=width](i)
                    comptime if OP == RED_MAX:
                        yo.unsafe_store(i, max(a, b))
                    elif OP == RED_MIN:
                        yo.unsafe_store(i, min(a, b))
                    else:
                        yo.unsafe_store(i, a + b)

                vectorize[SW](inner, body)
            comptime if OP == RED_MEAN:
                var s = 1.0 / Float32(red)
                for i in range(inner):
                    yo[unsafe_offset=i] = yo[unsafe_offset=i] * s


def reduce_dims[OP: Int](x: Tensor, dims: List[Int], keepdim: Bool) -> Tensor:
    var r = x.rank()
    if r == 0:
        var y0 = Tensor(List[Int]())
        y0.set(0, x.get(0))
        return y0^
    var is_red = List[Bool](length=r, fill=False)
    for d in dims:
        is_red[norm_dim(d, r)] = True
    if len(dims) == 0:
        for i in range(r):
            is_red[i] = True
    var oshape = List[Int]()
    for i in range(r):
        if is_red[i]:
            if keepdim:
                oshape.append(1)
        else:
            oshape.append(x.shape[i])
    # are the reduced dims one contiguous range?
    var first = -1
    var last = -1
    for i in range(r):
        if is_red[i]:
            if first < 0:
                first = i
            last = i
    if first < 0:
        return x.copy()
    var contiguous = True
    for i in range(first, last + 1):
        if not is_red[i]:
            contiguous = False
    var y = Tensor(oshape)
    if contiguous:
        var outer = 1
        var red = 1
        var inner = 1
        for i in range(r):
            if i < first:
                outer *= x.shape[i]
            elif i <= last:
                red *= x.shape[i]
            else:
                inner *= x.shape[i]
        _reduce_block[OP](x.data, y.data, outer, red, inner)
        return y^
    # general case: move reduced dims to the end, then reduce the tail
    var perm = List[Int]()
    var red = 1
    for i in range(r):
        if not is_red[i]:
            perm.append(i)
    for i in range(r):
        if is_red[i]:
            perm.append(i)
            red *= x.shape[i]
    var xt = permute(x, perm)
    _reduce_block[OP](xt.data, y.data, x.numel // red, red, 1)
    _ = xt^
    return y^


def sum_dims(x: Tensor, dims: List[Int], keepdim: Bool) -> Tensor:
    return reduce_dims[RED_SUM](x, dims, keepdim)


def mean_dims(x: Tensor, dims: List[Int], keepdim: Bool) -> Tensor:
    return reduce_dims[RED_MEAN](x, dims, keepdim)


def amax_dims(x: Tensor, dims: List[Int], keepdim: Bool) -> Tensor:
    return reduce_dims[RED_MAX](x, dims, keepdim)


def amin_dims(x: Tensor, dims: List[Int], keepdim: Bool) -> Tensor:
    return reduce_dims[RED_MIN](x, dims, keepdim)


# @op var_dims deps=permute
def _var_block(x: FPtr, y: FPtr, outer: Int, red: Int, inner: Int, correction: Float32):
    """Two-pass variance over [outer, red, inner] -> [outer, inner]."""
    var denom = Float32(red) - correction
    var inv_red = 1.0 / Float32(red)
    if inner == 1:
        for o in range(outer):
            var xo = x.unsafe_offset(o * red)
            var sv = SIMD[F32, SW](0)
            var r = 0
            while r + SW <= red:
                sv += xo.unsafe_load[width=SW](r)
                r += SW
            var s = sv.reduce_add()
            while r < red:
                s += xo[unsafe_offset=r]
                r += 1
            var mean = s * inv_red
            var vv = SIMD[F32, SW](0)
            var mv = SIMD[F32, SW](mean)
            r = 0
            while r + SW <= red:
                var diff = xo.unsafe_load[width=SW](r) - mv
                vv = diff.fma(diff, vv)
                r += SW
            var ss = vv.reduce_add()
            while r < red:
                var diff = xo[unsafe_offset=r] - mean
                ss += diff * diff
                r += 1
            y[unsafe_offset=o] = ss / denom if denom > 0.0 else nan[F32]()
    else:
        var mu = Tensor(shp(inner))
        for o in range(outer):
            var xo = x.unsafe_offset(o * red * inner)
            var yo = y.unsafe_offset(o * inner)
            for i in range(inner):
                mu.data[unsafe_offset=i] = xo[unsafe_offset=i]
            for r in range(1, red):
                var xr = xo.unsafe_offset(r * inner)
                var mp = mu.data

                def add_body[width: Int](i: Int) {imm}:
                    mp.unsafe_store(
                        i, mp.unsafe_load[width=width](i) + xr.unsafe_load[width=width](i)
                    )

                vectorize[SW](inner, add_body)
            for i in range(inner):
                mu.data[unsafe_offset=i] = mu.data[unsafe_offset=i] * inv_red
                yo[unsafe_offset=i] = 0.0
            for r in range(red):
                var xr = xo.unsafe_offset(r * inner)
                var mp = mu.data

                def sq_body[width: Int](i: Int) {imm}:
                    var diff = xr.unsafe_load[width=width](i) - mp.unsafe_load[width=width](i)
                    yo.unsafe_store(i, diff.fma(diff, yo.unsafe_load[width=width](i)))

                vectorize[SW](inner, sq_body)
            if denom > 0.0:
                var inv_d = 1.0 / denom
                for i in range(inner):
                    yo[unsafe_offset=i] = yo[unsafe_offset=i] * inv_d
            else:
                for i in range(inner):
                    yo[unsafe_offset=i] = nan[F32]()
        _ = mu^


def var_dims(x: Tensor, dims: List[Int], correction: Float32, keepdim: Bool) -> Tensor:
    """Variance over `dims` with Bessel `correction` (1.0=unbiased, 0.0=biased)."""
    var r = x.rank()
    if r == 0:
        var y0 = Tensor(List[Int]())
        var denom = Float32(1.0) - correction
        y0.set(0, Float32(0.0) if denom > 0.0 else nan[F32]())
        return y0^
    var is_red = List[Bool](length=r, fill=False)
    for d in dims:
        is_red[norm_dim(d, r)] = True
    if len(dims) == 0:
        for i in range(r):
            is_red[i] = True
    var oshape = List[Int]()
    for i in range(r):
        if is_red[i]:
            if keepdim:
                oshape.append(1)
        else:
            oshape.append(x.shape[i])
    var first = -1
    var last = -1
    for i in range(r):
        if is_red[i]:
            if first < 0:
                first = i
            last = i
    if first < 0:
        return Tensor.zeros(x.shape)
    var contiguous = True
    for i in range(first, last + 1):
        if not is_red[i]:
            contiguous = False
    var y = Tensor(oshape)
    if contiguous:
        var outer = 1
        var red = 1
        var inner = 1
        for i in range(r):
            if i < first:
                outer *= x.shape[i]
            elif i <= last:
                red *= x.shape[i]
            else:
                inner *= x.shape[i]
        _var_block(x.data, y.data, outer, red, inner, correction)
        return y^
    var perm = List[Int]()
    var red = 1
    for i in range(r):
        if not is_red[i]:
            perm.append(i)
    for i in range(r):
        if is_red[i]:
            perm.append(i)
            red *= x.shape[i]
    var xt = permute(x, perm)
    _var_block(xt.data, y.data, x.numel // red, red, 1, correction)
    _ = xt^
    return y^


# @op argmax
def argmax_all(x: Tensor) -> Tensor:
    """Index of maximum element over the flattened tensor (as float32 scalar)."""
    var y = Tensor(List[Int]())
    if x.numel <= 0:
        y.set(0, 0.0)
        return y^
    var best_val = x.data[unsafe_offset=0]
    var best_idx = 0
    for i in range(1, x.numel):
        var v = x.data[unsafe_offset=i]
        if v > best_val:
            best_val = v
            best_idx = i
    y.set(0, Float32(best_idx))
    return y^


def argmax_dim(x: Tensor, dim: Int, keepdim: Bool) -> Tensor:
    """Index of maximum element along `dim` (first tie wins, stored as float32)."""
    var r = x.rank()
    if r == 0:
        return Tensor.zeros(List[Int]())
    var d = norm_dim(dim, r)
    var n = x.shape[d]
    var inner = 1
    for i in range(d + 1, r):
        inner *= x.shape[i]
    var outer = x.numel // max(n * inner, 1)
    var oshape = List[Int]()
    for i in range(r):
        if i == d:
            if keepdim:
                oshape.append(1)
        else:
            oshape.append(x.shape[i])
    var y = Tensor(oshape)
    for o in range(outer):
        var xo = x.data.unsafe_offset(o * n * inner)
        var yo = y.data.unsafe_offset(o * inner)
        for i in range(inner):
            var best_val = xo[unsafe_offset=i]
            var best_k = 0
            for k in range(1, n):
                var v = xo[unsafe_offset=k * inner + i]
                if v > best_val:
                    best_val = v
                    best_k = k
            yo[unsafe_offset=i] = Float32(best_k)
    return y^
