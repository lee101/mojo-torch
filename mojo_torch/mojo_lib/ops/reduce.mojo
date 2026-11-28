# Reductions over one or more dims (sum, mean, amax, amin).
from std.algorithm.functional import vectorize
from std.sys import simd_width_of
from tensor import Tensor, FPtr, norm_dim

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
