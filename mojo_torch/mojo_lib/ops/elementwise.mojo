# Elementwise binary ops with NumPy/PyTorch broadcasting, scalar ops and
# unary math. The innermost dimension runs through `vectorize`.
from std.algorithm.functional import vectorize
from std.sys import simd_width_of
from std.math import exp, log, sqrt, rsqrt
from tensor import Tensor, FPtr

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op binary
comptime BIN_ADD = 0
comptime BIN_SUB = 1
comptime BIN_MUL = 2
comptime BIN_DIV = 3
comptime BIN_MAX = 4
comptime BIN_MIN = 5
comptime BIN_POW = 6


@inline(.always)
def _bin[OP: Int, w: Int](a: SIMD[F32, w], b: SIMD[F32, w]) -> SIMD[F32, w]:
    comptime if OP == BIN_ADD:
        return a + b
    elif OP == BIN_SUB:
        return a - b
    elif OP == BIN_MUL:
        return a * b
    elif OP == BIN_DIV:
        return a / b
    elif OP == BIN_MAX:
        return max(a, b)
    elif OP == BIN_MIN:
        return min(a, b)
    else:
        return a**b


def _inner[
    OP: Int
](a: FPtr, sa: Int, b: FPtr, sb: Int, y: FPtr, n: Int):
    """y[i] = op(a[i*sa], b[i*sb]) for i < n, with sa/sb in {0, 1} fast paths."""
    if sa == 1 and sb == 1:

        def both[width: Int](i: Int) {imm}:
            y.unsafe_store(
                i,
                _bin[OP, width](
                    a.unsafe_load[width=width](i), b.unsafe_load[width=width](i)
                ),
            )

        vectorize[SW](n, both)
    elif sa == 1 and sb == 0:
        var bs = b[unsafe_offset=0]

        def lhs[width: Int](i: Int) {imm}:
            y.unsafe_store(
                i, _bin[OP, width](a.unsafe_load[width=width](i), SIMD[F32, width](bs))
            )

        vectorize[SW](n, lhs)
    elif sa == 0 and sb == 1:
        var as_ = a[unsafe_offset=0]

        def rhs[width: Int](i: Int) {imm}:
            y.unsafe_store(
                i, _bin[OP, width](SIMD[F32, width](as_), b.unsafe_load[width=width](i))
            )

        vectorize[SW](n, rhs)
    else:
        for i in range(n):
            y[unsafe_offset=i] = _bin[OP, 1](
                a[unsafe_offset=i * sa], b[unsafe_offset=i * sb]
            )


def binary[OP: Int](a: Tensor, b: Tensor) -> Tensor:
    var ra = a.rank()
    var rb = b.rank()
    var r = max(ra, rb)
    if r == 0:
        var y0 = Tensor(a.shape)
        y0.data[unsafe_offset=0] = _bin[OP, 1](a.get(0), b.get(0))
        return y0^
    # broadcast shape and per-input strides (0 on broadcast dims)
    var oshape = List[Int](length=r, fill=1)
    var sa = List[Int](length=r, fill=0)
    var sb = List[Int](length=r, fill=0)
    for i in range(r):
        var da = a.shape[i - (r - ra)] if i >= r - ra else 1
        var db = b.shape[i - (r - rb)] if i >= r - rb else 1
        oshape[i] = max(da, db)
        if da != 1:
            sa[i] = a.strides[i - (r - ra)]
        if db != 1:
            sb[i] = b.strides[i - (r - rb)]
    var y = Tensor(oshape)
    if a.numel == y.numel and b.numel == y.numel:
        _inner[OP](a.data, 1, b.data, 1, y.data, y.numel)
        return y^
    if b.numel == 1:
        _inner[OP](a.data, 1, b.data, 0, y.data, y.numel)
        return y^
    if a.numel == 1:
        _inner[OP](a.data, 0, b.data, 1, y.data, y.numel)
        return y^
    # collapse trailing dims where both operands are contiguous-or-broadcast
    # in the same way, so the inner run is as long as possible.
    var inner = oshape[r - 1]
    var isa = sa[r - 1]
    var isb = sb[r - 1]
    var d = r - 1
    while d > 0:
        var nd = d - 1
        var ca = (isa == 0 and sa[nd] == 0) or (isa == 1 and sa[nd] == inner)
        var cb = (isb == 0 and sb[nd] == 0) or (isb == 1 and sb[nd] == inner)
        if ca and cb:
            inner *= oshape[nd]
            d = nd
        else:
            break
    var outer_rank = d
    var outer = y.numel // inner
    var idx = List[Int](length=max(outer_rank, 1), fill=0)
    var oa = 0
    var ob = 0
    for o in range(outer):
        _inner[OP](
            a.data.unsafe_offset(oa), isa, b.data.unsafe_offset(ob), isb,
            y.data.unsafe_offset(o * inner), inner,
        )
        # increment the multi-index over the outer dims
        var k = outer_rank - 1
        while k >= 0:
            idx[k] += 1
            oa += sa[k]
            ob += sb[k]
            if idx[k] < oshape[k]:
                break
            oa -= sa[k] * oshape[k]
            ob -= sb[k] * oshape[k]
            idx[k] = 0
            k -= 1
    return y^


def add(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_ADD](a, b)


def sub(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_SUB](a, b)


def mul(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_MUL](a, b)


def div(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_DIV](a, b)


def maximum(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_MAX](a, b)


def minimum(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_MIN](a, b)


def pow_t(a: Tensor, b: Tensor) -> Tensor:
    return binary[BIN_POW](a, b)


# @op scalar
comptime SC_ADD = 0
comptime SC_MUL = 1
comptime SC_RSUB = 2  # s - x
comptime SC_DIV = 3  # x / s
comptime SC_RDIV = 4  # s / x
comptime SC_POW = 5  # x ** s
comptime SC_SUB = 6  # x - s


def scalar_op[OP: Int](x: Tensor, s_in: Float32) -> Tensor:
    var s = s_in
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        var sv = SIMD[F32, width](s)
        var r: SIMD[F32, width]
        comptime if OP == SC_ADD:
            r = v + sv
        elif OP == SC_MUL:
            r = v * sv
        elif OP == SC_RSUB:
            r = sv - v
        elif OP == SC_DIV:
            r = v / sv
        elif OP == SC_RDIV:
            r = sv / v
        elif OP == SC_POW:
            r = v**sv
        else:
            r = v - sv
        yp.unsafe_store(i, r)

    vectorize[SW](x.numel, body)
    return y^


# @op unary_math
comptime UM_NEG = 0
comptime UM_EXP = 1
comptime UM_LOG = 2
comptime UM_SQRT = 3
comptime UM_RSQRT = 4
comptime UM_ABS = 5
comptime UM_SQUARE = 6
comptime UM_RECIP = 7


def unary_math[OP: Int](x: Tensor) -> Tensor:
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        var r: SIMD[F32, width]
        comptime if OP == UM_NEG:
            r = -v
        elif OP == UM_EXP:
            r = exp(v)
        elif OP == UM_LOG:
            r = log(v)
        elif OP == UM_SQRT:
            r = sqrt(v)
        elif OP == UM_RSQRT:
            r = 1.0 / sqrt(v)
        elif OP == UM_ABS:
            r = abs(v)
        elif OP == UM_SQUARE:
            r = v * v
        else:
            r = 1.0 / v
        yp.unsafe_store(i, r)

    vectorize[SW](x.numel, body)
    return y^
