# Elementwise binary ops with NumPy/PyTorch broadcasting, scalar ops,
# unary math, comparisons, logical ops, where, and masked_fill.
from std.algorithm.functional import vectorize
from std.sys import simd_width_of
from std.math import exp, log, sqrt, rsqrt, sin, cos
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
comptime UM_SIN = 8
comptime UM_COS = 9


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
        elif OP == UM_SIN:
            r = sin(v)
        elif OP == UM_COS:
            r = cos(v)
        else:
            r = 1.0 / v
        yp.unsafe_store(i, r)

    vectorize[SW](x.numel, body)
    return y^


# @op compare
comptime CMP_LT = 0
comptime CMP_LE = 1
comptime CMP_GT = 2
comptime CMP_GE = 3
comptime CMP_EQ = 4
comptime CMP_NE = 5


@inline(.always)
def _cmp[OP: Int, w: Int](a: SIMD[F32, w], b: SIMD[F32, w]) -> SIMD[F32, w]:
    var one = SIMD[F32, w](1.0)
    var zero = SIMD[F32, w](0.0)
    comptime if OP == CMP_LT:
        return a.lt(b).select(one, zero)
    elif OP == CMP_LE:
        return a.le(b).select(one, zero)
    elif OP == CMP_GT:
        return a.gt(b).select(one, zero)
    elif OP == CMP_GE:
        return a.ge(b).select(one, zero)
    elif OP == CMP_EQ:
        return a.eq(b).select(one, zero)
    else:
        return a.ne(b).select(one, zero)


def cmp_scalar[OP: Int](x: Tensor, s_in: Float32) -> Tensor:
    var s = s_in
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data

    def body[width: Int](i: Int) {imm}:
        yp.unsafe_store(i, _cmp[OP, width](xp.unsafe_load[width=width](i), SIMD[F32, width](s)))

    vectorize[SW](x.numel, body)
    return y^


def _cmp_inner[
    OP: Int
](a: FPtr, sa: Int, b: FPtr, sb: Int, y: FPtr, n: Int):
    if sa == 1 and sb == 1:

        def both[width: Int](i: Int) {imm}:
            y.unsafe_store(
                i,
                _cmp[OP, width](
                    a.unsafe_load[width=width](i), b.unsafe_load[width=width](i)
                ),
            )

        vectorize[SW](n, both)
    elif sa == 1 and sb == 0:
        var bs = b[unsafe_offset=0]

        def lhs[width: Int](i: Int) {imm}:
            y.unsafe_store(
                i, _cmp[OP, width](a.unsafe_load[width=width](i), SIMD[F32, width](bs))
            )

        vectorize[SW](n, lhs)
    elif sa == 0 and sb == 1:
        var as_ = a[unsafe_offset=0]

        def rhs[width: Int](i: Int) {imm}:
            y.unsafe_store(
                i, _cmp[OP, width](SIMD[F32, width](as_), b.unsafe_load[width=width](i))
            )

        vectorize[SW](n, rhs)
    else:
        for i in range(n):
            y[unsafe_offset=i] = _cmp[OP, 1](
                a[unsafe_offset=i * sa], b[unsafe_offset=i * sb]
            )


def cmp_tensor[OP: Int](a: Tensor, b: Tensor) -> Tensor:
    var ra = a.rank()
    var rb = b.rank()
    var r = max(ra, rb)
    if r == 0:
        var y0 = Tensor(a.shape)
        y0.data[unsafe_offset=0] = _cmp[OP, 1](a.get(0), b.get(0))
        return y0^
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
        _cmp_inner[OP](a.data, 1, b.data, 1, y.data, y.numel)
        return y^
    if b.numel == 1:
        _cmp_inner[OP](a.data, 1, b.data, 0, y.data, y.numel)
        return y^
    if a.numel == 1:
        _cmp_inner[OP](a.data, 0, b.data, 1, y.data, y.numel)
        return y^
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
        _cmp_inner[OP](
            a.data.unsafe_offset(oa), isa, b.data.unsafe_offset(ob), isb,
            y.data.unsafe_offset(o * inner), inner,
        )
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


# @op logical_not
def logical_not(x: Tensor) -> Tensor:
    var y = Tensor(x.shape)
    var xp = x.data
    var yp = y.data

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        yp.unsafe_store(
            i, v.eq(SIMD[F32, width](0.0)).select(SIMD[F32, width](1.0), SIMD[F32, width](0.0))
        )

    vectorize[SW](x.numel, body)
    return y^


# @op logical_bin
def _logical_bin[IS_AND: Bool](a: Tensor, b: Tensor) -> Tensor:
    var ra = a.rank()
    var rb = b.rank()
    var r = max(ra, rb)
    if r == 0:
        var y0 = Tensor(a.shape)
        var aa = a.get(0) != 0.0
        var bb = b.get(0) != 0.0
        comptime if IS_AND:
            y0.data[unsafe_offset=0] = 1.0 if (aa and bb) else 0.0
        else:
            y0.data[unsafe_offset=0] = 1.0 if (aa or bb) else 0.0
        return y0^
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
    var idx = List[Int](length=r, fill=0)
    var oa = 0
    var ob = 0
    for o in range(y.numel):
        var aa = a.data[unsafe_offset=oa] != 0.0
        var bb = b.data[unsafe_offset=ob] != 0.0
        comptime if IS_AND:
            y.data[unsafe_offset=o] = 1.0 if (aa and bb) else 0.0
        else:
            y.data[unsafe_offset=o] = 1.0 if (aa or bb) else 0.0
        var k = r - 1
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


def logical_and(a: Tensor, b: Tensor) -> Tensor:
    return _logical_bin[True](a, b)


def logical_or(a: Tensor, b: Tensor) -> Tensor:
    return _logical_bin[False](a, b)


# @op where_op
def where_op(cond: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Elementwise torch.where(cond, x, y) with 3-way NumPy/PyTorch broadcasting."""
    var rc = cond.rank()
    var rx = x.rank()
    var ry = y.rank()
    var r = max(rc, max(rx, ry))
    if r == 0:
        var o0 = Tensor(x.shape)
        o0.data[unsafe_offset=0] = x.get(0) if cond.get(0) != 0.0 else y.get(0)
        return o0^
    var oshape = List[Int](length=r, fill=1)
    var sc = List[Int](length=r, fill=0)
    var sx = List[Int](length=r, fill=0)
    var sy = List[Int](length=r, fill=0)
    for i in range(r):
        var dc = cond.shape[i - (r - rc)] if i >= r - rc else 1
        var dx = x.shape[i - (r - rx)] if i >= r - rx else 1
        var dy = y.shape[i - (r - ry)] if i >= r - ry else 1
        oshape[i] = max(dc, max(dx, dy))
        if dc != 1:
            sc[i] = cond.strides[i - (r - rc)]
        if dx != 1:
            sx[i] = x.strides[i - (r - rx)]
        if dy != 1:
            sy[i] = y.strides[i - (r - ry)]
    var out = Tensor(oshape)
    if cond.numel == out.numel and x.numel == out.numel and y.numel == out.numel:
        var cp = cond.data
        var xp = x.data
        var yp = y.data
        var op = out.data

        def fast_body[width: Int](i: Int) {imm}:
            var cv = cp.unsafe_load[width=width](i).ne(SIMD[F32, width](0.0))
            op.unsafe_store(
                i, cv.select(xp.unsafe_load[width=width](i), yp.unsafe_load[width=width](i))
            )

        vectorize[SW](out.numel, fast_body)
        return out^
    var inner = oshape[r - 1]
    var isc = sc[r - 1]
    var isx = sx[r - 1]
    var isy = sy[r - 1]
    var outer = out.numel // max(inner, 1)
    var idx = List[Int](length=max(r - 1, 1), fill=0)
    var oc = 0
    var ox = 0
    var oy = 0
    for o in range(outer):
        var cp = cond.data.unsafe_offset(oc)
        var xp = x.data.unsafe_offset(ox)
        var yp = y.data.unsafe_offset(oy)
        var op = out.data.unsafe_offset(o * inner)
        if (isc == 0 or isc == 1) and (isx == 0 or isx == 1) and (isy == 0 or isy == 1):
            var c0 = cp[unsafe_offset=0]
            var x0 = xp[unsafe_offset=0]
            var y0 = yp[unsafe_offset=0]

            def vec_row[width: Int](i: Int) {imm}:
                var cv = (
                    cp.unsafe_load[width=width](i) if isc == 1 else SIMD[F32, width](c0)
                ).ne(SIMD[F32, width](0.0))
                var xv = xp.unsafe_load[width=width](i) if isx == 1 else SIMD[F32, width](x0)
                var yv = yp.unsafe_load[width=width](i) if isy == 1 else SIMD[F32, width](y0)
                op.unsafe_store(i, cv.select(xv, yv))

            vectorize[SW](inner, vec_row)
        else:
            for i in range(inner):
                op[unsafe_offset=i] = (
                    xp[unsafe_offset=i * isx]
                    if cp[unsafe_offset=i * isc] != 0.0
                    else yp[unsafe_offset=i * isy]
                )
        var k = r - 2
        while k >= 0:
            idx[k] += 1
            oc += sc[k]
            ox += sx[k]
            oy += sy[k]
            if idx[k] < oshape[k]:
                break
            oc -= sc[k] * oshape[k]
            ox -= sx[k] * oshape[k]
            oy -= sy[k] * oshape[k]
            idx[k] = 0
            k -= 1
    return out^


# @op masked_fill
def masked_fill_scalar(x: Tensor, mask: Tensor, val_in: Float32) -> Tensor:
    """Fill elements of `x` with `val_in` wherever `mask != 0.0` (broadcasting supported)."""
    var val = val_in
    var rx = x.rank()
    var rm = mask.rank()
    var r = max(rx, rm)
    if r == 0:
        var y0 = Tensor(x.shape)
        y0.data[unsafe_offset=0] = val if mask.get(0) != 0.0 else x.get(0)
        return y0^
    var oshape = List[Int](length=r, fill=1)
    var sx = List[Int](length=r, fill=0)
    var sm = List[Int](length=r, fill=0)
    for i in range(r):
        var dx = x.shape[i - (r - rx)] if i >= r - rx else 1
        var dm = mask.shape[i - (r - rm)] if i >= r - rm else 1
        oshape[i] = max(dx, dm)
        if dx != 1:
            sx[i] = x.strides[i - (r - rx)]
        if dm != 1:
            sm[i] = mask.strides[i - (r - rm)]
    var out = Tensor(oshape)
    if x.numel == out.numel and mask.numel == out.numel:
        var xp = x.data
        var mp = mask.data
        var op = out.data

        def fast_mf[width: Int](i: Int) {imm}:
            var mv = mp.unsafe_load[width=width](i).ne(SIMD[F32, width](0.0))
            op.unsafe_store(
                i, mv.select(SIMD[F32, width](val), xp.unsafe_load[width=width](i))
            )

        vectorize[SW](out.numel, fast_mf)
        return out^
    var inner = oshape[r - 1]
    var isx = sx[r - 1]
    var ism = sm[r - 1]
    var outer = out.numel // max(inner, 1)
    var idx = List[Int](length=max(r - 1, 1), fill=0)
    var ox = 0
    var om = 0
    for o in range(outer):
        var xp = x.data.unsafe_offset(ox)
        var mp = mask.data.unsafe_offset(om)
        var op = out.data.unsafe_offset(o * inner)
        if (isx == 0 or isx == 1) and (ism == 0 or ism == 1):
            var x0 = xp[unsafe_offset=0]
            var m0 = mp[unsafe_offset=0]

            def vec_mf[width: Int](i: Int) {imm}:
                var mv = (
                    mp.unsafe_load[width=width](i) if ism == 1 else SIMD[F32, width](m0)
                ).ne(SIMD[F32, width](0.0))
                var xv = xp.unsafe_load[width=width](i) if isx == 1 else SIMD[F32, width](x0)
                op.unsafe_store(i, mv.select(SIMD[F32, width](val), xv))

            vectorize[SW](inner, vec_mf)
        else:
            for i in range(inner):
                op[unsafe_offset=i] = (
                    val if mp[unsafe_offset=i * ism] != 0.0 else xp[unsafe_offset=i * isx]
                )
        var k = r - 2
        while k >= 0:
            idx[k] += 1
            ox += sx[k]
            om += sm[k]
            if idx[k] < oshape[k]:
                break
            ox -= sx[k] * oshape[k]
            om -= sm[k] * oshape[k]
            idx[k] = 0
            k -= 1
    return out^


def masked_fill_tensor(x: Tensor, mask: Tensor, val: Tensor) -> Tensor:
    """Fill elements of `x` with scalar tensor `val[0]` wherever `mask != 0.0`."""
    return masked_fill_scalar(x, mask, val.get(0))
