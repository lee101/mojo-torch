# Reverse-mode VJP backward kernels for mojo-torch native training.
#
# All matrix kernels reuse transpose-free AVX2 gemm_nn_into / gemm_nt_into /
# gemm_tn_into directly on native PyTorch weight layouts (e.g. W[out, in]).
from std.algorithm.functional import vectorize
from std.math import cos, erf, exp, log, log1p, sin, sqrt, tanh
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.sys import simd_width_of
from tensor import Tensor, FPtr, shp, norm_dim, numel_of, contiguous_strides
from ops.linear import (
    gemm_into,
    gemm_nn_into,
    gemm_nt_into,
    gemm_tn_into,
    BIAS_NONE,
)
from ops.shape import permute, slice_dim, select

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# Activation codes (matching ops/activation.mojo + leaky_relu)
comptime BACT_RELU = 0
comptime BACT_GELU = 1
comptime BACT_GELU_TANH = 2
comptime BACT_SILU = 3
comptime BACT_TANH = 4
comptime BACT_SIGMOID = 5
comptime BACT_ELU = 6
comptime BACT_SOFTPLUS = 7
comptime BACT_HARDSIGMOID = 8
comptime BACT_HARDSWISH = 9
comptime BACT_MISH = 10
comptime BACT_LEAKY_RELU = 11

# Scalar op codes (matching ops/elementwise.mojo)
comptime BSC_ADD = 0
comptime BSC_MUL = 1
comptime BSC_RSUB = 2
comptime BSC_DIV = 3
comptime BSC_RDIV = 4
comptime BSC_POW = 5
comptime BSC_SUB = 6

# Unary math codes (matching ops/elementwise.mojo)
comptime BUM_NEG = 0
comptime BUM_EXP = 1
comptime BUM_LOG = 2
comptime BUM_SQRT = 3
comptime BUM_RSQRT = 4
comptime BUM_ABS = 5
comptime BUM_SQUARE = 6
comptime BUM_RECIP = 7
comptime BUM_SIN = 8
comptime BUM_COS = 9


# ===================================================================== utils
def zero_tensor(mut t: Tensor):
    if t.numel > 0:
        unsafe_memset_zero(t.data, t.numel)


def copy_into(mut dst: Tensor, src: Tensor):
    if dst.numel > 0:
        unsafe_memcpy(dest=dst.data, src=src.data, count=dst.numel)


def shapes_equal(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def add_into(mut dst: Tensor, src: Tensor):
    """Elementwise dst += src (same numel, SIMD vectorized)."""
    var n = dst.numel
    if n <= 0:
        return
    var dp = dst.data
    var sp = src.data

    def body[width: Int](i: Int) {imm}:
        dp.unsafe_store(
            i, dp.unsafe_load[width=width](i) + sp.unsafe_load[width=width](i)
        )

    vectorize[SW](n, body)


def sub_into(mut dst: Tensor, src: Tensor):
    """Elementwise dst -= src (same numel, SIMD vectorized)."""
    var n = dst.numel
    if n <= 0:
        return
    var dp = dst.data
    var sp = src.data

    def body[width: Int](i: Int) {imm}:
        dp.unsafe_store(
            i, dp.unsafe_load[width=width](i) - sp.unsafe_load[width=width](i)
        )

    vectorize[SW](n, body)


def add_scaled_into(mut dst: Tensor, src: Tensor, scale_in: Float32):
    """Elementwise dst += scale * src (same numel, SIMD vectorized)."""
    var n = dst.numel
    if n <= 0:
        return
    var dp = dst.data
    var sp = src.data
    var sc = scale_in

    def body[width: Int](i: Int) {imm}:
        dp.unsafe_store(
            i,
            sp.unsafe_load[width=width](i).fma(
                SIMD[F32, width](sc), dp.unsafe_load[width=width](i)
            ),
        )

    vectorize[SW](n, body)


def reduce_grad_to_shape(grad: Tensor, target_shape: List[Int]) -> Tensor:
    """Sum `grad` over any broadcasted (leading or size-1) dims to match `target_shape`."""
    if shapes_equal(grad.shape, target_shape):
        return grad.copy()
    var out = Tensor.zeros(target_shape)
    if grad.numel == 0 or out.numel == 0:
        return out^
    var rg = grad.rank()
    var rt = len(target_shape)
    if out.numel == 1:
        var gp = grad.data
        var accv = SIMD[F32, SW](0.0)
        var i = 0
        while i + SW <= grad.numel:
            accv += gp.unsafe_load[width=SW](i)
            i += SW
        var s = accv.reduce_add()
        while i < grad.numel:
            s += gp[unsafe_offset=i]
            i += 1
        out.data[unsafe_offset=0] = s
        return out^

    # Fast path: pure leading-dimension reduction (e.g. [M, D] -> [D] or [B, T, D] -> [D])
    var pure_leading = rt <= rg
    if pure_leading:
        for j in range(rt):
            if target_shape[j] != grad.shape[rg - rt + j]:
                pure_leading = False
                break
    if pure_leading:
        var D = out.numel
        var outer = grad.numel // D
        var op = out.data
        for r in range(outer):
            var gp = grad.data.unsafe_offset(r * D)

            def acc_row[width: Int](i: Int) {imm}:
                op.unsafe_store(
                    i,
                    op.unsafe_load[width=width](i) + gp.unsafe_load[width=width](i),
                )

            vectorize[SW](D, acc_row)
        return out^

    # General broadcast reduction with aligned target strides (0 on broadcast dims).
    var ost = contiguous_strides(target_shape)
    var tst = List[Int](length=rg, fill=0)
    var pad = rg - rt
    for i in range(rg):
        if i >= pad:
            var td = target_shape[i - pad]
            if td != 1:
                tst[i] = ost[i - pad]

    # Collapse contiguous trailing dims where target stride is 1 and grad stride is 1
    var inner = grad.shape[rg - 1]
    var itst = tst[rg - 1]
    var d = rg - 1
    while d > 0:
        var nd = d - 1
        var same_bcast = itst == 0 and tst[nd] == 0
        var same_contig = itst == 1 and tst[nd] == inner
        if same_bcast or same_contig:
            inner *= grad.shape[nd]
            d = nd
        else:
            break
    var outer_rank = d
    var outer = grad.numel // max(inner, 1)
    var idx = List[Int](length=max(outer_rank, 1), fill=0)
    var ot = 0
    for o in range(outer):
        var gp = grad.data.unsafe_offset(o * inner)
        var op = out.data.unsafe_offset(ot)
        if itst == 1:

            def add_c[width: Int](i: Int) {imm}:
                op.unsafe_store(
                    i,
                    op.unsafe_load[width=width](i) + gp.unsafe_load[width=width](i),
                )

            vectorize[SW](inner, add_c)
        elif itst == 0:
            var accv = SIMD[F32, SW](0.0)
            var j = 0
            while j + SW <= inner:
                accv += gp.unsafe_load[width=SW](j)
                j += SW
            var s = accv.reduce_add()
            while j < inner:
                s += gp[unsafe_offset=j]
                j += 1
            op[unsafe_offset=0] += s
        else:
            for j in range(inner):
                op[unsafe_offset=j * itst] += gp[unsafe_offset=j]
        var k = outer_rank - 1
        while k >= 0:
            idx[k] += 1
            ot += tst[k]
            if idx[k] < grad.shape[k]:
                break
            ot -= tst[k] * grad.shape[k]
            idx[k] = 0
            k -= 1
    return out^


def accum_grad(mut dst: Tensor, grad: Tensor):
    """Accumulate `grad` into `dst`, automatically reducing over any broadcast dims."""
    if shapes_equal(dst.shape, grad.shape):
        add_into(dst, grad)
    else:
        var red = reduce_grad_to_shape(grad, dst.shape)
        add_into(dst, red)
        _ = red^


def accum_neg_grad(mut dst: Tensor, grad: Tensor):
    """Accumulate `-grad` into `dst`, automatically reducing over any broadcast dims."""
    if shapes_equal(dst.shape, grad.shape):
        sub_into(dst, grad)
    else:
        var red = reduce_grad_to_shape(grad, dst.shape)
        sub_into(dst, red)
        _ = red^


# ============================================================ linear / mm / bmm
def linear_fwd_pt(
    x: Tensor,
    w: Tensor,
    b: Tensor,
    has_bias: Bool,
    n_workers: Int = 1,
) -> Tensor:
    """y = x @ W^T + b using native PyTorch weight layout W[out, in] (zero transpose!)."""
    var N = w.shape[0]
    var K = w.shape[1]
    var M = x.numel // K
    var oshape = x.shape.copy()
    oshape[len(oshape) - 1] = N
    var y = Tensor(oshape)
    gemm_nt_into(x.data, K, w.data, K, y.data, N, M, N, K, False, n_workers)
    if has_bias and M > 0 and N > 0:
        var bp = b.data
        for m in range(M):
            var yp = y.data.unsafe_offset(m * N)

            def add_b[width: Int](j: Int) {imm}:
                yp.unsafe_store(
                    j,
                    yp.unsafe_load[width=width](j) + bp.unsafe_load[width=width](j),
                )

            vectorize[SW](N, add_b)
    return y^


def linear_bwd(
    x: Tensor,
    w: Tensor,
    dy: Tensor,
    has_bias: Bool,
    mut dx: Tensor,
    mut dw: Tensor,
    mut db: Tensor,
    n_workers: Int = 1,
    need_dx: Bool = True,
    need_dw: Bool = True,
    need_db: Bool = True,
):
    """Exact backward for y = x @ W^T + b with PyTorch layout W[N, K].

    Accumulates:
      dX[M, K] += dY[M, N] @ W[N, K]       (gemm_nn_into, accum=True)
      dW[N, K] += dY^T[N, M] @ X[M, K]     (gemm_tn_into, accum=True)
      dB[N]    += sum_m dY[m, :]
    """
    var N = w.shape[0]
    var K = w.shape[1]
    var M = dy.numel // N
    if M <= 0:
        return
    if need_dx:
        gemm_nn_into(dy.data, N, w.data, K, dx.data, K, M, K, N, True, n_workers)
    if need_dw:
        gemm_tn_into(dy.data, N, x.data, K, dw.data, K, N, K, M, True, n_workers)
    if has_bias and need_db:
        var dbp = db.data
        for m in range(M):
            var dyp = dy.data.unsafe_offset(m * N)

            def acc_b[width: Int](j: Int) {imm}:
                dbp.unsafe_store(
                    j,
                    dbp.unsafe_load[width=width](j)
                    + dyp.unsafe_load[width=width](j),
                )

            vectorize[SW](N, acc_b)


def mm_w(a: Tensor, b: Tensor, n_workers: Int = 1) -> Tensor:
    var M = a.shape[0]
    var K = a.shape[1]
    var N = b.shape[1]
    var y = Tensor(shp(M, N))
    gemm_nn_into(a.data, K, b.data, N, y.data, N, M, N, K, False, n_workers)
    return y^


def mm_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    n_workers: Int = 1,
    need_da: Bool = True,
    need_db: Bool = True,
):
    """Backward for Y = A[M, K] @ B[K, N]."""
    var M = dy.shape[0]
    var N = dy.shape[1]
    if need_da:
        var K = b.shape[0]
        gemm_nt_into(dy.data, N, b.data, N, da.data, K, M, K, N, True, n_workers)
    if need_db:
        var K = a.shape[1]
        gemm_tn_into(a.data, K, dy.data, N, db.data, N, K, N, M, True, n_workers)


def bmm_w(a: Tensor, b: Tensor, n_workers: Int = 1) -> Tensor:
    """Batched matmul over flattened leading dims; supports batch==1 broadcasting on a or b."""
    var ra = a.rank()
    var rb = b.rank()
    var M = a.shape[ra - 2]
    var K = a.shape[ra - 1]
    var N = b.shape[rb - 1]
    var abatch = a.numel // (M * K)
    var bbatch = b.numel // (K * N)
    var batch = max(abatch, bbatch)
    var oshape = a.shape.copy() if abatch >= bbatch else b.shape.copy()
    oshape[len(oshape) - 2] = M
    oshape[len(oshape) - 1] = N
    var y = Tensor(oshape)
    for i in range(batch):
        var ai = i if abatch == batch else 0
        var bi = i if bbatch == batch else 0
        gemm_nn_into(
            a.data.unsafe_offset(ai * M * K),
            K,
            b.data.unsafe_offset(bi * K * N),
            N,
            y.data.unsafe_offset(i * M * N),
            N,
            M,
            N,
            K,
            False,
            n_workers,
        )
    return y^


def bmm_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    n_workers: Int = 1,
    need_da: Bool = True,
    need_db: Bool = True,
):
    """Backward for batched matmul supporting broadcast batch dim == 1."""
    if not need_da and not need_db:
        return
    var rdy = dy.rank()
    var M = dy.shape[rdy - 2]
    var N = dy.shape[rdy - 1]
    var K = b.shape[b.rank() - 2] if need_da else a.shape[a.rank() - 1]
    var batch = dy.numel // (M * N)
    var abatch = da.numel // (M * K) if need_da else a.numel // (M * K)
    var bbatch = db.numel // (K * N) if need_db else b.numel // (K * N)

    # Compute per-dim batch strides (0 where size == 1 or missing) for general multi-dim batch broadcast.
    var bdims = rdy - 2
    var ast = List[Int](length=max(bdims, 1), fill=0)
    var bst = List[Int](length=max(bdims, 1), fill=0)
    if need_da:
        var ra = da.rank()
        var a_bdims = ra - 2
        var cur_a = 1
        for j in range(a_bdims - 1, -1, -1):
            var dst_d = bdims - a_bdims + j
            if da.shape[j] != 1:
                ast[dst_d] = cur_a
            cur_a *= da.shape[j]
    else:
        var ra = a.rank()
        var a_bdims = ra - 2
        var cur_a = 1
        for j in range(a_bdims - 1, -1, -1):
            var dst_d = bdims - a_bdims + j
            if a.shape[j] != 1:
                ast[dst_d] = cur_a
            cur_a *= a.shape[j]
    if need_db:
        var rb = db.rank()
        var b_bdims = rb - 2
        var cur_b = 1
        for j in range(b_bdims - 1, -1, -1):
            var dst_d = bdims - b_bdims + j
            if db.shape[j] != 1:
                bst[dst_d] = cur_b
            cur_b *= db.shape[j]
    else:
        var rb = b.rank()
        var b_bdims = rb - 2
        var cur_b = 1
        for j in range(b_bdims - 1, -1, -1):
            var dst_d = bdims - b_bdims + j
            if b.shape[j] != 1:
                bst[dst_d] = cur_b
            cur_b *= b.shape[j]

    for i in range(batch):
        var ai = 0
        var bi = 0
        if abatch == batch and bbatch == batch:
            ai = i
            bi = i
        elif abatch == 1 and bbatch == batch:
            ai = 0
            bi = i
        elif abatch == batch and bbatch == 1:
            ai = i
            bi = 0
        else:
            var rem = i
            for d in range(bdims - 1, -1, -1):
                var sz = dy.shape[d]
                var coord = rem % sz
                rem //= sz
                ai += coord * ast[d]
                bi += coord * bst[d]
        var dyp = dy.data.unsafe_offset(i * M * N)
        if need_da:
            gemm_nt_into(
                dyp,
                N,
                b.data.unsafe_offset(bi * K * N),
                N,
                da.data.unsafe_offset(ai * M * K),
                K,
                M,
                K,
                N,
                True,
                n_workers,
            )
        if need_db:
            gemm_tn_into(
                a.data.unsafe_offset(ai * M * K),
                K,
                dyp,
                N,
                db.data.unsafe_offset(bi * K * N),
                N,
                K,
                N,
                M,
                True,
                n_workers,
            )


# ===================================================================== conv1d
def conv1d_bwd(
    x: Tensor,
    w: Tensor,
    dy: Tensor,
    stride: Int,
    pad: Int,
    dilation: Int,
    groups: Int,
    has_bias: Bool,
    mut dx: Tensor,
    mut dw: Tensor,
    mut db: Tensor,
    need_dx: Bool = True,
    need_dw: Bool = True,
    need_db: Bool = True,
):
    """Exact backward for conv1d: x[N, Cin, L], w[Cout, Cin/g, Kw], dy[N, Cout, Lout]."""
    var N = dy.shape[0]
    var Cout = w.shape[0]
    var Kw = w.shape[2]
    var Lout = dy.shape[2]
    var cig = w.shape[1]
    var Cin = cig * groups
    var L = dx.shape[2] if need_dx else (x.shape[2] if need_dw else 0)
    var cog = Cout // groups
    var rows = cig * Kw

    var cols = Tensor(shp(rows, Lout)) if need_dw else Tensor(shp(0))
    var dcols = Tensor(shp(rows, Lout)) if need_dx else Tensor(shp(0))

    for n in range(N):
        for g in range(groups):
            var dyg = dy.data.unsafe_offset((n * Cout + g * cog) * Lout)

            if has_bias and need_db:
                for c in range(cog):
                    var row = dyg.unsafe_offset(c * Lout)
                    var sv = SIMD[F32, SW](0.0)
                    var t = 0
                    while t + SW <= Lout:
                        sv += row.unsafe_load[width=SW](t)
                        t += SW
                    var s = sv.reduce_add()
                    while t < Lout:
                        s += row[unsafe_offset=t]
                        t += 1
                    db.data[unsafe_offset=g * cog + c] += s

            if need_dw:
                # im2col for (n, g)
                for ci in range(cig):
                    var xrow = x.data.unsafe_offset((n * Cin + g * cig + ci) * L)
                    for k in range(Kw):
                        var crow = cols.data.unsafe_offset((ci * Kw + k) * Lout)
                        var off = k * dilation - pad
                        if stride == 1:
                            var t0 = 0
                            var t1 = Lout
                            if off < 0:
                                t0 = min(-off, Lout)
                            if off + Lout > L:
                                t1 = max(L - off, t0)
                            for t in range(t0):
                                crow[unsafe_offset=t] = 0.0
                            for t in range(t0, t1):
                                crow[unsafe_offset=t] = xrow[unsafe_offset=t + off]
                            for t in range(t1, Lout):
                                crow[unsafe_offset=t] = 0.0
                        else:
                            for t in range(Lout):
                                var src = t * stride + off
                                if src >= 0 and src < L:
                                    crow[unsafe_offset=t] = xrow[unsafe_offset=src]
                                else:
                                    crow[unsafe_offset=t] = 0.0
                # dW_g [cog, rows] += dY_g [cog, Lout] @ cols^T [Lout, rows]
                var dwg = dw.data.unsafe_offset(g * cog * rows)
                gemm_nt_into(dyg, Lout, cols.data, Lout, dwg, rows, cog, rows, Lout, True)

            if need_dx:
                # dCols [rows, Lout] = W_g^T [rows, cog] @ dY_g [cog, Lout]
                var wg = w.data.unsafe_offset(g * cog * rows)
                gemm_tn_into(wg, rows, dyg, Lout, dcols.data, Lout, rows, Lout, cog, False)
                # col2im_1d accumulate into dx[n, g*cig:(g+1)*cig, :]
                for ci in range(cig):
                    var dxrow = dx.data.unsafe_offset((n * Cin + g * cig + ci) * L)
                    for k in range(Kw):
                        var dcrow = dcols.data.unsafe_offset((ci * Kw + k) * Lout)
                        var off = k * dilation - pad
                        if stride == 1:
                            var t0 = 0
                            var t1 = Lout
                            if off < 0:
                                t0 = min(-off, Lout)
                            if off + Lout > L:
                                t1 = max(L - off, t0)
                            var cnt = t1 - t0
                            if cnt > 0:
                                var dp = dxrow.unsafe_offset(t0 + off)
                                var sp = dcrow.unsafe_offset(t0)

                                def acc_c2i[width: Int](i: Int) {imm}:
                                    dp.unsafe_store(
                                        i,
                                        dp.unsafe_load[width=width](i)
                                        + sp.unsafe_load[width=width](i),
                                    )

                                vectorize[SW](cnt, acc_c2i)
                        else:
                            for t in range(Lout):
                                var src = t * stride + off
                                if src >= 0 and src < L:
                                    dxrow[unsafe_offset=src] += dcrow[unsafe_offset=t]
    _ = cols^
    _ = dcols^


# =============================================================== normalization
def layer_norm_train_into(
    x: Tensor,
    D: Int,
    w: Tensor,
    b: Tensor,
    has_affine: Bool,
    eps: Float32,
    mut mean_out: Tensor,
    mut rstd_out: Tensor,
) -> Tensor:
    """LayerNorm forward writing cached (mean, rstd) into caller buffers (reuses storage)."""
    var y = Tensor(x.shape)
    var rows = x.numel // D
    if mean_out.numel != rows or not mean_out.owned:
        mean_out = Tensor(shp(rows))
    if rstd_out.numel != rows or not rstd_out.owned:
        rstd_out = Tensor(shp(rows))
    var inv_d = Float32(1.0) / Float32(D)
    for r in range(rows):
        var xp = x.data.unsafe_offset(r * D)
        var yp = y.data.unsafe_offset(r * D)
        var sv = SIMD[F32, SW](0.0)
        var j = 0
        while j + SW <= D:
            sv += xp.unsafe_load[width=SW](j)
            j += SW
        var s = sv.reduce_add()
        while j < D:
            s += xp[unsafe_offset=j]
            j += 1
        var mean = s * inv_d
        var mv = SIMD[F32, SW](mean)
        var vv = SIMD[F32, SW](0.0)
        j = 0
        while j + SW <= D:
            var c = xp.unsafe_load[width=SW](j) - mv
            vv = c.fma(c, vv)
            j += SW
        var v = vv.reduce_add()
        while j < D:
            var c = xp[unsafe_offset=j] - mean
            v += c * c
            j += 1
        var rstd = Float32(1.0) / sqrt(v * inv_d + eps)
        mean_out.data[unsafe_offset=r] = mean
        rstd_out.data[unsafe_offset=r] = rstd
        var rv = SIMD[F32, SW](rstd)
        j = 0
        if has_affine:
            while j + SW <= D:
                var xhat = (xp.unsafe_load[width=SW](j) - mv) * rv
                yp.unsafe_store(
                    j,
                    xhat.fma(
                        w.data.unsafe_load[width=SW](j),
                        b.data.unsafe_load[width=SW](j),
                    ),
                )
                j += SW
            while j < D:
                yp[unsafe_offset=j] = (
                    (xp[unsafe_offset=j] - mean) * rstd * w.get(j) + b.get(j)
                )
                j += 1
        else:
            while j + SW <= D:
                yp.unsafe_store(j, (xp.unsafe_load[width=SW](j) - mv) * rv)
                j += SW
            while j < D:
                yp[unsafe_offset=j] = (xp[unsafe_offset=j] - mean) * rstd
                j += 1
    return y^


def layer_norm_train(
    x: Tensor,
    D: Int,
    w: Tensor,
    b: Tensor,
    has_affine: Bool,
    eps: Float32,
) -> Tuple[Tensor, Tensor, Tensor]:
    var mean = Tensor(shp(0))
    var rstd = Tensor(shp(0))
    var y = layer_norm_train_into(x, D, w, b, has_affine, eps, mean, rstd)
    return (y^, mean^, rstd^)


def layer_norm_bwd(
    x: Tensor,
    mean: Tensor,
    rstd: Tensor,
    w: Tensor,
    has_affine: Bool,
    dy: Tensor,
    mut dx: Tensor,
    mut dw: Tensor,
    mut db: Tensor,
    need_dx: Bool = True,
    need_dw: Bool = True,
    need_db: Bool = True,
):
    """Exact SIMD LayerNorm backward accumulating into dx, dw, db."""
    var rows = mean.numel
    if rows <= 0:
        return
    var D = x.numel // rows
    var inv_d = Float32(1.0) / Float32(D)
    for r in range(rows):
        var xp = x.data.unsafe_offset(r * D)
        var dyp = dy.data.unsafe_offset(r * D)
        var mu = mean.data[unsafe_offset=r]
        var rs = rstd.data[unsafe_offset=r]
        var muv = SIMD[F32, SW](mu)
        var rsv = SIMD[F32, SW](rs)

        # Pass 1: accumulate dw, db and compute row reductions sum_g, sum_gx
        var sg_v = SIMD[F32, SW](0.0)
        var sgx_v = SIMD[F32, SW](0.0)
        var j = 0
        while j + SW <= D:
            var xhat = (xp.unsafe_load[width=SW](j) - muv) * rsv
            var gy = dyp.unsafe_load[width=SW](j)
            var g = gy
            if has_affine:
                if need_dw:
                    dw.data.unsafe_store(
                        j, gy.fma(xhat, dw.data.unsafe_load[width=SW](j))
                    )
                if need_db:
                    db.data.unsafe_store(
                        j, db.data.unsafe_load[width=SW](j) + gy
                    )
                g = gy * w.data.unsafe_load[width=SW](j)
            if need_dx:
                sg_v += g
                sgx_v = g.fma(xhat, sgx_v)
            j += SW
        var sum_g = sg_v.reduce_add()
        var sum_gx = sgx_v.reduce_add()
        while j < D:
            var xhat = (xp[unsafe_offset=j] - mu) * rs
            var gy = dyp[unsafe_offset=j]
            var g = gy
            if has_affine:
                if need_dw:
                    dw.data[unsafe_offset=j] += gy * xhat
                if need_db:
                    db.data[unsafe_offset=j] += gy
                g = gy * w.data[unsafe_offset=j]
            if need_dx:
                sum_g += g
                sum_gx += g * xhat
            j += 1

        if need_dx:
            var dxp = dx.data.unsafe_offset(r * D)
            var c1 = sum_g * inv_d
            var c2 = sum_gx * inv_d
            var c1v = SIMD[F32, SW](c1)
            var c2v = SIMD[F32, SW](c2)
            j = 0
            while j + SW <= D:
                var xhat = (xp.unsafe_load[width=SW](j) - muv) * rsv
                var gy = dyp.unsafe_load[width=SW](j)
                var g = (
                    gy * w.data.unsafe_load[width=SW](j) if has_affine else gy
                )
                var dxi = rsv * (g - c1v - xhat * c2v)
                dxp.unsafe_store(j, dxp.unsafe_load[width=SW](j) + dxi)
                j += SW
            while j < D:
                var xhat = (xp[unsafe_offset=j] - mu) * rs
                var gy = dyp[unsafe_offset=j]
                var g = gy * w.data[unsafe_offset=j] if has_affine else gy
                dxp[unsafe_offset=j] += rs * (g - c1 - xhat * c2)
                j += 1


def rms_norm_train_into(
    x: Tensor,
    D: Int,
    w: Tensor,
    has_weight: Bool,
    eps: Float32,
    mut rrms_out: Tensor,
) -> Tensor:
    var y = Tensor(x.shape)
    var rows = x.numel // D
    if rrms_out.numel != rows or not rrms_out.owned:
        rrms_out = Tensor(shp(rows))
    var inv_d = Float32(1.0) / Float32(D)
    for r in range(rows):
        var xp = x.data.unsafe_offset(r * D)
        var yp = y.data.unsafe_offset(r * D)
        var sv = SIMD[F32, SW](0.0)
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
        var rr = Float32(1.0) / sqrt(s * inv_d + eps)
        rrms_out.data[unsafe_offset=r] = rr
        var rrv = SIMD[F32, SW](rr)
        j = 0
        if has_weight:
            while j + SW <= D:
                yp.unsafe_store(
                    j,
                    xp.unsafe_load[width=SW](j)
                    * rrv
                    * w.data.unsafe_load[width=SW](j),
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


def rms_norm_train(
    x: Tensor, D: Int, w: Tensor, has_weight: Bool, eps: Float32
) -> Tuple[Tensor, Tensor]:
    var rrms = Tensor(shp(0))
    var y = rms_norm_train_into(x, D, w, has_weight, eps, rrms)
    return (y^, rrms^)


def rms_norm_bwd(
    x: Tensor,
    rrms: Tensor,
    w: Tensor,
    has_weight: Bool,
    dy: Tensor,
    mut dx: Tensor,
    mut dw: Tensor,
    need_dx: Bool = True,
    need_dw: Bool = True,
):
    """Exact SIMD RMSNorm backward accumulating into dx, dw."""
    var rows = rrms.numel
    if rows <= 0:
        return
    var D = x.numel // rows
    var inv_d = Float32(1.0) / Float32(D)
    for r in range(rows):
        var xp = x.data.unsafe_offset(r * D)
        var dyp = dy.data.unsafe_offset(r * D)
        var rr = rrms.data[unsafe_offset=r]
        var rrv = SIMD[F32, SW](rr)
        var sgx_v = SIMD[F32, SW](0.0)
        var j = 0
        while j + SW <= D:
            var xhat = xp.unsafe_load[width=SW](j) * rrv
            var gy = dyp.unsafe_load[width=SW](j)
            var g = gy
            if has_weight:
                if need_dw:
                    dw.data.unsafe_store(
                        j, gy.fma(xhat, dw.data.unsafe_load[width=SW](j))
                    )
                g = gy * w.data.unsafe_load[width=SW](j)
            if need_dx:
                sgx_v = g.fma(xhat, sgx_v)
            j += SW
        var sum_gx = sgx_v.reduce_add()
        while j < D:
            var xhat = xp[unsafe_offset=j] * rr
            var gy = dyp[unsafe_offset=j]
            var g = gy
            if has_weight:
                if need_dw:
                    dw.data[unsafe_offset=j] += gy * xhat
                g = gy * w.data[unsafe_offset=j]
            if need_dx:
                sum_gx += g * xhat
            j += 1
        if need_dx:
            var dxp = dx.data.unsafe_offset(r * D)
            var c = sum_gx * inv_d
            var cv = SIMD[F32, SW](c)
            j = 0
            while j + SW <= D:
                var xhat = xp.unsafe_load[width=SW](j) * rrv
                var gy = dyp.unsafe_load[width=SW](j)
                var g = (
                    gy * w.data.unsafe_load[width=SW](j) if has_weight else gy
                )
                dxp.unsafe_store(
                    j, dxp.unsafe_load[width=SW](j) + rrv * (g - xhat * cv)
                )
                j += SW
            while j < D:
                var xhat = xp[unsafe_offset=j] * rr
                var gy = dyp[unsafe_offset=j]
                var g = gy * w.data[unsafe_offset=j] if has_weight else gy
                dxp[unsafe_offset=j] += rr * (g - xhat * c)
                j += 1


# ==================================================================== softmax
def softmax_bwd(y: Tensor, dy: Tensor, dim: Int) -> Tensor:
    """Backward for y = softmax(x, dim): dx = y * (dy - sum(dy * y))."""
    var d = norm_dim(dim, y.rank())
    var n = y.shape[d]
    var inner = 1
    for i in range(d + 1, y.rank()):
        inner *= y.shape[i]
    var outer = y.numel // (n * inner)
    var dx = Tensor(y.shape)
    for o in range(outer):
        if inner == 1:
            var yp = y.data.unsafe_offset(o * n)
            var dyp = dy.data.unsafe_offset(o * n)
            var dxp = dx.data.unsafe_offset(o * n)
            var dv = SIMD[DType.float64, SW](0.0)
            var k = 0
            while k + SW <= n:
                dv = dyp.unsafe_load[width=SW](k).cast[DType.float64]().fma(
                    yp.unsafe_load[width=SW](k).cast[DType.float64](), dv
                )
                k += SW
            var dot64 = dv.reduce_add()
            while k < n:
                dot64 += Float64(dyp[unsafe_offset=k]) * Float64(yp[unsafe_offset=k])
                k += 1
            var dot = Float32(dot64)
            var dotv = SIMD[F32, SW](dot)
            k = 0
            while k + SW <= n:
                dxp.unsafe_store(
                    k,
                    yp.unsafe_load[width=SW](k)
                    * (dyp.unsafe_load[width=SW](k) - dotv),
                )
                k += SW
            while k < n:
                dxp[unsafe_offset=k] = yp[unsafe_offset=k] * (
                    dyp[unsafe_offset=k] - dot
                )
                k += 1
        else:
            for i in range(inner):
                var base = o * n * inner + i
                var yp = y.data.unsafe_offset(base)
                var dyp = dy.data.unsafe_offset(base)
                var dxp = dx.data.unsafe_offset(base)
                var dot: Float32 = 0.0
                for k in range(n):
                    dot += dyp[unsafe_offset=k * inner] * yp[unsafe_offset=k * inner]
                for k in range(n):
                    dxp[unsafe_offset=k * inner] = yp[unsafe_offset=k * inner] * (
                        dyp[unsafe_offset=k * inner] - dot
                    )
    return dx^


def log_softmax_bwd(y: Tensor, dy: Tensor, dim: Int) -> Tensor:
    """Backward for y = log_softmax(x, dim): dx = dy - exp(y) * sum(dy)."""
    var d = norm_dim(dim, y.rank())
    var n = y.shape[d]
    var inner = 1
    for i in range(d + 1, y.rank()):
        inner *= y.shape[i]
    var outer = y.numel // (n * inner)
    var dx = Tensor(y.shape)
    for o in range(outer):
        if inner == 1:
            var yp = y.data.unsafe_offset(o * n)
            var dyp = dy.data.unsafe_offset(o * n)
            var dxp = dx.data.unsafe_offset(o * n)
            var sv = SIMD[F32, SW](0.0)
            var k = 0
            while k + SW <= n:
                sv += dyp.unsafe_load[width=SW](k)
                k += SW
            var s = sv.reduce_add()
            while k < n:
                s += dyp[unsafe_offset=k]
                k += 1
            var sv_b = SIMD[F32, SW](s)
            k = 0
            while k + SW <= n:
                dxp.unsafe_store(
                    k,
                    dyp.unsafe_load[width=SW](k)
                    - exp(yp.unsafe_load[width=SW](k)) * sv_b,
                )
                k += SW
            while k < n:
                dxp[unsafe_offset=k] = (
                    dyp[unsafe_offset=k] - exp(yp[unsafe_offset=k]) * s
                )
                k += 1
        else:
            for i in range(inner):
                var base = o * n * inner + i
                var yp = y.data.unsafe_offset(base)
                var dyp = dy.data.unsafe_offset(base)
                var dxp = dx.data.unsafe_offset(base)
                var s: Float32 = 0.0
                for k in range(n):
                    s += dyp[unsafe_offset=k * inner]
                for k in range(n):
                    dxp[unsafe_offset=k * inner] = (
                        dyp[unsafe_offset=k * inner]
                        - exp(yp[unsafe_offset=k * inner]) * s
                    )
    return dx^


# ======================================================================= sdpa
def sdpa_train_into(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor,
    has_mask: Bool,
    scale: Float32,
    is_causal: Bool,
    mut probs_out: Tensor,
    n_workers: Int = 1,
) -> Tensor:
    """SDPA forward saving attention probabilities [..., L, S] into `probs_out`."""
    var r = q.rank()
    var L = q.shape[r - 2]
    var E = q.shape[r - 1]
    var S = k.shape[r - 2]
    var Ev = v.shape[r - 1]
    var batch = q.numel // (L * E)
    var kbatch = k.numel // (S * E)
    var vbatch = v.numel // (S * Ev)
    var oshape = q.shape.copy()
    oshape[r - 1] = Ev
    var pshape = q.shape.copy()
    pshape[r - 1] = S
    var y = Tensor(oshape)
    if not shapes_equal(probs_out.shape, pshape) or not probs_out.owned:
        probs_out = Tensor(pshape)

    var mst = List[Int](length=r, fill=0)
    if has_mask:
        var mr = mask.rank()
        for d in range(r):
            var md = d - (r - mr)
            if md >= 0 and mask.shape[md] != 1:
                mst[d] = mask.strides[md]
    var m_row_st = mst[r - 2]
    var m_col_st = mst[r - 1]

    for bi in range(batch):
        var kbi = bi if kbatch == batch else 0
        var vbi = bi if vbatch == batch else 0
        var m_boff = 0
        if has_mask:
            var rem = bi
            for d in range(r - 3, -1, -1):
                var sz = q.shape[d]
                var coord = rem % sz
                rem //= sz
                m_boff += coord * mst[d]

        var p_bi = probs_out.data.unsafe_offset(bi * L * S)
        gemm_nt_into(
            q.data.unsafe_offset(bi * L * E),
            E,
            k.data.unsafe_offset(kbi * S * E),
            E,
            p_bi,
            S,
            L,
            S,
            E,
            False,
            n_workers,
        )
        for i in range(L):
            var row = p_bi.unsafe_offset(i * S)
            var lim = min(i + 1, S) if is_causal else S
            var m = Float32.MIN
            if has_mask:
                var m_row_base = m_boff + i * m_row_st
                for j in range(lim):
                    var val = (
                        row[unsafe_offset=j] * scale
                        + mask.data[unsafe_offset=m_row_base + j * m_col_st]
                    )
                    row[unsafe_offset=j] = val
                    if val > m:
                        m = val
            else:
                for j in range(lim):
                    var val = row[unsafe_offset=j] * scale
                    row[unsafe_offset=j] = val
                    if val > m:
                        m = val
            if m <= Float32.MIN * Float32(0.5):
                for j in range(S):
                    row[unsafe_offset=j] = 0.0
            else:
                var tot: Float32 = 0.0
                for j in range(lim):
                    var e = exp(row[unsafe_offset=j] - m)
                    row[unsafe_offset=j] = e
                    tot += e
                var inv: Float32 = 1.0 / tot if tot > 0.0 else 0.0
                for j in range(lim):
                    row[unsafe_offset=j] = row[unsafe_offset=j] * inv
                for j in range(lim, S):
                    row[unsafe_offset=j] = 0.0
        gemm_nn_into(
            p_bi,
            S,
            v.data.unsafe_offset(vbi * S * Ev),
            Ev,
            y.data.unsafe_offset(bi * L * Ev),
            Ev,
            L,
            Ev,
            S,
            False,
            n_workers,
        )
    return y^


def sdpa_train(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor,
    has_mask: Bool,
    scale: Float32,
    is_causal: Bool,
) -> Tuple[Tensor, Tensor]:
    var probs = Tensor(shp(0))
    var o = sdpa_train_into(q, k, v, mask, has_mask, scale, is_causal, probs)
    return (o^, probs^)


def sdpa_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    probs: Tensor,
    do_: Tensor,
    scale: Float32,
    has_mask: Bool,
    mask_shape: List[Int],
    mut dq: Tensor,
    mut dk: Tensor,
    mut dv: Tensor,
    mut dmask: Tensor,
    need_dq: Bool = True,
    need_dk: Bool = True,
    need_dv: Bool = True,
    need_dmask: Bool = False,
    n_workers: Int = 1,
):
    """Exact SDPA backward using cached probs [..., L, S] and zero-transpose GEMMs."""
    var r = q.rank()
    var L = q.shape[r - 2]
    var E = q.shape[r - 1]
    var S = k.shape[r - 2]
    var Ev = v.shape[r - 1]
    var batch = q.numel // (L * E)
    var kbatch = k.numel // (S * E)
    var vbatch = v.numel // (S * Ev)

    var mst = List[Int](length=r, fill=0)
    if has_mask and need_dmask:
        var mr = len(mask_shape)
        var mstrides = contiguous_strides(mask_shape)
        for d in range(r):
            var md = d - (r - mr)
            if md >= 0 and mask_shape[md] != 1:
                mst[d] = mstrides[md]
    var m_row_st = mst[r - 2]
    var m_col_st = mst[r - 1]

    var need_ds = need_dq or need_dk or (has_mask and need_dmask)
    var ds = Tensor(shp(L, S)) if need_ds else Tensor(shp(0))

    for bi in range(batch):
        var kbi = bi if kbatch == batch else 0
        var vbi = bi if vbatch == batch else 0
        var p_bi = probs.data.unsafe_offset(bi * L * S)
        var do_bi = do_.data.unsafe_offset(bi * L * Ev)

        # 1. dV[vbi] += P^T @ dO
        if need_dv:
            gemm_tn_into(
                p_bi,
                S,
                do_bi,
                Ev,
                dv.data.unsafe_offset(vbi * S * Ev),
                Ev,
                S,
                Ev,
                L,
                True,
                n_workers,
            )

        if not need_ds:
            continue

        # 2. dP = dO @ V^T -> stored in ds[L, S]
        gemm_nt_into(
            do_bi,
            Ev,
            v.data.unsafe_offset(vbi * S * Ev),
            Ev,
            ds.data,
            S,
            L,
            S,
            Ev,
            False,
            n_workers,
        )

        # 3. Softmax backward in-place: dS_raw[i, j] = P[i, j] * (dP[i, j] - sum_m dP[i, m] * P[i, m])
        for i in range(L):
            var prow = p_bi.unsafe_offset(i * S)
            var drow = ds.data.unsafe_offset(i * S)
            var dv_acc = SIMD[DType.float64, SW](0.0)
            var j = 0
            while j + SW <= S:
                dv_acc = drow.unsafe_load[width=SW](j).cast[DType.float64]().fma(
                    prow.unsafe_load[width=SW](j).cast[DType.float64](), dv_acc
                )
                j += SW
            var dot64 = dv_acc.reduce_add()
            while j < S:
                dot64 += Float64(drow[unsafe_offset=j]) * Float64(prow[unsafe_offset=j])
                j += 1
            var dot = Float32(dot64)
            var dotv = SIMD[F32, SW](dot)
            j = 0
            while j + SW <= S:
                drow.unsafe_store(
                    j,
                    prow.unsafe_load[width=SW](j)
                    * (drow.unsafe_load[width=SW](j) - dotv),
                )
                j += SW
            while j < S:
                drow[unsafe_offset=j] = prow[unsafe_offset=j] * (
                    drow[unsafe_offset=j] - dot
                )
                j += 1

        # 4. Accumulate dmask = dS_raw (unscaled by 1/sqrt(E)) if needed
        if has_mask and need_dmask:
            var m_boff = 0
            var rem = bi
            for d in range(r - 3, -1, -1):
                var sz = q.shape[d]
                var coord = rem % sz
                rem //= sz
                m_boff += coord * mst[d]
            for i in range(L):
                var drow = ds.data.unsafe_offset(i * S)
                var m_row_base = m_boff + i * m_row_st
                for j in range(S):
                    dmask.data[unsafe_offset=m_row_base + j * m_col_st] += drow[
                        unsafe_offset=j
                    ]

        if not (need_dq or need_dk):
            continue

        # 5. Scale dS_scaled = dS_raw * scale in-place
        var sc = scale
        var dsp = ds.data

        def scale_ds[width: Int](idx: Int) {imm}:
            dsp.unsafe_store(
                idx, dsp.unsafe_load[width=width](idx) * SIMD[F32, width](sc)
            )

        vectorize[SW](L * S, scale_ds)

        # 6. dQ[bi] += dS_scaled @ K[kbi]
        if need_dq:
            gemm_nn_into(
                ds.data,
                S,
                k.data.unsafe_offset(kbi * S * E),
                E,
                dq.data.unsafe_offset(bi * L * E),
                E,
                L,
                E,
                S,
                True,
                n_workers,
            )

        # 7. dK[kbi] += dS_scaled^T @ Q[bi]
        if need_dk:
            gemm_tn_into(
                ds.data,
                S,
                q.data.unsafe_offset(bi * L * E),
                E,
                dk.data.unsafe_offset(kbi * S * E),
                E,
                S,
                E,
                L,
                True,
                n_workers,
            )
    _ = ds^


# ============================================================ activations bwd
@inline(.always)
def _act_deriv[
    OP: Int, w: Int
](x: SIMD[F32, w], dy: SIMD[F32, w], p: Float32) -> SIMD[F32, w]:
    var zero = SIMD[F32, w](0.0)
    var one = SIMD[F32, w](1.0)
    comptime if OP == BACT_RELU:
        return x.gt(zero).select(dy, zero)
    elif OP == BACT_GELU:
        var cdf = SIMD[F32, w](0.5) * (one + erf(x * SIMD[F32, w](0.7071067811865476)))
        var pdf = SIMD[F32, w](0.3989422804014327) * exp(SIMD[F32, w](-0.5) * x * x)
        return dy * (cdf + x * pdf)
    elif OP == BACT_GELU_TANH:
        var k = SIMD[F32, w](0.7978845608028654)
        var x2 = x * x
        var u = k * (x + SIMD[F32, w](0.044715) * x2 * x)
        var t = tanh(u)
        var du = k * (one + SIMD[F32, w](0.134145) * x2)
        return dy * (
            SIMD[F32, w](0.5) * (one + t)
            + SIMD[F32, w](0.5) * x * (one - t * t) * du
        )
    elif OP == BACT_SILU:
        var s = one / (one + exp(-x))
        return dy * (s * (one + x * (one - s)))
    elif OP == BACT_TANH:
        var t = tanh(x)
        return dy * (one - t * t)
    elif OP == BACT_SIGMOID:
        var s = one / (one + exp(-x))
        return dy * s * (one - s)
    elif OP == BACT_ELU:
        return x.gt(zero).select(dy, dy * SIMD[F32, w](p) * exp(x))
    elif OP == BACT_SOFTPLUS:
        var s = one / (one + exp(-x))
        return x.gt(SIMD[F32, w](20.0)).select(dy, dy * s)
    elif OP == BACT_HARDSIGMOID:
        var inside = x.gt(SIMD[F32, w](-3.0)) & x.lt(SIMD[F32, w](3.0))
        return inside.select(dy * SIMD[F32, w](1.0 / 6.0), zero)
    elif OP == BACT_HARDSWISH:
        var ge3 = x.ge(SIMD[F32, w](3.0))
        var le_m3 = x.le(SIMD[F32, w](-3.0))
        var mid = dy * (SIMD[F32, w](2.0) * x + SIMD[F32, w](3.0)) * SIMD[F32, w](1.0 / 6.0)
        return le_m3.select(zero, ge3.select(dy, mid))
    elif OP == BACT_MISH:
        var sp = x.gt(SIMD[F32, w](20.0)).select(x, log1p(exp(x)))
        var tsp = tanh(sp)
        var sig = one / (one + exp(-x))
        return dy * (tsp + x * (one - tsp * tsp) * sig)
    else:  # BACT_LEAKY_RELU
        return x.gt(zero).select(dy, dy * SIMD[F32, w](p))


def act_bwd[OP: Int](x: Tensor, dy: Tensor, p: Float32 = 0.0) -> Tensor:
    var dx = Tensor(x.shape)
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data
    var pp = p

    def body[width: Int](i: Int) {imm}:
        dxp.unsafe_store(
            i,
            _act_deriv[OP, width](
                xp.unsafe_load[width=width](i),
                dyp.unsafe_load[width=width](i),
                pp,
            ),
        )

    vectorize[SW](x.numel, body)
    return dx^


def act_bwd_into[OP: Int](mut dx: Tensor, x: Tensor, dy: Tensor, p: Float32 = 0.0):
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data
    var pp = p

    def body[width: Int](i: Int) {imm}:
        dxp.unsafe_store(
            i,
            dxp.unsafe_load[width=width](i)
            + _act_deriv[OP, width](
                xp.unsafe_load[width=width](i),
                dyp.unsafe_load[width=width](i),
                pp,
            ),
        )

    vectorize[SW](x.numel, body)


def clamp_bwd(x: Tensor, dy: Tensor, lo_in: Float32, hi_in: Float32) -> Tensor:
    var dx = Tensor(x.shape)
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data
    var lo = lo_in
    var hi = hi_in

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        var g = dyp.unsafe_load[width=width](i)
        var keep = v.gt(SIMD[F32, width](lo)) & v.lt(SIMD[F32, width](hi))
        dxp.unsafe_store(i, keep.select(g, SIMD[F32, width](0.0)))

    vectorize[SW](x.numel, body)
    return dx^


def clamp_bwd_into(
    mut dx: Tensor, x: Tensor, dy: Tensor, lo_in: Float32, hi_in: Float32
):
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data
    var lo = lo_in
    var hi = hi_in

    def body[width: Int](i: Int) {imm}:
        var v = xp.unsafe_load[width=width](i)
        var g = dyp.unsafe_load[width=width](i)
        var keep = v.gt(SIMD[F32, width](lo)) & v.lt(SIMD[F32, width](hi))
        dxp.unsafe_store(
            i, dxp.unsafe_load[width=width](i) + keep.select(g, SIMD[F32, width](0.0))
        )

    vectorize[SW](x.numel, body)


# ============================================================ elementwise bwd
def add_bwd(
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    if need_da:
        accum_grad(da, dy)
    if need_db:
        accum_grad(db, dy)


def sub_bwd(
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    if need_da:
        accum_grad(da, dy)
    if need_db:
        accum_neg_grad(db, dy)


def _bcast_strides(src: Tensor, out_shape: List[Int]) -> List[Int]:
    var r = len(out_shape)
    var rs = src.rank()
    var st = List[Int](length=r, fill=0)
    for i in range(r):
        if i >= r - rs:
            var d = src.shape[i - (r - rs)]
            if d != 1:
                st[i] = src.strides[i - (r - rs)]
    return st^


def mul_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    if dy.numel <= 0 or (not need_da and not need_db):
        return
    var fast_a = (not need_da) or (da.numel == dy.numel and b.numel == dy.numel)
    var fast_b = (not need_db) or (db.numel == dy.numel and a.numel == dy.numel)
    if fast_a and fast_b:
        var ap = a.data
        var bp = b.data
        var dyp = dy.data
        if need_da:
            var dap = da.data

            def body_a[width: Int](i: Int) {imm}:
                dap.unsafe_store(
                    i,
                    dyp.unsafe_load[width=width](i).fma(
                        bp.unsafe_load[width=width](i),
                        dap.unsafe_load[width=width](i),
                    ),
                )

            vectorize[SW](dy.numel, body_a)
        if need_db:
            var dbp = db.data

            def body_b[width: Int](i: Int) {imm}:
                dbp.unsafe_store(
                    i,
                    dyp.unsafe_load[width=width](i).fma(
                        ap.unsafe_load[width=width](i),
                        dbp.unsafe_load[width=width](i),
                    ),
                )

            vectorize[SW](dy.numel, body_b)
        return

    var r = dy.rank()
    if r == 0:
        var g = dy.get(0)
        if need_da:
            da.data[unsafe_offset=0] += g * b.get(0)
        if need_db:
            db.data[unsafe_offset=0] += g * a.get(0)
        return
    var sa = _bcast_strides(da, dy.shape) if need_da else _bcast_strides(a, dy.shape)
    var sb = _bcast_strides(db, dy.shape) if need_db else _bcast_strides(b, dy.shape)
    var idx = List[Int](length=r, fill=0)
    var oa = 0
    var ob = 0
    for o in range(dy.numel):
        var g = dy.data[unsafe_offset=o]
        if need_da:
            da.data[unsafe_offset=oa] += g * b.data[unsafe_offset=ob]
        if need_db:
            db.data[unsafe_offset=ob] += g * a.data[unsafe_offset=oa]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            oa += sa[k]
            ob += sb[k]
            if idx[k] < dy.shape[k]:
                break
            oa -= sa[k] * dy.shape[k]
            ob -= sb[k] * dy.shape[k]
            idx[k] = 0
            k -= 1


def div_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    if dy.numel <= 0:
        return
    if a.numel == dy.numel and b.numel == dy.numel:
        var ap = a.data
        var bp = b.data
        var dyp = dy.data
        if need_da:
            var dap = da.data

            def body_a[width: Int](i: Int) {imm}:
                dap.unsafe_store(
                    i,
                    dap.unsafe_load[width=width](i)
                    + dyp.unsafe_load[width=width](i) / bp.unsafe_load[width=width](i),
                )

            vectorize[SW](dy.numel, body_a)
        if need_db:
            var dbp = db.data

            def body_b[width: Int](i: Int) {imm}:
                var bv = bp.unsafe_load[width=width](i)
                dbp.unsafe_store(
                    i,
                    dbp.unsafe_load[width=width](i)
                    - dyp.unsafe_load[width=width](i)
                    * ap.unsafe_load[width=width](i)
                    / (bv * bv),
                )

            vectorize[SW](dy.numel, body_b)
        return

    var r = dy.rank()
    if r == 0:
        var g = dy.get(0)
        var bv = b.get(0)
        if need_da:
            da.data[unsafe_offset=0] += g / bv
        if need_db:
            db.data[unsafe_offset=0] -= g * a.get(0) / (bv * bv)
        return
    var sa = _bcast_strides(a, dy.shape)
    var sb = _bcast_strides(b, dy.shape)
    var idx = List[Int](length=r, fill=0)
    var oa = 0
    var ob = 0
    for o in range(dy.numel):
        var g = dy.data[unsafe_offset=o]
        var bv = b.data[unsafe_offset=ob]
        if need_da:
            da.data[unsafe_offset=oa] += g / bv
        if need_db:
            db.data[unsafe_offset=ob] -= g * a.data[unsafe_offset=oa] / (bv * bv)
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            oa += sa[k]
            ob += sb[k]
            if idx[k] < dy.shape[k]:
                break
            oa -= sa[k] * dy.shape[k]
            ob -= sb[k] * dy.shape[k]
            idx[k] = 0
            k -= 1


def pow_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    if dy.numel <= 0:
        return
    var r = dy.rank()
    if r == 0:
        var g = dy.get(0)
        var av = a.get(0)
        var bv = b.get(0)
        if need_da and bv != 0.0:
            da.data[unsafe_offset=0] += g * bv * (av ** (bv - 1.0))
        if need_db and av > 0.0:
            db.data[unsafe_offset=0] += g * (av**bv) * log(av)
        return
    var sa = _bcast_strides(a, dy.shape)
    var sb = _bcast_strides(b, dy.shape)
    var idx = List[Int](length=r, fill=0)
    var oa = 0
    var ob = 0
    for o in range(dy.numel):
        var g = dy.data[unsafe_offset=o]
        var av = a.data[unsafe_offset=oa]
        var bv = b.data[unsafe_offset=ob]
        if need_da and bv != 0.0:
            da.data[unsafe_offset=oa] += g * bv * (av ** (bv - 1.0))
        if need_db and av > 0.0:
            db.data[unsafe_offset=ob] += g * (av**bv) * log(av)
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            oa += sa[k]
            ob += sb[k]
            if idx[k] < dy.shape[k]:
                break
            oa -= sa[k] * dy.shape[k]
            ob -= sb[k] * dy.shape[k]
            idx[k] = 0
            k -= 1


def _minmax_bwd[
    IS_MAX: Bool
](
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    if dy.numel <= 0:
        return
    var r = dy.rank()
    if r == 0:
        var g = dy.get(0)
        var av = a.get(0)
        var bv = b.get(0)
        var a_wins = (av > bv) if IS_MAX else (av < bv)
        var eq = av == bv
        if need_da:
            da.data[unsafe_offset=0] += g if a_wins else (Float32(0.5) * g if eq else Float32(0.0))
        if need_db:
            db.data[unsafe_offset=0] += Float32(0.0) if a_wins else (Float32(0.5) * g if eq else g)
        return
    var sa = _bcast_strides(a, dy.shape)
    var sb = _bcast_strides(b, dy.shape)
    var idx = List[Int](length=r, fill=0)
    var oa = 0
    var ob = 0
    for o in range(dy.numel):
        var g = dy.data[unsafe_offset=o]
        var av = a.data[unsafe_offset=oa]
        var bv = b.data[unsafe_offset=ob]
        var a_wins = (av > bv) if IS_MAX else (av < bv)
        var eq = av == bv
        if need_da:
            if a_wins:
                da.data[unsafe_offset=oa] += g
            elif eq:
                da.data[unsafe_offset=oa] += Float32(0.5) * g
        if need_db:
            if eq:
                db.data[unsafe_offset=ob] += Float32(0.5) * g
            elif not a_wins:
                db.data[unsafe_offset=ob] += g
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            oa += sa[k]
            ob += sb[k]
            if idx[k] < dy.shape[k]:
                break
            oa -= sa[k] * dy.shape[k]
            ob -= sb[k] * dy.shape[k]
            idx[k] = 0
            k -= 1


def maximum_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    _minmax_bwd[True](a, b, dy, da, db, need_da, need_db)


def minimum_bwd(
    a: Tensor,
    b: Tensor,
    dy: Tensor,
    mut da: Tensor,
    mut db: Tensor,
    need_da: Bool = True,
    need_db: Bool = True,
):
    _minmax_bwd[False](a, b, dy, da, db, need_da, need_db)


@inline(.always)
def _scalar_deriv[
    OP: Int, w: Int
](x: SIMD[F32, w], dy: SIMD[F32, w], s: Float32) -> SIMD[F32, w]:
    var sv = SIMD[F32, w](s)
    comptime if OP == BSC_ADD or OP == BSC_SUB:
        return dy
    elif OP == BSC_RSUB:
        return -dy
    elif OP == BSC_MUL:
        return dy * sv
    elif OP == BSC_DIV:
        return dy / sv
    elif OP == BSC_RDIV:
        return -dy * sv / (x * x)
    else:  # BSC_POW
        return dy * sv * (x ** SIMD[F32, w](s - 1.0))


def scalar_op_bwd[OP: Int](x: Tensor, dy: Tensor, s_in: Float32) -> Tensor:
    var dx = Tensor(dy.shape)
    var s = s_in
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data
    comptime if OP == BSC_POW:
        if s == 0.0:
            zero_tensor(dx)
            return dx^

    def body[width: Int](i: Int) {imm}:
        comptime if OP == BSC_RDIV or OP == BSC_POW:
            var xv = xp.unsafe_load[width=width](i)
            dxp.unsafe_store(
                i, _scalar_deriv[OP, width](xv, dyp.unsafe_load[width=width](i), s)
            )
        else:
            dxp.unsafe_store(
                i,
                _scalar_deriv[OP, width](
                    SIMD[F32, width](0.0), dyp.unsafe_load[width=width](i), s
                ),
            )

    vectorize[SW](dy.numel, body)
    return dx^


def scalar_op_bwd_into[OP: Int](mut dx: Tensor, x: Tensor, dy: Tensor, s_in: Float32):
    var s = s_in
    comptime if OP == BSC_POW:
        if s == 0.0:
            return
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data

    def body[width: Int](i: Int) {imm}:
        comptime if OP == BSC_RDIV or OP == BSC_POW:
            var xv = xp.unsafe_load[width=width](i)
            dxp.unsafe_store(
                i,
                dxp.unsafe_load[width=width](i)
                + _scalar_deriv[OP, width](xv, dyp.unsafe_load[width=width](i), s),
            )
        else:
            dxp.unsafe_store(
                i,
                dxp.unsafe_load[width=width](i)
                + _scalar_deriv[OP, width](
                    SIMD[F32, width](0.0), dyp.unsafe_load[width=width](i), s
                ),
            )

    vectorize[SW](dy.numel, body)


@inline(.always)
def _um_deriv[
    OP: Int, w: Int
](x: SIMD[F32, w], dy: SIMD[F32, w]) -> SIMD[F32, w]:
    var zero = SIMD[F32, w](0.0)
    comptime if OP == BUM_NEG:
        return -dy
    elif OP == BUM_EXP:
        return dy * exp(x)
    elif OP == BUM_LOG:
        return dy / x
    elif OP == BUM_SQRT:
        return dy / (SIMD[F32, w](2.0) * sqrt(x))
    elif OP == BUM_RSQRT:
        return SIMD[F32, w](-0.5) * dy / (x * sqrt(x))
    elif OP == BUM_ABS:
        var pos = x.gt(zero).select(dy, zero)
        return x.lt(zero).select(-dy, pos)
    elif OP == BUM_SQUARE:
        return SIMD[F32, w](2.0) * x * dy
    elif OP == BUM_SIN:
        return dy * cos(x)
    elif OP == BUM_COS:
        return -dy * sin(x)
    else:  # BUM_RECIP
        return -dy / (x * x)


def unary_math_bwd[OP: Int](x: Tensor, dy: Tensor) -> Tensor:
    var dx = Tensor(dy.shape)
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data

    def body[width: Int](i: Int) {imm}:
        comptime if OP == BUM_NEG:
            dxp.unsafe_store(i, -dyp.unsafe_load[width=width](i))
        else:
            dxp.unsafe_store(
                i,
                _um_deriv[OP, width](
                    xp.unsafe_load[width=width](i),
                    dyp.unsafe_load[width=width](i),
                ),
            )

    vectorize[SW](dy.numel, body)
    return dx^


def unary_math_bwd_into[OP: Int](mut dx: Tensor, x: Tensor, dy: Tensor):
    var xp = x.data
    var dyp = dy.data
    var dxp = dx.data

    def body[width: Int](i: Int) {imm}:
        comptime if OP == BUM_NEG:
            dxp.unsafe_store(
                i,
                dxp.unsafe_load[width=width](i) - dyp.unsafe_load[width=width](i),
            )
        else:
            dxp.unsafe_store(
                i,
                dxp.unsafe_load[width=width](i)
                + _um_deriv[OP, width](
                    xp.unsafe_load[width=width](i),
                    dyp.unsafe_load[width=width](i),
                ),
            )

    vectorize[SW](dy.numel, body)


def where_bwd(
    cond: Tensor,
    dy: Tensor,
    mut dx: Tensor,
    mut dy_in: Tensor,
    need_dx: Bool = True,
    need_dy: Bool = True,
):
    if dy.numel <= 0:
        return
    if cond.numel == dy.numel and (not need_dx or dx.numel == dy.numel) and (not need_dy or dy_in.numel == dy.numel):
        var cp = cond.data
        var dyp = dy.data
        if need_dx:
            var dxp = dx.data

            def bx[width: Int](i: Int) {imm}:
                var m = cp.unsafe_load[width=width](i).ne(SIMD[F32, width](0.0))
                dxp.unsafe_store(
                    i,
                    dxp.unsafe_load[width=width](i)
                    + m.select(dyp.unsafe_load[width=width](i), SIMD[F32, width](0.0)),
                )

            vectorize[SW](dy.numel, bx)
        if need_dy:
            var dyip = dy_in.data

            def by[width: Int](i: Int) {imm}:
                var m = cp.unsafe_load[width=width](i).eq(SIMD[F32, width](0.0))
                dyip.unsafe_store(
                    i,
                    dyip.unsafe_load[width=width](i)
                    + m.select(dyp.unsafe_load[width=width](i), SIMD[F32, width](0.0)),
                )

            vectorize[SW](dy.numel, by)
        return

    var r = dy.rank()
    if r == 0:
        if cond.get(0) != 0.0:
            if need_dx:
                dx.data[unsafe_offset=0] += dy.get(0)
        else:
            if need_dy:
                dy_in.data[unsafe_offset=0] += dy.get(0)
        return
    var sc = _bcast_strides(cond, dy.shape)
    var sx = _bcast_strides(dx, dy.shape) if need_dx else List[Int](length=r, fill=0)
    var sy = _bcast_strides(dy_in, dy.shape) if need_dy else List[Int](length=r, fill=0)
    var idx = List[Int](length=r, fill=0)
    var oc = 0
    var ox = 0
    var oy = 0
    for o in range(dy.numel):
        var g = dy.data[unsafe_offset=o]
        if cond.data[unsafe_offset=oc] != 0.0:
            if need_dx:
                dx.data[unsafe_offset=ox] += g
        else:
            if need_dy:
                dy_in.data[unsafe_offset=oy] += g
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            oc += sc[k]
            ox += sx[k]
            oy += sy[k]
            if idx[k] < dy.shape[k]:
                break
            oc -= sc[k] * dy.shape[k]
            ox -= sx[k] * dy.shape[k]
            oy -= sy[k] * dy.shape[k]
            idx[k] = 0
            k -= 1


def masked_fill_bwd(mask: Tensor, dy: Tensor, mut dx: Tensor):
    """Backward for masked_fill(x, mask, val): pass grad where mask == 0."""
    if dy.numel <= 0:
        return
    if mask.numel == dy.numel and dx.numel == dy.numel:
        var mp = mask.data
        var dyp = dy.data
        var dxp = dx.data

        def body[width: Int](i: Int) {imm}:
            var keep = mp.unsafe_load[width=width](i).eq(SIMD[F32, width](0.0))
            dxp.unsafe_store(
                i,
                dxp.unsafe_load[width=width](i)
                + keep.select(dyp.unsafe_load[width=width](i), SIMD[F32, width](0.0)),
            )

        vectorize[SW](dy.numel, body)
        return
    var r = dy.rank()
    if r == 0:
        if mask.get(0) == 0.0:
            dx.data[unsafe_offset=0] += dy.get(0)
        return
    var sm = _bcast_strides(mask, dy.shape)
    var sx = _bcast_strides(dx, dy.shape)
    var idx = List[Int](length=r, fill=0)
    var om = 0
    var ox = 0
    for o in range(dy.numel):
        if mask.data[unsafe_offset=om] == 0.0:
            dx.data[unsafe_offset=ox] += dy.data[unsafe_offset=o]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            om += sm[k]
            ox += sx[k]
            if idx[k] < dy.shape[k]:
                break
            om -= sm[k] * dy.shape[k]
            ox -= sx[k] * dy.shape[k]
            idx[k] = 0
            k -= 1


def masked_fill_val_bwd(mask: Tensor, dy: Tensor, mut dval: Tensor):
    """Backward w.r.t. scalar tensor `val` in masked_fill_tensor."""
    if dy.numel <= 0:
        return
    var acc: Float32 = 0.0
    var r = dy.rank()
    if r == 0:
        if mask.get(0) != 0.0:
            dval.data[unsafe_offset=0] += dy.get(0)
        return
    var sm = _bcast_strides(mask, dy.shape)
    var idx = List[Int](length=r, fill=0)
    var om = 0
    for o in range(dy.numel):
        if mask.data[unsafe_offset=om] != 0.0:
            acc += dy.data[unsafe_offset=o]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            om += sm[k]
            if idx[k] < dy.shape[k]:
                break
            om -= sm[k] * dy.shape[k]
            idx[k] = 0
            k -= 1
    dval.data[unsafe_offset=0] += acc


# =============================================================== reduce bwd
def _expand_reduced(
    dy: Tensor, x_shape: List[Int], dims: List[Int], keepdim: Bool, scale: Float32
) -> Tensor:
    var r = len(x_shape)
    if r == 0:
        var out0 = Tensor(List[Int]())
        out0.data[unsafe_offset=0] = dy.get(0) * scale
        return out0^
    var is_red = List[Bool](length=r, fill=False)
    if len(dims) == 0:
        for i in range(r):
            is_red[i] = True
    else:
        for d in dims:
            is_red[norm_dim(d, r)] = True

    var dy_keep_shape = List[Int]()
    for i in range(r):
        dy_keep_shape.append(1 if is_red[i] else x_shape[i])
    var dy_st_raw = contiguous_strides(dy_keep_shape)
    var st = List[Int](length=r, fill=0)
    for i in range(r):
        if not is_red[i]:
            st[i] = dy_st_raw[i]

    var dx = Tensor(x_shape)
    var idx = List[Int](length=r, fill=0)
    var src = 0
    for o in range(dx.numel):
        dx.data[unsafe_offset=o] = dy.data[unsafe_offset=src] * scale
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            src += st[k]
            if idx[k] < x_shape[k]:
                break
            src -= st[k] * x_shape[k]
            idx[k] = 0
            k -= 1
    return dx^


def sum_bwd(
    dy: Tensor, x_shape: List[Int], dims: List[Int], keepdim: Bool
) -> Tensor:
    return _expand_reduced(dy, x_shape, dims, keepdim, Float32(1.0))


def mean_bwd(
    dy: Tensor, x_shape: List[Int], dims: List[Int], keepdim: Bool
) -> Tensor:
    var red = numel_of(x_shape) // max(dy.numel, 1)
    var scale = Float32(1.0) / Float32(max(red, 1))
    return _expand_reduced(dy, x_shape, dims, keepdim, scale)


def var_dims_bwd(
    x: Tensor,
    dy: Tensor,
    dims: List[Int],
    correction: Float32,
    keepdim: Bool,
) -> Tensor:
    """Exact backward for var_dims(x, dims, correction, keepdim)."""
    var r = x.rank()
    if r == 0:
        return Tensor.zeros(List[Int]())
    var is_red = List[Bool](length=r, fill=False)
    if len(dims) == 0:
        for i in range(r):
            is_red[i] = True
    else:
        for d in dims:
            is_red[norm_dim(d, r)] = True

    var red = 1
    var keep_shape = List[Int]()
    for i in range(r):
        if is_red[i]:
            red *= x.shape[i]
            keep_shape.append(1)
        else:
            keep_shape.append(x.shape[i])

    var denom = Float32(red) - correction
    if denom <= 0.0:
        return Tensor.zeros(x.shape)

    # Compute mean into `mu` of shape keep_shape
    var mu = Tensor.zeros(keep_shape)
    var mst_raw = contiguous_strides(keep_shape)
    var st = List[Int](length=r, fill=0)
    for i in range(r):
        if not is_red[i]:
            st[i] = mst_raw[i]

    var idx = List[Int](length=r, fill=0)
    var dst = 0
    for o in range(x.numel):
        mu.data[unsafe_offset=dst] += x.data[unsafe_offset=o]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            dst += st[k]
            if idx[k] < x.shape[k]:
                break
            dst -= st[k] * x.shape[k]
            idx[k] = 0
            k -= 1
    var inv_red = Float32(1.0) / Float32(red)
    for i in range(mu.numel):
        mu.data[unsafe_offset=i] *= inv_red

    var dx = Tensor(x.shape)
    var scale = Float32(2.0) / denom
    idx = List[Int](length=r, fill=0)
    dst = 0
    for o in range(x.numel):
        dx.data[unsafe_offset=o] = (
            scale * (x.data[unsafe_offset=o] - mu.data[unsafe_offset=dst])
            * dy.data[unsafe_offset=dst]
        )
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            dst += st[k]
            if idx[k] < x.shape[k]:
                break
            dst -= st[k] * x.shape[k]
            idx[k] = 0
            k -= 1
    _ = mu^
    return dx^


def _extrema_bwd(
    x: Tensor,
    y: Tensor,
    dy: Tensor,
    dims: List[Int],
    keepdim: Bool,
    first_only: Bool,
) -> Tensor:
    """Exact backward for amax/amin/max.dim/min.dim over arbitrary dims."""
    var r = x.rank()
    if r == 0:
        return dy.copy()
    var dx = Tensor.zeros(x.shape)
    if x.numel <= 0 or y.numel <= 0:
        return dx^
    var is_red = List[Bool](length=r, fill=False)
    if len(dims) == 0:
        for i in range(r):
            is_red[i] = True
    else:
        for d in dims:
            is_red[norm_dim(d, r)] = True
    var keep_shape = List[Int]()
    for i in range(r):
        keep_shape.append(1 if is_red[i] else x.shape[i])
    var kst = contiguous_strides(keep_shape)
    var st = List[Int](length=r, fill=0)
    for i in range(r):
        if not is_red[i]:
            st[i] = kst[i]

    if first_only:
        var seen = List[Bool](length=y.numel, fill=False)
        var idx = List[Int](length=r, fill=0)
        var dst = 0
        for o in range(x.numel):
            if not seen[dst] and x.data[unsafe_offset=o] == y.data[unsafe_offset=dst]:
                dx.data[unsafe_offset=o] = dy.data[unsafe_offset=dst]
                seen[dst] = True
            var k = r - 1
            while k >= 0:
                idx[k] += 1
                dst += st[k]
                if idx[k] < x.shape[k]:
                    break
                dst -= st[k] * x.shape[k]
                idx[k] = 0
                k -= 1
        return dx^

    var counts = List[Int](length=y.numel, fill=0)
    var idx = List[Int](length=r, fill=0)
    var dst = 0
    for o in range(x.numel):
        if x.data[unsafe_offset=o] == y.data[unsafe_offset=dst]:
            counts[dst] += 1
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            dst += st[k]
            if idx[k] < x.shape[k]:
                break
            dst -= st[k] * x.shape[k]
            idx[k] = 0
            k -= 1

    idx = List[Int](length=r, fill=0)
    dst = 0
    for o in range(x.numel):
        if x.data[unsafe_offset=o] == y.data[unsafe_offset=dst] and counts[dst] > 0:
            dx.data[unsafe_offset=o] = dy.data[unsafe_offset=dst] / Float32(counts[dst])
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            dst += st[k]
            if idx[k] < x.shape[k]:
                break
            dst -= st[k] * x.shape[k]
            idx[k] = 0
            k -= 1
    return dx^


def amax_bwd(
    x: Tensor,
    y: Tensor,
    dy: Tensor,
    dims: List[Int],
    keepdim: Bool,
    first_only: Bool = False,
) -> Tensor:
    return _extrema_bwd(x, y, dy, dims, keepdim, first_only)


def amin_bwd(
    x: Tensor,
    y: Tensor,
    dy: Tensor,
    dims: List[Int],
    keepdim: Bool,
    first_only: Bool = False,
) -> Tensor:
    return _extrema_bwd(x, y, dy, dims, keepdim, first_only)


# ================================================================ shape bwd
def reshape_bwd(dy: Tensor, x_shape: List[Int]) -> Tensor:
    var dx = dy.copy()
    return dx^.reshaped(x_shape)


def permute_bwd(dy: Tensor, perm: List[Int]) -> Tensor:
    var r = len(perm)
    var inv = List[Int](length=r, fill=0)
    for i in range(r):
        inv[norm_dim(perm[i], r)] = i
    return permute(dy, inv)


def transpose_bwd(dy: Tensor, d0: Int, d1: Int) -> Tensor:
    var r = dy.rank()
    var perm = List[Int]()
    for i in range(r):
        perm.append(i)
    var a = norm_dim(d0, r)
    var b = norm_dim(d1, r)
    perm[a] = b
    perm[b] = a
    return permute(dy, perm)


def slice_bwd_into(
    mut dx: Tensor, dy: Tensor, dim: Int, start_in: Int, end_in: Int, step: Int
):
    """Scatter-add `dy` into `dx` along `dim` matching `slice_dim(x, dim, start, end, step)`."""
    var d = norm_dim(dim, dx.rank())
    var n = dx.shape[d]
    var start = start_in
    var end = end_in
    if start < 0:
        start += n
    if end < 0:
        end += n
    start = min(max(start, 0), n)
    end = min(max(end, start), n)
    var cnt = max(0, (end - start + step - 1) // step)
    if cnt <= 0 or dy.numel <= 0:
        return
    var inner = 1
    for i in range(d + 1, dx.rank()):
        inner *= dx.shape[i]
    var outer = dx.numel // max(n * inner, 1)
    for o in range(outer):
        for k in range(cnt):
            var dp = dx.data.unsafe_offset((o * n + start + k * step) * inner)
            var sp = dy.data.unsafe_offset((o * cnt + k) * inner)

            def acc[width: Int](i: Int) {imm}:
                dp.unsafe_store(
                    i,
                    dp.unsafe_load[width=width](i) + sp.unsafe_load[width=width](i),
                )

            vectorize[SW](inner, acc)


def select_bwd_into(mut dx: Tensor, dy: Tensor, dim: Int, index: Int):
    """Scatter-add `dy` into `dx` at slice `index` along `dim`."""
    var d = norm_dim(dim, dx.rank())
    var idx = index if index >= 0 else index + dx.shape[d]
    var n = dx.shape[d]
    var inner = 1
    for i in range(d + 1, dx.rank()):
        inner *= dx.shape[i]
    var outer = dx.numel // max(n * inner, 1)
    for o in range(outer):
        var dp = dx.data.unsafe_offset((o * n + idx) * inner)
        var sp = dy.data.unsafe_offset(o * inner)

        def acc[width: Int](i: Int) {imm}:
            dp.unsafe_store(
                i,
                dp.unsafe_load[width=width](i) + sp.unsafe_load[width=width](i),
            )

        vectorize[SW](inner, acc)


def cat_bwd(dy: Tensor, dim: Int, offset: Int, size: Int) -> Tensor:
    return slice_dim(dy, dim, offset, offset + size, 1)


def stack_bwd(dy: Tensor, dim: Int, index: Int) -> Tensor:
    return select(dy, dim, index)


def expand_bwd(dy: Tensor, x_shape: List[Int]) -> Tensor:
    return reduce_grad_to_shape(dy, x_shape)


def repeat_bwd(dy: Tensor, x_shape: List[Int], repeats: List[Int]) -> Tensor:
    """Sum tiled slices of `dy` back into `x_shape`."""
    var dx = Tensor.zeros(x_shape)
    if dy.numel <= 0 or dx.numel <= 0:
        return dx^
    var r = len(repeats)
    var rx = len(x_shape)
    if r == 0:
        add_into(dx, dy)
        return dx^
    var pad = r - rx
    var xpad = List[Int](length=r, fill=1)
    var xst = List[Int](length=r, fill=0)
    var raw_xst = contiguous_strides(x_shape)
    for i in range(r):
        if i >= pad:
            xpad[i] = x_shape[i - pad]
            xst[i] = raw_xst[i - pad]
    var inner_x = xpad[r - 1]
    var inner_rep = repeats[r - 1]
    var inner_out = dy.shape[r - 1]
    var outer = dy.numel // max(inner_out, 1)
    var idx = List[Int](length=max(r - 1, 1), fill=0)
    for o in range(outer):
        var dst = 0
        for d in range(r - 1):
            dst += (idx[d] % xpad[d]) * xst[d]
        var dp = dx.data.unsafe_offset(dst)
        var yp = dy.data.unsafe_offset(o * inner_out)
        for rep in range(inner_rep):
            var sp = yp.unsafe_offset(rep * inner_x)

            def acc[width: Int](i: Int) {imm}:
                dp.unsafe_store(
                    i,
                    dp.unsafe_load[width=width](i) + sp.unsafe_load[width=width](i),
                )

            vectorize[SW](inner_x, acc)
        var k = r - 2
        while k >= 0:
            idx[k] += 1
            if idx[k] < dy.shape[k]:
                break
            idx[k] = 0
            k -= 1
    return dx^


def pad_bwd(dy: Tensor, x_shape: List[Int], pads: List[Int]) -> Tensor:
    """Inverse of constant_pad: extract interior region matching `x_shape`."""
    var r = len(x_shape)
    var lo = List[Int](length=r, fill=0)
    for i in range(len(pads) // 2):
        var d = r - 1 - i
        lo[d] = pads[2 * i]
    var dx = Tensor.zeros(x_shape)
    var idx = List[Int](length=r, fill=0)
    for s in range(dx.numel):
        var ok = True
        var dst = 0
        for d in range(r):
            var o = idx[d] + lo[d]
            if o < 0 or o >= dy.shape[d]:
                ok = False
            dst += o * dy.strides[d]
        if ok:
            dx.data[unsafe_offset=s] = dy.data[unsafe_offset=dst]
        var k = r - 1
        while k >= 0:
            idx[k] += 1
            if idx[k] < x_shape[k]:
                break
            idx[k] = 0
            k -= 1
    return dx^


def embedding_bwd_into(mut dw: Tensor, idx: Tensor, dy: Tensor):
    """Scatter-add dy[*, D] into dw[V, D] at indices idx[*]."""
    var D = dw.shape[1]
    for i in range(idx.numel):
        var row = Int(idx.get(i))
        var dp = dw.data.unsafe_offset(row * D)
        var sp = dy.data.unsafe_offset(i * D)

        def acc[width: Int](j: Int) {imm}:
            dp.unsafe_store(
                j,
                dp.unsafe_load[width=width](j) + sp.unsafe_load[width=width](j),
            )

        vectorize[SW](D, acc)


def unsqueeze_shape(sh: List[Int], dim: Int) -> List[Int]:
    var r = len(sh)
    var d = dim if dim >= 0 else dim + r + 1
    var out = List[Int]()
    for i in range(r + 1):
        if i == d:
            out.append(1)
        if i < r:
            out.append(sh[i])
    return out^


def squeeze_shape(sh: List[Int], dim: Int) -> List[Int]:
    var r = len(sh)
    var d = norm_dim(dim, r)
    var out = List[Int]()
    for i in range(r):
        if i == d and sh[i] == 1:
            continue
        out.append(sh[i])
    return out^


def squeeze_all_shape(sh: List[Int]) -> List[Int]:
    var out = List[Int]()
    for i in range(len(sh)):
        if sh[i] != 1:
            out.append(sh[i])
    return out^


def flatten_shape(sh: List[Int], start_dim: Int, end_dim: Int) -> List[Int]:
    var r = len(sh)
    var sd = norm_dim(start_dim, r)
    var ed = norm_dim(end_dim, r)
    var out = List[Int]()
    var prod = 1
    for i in range(r):
        if i < sd or i > ed:
            out.append(sh[i])
        else:
            prod *= sh[i]
            if i == ed:
                out.append(prod)
    return out^


def stack_shape(sh: List[Int], dim: Int, count: Int) -> List[Int]:
    var r = len(sh)
    var d = dim if dim >= 0 else dim + r + 1
    var out = List[Int]()
    for i in range(r + 1):
        if i == d:
            out.append(count)
        if i < r:
            out.append(sh[i])
    return out^


def cat_shape(sh: List[Int], dim: Int, total_d: Int) -> List[Int]:
    var r = len(sh)
    var d = norm_dim(dim, r)
    var out = sh.copy()
    out[d] = total_d
    return out^

