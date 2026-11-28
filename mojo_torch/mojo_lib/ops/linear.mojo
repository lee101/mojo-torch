# Linear algebra: GEMM micro-kernel, linear, mm, addmm, bmm, matmul.
from std.sys import simd_width_of
from tensor import Tensor, FPtr, shp
from tuning import MM_MR, MM_NV, MV_NV

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op gemm
# Bias modes for gemm_into.
comptime BIAS_NONE = 0
comptime BIAS_COL = 1  # bias[j] added to every row (linear layers)
comptime BIAS_ROW = 2  # bias[i] added to every column (conv as GEMM)


@inline(.always)
def _mm_tile[
    MR: Int, NV: Int
](
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    i0: Int,
    j0: Int,
    K: Int,
    bias: FPtr,
    bias_mode: Int,
):
    """C[i0:i0+MR, j0:j0+NV*SW] = A[i0:i0+MR, :] @ B[:, j0:...] (+ bias).

    Accumulators live in MR*NV SIMD registers; the k loop streams one row of
    B (NV vectors) and broadcasts MR scalars of A per step.
    """
    var acc = Array[SIMD[F32, SW], MR * NV](fill=0)
    if bias_mode == BIAS_COL:
        comptime for v in range(NV):
            var bv = bias.unsafe_load[width=SW](j0 + v * SW)
            comptime for r in range(MR):
                acc[r * NV + v] = bv
    elif bias_mode == BIAS_ROW:
        comptime for r in range(MR):
            var bs = SIMD[F32, SW](bias[unsafe_offset=i0 + r])
            comptime for v in range(NV):
                acc[r * NV + v] = bs
    var arow = a.unsafe_offset(i0 * lda)
    var bcol = b.unsafe_offset(j0)
    for k in range(K):
        var av = Array[SIMD[F32, SW], MR](fill=0)
        comptime for r in range(MR):
            av[r] = SIMD[F32, SW](arow[unsafe_offset=r * lda + k])
        var brow = bcol.unsafe_offset(k * ldb)
        comptime for v in range(NV):
            var bv = brow.unsafe_load[width=SW](v * SW)
            comptime for r in range(MR):
                acc[r * NV + v] = av[r].fma(bv, acc[r * NV + v])
    comptime for r in range(MR):
        var crow = c.unsafe_offset((i0 + r) * ldc + j0)
        comptime for v in range(NV):
            crow.unsafe_store(v * SW, acc[r * NV + v])


@inline(.always)
def _mm_scalar(
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    i: Int,
    j: Int,
    K: Int,
    bias: FPtr,
    bias_mode: Int,
):
    var s: Float32 = 0
    if bias_mode == BIAS_COL:
        s = bias[unsafe_offset=j]
    elif bias_mode == BIAS_ROW:
        s = bias[unsafe_offset=i]
    for k in range(K):
        s += a[unsafe_offset=i * lda + k] * b[unsafe_offset=k * ldb + j]
    c[unsafe_offset=i * ldc + j] = s


def _mm_rows[
    MR: Int, NV: Int
](
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    i0: Int,
    N: Int,
    K: Int,
    bias: FPtr,
    bias_mode: Int,
):
    comptime NB = NV * SW
    var j = 0
    while j + NB <= N:
        _mm_tile[MR, NV](a, lda, b, ldb, c, ldc, i0, j, K, bias, bias_mode)
        j += NB
    comptime if NV > 2:
        while j + 2 * SW <= N:
            _mm_tile[MR, 2](a, lda, b, ldb, c, ldc, i0, j, K, bias, bias_mode)
            j += 2 * SW
    while j + SW <= N:
        _mm_tile[MR, 1](a, lda, b, ldb, c, ldc, i0, j, K, bias, bias_mode)
        j += SW
    while j < N:
        for r in range(MR):
            _mm_scalar(a, lda, b, ldb, c, ldc, i0 + r, j, K, bias, bias_mode)
        j += 1


def gemm_into_t[
    MR: Int, NV: Int, NV1: Int
](
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    M: Int,
    N: Int,
    K: Int,
    bias: FPtr,
    bias_mode: Int,
):
    var i = 0
    while i + MR <= M:
        _mm_rows[MR, NV](a, lda, b, ldb, c, ldc, i, N, K, bias, bias_mode)
        i += MR
    while i < M:
        # single rows (M == 1 mat-vec, or the M % MR tail) use a wider tile so
        # enough independent FMA chains are in flight to hide FMA latency
        _mm_rows[1, NV1](a, lda, b, ldb, c, ldc, i, N, K, bias, bias_mode)
        i += 1


def gemm_into(
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    M: Int,
    N: Int,
    K: Int,
    bias: FPtr,
    bias_mode: Int,
):
    """C[M,N] = A[M,K] @ B[K,N] (+ bias), all row-major with leading dims."""
    gemm_into_t[MM_MR, MM_NV, MV_NV](a, lda, b, ldb, c, ldc, M, N, K, bias, bias_mode)


# @op linear deps=gemm
def linear(x: Tensor, wt: Tensor, b: Tensor) -> Tensor:
    """y = x @ wt + b, wt is the PRE-TRANSPOSED weight [in, out]."""
    var K = wt.shape[0]
    var N = wt.shape[1]
    var M = x.numel // K
    var oshape = x.shape.copy()
    oshape[len(oshape) - 1] = N
    var y = Tensor(oshape)
    gemm_into(x.data, K, wt.data, N, y.data, N, M, N, K, b.data, BIAS_COL)
    return y^


def linear_nobias(x: Tensor, wt: Tensor) -> Tensor:
    var K = wt.shape[0]
    var N = wt.shape[1]
    var M = x.numel // K
    var oshape = x.shape.copy()
    oshape[len(oshape) - 1] = N
    var y = Tensor(oshape)
    gemm_into(x.data, K, wt.data, N, y.data, N, M, N, K, y.data, BIAS_NONE)
    return y^


# @op mm deps=gemm
def mm(a: Tensor, b: Tensor) -> Tensor:
    var M = a.shape[0]
    var K = a.shape[1]
    var N = b.shape[1]
    var y = Tensor(shp(M, N))
    gemm_into(a.data, K, b.data, N, y.data, N, M, N, K, y.data, BIAS_NONE)
    return y^


def addmm(bias: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """bias[N] + a @ b (bias must be 1-D; other cases are lowered to mm+add)."""
    var M = a.shape[0]
    var K = a.shape[1]
    var N = b.shape[1]
    var y = Tensor(shp(M, N))
    gemm_into(a.data, K, b.data, N, y.data, N, M, N, K, bias.data, BIAS_COL)
    return y^


# @op bmm deps=gemm
def bmm(a: Tensor, b: Tensor) -> Tensor:
    """Batched matmul over flattened leading dims; b may have batch 1."""
    var ra = a.rank()
    var rb = b.rank()
    var M = a.shape[ra - 2]
    var K = a.shape[ra - 1]
    var N = b.shape[rb - 1]
    var batch = a.numel // (M * K)
    var bbatch = b.numel // (K * N)
    var oshape = a.shape.copy()
    oshape[ra - 1] = N
    var y = Tensor(oshape)
    for i in range(batch):
        var bi = i if bbatch == batch else 0
        gemm_into(
            a.data.unsafe_offset(i * M * K),
            K,
            b.data.unsafe_offset(bi * K * N),
            N,
            y.data.unsafe_offset(i * M * N),
            N,
            M,
            N,
            K,
            y.data,
            BIAS_NONE,
        )
    return y^
