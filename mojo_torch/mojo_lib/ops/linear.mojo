# Linear algebra: zero-spill AVX2 GEMM micro-kernel, K-blocking, transpose-free
# NN/NT/TN kernels, linear, mm, addmm, bmm, matmul.
from std.memory.alloc import unsafe_alloc
from std.sys import simd_width_of
from max.algorithm import parallelize
from tensor import Tensor, FPtr, shp
from tuning import MM_MR, MM_NV, MV_NV

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op gemm
# Bias modes for gemm_into.
comptime BIAS_NONE = 0
comptime BIAS_COL = 1  # bias[j] added to every row (linear layers)
comptime BIAS_ROW = 2  # bias[i] added to every column (conv as GEMM)

# L1/L2 cache blocking and multi-thread dispatch thresholds.
comptime GEMM_KC = 256
comptime GEMM_MC = 96
comptime GEMM_NC = 256
comptime GEMM_BLOCK_WORK = 262144
comptime GEMM_PAR_FLOPS = 16000000


@inline(.always)
def _mm_tile[
    MR: Int, NV: Int, BIAS_MODE: Int, ACCUM: Bool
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
):
    """C[i0:i0+MR, j0:j0+NV*SW] (+)= A[i0:i0+MR, :] @ B[:, j0:...] (+ bias).

    Inverted broadcast loop: loads NV vectors of B per k-step and broadcasts one
    scalar of A at a time -> MR*NV + NV + 1 live SIMD regs (6x2 = 15 <= 16 YMMs).
    For MR == 1, broadcasts A once and streams B -> NV + 2 live SIMD regs.
    """
    var acc = Array[SIMD[F32, SW], MR * NV](fill=0)
    comptime if ACCUM:
        comptime for r in range(MR):
            var crow = c.unsafe_offset((i0 + r) * ldc + j0)
            comptime for v in range(NV):
                acc[r * NV + v] = crow.unsafe_load[width=SW](v * SW)
        comptime if BIAS_MODE == BIAS_COL:
            comptime for v in range(NV):
                var bv = bias.unsafe_load[width=SW](j0 + v * SW)
                comptime for r in range(MR):
                    acc[r * NV + v] += bv
        elif BIAS_MODE == BIAS_ROW:
            comptime for r in range(MR):
                var bs = SIMD[F32, SW](bias[unsafe_offset=i0 + r])
                comptime for v in range(NV):
                    acc[r * NV + v] += bs
    else:
        comptime if BIAS_MODE == BIAS_COL:
            comptime for v in range(NV):
                var bv = bias.unsafe_load[width=SW](j0 + v * SW)
                comptime for r in range(MR):
                    acc[r * NV + v] = bv
        elif BIAS_MODE == BIAS_ROW:
            comptime for r in range(MR):
                var bs = SIMD[F32, SW](bias[unsafe_offset=i0 + r])
                comptime for v in range(NV):
                    acc[r * NV + v] = bs
    var arow = a.unsafe_offset(i0 * lda)
    var bcol = b.unsafe_offset(j0)
    comptime if MR == 1:
        for k in range(K):
            var av = SIMD[F32, SW](arow[unsafe_offset=k])
            var brow = bcol.unsafe_offset(k * ldb)
            comptime for v in range(NV):
                var bv = brow.unsafe_load[width=SW](v * SW)
                acc[v] = av.fma(bv, acc[v])
    else:
        for k in range(K):
            var brow = bcol.unsafe_offset(k * ldb)
            var bv = Array[SIMD[F32, SW], NV](fill=0)
            comptime for v in range(NV):
                bv[v] = brow.unsafe_load[width=SW](v * SW)
            comptime for r in range(MR):
                var av = SIMD[F32, SW](arow[unsafe_offset=r * lda + k])
                comptime for v in range(NV):
                    acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
    comptime for r in range(MR):
        var crow = c.unsafe_offset((i0 + r) * ldc + j0)
        comptime for v in range(NV):
            crow.unsafe_store(v * SW, acc[r * NV + v])


@inline(.always)
def _mm_scalar[
    BIAS_MODE: Int, ACCUM: Bool
](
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
):
    var s: Float32 = c[unsafe_offset=i * ldc + j] if ACCUM else 0.0
    comptime if BIAS_MODE == BIAS_COL:
        s += bias[unsafe_offset=j]
    elif BIAS_MODE == BIAS_ROW:
        s += bias[unsafe_offset=i]
    for k in range(K):
        s += a[unsafe_offset=i * lda + k] * b[unsafe_offset=k * ldb + j]
    c[unsafe_offset=i * ldc + j] = s


def _mm_rows[
    MR: Int, NV: Int, BIAS_MODE: Int, ACCUM: Bool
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
):
    comptime NB = NV * SW
    var j = 0
    while j + NB <= N:
        _mm_tile[MR, NV, BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K, bias)
        j += NB
    comptime if NV > 4:
        while j + 4 * SW <= N:
            _mm_tile[MR, 4, BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K, bias)
            j += 4 * SW
    comptime if NV > 2:
        while j + 2 * SW <= N:
            _mm_tile[MR, 2, BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K, bias)
            j += 2 * SW
    while j + SW <= N:
        _mm_tile[MR, 1, BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K, bias)
        j += SW
    while j < N:
        for r in range(MR):
            _mm_scalar[BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i0 + r, j, K, bias)
        j += 1


def _gemm_nn_strip[
    MR: Int, NV: Int, NV1: Int, BIAS_MODE: Int, ACCUM: Bool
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
):
    var i = 0
    while i + MR <= M:
        _mm_rows[MR, NV, BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i, N, K, bias)
        i += MR
    while i < M:
        _mm_rows[1, NV1, BIAS_MODE, ACCUM](a, lda, b, ldb, c, ldc, i, N, K, bias)
        i += 1


def _gemm_nn_core[
    MR: Int, NV: Int, NV1: Int, BIAS_MODE: Int, ACCUM: Bool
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
):
    if M <= 0 or N <= 0:
        return
    if K <= GEMM_KC and M * N * K <= GEMM_BLOCK_WORK:
        _gemm_nn_strip[MR, NV, NV1, BIAS_MODE, ACCUM](
            a, lda, b, ldb, c, ldc, M, N, K, bias
        )
        return
    var j0 = 0
    while j0 < N:
        var nc = min(GEMM_NC, N - j0)
        var k0 = 0
        while k0 < K:
            var kc = min(GEMM_KC, K - k0)
            var i0 = 0
            while i0 < M:
                var mc = min(GEMM_MC, M - i0)
                var ap = a.unsafe_offset(i0 * lda + k0)
                var bp = b.unsafe_offset(k0 * ldb + j0)
                var cp = c.unsafe_offset(i0 * ldc + j0)
                if k0 == 0:
                    var bias_p = bias
                    comptime if BIAS_MODE == BIAS_COL:
                        bias_p = bias.unsafe_offset(j0)
                    elif BIAS_MODE == BIAS_ROW:
                        bias_p = bias.unsafe_offset(i0)
                    _gemm_nn_strip[MR, NV, NV1, BIAS_MODE, ACCUM](
                        ap, lda, bp, ldb, cp, ldc, mc, nc, kc, bias_p
                    )
                else:
                    _gemm_nn_strip[MR, NV, NV1, BIAS_NONE, True](
                        ap, lda, bp, ldb, cp, ldc, mc, nc, kc, cp
                    )
                i0 += GEMM_MC
            k0 += GEMM_KC
        j0 += GEMM_NC


def _gemm_nn_dispatch[
    MR: Int, NV: Int, NV1: Int, BIAS_MODE: Int, ACCUM: Bool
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
    n_workers: Int,
):
    if M <= 0 or N <= 0:
        return
    if n_workers > 1 and 2 * M * N * K >= GEMM_PAR_FLOPS and M >= MR * 2:
        var chunks = min(n_workers, M // MR)
        var rows_per = ((M + chunks - 1) // chunks)
        rows_per = ((rows_per + MR - 1) // MR) * MR
        var actual_chunks = (M + rows_per - 1) // rows_per

        def worker(tid: Int) {imm}:
            var r0 = tid * rows_per
            var mc = min(rows_per, M - r0)
            if mc <= 0:
                return
            var bias_p = bias
            comptime if BIAS_MODE == BIAS_ROW:
                bias_p = bias.unsafe_offset(r0)
            _gemm_nn_core[MR, NV, NV1, BIAS_MODE, ACCUM](
                a.unsafe_offset(r0 * lda),
                lda,
                b,
                ldb,
                c.unsafe_offset(r0 * ldc),
                ldc,
                mc,
                N,
                K,
                bias_p,
            )

        parallelize(worker, actual_chunks, actual_chunks)
    else:
        _gemm_nn_core[MR, NV, NV1, BIAS_MODE, ACCUM](
            a, lda, b, ldb, c, ldc, M, N, K, bias
        )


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
    accum: Bool = False,
    n_workers: Int = 1,
):
    if accum:
        if bias_mode == BIAS_COL:
            _gemm_nn_dispatch[MR, NV, NV1, BIAS_COL, True](
                a, lda, b, ldb, c, ldc, M, N, K, bias, n_workers
            )
        elif bias_mode == BIAS_ROW:
            _gemm_nn_dispatch[MR, NV, NV1, BIAS_ROW, True](
                a, lda, b, ldb, c, ldc, M, N, K, bias, n_workers
            )
        else:
            _gemm_nn_dispatch[MR, NV, NV1, BIAS_NONE, True](
                a, lda, b, ldb, c, ldc, M, N, K, bias, n_workers
            )
    else:
        if bias_mode == BIAS_COL:
            _gemm_nn_dispatch[MR, NV, NV1, BIAS_COL, False](
                a, lda, b, ldb, c, ldc, M, N, K, bias, n_workers
            )
        elif bias_mode == BIAS_ROW:
            _gemm_nn_dispatch[MR, NV, NV1, BIAS_ROW, False](
                a, lda, b, ldb, c, ldc, M, N, K, bias, n_workers
            )
        else:
            _gemm_nn_dispatch[MR, NV, NV1, BIAS_NONE, False](
                a, lda, b, ldb, c, ldc, M, N, K, bias, n_workers
            )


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
    accum: Bool = False,
    n_workers: Int = 1,
):
    """C[M,N] (+)= A[M,K] @ B[K,N] (+ bias), all row-major with leading dims."""
    gemm_into_t[MM_MR, MM_NV, MV_NV](
        a, lda, b, ldb, c, ldc, M, N, K, bias, bias_mode, accum, n_workers
    )


def gemm_nn_into(
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    M: Int,
    N: Int,
    K: Int,
    accum: Bool = False,
    n_workers: Int = 1,
):
    """C[M,N] (+)= A[M,K] @ B[K,N] (row-major, no bias)."""
    if accum:
        _gemm_nn_dispatch[MM_MR, MM_NV, MV_NV, BIAS_NONE, True](
            a, lda, b, ldb, c, ldc, M, N, K, c, n_workers
        )
    else:
        _gemm_nn_dispatch[MM_MR, MM_NV, MV_NV, BIAS_NONE, False](
            a, lda, b, ldb, c, ldc, M, N, K, c, n_workers
        )


# @op gemm_nt deps=gemm
@inline(.always)
def _nt_dot_tile[
    RM: Int, RN: Int, ACCUM: Bool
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
):
    """Compute C[i0:i0+RM, j0:j0+RN] (+)= A[i0:i0+RM, :] @ B[j0:j0+RN, :]^T."""
    var acc = Array[SIMD[F32, SW], RM * RN](fill=0)
    var k = 0
    while k + SW <= K:
        comptime if RM <= RN:
            var av = Array[SIMD[F32, SW], RM](fill=0)
            comptime for r in range(RM):
                av[r] = a.unsafe_load[width=SW]((i0 + r) * lda + k)
            comptime for q in range(RN):
                var bv = b.unsafe_load[width=SW]((j0 + q) * ldb + k)
                comptime for r in range(RM):
                    acc[r * RN + q] = av[r].fma(bv, acc[r * RN + q])
        else:
            var bv = Array[SIMD[F32, SW], RN](fill=0)
            comptime for q in range(RN):
                bv[q] = b.unsafe_load[width=SW]((j0 + q) * ldb + k)
            comptime for r in range(RM):
                var av = a.unsafe_load[width=SW]((i0 + r) * lda + k)
                comptime for q in range(RN):
                    acc[r * RN + q] = av.fma(bv[q], acc[r * RN + q])
        k += SW
    var sums = Array[Float32, RM * RN](fill=0)
    comptime for r in range(RM):
        comptime for q in range(RN):
            sums[r * RN + q] = acc[r * RN + q].reduce_add()
    while k < K:
        comptime for r in range(RM):
            var avs = a[unsafe_offset=(i0 + r) * lda + k]
            comptime for q in range(RN):
                sums[r * RN + q] += avs * b[unsafe_offset=(j0 + q) * ldb + k]
        k += 1
    comptime for r in range(RM):
        var crow = c.unsafe_offset((i0 + r) * ldc + j0)
        comptime for q in range(RN):
            comptime if ACCUM:
                crow[unsafe_offset=q] += sums[r * RN + q]
            else:
                crow[unsafe_offset=q] = sums[r * RN + q]


def _gemm_nt_small[
    ACCUM: Bool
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
):
    """SIMD dot-product fastpath for small M <= 8 (zero allocations, zero spills)."""
    var i = 0
    while i + 4 <= M:
        var j = 0
        while j + 4 <= N:
            _nt_dot_tile[4, 2, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            _nt_dot_tile[4, 2, ACCUM](a, lda, b, ldb, c, ldc, i, j + 2, K)
            j += 4
        while j + 2 <= N:
            _nt_dot_tile[4, 2, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 2
        while j < N:
            _nt_dot_tile[4, 1, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 1
        i += 4
    while i + 2 <= M:
        var j = 0
        while j + 4 <= N:
            _nt_dot_tile[2, 4, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 4
        while j + 2 <= N:
            _nt_dot_tile[2, 2, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 2
        while j < N:
            _nt_dot_tile[2, 1, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 1
        i += 2
    while i < M:
        var j = 0
        while j + 4 <= N:
            _nt_dot_tile[1, 4, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 4
        while j + 2 <= N:
            _nt_dot_tile[1, 2, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 2
        while j < N:
            _nt_dot_tile[1, 1, ACCUM](a, lda, b, ldb, c, ldc, i, j, K)
            j += 1
        i += 1


def _pack_b_nt_panel(
    b: FPtr, ldb: Int, bp: FPtr, j0: Int, nb: Int, k0: Int, kc: Int
):
    """Pack B[j0:j0+nb, k0:k0+kc]^T into contiguous L1 micro-panel bp[kc, nb]."""
    var kk = 0
    while kk + 8 <= kc:
        for jj in range(nb):
            var src = b.unsafe_offset((j0 + jj) * ldb + k0 + kk)
            bp[unsafe_offset=(kk + 0) * nb + jj] = src[unsafe_offset=0]
            bp[unsafe_offset=(kk + 1) * nb + jj] = src[unsafe_offset=1]
            bp[unsafe_offset=(kk + 2) * nb + jj] = src[unsafe_offset=2]
            bp[unsafe_offset=(kk + 3) * nb + jj] = src[unsafe_offset=3]
            bp[unsafe_offset=(kk + 4) * nb + jj] = src[unsafe_offset=4]
            bp[unsafe_offset=(kk + 5) * nb + jj] = src[unsafe_offset=5]
            bp[unsafe_offset=(kk + 6) * nb + jj] = src[unsafe_offset=6]
            bp[unsafe_offset=(kk + 7) * nb + jj] = src[unsafe_offset=7]
        kk += 8
    while kk < kc:
        for jj in range(nb):
            bp[unsafe_offset=kk * nb + jj] = b[unsafe_offset=(j0 + jj) * ldb + k0 + kk]
        kk += 1


def _gemm_nt_packed[
    ACCUM: Bool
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
):
    """Packed KC x NB L1 micro-panel GEMM-NT for M > 8 (no full-B transpose)."""
    comptime NB = MM_NV * SW
    var kc_max = min(K, GEMM_KC)
    var bp = unsafe_alloc[Float32](max(kc_max * NB, 1), alignment=64)
    var k0 = 0
    while k0 < K:
        var kc = min(GEMM_KC, K - k0)
        var j0 = 0
        while j0 < N:
            var nb = min(NB, N - j0)
            _pack_b_nt_panel(b, ldb, bp, j0, nb, k0, kc)
            var ap = a.unsafe_offset(k0)
            var cp = c.unsafe_offset(j0)
            if nb == NB:
                var i = 0
                if k0 == 0:
                    while i + MM_MR <= M:
                        _mm_tile[MM_MR, MM_NV, BIAS_NONE, ACCUM](
                            ap, lda, bp, NB, cp, ldc, i, 0, kc, cp
                        )
                        i += MM_MR
                    while i < M:
                        _mm_tile[1, MM_NV, BIAS_NONE, ACCUM](
                            ap, lda, bp, NB, cp, ldc, i, 0, kc, cp
                        )
                        i += 1
                else:
                    while i + MM_MR <= M:
                        _mm_tile[MM_MR, MM_NV, BIAS_NONE, True](
                            ap, lda, bp, NB, cp, ldc, i, 0, kc, cp
                        )
                        i += MM_MR
                    while i < M:
                        _mm_tile[1, MM_NV, BIAS_NONE, True](
                            ap, lda, bp, NB, cp, ldc, i, 0, kc, cp
                        )
                        i += 1
            else:
                if k0 == 0:
                    _gemm_nn_strip[MM_MR, MM_NV, MV_NV, BIAS_NONE, ACCUM](
                        ap, lda, bp, nb, cp, ldc, M, nb, kc, cp
                    )
                else:
                    _gemm_nn_strip[MM_MR, MM_NV, MV_NV, BIAS_NONE, True](
                        ap, lda, bp, nb, cp, ldc, M, nb, kc, cp
                    )
            j0 += NB
        k0 += GEMM_KC
    bp.unsafe_free()


def _gemm_nt_core[
    ACCUM: Bool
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
):
    if M <= 0 or N <= 0:
        return
    if K <= 0:
        comptime if not ACCUM:
            for i in range(M):
                var crow = c.unsafe_offset(i * ldc)
                for j in range(N):
                    crow[unsafe_offset=j] = 0.0
        return
    if M <= 8:
        _gemm_nt_small[ACCUM](a, lda, b, ldb, c, ldc, M, N, K)
    else:
        _gemm_nt_packed[ACCUM](a, lda, b, ldb, c, ldc, M, N, K)


def _gemm_nt_dispatch[
    ACCUM: Bool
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
    n_workers: Int,
):
    if M <= 0 or N <= 0:
        return
    if n_workers > 1 and 2 * M * N * K >= GEMM_PAR_FLOPS and M >= MM_MR * 2:
        var chunks = min(n_workers, M // MM_MR)
        var rows_per = ((M + chunks - 1) // chunks)
        rows_per = ((rows_per + MM_MR - 1) // MM_MR) * MM_MR
        var actual_chunks = (M + rows_per - 1) // rows_per

        def worker(tid: Int) {imm}:
            var r0 = tid * rows_per
            var mc = min(rows_per, M - r0)
            if mc <= 0:
                return
            _gemm_nt_core[ACCUM](
                a.unsafe_offset(r0 * lda),
                lda,
                b,
                ldb,
                c.unsafe_offset(r0 * ldc),
                ldc,
                mc,
                N,
                K,
            )

        parallelize(worker, actual_chunks, actual_chunks)
    else:
        _gemm_nt_core[ACCUM](a, lda, b, ldb, c, ldc, M, N, K)


def gemm_nt_into(
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    M: Int,
    N: Int,
    K: Int,
    accum: Bool = False,
    n_workers: Int = 1,
):
    """C[M,N] (+)= A[M,K] @ B^T[K,N] where A is [M,K] (stride lda) and B is [N,K] (stride ldb)."""
    if accum:
        _gemm_nt_dispatch[True](a, lda, b, ldb, c, ldc, M, N, K, n_workers)
    else:
        _gemm_nt_dispatch[False](a, lda, b, ldb, c, ldc, M, N, K, n_workers)


# @op gemm_tn deps=gemm
@inline(.always)
def _mm_tile_tn[
    MR: Int, NV: Int, ACCUM: Bool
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
):
    """C[i0:i0+MR, j0:j0+NV*SW] (+)= A^T[i0:i0+MR, 0:K] @ B[0:K, j0:...].

    A is [K, M] (stride lda) so A[k, i0:i0+MR] is contiguous; B is [K, N] (stride ldb).
    """
    var acc = Array[SIMD[F32, SW], MR * NV](fill=0)
    comptime if ACCUM:
        comptime for r in range(MR):
            var crow = c.unsafe_offset((i0 + r) * ldc + j0)
            comptime for v in range(NV):
                acc[r * NV + v] = crow.unsafe_load[width=SW](v * SW)
    var acol = a.unsafe_offset(i0)
    var bcol = b.unsafe_offset(j0)
    comptime if MR == 1:
        for k in range(K):
            var av = SIMD[F32, SW](acol[unsafe_offset=k * lda])
            var brow = bcol.unsafe_offset(k * ldb)
            comptime for v in range(NV):
                var bv = brow.unsafe_load[width=SW](v * SW)
                acc[v] = av.fma(bv, acc[v])
    else:
        for k in range(K):
            var brow = bcol.unsafe_offset(k * ldb)
            var bv = Array[SIMD[F32, SW], NV](fill=0)
            comptime for v in range(NV):
                bv[v] = brow.unsafe_load[width=SW](v * SW)
            var arow = acol.unsafe_offset(k * lda)
            comptime for r in range(MR):
                var av = SIMD[F32, SW](arow[unsafe_offset=r])
                comptime for v in range(NV):
                    acc[r * NV + v] = av.fma(bv[v], acc[r * NV + v])
    comptime for r in range(MR):
        var crow = c.unsafe_offset((i0 + r) * ldc + j0)
        comptime for v in range(NV):
            crow.unsafe_store(v * SW, acc[r * NV + v])


@inline(.always)
def _mm_scalar_tn[
    ACCUM: Bool
](
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    i: Int,
    j: Int,
    K: Int,
):
    var s: Float32 = c[unsafe_offset=i * ldc + j] if ACCUM else 0.0
    for k in range(K):
        s += a[unsafe_offset=k * lda + i] * b[unsafe_offset=k * ldb + j]
    c[unsafe_offset=i * ldc + j] = s


def _mm_rows_tn[
    MR: Int, NV: Int, ACCUM: Bool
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
):
    comptime NB = NV * SW
    var j = 0
    while j + NB <= N:
        _mm_tile_tn[MR, NV, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K)
        j += NB
    comptime if NV > 4:
        while j + 4 * SW <= N:
            _mm_tile_tn[MR, 4, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K)
            j += 4 * SW
    comptime if NV > 2:
        while j + 2 * SW <= N:
            _mm_tile_tn[MR, 2, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K)
            j += 2 * SW
    while j + SW <= N:
        _mm_tile_tn[MR, 1, ACCUM](a, lda, b, ldb, c, ldc, i0, j, K)
        j += SW
    while j < N:
        for r in range(MR):
            _mm_scalar_tn[ACCUM](a, lda, b, ldb, c, ldc, i0 + r, j, K)
        j += 1


def _gemm_tn_strip[
    MR: Int, NV: Int, NV1: Int, ACCUM: Bool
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
):
    var i = 0
    while i + MR <= M:
        _mm_rows_tn[MR, NV, ACCUM](a, lda, b, ldb, c, ldc, i, N, K)
        i += MR
    while i < M:
        _mm_rows_tn[1, NV1, ACCUM](a, lda, b, ldb, c, ldc, i, N, K)
        i += 1


def _gemm_tn_core[
    MR: Int, NV: Int, NV1: Int, ACCUM: Bool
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
):
    if M <= 0 or N <= 0:
        return
    if K <= GEMM_KC and M * N * K <= GEMM_BLOCK_WORK:
        _gemm_tn_strip[MR, NV, NV1, ACCUM](a, lda, b, ldb, c, ldc, M, N, K)
        return
    var j0 = 0
    while j0 < N:
        var nc = min(GEMM_NC, N - j0)
        var k0 = 0
        while k0 < K:
            var kc = min(GEMM_KC, K - k0)
            var i0 = 0
            while i0 < M:
                var mc = min(GEMM_MC, M - i0)
                var ap = a.unsafe_offset(k0 * lda + i0)
                var bp = b.unsafe_offset(k0 * ldb + j0)
                var cp = c.unsafe_offset(i0 * ldc + j0)
                if k0 == 0:
                    _gemm_tn_strip[MR, NV, NV1, ACCUM](
                        ap, lda, bp, ldb, cp, ldc, mc, nc, kc
                    )
                else:
                    _gemm_tn_strip[MR, NV, NV1, True](
                        ap, lda, bp, ldb, cp, ldc, mc, nc, kc
                    )
                i0 += GEMM_MC
            k0 += GEMM_KC
        j0 += GEMM_NC


def _gemm_tn_dispatch[
    MR: Int, NV: Int, NV1: Int, ACCUM: Bool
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
    n_workers: Int,
):
    if M <= 0 or N <= 0:
        return
    if n_workers > 1 and 2 * M * N * K >= GEMM_PAR_FLOPS and M >= MR * 2:
        var chunks = min(n_workers, M // MR)
        var rows_per = ((M + chunks - 1) // chunks)
        rows_per = ((rows_per + MR - 1) // MR) * MR
        var actual_chunks = (M + rows_per - 1) // rows_per

        def worker(tid: Int) {imm}:
            var r0 = tid * rows_per
            var mc = min(rows_per, M - r0)
            if mc <= 0:
                return
            _gemm_tn_core[MR, NV, NV1, ACCUM](
                a.unsafe_offset(r0),
                lda,
                b,
                ldb,
                c.unsafe_offset(r0 * ldc),
                ldc,
                mc,
                N,
                K,
            )

        parallelize(worker, actual_chunks, actual_chunks)
    else:
        _gemm_tn_core[MR, NV, NV1, ACCUM](a, lda, b, ldb, c, ldc, M, N, K)


def gemm_tn_into(
    a: FPtr,
    lda: Int,
    b: FPtr,
    ldb: Int,
    c: FPtr,
    ldc: Int,
    M: Int,
    N: Int,
    K: Int,
    accum: Bool = False,
    n_workers: Int = 1,
):
    """C[M,N] (+)= A^T[M,K] @ B[K,N] where A is [K,M] (stride lda) and B is [K,N] (stride ldb).

    Example (weight gradient dW_t = X^T @ dY with X[batch, P], dY[batch, Q] -> C[P, Q]):
        gemm_tn_into(X, P, dY, Q, dW_t, Q, P, Q, batch, accum=True)
    """
    if accum:
        _gemm_tn_dispatch[MM_MR, MM_NV, MV_NV, True](
            a, lda, b, ldb, c, ldc, M, N, K, n_workers
        )
    else:
        _gemm_tn_dispatch[MM_MR, MM_NV, MV_NV, False](
            a, lda, b, ldb, c, ldc, M, N, K, n_workers
        )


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
