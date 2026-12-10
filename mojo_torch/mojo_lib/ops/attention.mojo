# Scaled dot-product attention: softmax(q k^T * scale [+ mask]) v.
# Uses transpose-free gemm_nt_into for Q @ K^T (no kt copy allocation).
from std.math import exp
from tensor import Tensor, FPtr, shp

# @op sdpa deps=gemm,gemm_nt
def bool_to_attn_mask(mask: Tensor) -> Tensor:
    """Convert bool mask (1.0=attend, 0.0=mask out) to additive float mask (0.0 / -inf)."""
    var y = Tensor(mask.shape)
    for i in range(mask.numel):
        y.data[unsafe_offset=i] = (
            Float32(0.0) if mask.data[unsafe_offset=i] != 0.0 else Float32.MIN
        )
    return y^


def sdpa(q: Tensor, k: Tensor, v: Tensor, scale: Float32, is_causal: Bool) -> Tensor:
    """q [..., L, E], k [..., S, E], v [..., S, Ev] -> [..., L, Ev]."""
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
    var y = Tensor(oshape)
    var sc = Tensor(shp(L, S))
    for bi in range(batch):
        var kbi = bi if kbatch == batch else 0
        var vbi = bi if vbatch == batch else 0
        gemm_nt_into(
            q.data.unsafe_offset(bi * L * E),
            E,
            k.data.unsafe_offset(kbi * S * E),
            E,
            sc.data,
            S,
            L,
            S,
            E,
        )
        for i in range(L):
            var row = sc.data.unsafe_offset(i * S)
            var lim = min(i + 1, S) if is_causal else S
            var m = Float32.MIN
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
        gemm_into(
            sc.data,
            S,
            v.data.unsafe_offset(vbi * S * Ev),
            Ev,
            y.data.unsafe_offset(bi * L * Ev),
            Ev,
            L,
            Ev,
            S,
            y.data,
            BIAS_NONE,
        )
    _ = sc^
    return y^


def sdpa_masked(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor,
    scale: Float32,
    is_causal: Bool,
) -> Tensor:
    """q [..., L, E], k [..., S, E], v [..., S, Ev], additive mask broadcastable to [..., L, S]."""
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
    var y = Tensor(oshape)
    var sc = Tensor(shp(L, S))

    # Broadcast strides of `mask` aligned to [q.shape[0..r-2], L, S].
    var mr = mask.rank()
    var mst = List[Int](length=r, fill=0)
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
        var rem = bi
        for d in range(r - 3, -1, -1):
            var sz = q.shape[d]
            var coord = rem % sz
            rem //= sz
            m_boff += coord * mst[d]

        gemm_nt_into(
            q.data.unsafe_offset(bi * L * E),
            E,
            k.data.unsafe_offset(kbi * S * E),
            E,
            sc.data,
            S,
            L,
            S,
            E,
        )
        for i in range(L):
            var row = sc.data.unsafe_offset(i * S)
            var m_row_base = m_boff + i * m_row_st
            var lim = min(i + 1, S) if is_causal else S
            var m = Float32.MIN
            for j in range(lim):
                var val = (
                    row[unsafe_offset=j] * scale
                    + mask.data[unsafe_offset=m_row_base + j * m_col_st]
                )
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
        gemm_into(
            sc.data,
            S,
            v.data.unsafe_offset(vbi * S * Ev),
            Ev,
            y.data.unsafe_offset(bi * L * Ev),
            Ev,
            L,
            Ev,
            S,
            y.data,
            BIAS_NONE,
        )
    _ = sc^
    return y^
