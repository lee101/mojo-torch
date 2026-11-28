# Scaled dot-product attention: softmax(q k^T * scale [+ mask]) v.
from std.math import exp
from tensor import Tensor, FPtr, shp

# @op sdpa deps=gemm
def sdpa(q: Tensor, k: Tensor, v: Tensor, scale: Float32, is_causal: Bool) -> Tensor:
    """q [..., L, E], k [..., S, E], v [..., S, Ev] -> [..., L, Ev]."""
    var r = q.rank()
    var L = q.shape[r - 2]
    var E = q.shape[r - 1]
    var S = k.shape[r - 2]
    var Ev = v.shape[r - 1]
    var batch = q.numel // (L * E)
    var oshape = q.shape.copy()
    oshape[r - 1] = Ev
    var y = Tensor(oshape)
    var kt = Tensor(shp(E, S))
    var sc = Tensor(shp(L, S))
    for bi in range(batch):
        var kp = k.data.unsafe_offset(bi * S * E)
        for s in range(S):
            for e in range(E):
                kt.data[unsafe_offset=e * S + s] = kp[unsafe_offset=s * E + e]
        gemm_into(q.data.unsafe_offset(bi * L * E), E, kt.data, S, sc.data, S, L, S, E, sc.data, BIAS_NONE)
        for i in range(L):
            var row = sc.data.unsafe_offset(i * S)
            var lim = min(i + 1, S) if is_causal else S
            var m = Float32.MIN
            for j in range(lim):
                row[unsafe_offset=j] = row[unsafe_offset=j] * scale
                m = max(m, row[unsafe_offset=j])
            var tot: Float32 = 0
            for j in range(lim):
                var e = exp(row[unsafe_offset=j] - m)
                row[unsafe_offset=j] = e
                tot += e
            var inv = 1.0 / tot
            for j in range(lim):
                row[unsafe_offset=j] = row[unsafe_offset=j] * inv
            for j in range(lim, S):
                row[unsafe_offset=j] = 0
        gemm_into(sc.data, S, v.data.unsafe_offset(bi * S * Ev), Ev, y.data.unsafe_offset(bi * L * Ev), Ev, L, Ev, S, y.data, BIAS_NONE)
    _ = kt^
    _ = sc^
    return y^
