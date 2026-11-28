# Convolutions lowered to im2col + GEMM (the GEMM micro-kernel is SIMD-tiled).
from std.memory import unsafe_memset_zero
from tensor import Tensor, FPtr, shp

# @op conv1d deps=gemm
def conv1d(
    x: Tensor,
    w: Tensor,
    b: Tensor,
    has_bias: Bool,
    stride: Int,
    padding: Int,
    dilation: Int,
    groups: Int,
) -> Tensor:
    """x [N, Cin, L], w [Cout, Cin/groups, K] -> [N, Cout, Lout]."""
    var N = x.shape[0]
    var Cin = x.shape[1]
    var L = x.shape[2]
    var Cout = w.shape[0]
    var Kw = w.shape[2]
    var cig = Cin // groups
    var cog = Cout // groups
    var Lout = (L + 2 * padding - dilation * (Kw - 1) - 1) // stride + 1
    var y = Tensor(shp(N, Cout, Lout))
    var rows = cig * Kw
    var cols = Tensor(shp(rows, Lout))
    for n in range(N):
        for g in range(groups):
            # im2col for this group: cols[ci*K + k, t] = x[n, g*cig+ci, t*s + k*d - p]
            for ci in range(cig):
                var xrow = x.data.unsafe_offset((n * Cin + g * cig + ci) * L)
                for k in range(Kw):
                    var crow = cols.data.unsafe_offset((ci * Kw + k) * Lout)
                    var off = k * dilation - padding
                    if stride == 1:
                        var t0 = 0
                        var t1 = Lout
                        if off < 0:
                            t0 = min(-off, Lout)
                        if off + Lout > L:
                            t1 = max(L - off, t0)
                        for t in range(t0):
                            crow[unsafe_offset=t] = 0
                        for t in range(t0, t1):
                            crow[unsafe_offset=t] = xrow[unsafe_offset=t + off]
                        for t in range(t1, Lout):
                            crow[unsafe_offset=t] = 0
                    else:
                        for t in range(Lout):
                            var src = t * stride + off
                            if src >= 0 and src < L:
                                crow[unsafe_offset=t] = xrow[unsafe_offset=src]
                            else:
                                crow[unsafe_offset=t] = 0
            var wg = w.data.unsafe_offset(g * cog * rows)
            var yg = y.data.unsafe_offset((n * Cout + g * cog) * Lout)
            if has_bias:
                gemm_into(
                    wg, rows, cols.data, Lout, yg, Lout, cog, Lout, rows,
                    b.data.unsafe_offset(g * cog), BIAS_ROW,
                )
            else:
                gemm_into(
                    wg, rows, cols.data, Lout, yg, Lout, cog, Lout, rows,
                    yg, BIAS_NONE,
                )
    _ = cols^
    return y^


# @op conv2d deps=gemm
def conv2d(
    x: Tensor,
    w: Tensor,
    b: Tensor,
    has_bias: Bool,
    sh: Int,
    sw: Int,
    ph: Int,
    pw: Int,
    dh: Int,
    dw: Int,
    groups: Int,
) -> Tensor:
    """x [N, Cin, H, W], w [Cout, Cin/groups, KH, KW] -> [N, Cout, OH, OW]."""
    var N = x.shape[0]
    var Cin = x.shape[1]
    var H = x.shape[2]
    var W = x.shape[3]
    var Cout = w.shape[0]
    var KH = w.shape[2]
    var KW = w.shape[3]
    var cig = Cin // groups
    var cog = Cout // groups
    var OH = (H + 2 * ph - dh * (KH - 1) - 1) // sh + 1
    var OW = (W + 2 * pw - dw * (KW - 1) - 1) // sw + 1
    var y = Tensor(shp(N, Cout, OH, OW))
    var rows = cig * KH * KW
    var P = OH * OW
    var cols = Tensor(shp(rows, P))
    for n in range(N):
        for g in range(groups):
            for ci in range(cig):
                var xpl = x.data.unsafe_offset((n * Cin + g * cig + ci) * H * W)
                for kh in range(KH):
                    for kw in range(KW):
                        var crow = cols.data.unsafe_offset(
                            ((ci * KH + kh) * KW + kw) * P
                        )
                        for oh in range(OH):
                            var ih = oh * sh + kh * dh - ph
                            var dst = crow.unsafe_offset(oh * OW)
                            if ih < 0 or ih >= H:
                                unsafe_memset_zero(dst, OW)
                                continue
                            var srow = xpl.unsafe_offset(ih * W)
                            for ow in range(OW):
                                var iw = ow * sw + kw * dw - pw
                                if iw >= 0 and iw < W:
                                    dst[unsafe_offset=ow] = srow[unsafe_offset=iw]
                                else:
                                    dst[unsafe_offset=ow] = 0
            var wg = w.data.unsafe_offset(g * cog * rows)
            var yg = y.data.unsafe_offset((n * Cout + g * cog) * P)
            if has_bias:
                gemm_into(
                    wg, rows, cols.data, P, yg, P, cog, P, rows,
                    b.data.unsafe_offset(g * cog), BIAS_ROW,
                )
            else:
                gemm_into(wg, rows, cols.data, P, yg, P, cog, P, rows, yg, BIAS_NONE)
    _ = cols^
    return y^
