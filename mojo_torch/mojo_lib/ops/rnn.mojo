# Recurrent layers (inference). One call = one layer, one direction; the
# exporter chains calls for num_layers > 1 and bidirectional=True.
#
# The input projection for all timesteps is a single GEMM; each step then does
# one [B, H] x [H, G*H] GEMM (a mat-vec for batch 1) plus SIMD gate math.
from std.sys import simd_width_of
from std.math import exp, tanh
from std.memory import unsafe_memcpy, unsafe_memset_zero
from tensor import Tensor, FPtr, shp

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op rnn_common
@inline(.always)
def _sigm[w: Int](v: SIMD[F32, w]) -> SIMD[F32, w]:
    return 1.0 / (1.0 + exp(-v))


# @op gru deps=gemm,rnn_common
def gru_layer(
    x: Tensor,
    h0: Tensor,
    h0_off: Int,
    w_ih_t: Tensor,
    w_hh_t: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
    has_bias: Bool,
    reverse: Bool,
    mut hn: Tensor,
    hn_off: Int,
) -> Tensor:
    """x [B, T, I] -> out [B, T, H]. PyTorch gate order (r, z, n)."""
    var B = x.shape[0]
    var T = x.shape[1]
    var I = x.shape[2]
    var H = w_hh_t.shape[0]
    var G = 3 * H
    var xp = Tensor(shp(B * T, G))
    if has_bias:
        gemm_into(x.data, I, w_ih_t.data, G, xp.data, G, B * T, G, I, b_ih.data, BIAS_COL)
    else:
        gemm_into(x.data, I, w_ih_t.data, G, xp.data, G, B * T, G, I, xp.data, BIAS_NONE)
    var out = Tensor(shp(B, T, H))
    var h = Tensor(shp(B, H))
    unsafe_memcpy(dest=h.data, src=h0.data.unsafe_offset(h0_off), count=B * H)
    var hp = Tensor(shp(B, G))
    for step in range(T):
        var t = T - 1 - step if reverse else step
        if has_bias:
            gemm_into(h.data, H, w_hh_t.data, G, hp.data, G, B, G, H, b_hh.data, BIAS_COL)
        else:
            gemm_into(h.data, H, w_hh_t.data, G, hp.data, G, B, G, H, hp.data, BIAS_NONE)
        for b in range(B):
            var gx = xp.data.unsafe_offset((b * T + t) * G)
            var gh = hp.data.unsafe_offset(b * G)
            var hb = h.data.unsafe_offset(b * H)
            var j = 0
            while j + SW <= H:
                var r = _sigm(gx.unsafe_load[width=SW](j) + gh.unsafe_load[width=SW](j))
                var z = _sigm(gx.unsafe_load[width=SW](H + j) + gh.unsafe_load[width=SW](H + j))
                var n = tanh(gx.unsafe_load[width=SW](2 * H + j) + r * gh.unsafe_load[width=SW](2 * H + j))
                var hv = hb.unsafe_load[width=SW](j)
                hb.unsafe_store(j, n + z * (hv - n))
                j += SW
            while j < H:
                var r = _sigm[1](gx[unsafe_offset=j] + gh[unsafe_offset=j])
                var z = _sigm[1](gx[unsafe_offset=H + j] + gh[unsafe_offset=H + j])
                var n = tanh(gx[unsafe_offset=2 * H + j] + r * gh[unsafe_offset=2 * H + j])
                var hv = hb[unsafe_offset=j]
                hb[unsafe_offset=j] = n + z * (hv - n)
                j += 1
            unsafe_memcpy(dest=out.data.unsafe_offset((b * T + t) * H), src=hb, count=H)
    unsafe_memcpy(dest=hn.data.unsafe_offset(hn_off), src=h.data, count=B * H)
    _ = h^  # keep `h` alive until after the raw-pointer copy
    _ = xp^
    _ = hp^
    return out^


# @op lstm deps=gemm,rnn_common
def lstm_layer(
    x: Tensor,
    h0: Tensor,
    c0: Tensor,
    s_off: Int,
    w_ih_t: Tensor,
    w_hh_t: Tensor,
    b_ih: Tensor,
    b_hh: Tensor,
    has_bias: Bool,
    reverse: Bool,
    mut hn: Tensor,
    mut cn: Tensor,
) -> Tensor:
    """x [B, T, I] -> out [B, T, H]. PyTorch gate order (i, f, g, o)."""
    var B = x.shape[0]
    var T = x.shape[1]
    var I = x.shape[2]
    var H = w_hh_t.shape[0]
    var G = 4 * H
    var xp = Tensor(shp(B * T, G))
    if has_bias:
        # fold b_hh into the input projection bias
        var bsum = Tensor(shp(G))
        for k in range(G):
            bsum.set(k, b_ih.get(k) + b_hh.get(k))
        gemm_into(x.data, I, w_ih_t.data, G, xp.data, G, B * T, G, I, bsum.data, BIAS_COL)
        _ = bsum^
    else:
        gemm_into(x.data, I, w_ih_t.data, G, xp.data, G, B * T, G, I, xp.data, BIAS_NONE)
    var out = Tensor(shp(B, T, H))
    var h = Tensor(shp(B, H))
    var c = Tensor(shp(B, H))
    unsafe_memcpy(dest=h.data, src=h0.data.unsafe_offset(s_off), count=B * H)
    unsafe_memcpy(dest=c.data, src=c0.data.unsafe_offset(s_off), count=B * H)
    var hp = Tensor(shp(B, G))
    for step in range(T):
        var t = T - 1 - step if reverse else step
        gemm_into(h.data, H, w_hh_t.data, G, hp.data, G, B, G, H, hp.data, BIAS_NONE)
        for b in range(B):
            var gx = xp.data.unsafe_offset((b * T + t) * G)
            var gh = hp.data.unsafe_offset(b * G)
            var hb = h.data.unsafe_offset(b * H)
            var cb = c.data.unsafe_offset(b * H)
            var j = 0
            while j + SW <= H:
                var ig = _sigm(gx.unsafe_load[width=SW](j) + gh.unsafe_load[width=SW](j))
                var fg = _sigm(gx.unsafe_load[width=SW](H + j) + gh.unsafe_load[width=SW](H + j))
                var gg = tanh(gx.unsafe_load[width=SW](2 * H + j) + gh.unsafe_load[width=SW](2 * H + j))
                var og = _sigm(gx.unsafe_load[width=SW](3 * H + j) + gh.unsafe_load[width=SW](3 * H + j))
                var cv = fg * cb.unsafe_load[width=SW](j) + ig * gg
                cb.unsafe_store(j, cv)
                hb.unsafe_store(j, og * tanh(cv))
                j += SW
            while j < H:
                var ig = _sigm[1](gx[unsafe_offset=j] + gh[unsafe_offset=j])
                var fg = _sigm[1](gx[unsafe_offset=H + j] + gh[unsafe_offset=H + j])
                var gg = tanh(gx[unsafe_offset=2 * H + j] + gh[unsafe_offset=2 * H + j])
                var og = _sigm[1](gx[unsafe_offset=3 * H + j] + gh[unsafe_offset=3 * H + j])
                var cv = fg * cb[unsafe_offset=j] + ig * gg
                cb[unsafe_offset=j] = cv
                hb[unsafe_offset=j] = og * tanh(cv)
                j += 1
            unsafe_memcpy(dest=out.data.unsafe_offset((b * T + t) * H), src=hb, count=H)
    unsafe_memcpy(dest=hn.data.unsafe_offset(s_off), src=h.data, count=B * H)
    unsafe_memcpy(dest=cn.data.unsafe_offset(s_off), src=c.data, count=B * H)
    _ = h^
    _ = c^
    _ = xp^
    _ = hp^
    return out^
