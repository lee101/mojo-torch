# Pooling over the trailing spatial dims of [N, C, L] / [N, C, H, W].
from tensor import Tensor, FPtr, shp

# @op pool2d
def pool2d[
    IS_MAX: Bool
](x: Tensor, kh: Int, kw: Int, sh: Int, sw: Int, ph: Int, pw: Int, count_pad: Bool) -> Tensor:
    var N = x.shape[0]
    var C = x.shape[1]
    var H = x.shape[2]
    var W = x.shape[3]
    var OH = (H + 2 * ph - kh) // sh + 1
    var OW = (W + 2 * pw - kw) // sw + 1
    var y = Tensor(shp(N, C, OH, OW))
    for nc in range(N * C):
        var xp = x.data.unsafe_offset(nc * H * W)
        var yp = y.data.unsafe_offset(nc * OH * OW)
        for oh in range(OH):
            for ow in range(OW):
                var acc: Float32 = Float32.MIN if IS_MAX else 0
                var cnt = 0
                for i in range(kh):
                    var ih = oh * sh + i - ph
                    for j in range(kw):
                        var iw = ow * sw + j - pw
                        if ih >= 0 and ih < H and iw >= 0 and iw < W:
                            var v = xp[unsafe_offset=ih * W + iw]
                            comptime if IS_MAX:
                                acc = max(acc, v)
                            else:
                                acc += v
                            cnt += 1
                comptime if not IS_MAX:
                    acc /= Float32(kh * kw if count_pad else max(cnt, 1))
                yp[unsafe_offset=oh * OW + ow] = acc
    return y^


def max_pool2d(x: Tensor, kh: Int, kw: Int, sh: Int, sw: Int, ph: Int, pw: Int) -> Tensor:
    return pool2d[True](x, kh, kw, sh, sw, ph, pw, False)


def avg_pool2d(
    x: Tensor, kh: Int, kw: Int, sh: Int, sw: Int, ph: Int, pw: Int, count_pad: Bool
) -> Tensor:
    return pool2d[False](x, kh, kw, sh, sw, ph, pw, count_pad)


def max_pool1d(x: Tensor, k: Int, s: Int, p: Int) -> Tensor:
    var y = pool2d[True](x.copy().reshaped(shp(x.shape[0], x.shape[1], 1, x.shape[2])), 1, k, 1, s, 0, p, False)
    return y^.reshaped(shp(y.shape[0], y.shape[1], y.shape[3]))


def avg_pool1d(x: Tensor, k: Int, s: Int, p: Int, count_pad: Bool) -> Tensor:
    var y = pool2d[False](x.copy().reshaped(shp(x.shape[0], x.shape[1], 1, x.shape[2])), 1, k, 1, s, 0, p, count_pad)
    return y^.reshaped(shp(y.shape[0], y.shape[1], y.shape[3]))


# @op adaptive_avg_pool2d
def adaptive_avg_pool2d(x: Tensor, OH: Int, OW: Int) -> Tensor:
    var N = x.shape[0]
    var C = x.shape[1]
    var H = x.shape[2]
    var W = x.shape[3]
    var y = Tensor(shp(N, C, OH, OW))
    for nc in range(N * C):
        var xp = x.data.unsafe_offset(nc * H * W)
        for oh in range(OH):
            var h0 = (oh * H) // OH
            var h1 = ((oh + 1) * H + OH - 1) // OH
            for ow in range(OW):
                var w0 = (ow * W) // OW
                var w1 = ((ow + 1) * W + OW - 1) // OW
                var s: Float32 = 0
                for i in range(h0, h1):
                    for j in range(w0, w1):
                        s += xp[unsafe_offset=i * W + j]
                y.data[unsafe_offset=(nc * OH + oh) * OW + ow] = s / Float32((h1 - h0) * (w1 - w0))
    return y^
