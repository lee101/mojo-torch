# softmax / log_softmax along one dim.
from std.sys import simd_width_of
from std.math import exp, log
from tensor import Tensor, FPtr, norm_dim

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

# @op softmax
def _softmax_impl[LOG: Bool](x: Tensor, dim: Int) -> Tensor:
    var d = norm_dim(dim, x.rank())
    var n = x.shape[d]
    var inner = 1
    for i in range(d + 1, x.rank()):
        inner *= x.shape[i]
    var outer = x.numel // (n * inner)
    var y = Tensor(x.shape)
    for o in range(outer):
        for i in range(inner):
            var base = o * n * inner + i
            var xp = x.data.unsafe_offset(base)
            var yp = y.data.unsafe_offset(base)
            var m = Float32.MIN
            if inner == 1:
                var mv = SIMD[F32, SW](Float32.MIN)
                var r = 0
                while r + SW <= n:
                    mv = max(mv, xp.unsafe_load[width=SW](r))
                    r += SW
                m = mv.reduce_max()
                while r < n:
                    m = max(m, xp[unsafe_offset=r])
                    r += 1
                var sv = SIMD[F32, SW](0)
                r = 0
                while r + SW <= n:
                    var e = exp(xp.unsafe_load[width=SW](r) - m)
                    comptime if not LOG:
                        yp.unsafe_store(r, e)
                    sv += e
                    r += SW
                var s = sv.reduce_add()
                while r < n:
                    var e = exp(xp[unsafe_offset=r] - m)
                    comptime if not LOG:
                        yp[unsafe_offset=r] = e
                    s += e
                    r += 1
                comptime if LOG:
                    var ls = log(s) + m
                    for k in range(n):
                        yp[unsafe_offset=k] = xp[unsafe_offset=k] - ls
                else:
                    var inv = 1.0 / s
                    r = 0
                    while r + SW <= n:
                        yp.unsafe_store(r, yp.unsafe_load[width=SW](r) * inv)
                        r += SW
                    while r < n:
                        yp[unsafe_offset=r] = yp[unsafe_offset=r] * inv
                        r += 1
            else:
                for k in range(n):
                    m = max(m, xp[unsafe_offset=k * inner])
                var s: Float32 = 0
                for k in range(n):
                    var e = exp(xp[unsafe_offset=k * inner] - m)
                    yp[unsafe_offset=k * inner] = e
                    s += e
                comptime if LOG:
                    var ls = log(s) + m
                    for k in range(n):
                        yp[unsafe_offset=k * inner] = xp[unsafe_offset=k * inner] - ls
                else:
                    var inv = 1.0 / s
                    for k in range(n):
                        yp[unsafe_offset=k * inner] = yp[unsafe_offset=k * inner] * inv
    return y^


def softmax(x: Tensor, dim: Int) -> Tensor:
    return _softmax_impl[False](x, dim)


def log_softmax(x: Tensor, dim: Int) -> Tensor:
    return _softmax_impl[True](x, dim)
