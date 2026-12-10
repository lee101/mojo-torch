# Exact PyTorch AdamW, SGD, global L2 gradient clipping, Cosine LR, SplitMix64 shuffle, and Online TTT proximal anchor.
from std.algorithm.functional import vectorize
from std.math import cos, sqrt
from std.sys import simd_width_of
from tensor import Tensor, FPtr

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()
comptime PI_F64: Float64 = 3.14159265358979323846

comptime OPT_ADAMW = 0
comptime OPT_SGD = 1
comptime OPT_SGD_NESTEROV = 2


@inline(.always)
def cosine_lr(
    step: Int, total_steps: Int, lr_init: Float32, lr_min: Float32
) -> Float32:
    """Cosine annealing LR matching PyTorch CosineAnnealingLR(T_max=total_steps, eta_min=lr_min).

    When `lr_min < 0.0`, returns constant `lr_init`. `step` is 0-indexed.
    """
    if lr_min < 0.0:
        return lr_init
    var t = max(total_steps, 1)
    var s = min(max(step, 0), t)
    var progress = Float64(s) / Float64(t)
    var factor = 0.5 * (1.0 + cos(PI_F64 * progress))
    return Float32(
        Float64(lr_min) + (Float64(lr_init) - Float64(lr_min)) * factor
    )


@inline(.always)
def splitmix64_next(mut state: UInt64) -> UInt64:
    """Deterministic SplitMix64 PRNG step (zero global mutable state)."""
    state += UInt64(0x9E3779B97F4A7C15)
    var z = state
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


def shuffle_indices(mut perm: List[Int], mut rng_state: UInt64):
    """In-place deterministic Fisher-Yates shuffle driven by SplitMix64."""
    var n = len(perm)
    var i = n - 1
    while i > 0:
        var j = Int(splitmix64_next(rng_state) % UInt64(i + 1))
        var tmp = perm[i]
        perm[i] = perm[j]
        perm[j] = tmp
        i -= 1


def add_ttt_prox_grad(
    w: Tensor,
    mut g: Tensor,
    base: Tensor,
    ttt_prox: Float32,
    per_param_mean: Bool = False,
) -> Float32:
    """Compute proximal anchor loss 0.5 * scale * sum((w - base)^2) and accumulate
    `g += scale * (w - base)` BEFORE grad clipping.

    When `per_param_mean` is False, `scale = ttt_prox` (exact match to PyTorch
    `0.5 * ttt_prox * sum((p - base).pow(2).sum())`).
    When `per_param_mean` is True, `scale = ttt_prox / w.numel` (matches
    `0.5 * ttt_prox * (p - base).pow(2).mean()`).
    """
    var n = w.numel
    if ttt_prox <= 0.0 or n <= 0:
        return 0.0
    var scale = ttt_prox / Float32(n) if per_param_mean else ttt_prox
    var scv = SIMD[F32, SW](scale)
    var wp = w.data
    var gp = g.data
    var bp = base.data
    var sq_acc = SIMD[DType.float64, SW](0.0)
    var i = 0
    while i + SW <= n:
        var diff = wp.unsafe_load[width=SW](i) - bp.unsafe_load[width=SW](i)
        gp.unsafe_store(i, diff.fma(scv, gp.unsafe_load[width=SW](i)))
        var d64 = diff.cast[DType.float64]()
        sq_acc = d64.fma(d64, sq_acc)
        i += SW
    var sq_sum = sq_acc.reduce_add()
    while i < n:
        var diff = wp[unsafe_offset=i] - bp[unsafe_offset=i]
        gp[unsafe_offset=i] += scale * diff
        sq_sum += Float64(diff) * Float64(diff)
        i += 1
    return Float32(0.5 * Float64(scale) * sq_sum)


def grad_norm_sq_f64(g: Tensor) -> Float64:
    """Accumulate sum(g^2) in Float64 for exact global L2 gradient clipping."""
    var n = g.numel
    if n <= 0:
        return 0.0
    var gp = g.data
    var acc = SIMD[DType.float64, SW](0.0)
    var i = 0
    while i + SW <= n:
        var v = gp.unsafe_load[width=SW](i).cast[DType.float64]()
        acc = v.fma(v, acc)
        i += SW
    var total = acc.reduce_add()
    while i < n:
        var v = Float64(gp[unsafe_offset=i])
        total += v * v
        i += 1
    return total


def scale_tensor_inplace(mut g: Tensor, scale_in: Float32):
    var n = g.numel
    if n <= 0:
        return
    var gp = g.data
    var sc = scale_in

    def body[width: Int](i: Int) {imm}:
        gp.unsafe_store(
            i, gp.unsafe_load[width=width](i) * SIMD[F32, width](sc)
        )

    vectorize[SW](n, body)


def adamw_step(
    mut w: Tensor,
    g: Tensor,
    mut m: Tensor,
    mut v: Tensor,
    step: Int,
    lr: Float32,
    beta1: Float32,
    beta2: Float32,
    eps: Float32,
    wd: Float32,
):
    """Exact PyTorch torch.optim.AdamW step (1-indexed `step`)."""
    var n = w.numel
    if n <= 0:
        return
    var bc1 = Float64(1.0) - (Float64(beta1) ** Float64(step))
    var bc2_sqrt = sqrt(Float64(1.0) - (Float64(beta2) ** Float64(step)))
    var step_size = Float32(Float64(lr) / bc1)
    var inv_bc2_sqrt = Float32(1.0 / bc2_sqrt)
    var decay = Float32(1.0) - lr * wd
    var b1 = beta1
    var b2 = beta2
    var one_m_b1 = Float32(1.0) - beta1
    var one_m_b2 = Float32(1.0) - beta2
    var ep = eps
    var has_wd = wd != 0.0

    var wp = w.data
    var gp = g.data
    var mp = m.data
    var vp = v.data

    def body[width: Int](i: Int) {imm}:
        var p = wp.unsafe_load[width=width](i)
        var gi = gp.unsafe_load[width=width](i)
        if has_wd:
            p = p * SIMD[F32, width](decay)
        var mi = (
            SIMD[F32, width](b1) * mp.unsafe_load[width=width](i)
            + SIMD[F32, width](one_m_b1) * gi
        )
        var vi = (
            SIMD[F32, width](b2) * vp.unsafe_load[width=width](i)
            + SIMD[F32, width](one_m_b2) * gi * gi
        )
        mp.unsafe_store(i, mi)
        vp.unsafe_store(i, vi)
        var denom = sqrt(vi) * SIMD[F32, width](inv_bc2_sqrt) + SIMD[F32, width](ep)
        p = p - SIMD[F32, width](step_size) * mi / denom
        wp.unsafe_store(i, p)

    vectorize[SW](n, body)


def sgd_step(
    mut w: Tensor,
    g: Tensor,
    mut buf: Tensor,
    lr: Float32,
    momentum: Float32,
    wd: Float32,
    nesterov: Bool,
):
    """Exact PyTorch torch.optim.SGD step (dampening=0, zero-initialized `buf`)."""
    var n = w.numel
    if n <= 0:
        return
    var wp = w.data
    var gp = g.data
    var bp = buf.data
    var lr_v = lr
    var mom_v = momentum
    var wd_v = wd
    var has_wd = wd != 0.0
    var has_mom = momentum != 0.0
    var is_nest = nesterov

    def body[width: Int](i: Int) {imm}:
        var p = wp.unsafe_load[width=width](i)
        var dp = gp.unsafe_load[width=width](i)
        if has_wd:
            dp = dp + SIMD[F32, width](wd_v) * p
        if has_mom:
            var b = SIMD[F32, width](mom_v) * bp.unsafe_load[width=width](i) + dp
            bp.unsafe_store(i, b)
            if is_nest:
                dp = dp + SIMD[F32, width](mom_v) * b
            else:
                dp = b
        p = p - SIMD[F32, width](lr_v) * dp
        wp.unsafe_store(i, p)

    vectorize[SW](n, body)
