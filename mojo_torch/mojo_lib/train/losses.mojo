# Fused single-pass losses and exact gradients for mojo-torch native training.
#
# Loss IDs:
#   0: LOSS_MSE             - mean squared error
#   1: LOSS_SMOOTH_L1       - exact PyTorch F.smooth_l1_loss(beta=beta)
#   2: LOSS_L1              - mean absolute error
#   3: LOSS_BCE_WITH_LOGITS - numerically stable BCE with logits
#   4: LOSS_CROSS_ENTROPY   - log-softmax + NLL over last dim
#   5: LOSS_CS_MAE_IC       - cross-sectional masked L1 + beta * (1 - Pearson IC)
#   6: LOSS_TRADING_V3      - 4-horizon CS-MAE + CS-IC + non-crossing Pinball(q10,q90) + Stop-Hazard BCE
from std.algorithm.functional import vectorize
from std.math import exp, log, log1p, sqrt
from std.memory import unsafe_memset_zero
from std.sys import simd_width_of
from tensor import Tensor, FPtr

comptime F32 = DType.float32
comptime SW = simd_width_of[F32]()

comptime LOSS_MSE = 0
comptime LOSS_SMOOTH_L1 = 1
comptime LOSS_L1 = 2
comptime LOSS_BCE_WITH_LOGITS = 3
comptime LOSS_CROSS_ENTROPY = 4
comptime LOSS_CS_MAE_IC = 5
comptime LOSS_TRADING_V3 = 6


struct LossOut(Movable):
    var loss: Float32
    var d_out: Tensor

    def __init__(out self, loss: Float32, var d_out: Tensor):
        self.loss = loss
        self.d_out = d_out^


def _scale_inplace(mut t: Tensor, s_in: Float32):
    var n = t.numel
    if n <= 0:
        return
    var tp = t.data
    var s = s_in

    def body[width: Int](i: Int) {imm}:
        tp.unsafe_store(
            i, tp.unsafe_load[width=width](i) * SIMD[F32, width](s)
        )

    vectorize[SW](n, body)


def _loss_mse(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    mut d_out: Tensor,
) -> Float32:
    var n = pred.numel
    if n <= 0:
        return 0.0
    var pp = pred.data
    var tp = target.data
    var dp = d_out.data
    var total: Float64 = 0.0
    var denom: Float64 = 0.0
    if not has_mask and not has_row_weights:
        var inv_n = Float32(1.0 / Float64(n))
        var scale2 = Float32(2.0 / Float64(n))
        var accv = SIMD[DType.float64, SW](0.0)
        var i = 0
        while i + SW <= n:
            var diff = pp.unsafe_load[width=SW](i) - tp.unsafe_load[width=SW](i)
            dp.unsafe_store(i, diff * SIMD[F32, SW](scale2))
            var d64 = diff.cast[DType.float64]()
            accv = d64.fma(d64, accv)
            i += SW
        total = accv.reduce_add()
        while i < n:
            var diff = pp[unsafe_offset=i] - tp[unsafe_offset=i]
            dp[unsafe_offset=i] = diff * scale2
            total += Float64(diff) * Float64(diff)
            i += 1
        return Float32(total * Float64(inv_n))
    else:
        var m_numel = mask.numel if has_mask else 0
        var m_div = n // max(m_numel, 1) if has_mask else 1
        var rw_numel = row_weights.numel if has_row_weights else 0
        var rw_div = n // max(rw_numel, 1) if has_row_weights else 1
        for i in range(n):
            var w = Float32(1.0)
            if has_mask:
                w *= mask.data[unsafe_offset=i if m_numel == n else (i // m_div)]
            if has_row_weights:
                w *= row_weights.data[unsafe_offset=i // rw_div]
            if w != 0.0:
                var diff = pp[unsafe_offset=i] - tp[unsafe_offset=i]
                total += Float64(w) * Float64(diff) * Float64(diff)
                denom += Float64(w)
                dp[unsafe_offset=i] = Float32(2.0) * w * diff
            else:
                dp[unsafe_offset=i] = 0.0
        if denom <= 0.0:
            return 0.0
        _scale_inplace(d_out, Float32(1.0 / denom))
        return Float32(total / denom)


def _loss_l1(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    mut d_out: Tensor,
) -> Float32:
    var n = pred.numel
    if n <= 0:
        return 0.0
    var pp = pred.data
    var tp = target.data
    var dp = d_out.data
    var total: Float64 = 0.0
    var denom: Float64 = 0.0
    if not has_mask and not has_row_weights:
        var inv_n = Float32(1.0 / Float64(n))
        var zero = SIMD[F32, SW](0.0)
        var pos = SIMD[F32, SW](inv_n)
        var neg = SIMD[F32, SW](-inv_n)
        var accv = SIMD[DType.float64, SW](0.0)
        var i = 0
        while i + SW <= n:
            var diff = pp.unsafe_load[width=SW](i) - tp.unsafe_load[width=SW](i)
            var g = diff.gt(zero).select(pos, diff.lt(zero).select(neg, zero))
            dp.unsafe_store(i, g)
            accv += abs(diff).cast[DType.float64]()
            i += SW
        total = accv.reduce_add()
        while i < n:
            var diff = pp[unsafe_offset=i] - tp[unsafe_offset=i]
            total += Float64(abs(diff))
            dp[unsafe_offset=i] = (
                inv_n if diff > 0.0 else (-inv_n if diff < 0.0 else Float32(0.0))
            )
            i += 1
        return Float32(total / Float64(n))
    else:
        var m_numel = mask.numel if has_mask else 0
        var m_div = n // max(m_numel, 1) if has_mask else 1
        var rw_numel = row_weights.numel if has_row_weights else 0
        var rw_div = n // max(rw_numel, 1) if has_row_weights else 1
        for i in range(n):
            var w = Float32(1.0)
            if has_mask:
                w *= mask.data[unsafe_offset=i if m_numel == n else (i // m_div)]
            if has_row_weights:
                w *= row_weights.data[unsafe_offset=i // rw_div]
            if w != 0.0:
                var diff = pp[unsafe_offset=i] - tp[unsafe_offset=i]
                total += Float64(w) * Float64(abs(diff))
                denom += Float64(w)
                dp[unsafe_offset=i] = (
                    w if diff > 0.0 else (-w if diff < 0.0 else Float32(0.0))
                )
            else:
                dp[unsafe_offset=i] = 0.0
        if denom <= 0.0:
            return 0.0
        _scale_inplace(d_out, Float32(1.0 / denom))
        return Float32(total / denom)


def _loss_smooth_l1(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    beta: Float32,
    mut d_out: Tensor,
) -> Float32:
    if beta <= 0.0:
        return _loss_l1(pred, target, mask, has_mask, row_weights, has_row_weights, d_out)
    var n = pred.numel
    if n <= 0:
        return 0.0
    var pp = pred.data
    var tp = target.data
    var dp = d_out.data
    var inv_beta = Float32(1.0) / beta
    var half_beta = Float32(0.5) * beta
    var total: Float64 = 0.0
    var denom: Float64 = 0.0
    if not has_mask and not has_row_weights:
        var inv_n = Float32(1.0 / Float64(n))
        var bv = SIMD[F32, SW](beta)
        var ibv = SIMD[F32, SW](inv_beta)
        var hbv = SIMD[F32, SW](half_beta)
        var inv_nv = SIMD[F32, SW](inv_n)
        var zero = SIMD[F32, SW](0.0)
        var one = SIMD[F32, SW](1.0)
        var neg_one = SIMD[F32, SW](-1.0)
        var accv = SIMD[DType.float64, SW](0.0)
        var i = 0
        while i + SW <= n:
            var diff = pp.unsafe_load[width=SW](i) - tp.unsafe_load[width=SW](i)
            var ad = abs(diff)
            var quad = ad.lt(bv)
            var lv = quad.select(SIMD[F32, SW](0.5) * diff * diff * ibv, ad - hbv)
            var sgn = diff.gt(zero).select(one, diff.lt(zero).select(neg_one, zero))
            var gv = quad.select(diff * ibv, sgn) * inv_nv
            dp.unsafe_store(i, gv)
            accv += lv.cast[DType.float64]()
            i += SW
        total = accv.reduce_add()
        while i < n:
            var diff = pp[unsafe_offset=i] - tp[unsafe_offset=i]
            var ad = abs(diff)
            if ad < beta:
                total += Float64(Float32(0.5) * diff * diff * inv_beta)
                dp[unsafe_offset=i] = (diff * inv_beta) * inv_n
            else:
                total += Float64(ad - half_beta)
                var sgn = Float32(1.0) if diff > 0.0 else (Float32(-1.0) if diff < 0.0 else Float32(0.0))
                dp[unsafe_offset=i] = sgn * inv_n
            i += 1
        return Float32(total / Float64(n))
    else:
        var m_numel = mask.numel if has_mask else 0
        var m_div = n // max(m_numel, 1) if has_mask else 1
        var rw_numel = row_weights.numel if has_row_weights else 0
        var rw_div = n // max(rw_numel, 1) if has_row_weights else 1
        for i in range(n):
            var w = Float32(1.0)
            if has_mask:
                w *= mask.data[unsafe_offset=i if m_numel == n else (i // m_div)]
            if has_row_weights:
                w *= row_weights.data[unsafe_offset=i // rw_div]
            if w != 0.0:
                var diff = pp[unsafe_offset=i] - tp[unsafe_offset=i]
                var ad = abs(diff)
                denom += Float64(w)
                if ad < beta:
                    total += Float64(w) * Float64(Float32(0.5) * diff * diff * inv_beta)
                    dp[unsafe_offset=i] = w * diff * inv_beta
                else:
                    total += Float64(w) * Float64(ad - half_beta)
                    var sgn = Float32(1.0) if diff > 0.0 else (Float32(-1.0) if diff < 0.0 else Float32(0.0))
                    dp[unsafe_offset=i] = w * sgn
            else:
                dp[unsafe_offset=i] = 0.0
        if denom <= 0.0:
            return 0.0
        _scale_inplace(d_out, Float32(1.0 / denom))
        return Float32(total / denom)


def _loss_bce_with_logits(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    mut d_out: Tensor,
) -> Float32:
    var n = pred.numel
    if n <= 0:
        return 0.0
    var pp = pred.data
    var tp = target.data
    var dp = d_out.data
    var total: Float64 = 0.0
    var denom: Float64 = 0.0
    if not has_mask and not has_row_weights:
        var inv_n = Float32(1.0 / Float64(n))
        var zero = SIMD[F32, SW](0.0)
        var one = SIMD[F32, SW](1.0)
        var inv_nv = SIMD[F32, SW](inv_n)
        var accv = SIMD[DType.float64, SW](0.0)
        var i = 0
        while i + SW <= n:
            var x = pp.unsafe_load[width=SW](i)
            var t = tp.unsafe_load[width=SW](i)
            var lv = max(x, zero) - x * t + log1p(exp(-abs(x)))
            var sig = one / (one + exp(-x))
            dp.unsafe_store(i, (sig - t) * inv_nv)
            accv += lv.cast[DType.float64]()
            i += SW
        total = accv.reduce_add()
        while i < n:
            var x = pp[unsafe_offset=i]
            var t = tp[unsafe_offset=i]
            var lv = max(x, Float32(0.0)) - x * t + log1p(exp(-abs(x)))
            var sig = Float32(1.0) / (Float32(1.0) + exp(-x))
            dp[unsafe_offset=i] = (sig - t) * inv_n
            total += Float64(lv)
            i += 1
        return Float32(total / Float64(n))
    else:
        var m_numel = mask.numel if has_mask else 0
        var m_div = n // max(m_numel, 1) if has_mask else 1
        var rw_numel = row_weights.numel if has_row_weights else 0
        var rw_div = n // max(rw_numel, 1) if has_row_weights else 1
        for i in range(n):
            var w = Float32(1.0)
            if has_mask:
                w *= mask.data[unsafe_offset=i if m_numel == n else (i // m_div)]
            if has_row_weights:
                w *= row_weights.data[unsafe_offset=i // rw_div]
            if w != 0.0:
                var x = pp[unsafe_offset=i]
                var t = tp[unsafe_offset=i]
                var lv = max(x, Float32(0.0)) - x * t + log1p(exp(-abs(x)))
                var sig = Float32(1.0) / (Float32(1.0) + exp(-x))
                total += Float64(w) * Float64(lv)
                denom += Float64(w)
                dp[unsafe_offset=i] = w * (sig - t)
            else:
                dp[unsafe_offset=i] = 0.0
        if denom <= 0.0:
            return 0.0
        _scale_inplace(d_out, Float32(1.0 / denom))
        return Float32(total / denom)


def _loss_cross_entropy(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    mut d_out: Tensor,
) -> Float32:
    """Log-softmax + NLL over last dim C; target stores class indices as float32."""
    var r = pred.rank()
    var C = pred.shape[r - 1]
    var N = pred.numel // max(C, 1)
    if N <= 0 or C <= 0:
        return 0.0
    var rw_div = N // max(row_weights.numel, 1) if has_row_weights else 1
    var total: Float64 = 0.0
    var denom: Float64 = 0.0
    for row in range(N):
        var cls = Int(target.data[unsafe_offset=row])
        var w = mask.data[unsafe_offset=row] if has_mask else Float32(1.0)
        if has_row_weights:
            w *= row_weights.data[unsafe_offset=row // rw_div]
        var dp = d_out.data.unsafe_offset(row * C)
        if cls < 0 or cls >= C or w == 0.0:
            unsafe_memset_zero(dp, C)
            continue
        var pp = pred.data.unsafe_offset(row * C)
        var m = pp[unsafe_offset=0]
        for c in range(1, C):
            if pp[unsafe_offset=c] > m:
                m = pp[unsafe_offset=c]
        var s: Float32 = 0.0
        for c in range(C):
            var e = exp(pp[unsafe_offset=c] - m)
            dp[unsafe_offset=c] = e
            s += e
        var inv_s = Float32(1.0) / s
        var loss_r = -(pp[unsafe_offset=cls] - m - log(s))
        total += Float64(w) * Float64(loss_r)
        denom += Float64(w)
        for c in range(C):
            var p = dp[unsafe_offset=c] * inv_s
            dp[unsafe_offset=c] = w * (p - (Float32(1.0) if c == cls else Float32(0.0)))
    if denom <= 0.0:
        return 0.0
    _scale_inplace(d_out, Float32(1.0 / denom))
    return Float32(total / denom)


def _loss_cs_mae_ic(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    ic_weight: Float32,
    mut d_out: Tensor,
) -> Float32:
    """Cross-sectional masked L1 + ic_weight * (1 - Pearson IC) over (B, K) asset panels.

    For each valid cross-section b with total mask weight W_b > 0:
      l1_b = sum_k (w_k * |p_k - y_k|) / W_b
      if W_b >= 2 and ic_weight != 0:
        ic_b = sum_k w_k*(p_k - mu_p)*(y_k - mu_y) / (sqrt(var_p + 1e-8) * sqrt(var_y + 1e-8))
        loss_b = l1_b + ic_weight * (1.0 - ic_b)
      else:
        loss_b = l1_b
    Final loss is row-weighted mean over valid cross-sections.
    """
    var r = pred.rank()
    var K = pred.shape[r - 1] if r >= 1 else pred.numel
    var B = pred.numel // max(K, 1)
    if B <= 0 or K <= 0:
        return 0.0
    var eps: Float32 = 1e-8
    var total_loss: Float64 = 0.0
    var total_rw: Float64 = 0.0
    var m_numel = mask.numel if has_mask else 0
    var m_div = pred.numel // max(m_numel, 1) if has_mask else 1
    var rw_div = B // max(row_weights.numel, 1) if has_row_weights else 1

    for b in range(B):
        var base = b * K
        var pp = pred.data.unsafe_offset(base)
        var tp = target.data.unsafe_offset(base)
        var dp = d_out.data.unsafe_offset(base)
        var rw_b = (
            Float64(row_weights.data[unsafe_offset=b // rw_div])
            if has_row_weights
            else 1.0
        )
        if rw_b == 0.0:
            unsafe_memset_zero(dp, K)
            continue

        var W_b: Float64 = 0.0
        var sum_p: Float64 = 0.0
        var sum_y: Float64 = 0.0
        var l1_sum: Float64 = 0.0
        for k in range(K):
            var w = (
                mask.data[
                    unsafe_offset=(base + k) if m_numel == pred.numel else ((base + k) // m_div)
                ]
                if has_mask
                else Float32(1.0)
            )
            if w != 0.0:
                var p = pp[unsafe_offset=k]
                var y = tp[unsafe_offset=k]
                var wf = Float64(w)
                W_b += wf
                sum_p += wf * Float64(p)
                sum_y += wf * Float64(y)
                l1_sum += wf * Float64(abs(p - y))

        if W_b <= 0.0:
            unsafe_memset_zero(dp, K)
            continue

        total_rw += rw_b
        var rw_f32 = Float32(rw_b)
        var inv_W = Float32(1.0 / W_b)
        var l1_b = l1_sum / W_b

        if W_b >= 2.0 and ic_weight != 0.0:
            var mu_p = Float32(sum_p / W_b)
            var mu_y = Float32(sum_y / W_b)
            var cov: Float64 = 0.0
            var var_p: Float64 = 0.0
            var var_y: Float64 = 0.0
            for k in range(K):
                var w = (
                    mask.data[
                        unsafe_offset=(base + k) if m_numel == pred.numel else ((base + k) // m_div)
                    ]
                    if has_mask
                    else Float32(1.0)
                )
                if w != 0.0:
                    var dpk = Float64(pp[unsafe_offset=k] - mu_p)
                    var dyk = Float64(tp[unsafe_offset=k] - mu_y)
                    var wf = Float64(w)
                    cov += wf * dpk * dyk
                    var_p += wf * dpk * dpk
                    var_y += wf * dyk * dyk

            var vp_eps = var_p + Float64(eps)
            var vy_eps = var_y + Float64(eps)
            var denom_ic = sqrt(vp_eps) * sqrt(vy_eps)
            var ic_b = cov / denom_ic
            total_loss += rw_b * (l1_b + Float64(ic_weight) * (1.0 - ic_b))

            var inv_denom_ic = Float32(1.0 / denom_ic)
            var ic_over_vp = Float32(ic_b / vp_eps)
            for k in range(K):
                var w = (
                    mask.data[
                        unsafe_offset=(base + k) if m_numel == pred.numel else ((base + k) // m_div)
                    ]
                    if has_mask
                    else Float32(1.0)
                )
                if w != 0.0:
                    var diff = pp[unsafe_offset=k] - tp[unsafe_offset=k]
                    var sgn = Float32(1.0) if diff > 0.0 else (Float32(-1.0) if diff < 0.0 else Float32(0.0))
                    var g_l1 = w * inv_W * sgn
                    var dpk = pp[unsafe_offset=k] - mu_p
                    var dyk = tp[unsafe_offset=k] - mu_y
                    var g_ic = w * (dyk * inv_denom_ic - ic_over_vp * dpk)
                    dp[unsafe_offset=k] = rw_f32 * (g_l1 - ic_weight * g_ic)
                else:
                    dp[unsafe_offset=k] = 0.0
        else:
            total_loss += rw_b * l1_b
            for k in range(K):
                var w = (
                    mask.data[
                        unsafe_offset=(base + k) if m_numel == pred.numel else ((base + k) // m_div)
                    ]
                    if has_mask
                    else Float32(1.0)
                )
                if w != 0.0:
                    var diff = pp[unsafe_offset=k] - tp[unsafe_offset=k]
                    var sgn = Float32(1.0) if diff > 0.0 else (Float32(-1.0) if diff < 0.0 else Float32(0.0))
                    dp[unsafe_offset=k] = rw_f32 * w * inv_W * sgn
                else:
                    dp[unsafe_offset=k] = 0.0

    if total_rw <= 0.0:
        return 0.0
    if total_rw != 1.0:
        _scale_inplace(d_out, Float32(1.0 / total_rw))
    return Float32(total_loss / total_rw)


def _loss_trading_v3(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    ic_weight_in: Float32,
    mut d_out: Tensor,
) -> Float32:
    """Multi-head cross-sectional trading loss (exact match to fused CS-v3 objective).

    Layout:
      pred   : (..., K, 8) = [p0, p1, p2, p3, d_lo_raw, d_hi_raw, sl_l_logit, sl_s_logit]
      target : (..., K, 6) = [y0, y1, y2, y3, sl_l_target, sl_s_target]
      mask   : optional (..., K) binary valid-asset indicator (non-zero = valid)
      row_weights: optional (M,) per-row recency/sample weights

    Components (weights w_mae=0.35, w_quant=0.25, w_stop=0.20, w_ic=ic_weight_in if >=0 else 0.55):
      1. 4-horizon weighted L1/MAE (horizon weights 0.20, 0.35, 0.20, 0.25)
      2. 4-horizon masked cross-sectional Pearson IC (-w_ic * sum_h w_h * ic_h)
      3. Non-crossing Pinball quantiles around horizon 1:
           q10 = p1 - softplus(d_lo_raw), q90 = p1 + softplus(d_hi_raw)
      4. Stop-hazard BCE with logits on long & short hazard heads (channels 6, 7)
    """
    var r = pred.rank()
    if r < 2 or pred.shape[r - 1] != 8:
        unsafe_memset_zero(d_out.data, d_out.numel)
        return 0.0
    var K = pred.shape[r - 2]
    var M = pred.numel // max(K * 8, 1)
    if M <= 0 or K <= 0:
        return 0.0

    var w_mae: Float64 = 0.35
    var w_quant: Float64 = 0.25
    var w_stop: Float64 = 0.20
    var w_ic: Float64 = Float64(ic_weight_in) if ic_weight_in >= 0.0 else 0.55
    var wh = Array[Float64, 4](fill=0.0)
    wh[0] = 0.20
    wh[1] = 0.35
    wh[2] = 0.20
    wh[3] = 0.25

    var m_numel = mask.numel if has_mask else 0
    var m_expected = M * K
    var m_div = m_expected // max(m_numel, 1) if has_mask else 1
    var rw_div = M // max(row_weights.numel, 1) if has_row_weights else 1

    # Pass 0: total weighted valid asset count and total row weight
    var total_valid: Float64 = 0.0
    var total_rw: Float64 = 0.0
    for m in range(M):
        var rw_m = (
            Float64(row_weights.data[unsafe_offset=m // rw_div])
            if has_row_weights
            else 1.0
        )
        total_rw += rw_m
        if rw_m == 0.0:
            continue
        var m_base = m * K
        for k in range(K):
            var mv = (
                mask.data[
                    unsafe_offset=(m_base + k) if m_numel == m_expected else ((m_base + k) // m_div)
                ]
                if has_mask
                else Float32(1.0)
            )
            if mv != 0.0:
                total_valid += rw_m

    if total_valid <= 0.0 or total_rw <= 0.0:
        unsafe_memset_zero(d_out.data, d_out.numel)
        return 0.0

    var denom_v = max(total_valid, 1.0) if not has_row_weights else total_valid
    var inv_tot = 1.0 / denom_v
    var inv_m = 1.0 / total_rw
    var total_loss: Float64 = 0.0

    for m in range(M):
        var o_base = m * K * 8
        var y_base = m * K * 6
        var m_base = m * K
        var dp_row = d_out.data.unsafe_offset(o_base)
        var rw_m = (
            Float64(row_weights.data[unsafe_offset=m // rw_div])
            if has_row_weights
            else 1.0
        )
        if rw_m == 0.0:
            unsafe_memset_zero(dp_row, K * 8)
            continue

        # Cross-section means for 4 horizons
        var cnt: Float64 = 0.0
        var sum_p = Array[Float64, 4](fill=0.0)
        var sum_y = Array[Float64, 4](fill=0.0)
        for k in range(K):
            var mv = (
                mask.data[
                    unsafe_offset=(m_base + k) if m_numel == m_expected else ((m_base + k) // m_div)
                ]
                if has_mask
                else Float32(1.0)
            )
            if mv != 0.0:
                cnt += 1.0
                var pk = pred.data.unsafe_offset(o_base + k * 8)
                var yk = target.data.unsafe_offset(y_base + k * 6)
                comptime for h in range(4):
                    sum_p[h] += Float64(pk[unsafe_offset=h])
                    sum_y[h] += Float64(yk[unsafe_offset=h])

        var cnt_safe = max(cnt, 1.0)
        var pm = Array[Float64, 4](fill=0.0)
        var tm = Array[Float64, 4](fill=0.0)
        comptime for h in range(4):
            pm[h] = sum_p[h] / cnt_safe
            tm[h] = sum_y[h] / cnt_safe

        # Cross-section covariance and variance norms for 4 horizons
        var cov = Array[Float64, 4](fill=0.0)
        var np_sq_raw = Array[Float64, 4](fill=0.0)
        var nt_sq_raw = Array[Float64, 4](fill=0.0)
        for k in range(K):
            var mv = (
                mask.data[
                    unsafe_offset=(m_base + k) if m_numel == m_expected else ((m_base + k) // m_div)
                ]
                if has_mask
                else Float32(1.0)
            )
            if mv != 0.0:
                var pk = pred.data.unsafe_offset(o_base + k * 8)
                var yk = target.data.unsafe_offset(y_base + k * 6)
                comptime for h in range(4):
                    var pc = Float64(pk[unsafe_offset=h]) - pm[h]
                    var tc = Float64(yk[unsafe_offset=h]) - tm[h]
                    cov[h] += pc * tc
                    np_sq_raw[h] += pc * pc
                    nt_sq_raw[h] += tc * tc

        var inv_np_nt = Array[Float64, 4](fill=0.0)
        var ic_over_npsq = Array[Float64, 4](fill=0.0)
        var ic_total: Float64 = 0.0
        comptime for h in range(4):
            var npsq = max(np_sq_raw[h], 1e-6)
            var ntsq = max(nt_sq_raw[h], 1e-6)
            var denom_ic = sqrt(npsq) * sqrt(ntsq)
            var ic_h = cov[h] / denom_ic
            ic_total += wh[h] * ic_h
            inv_np_nt[h] = 1.0 / denom_ic
            ic_over_npsq[h] = (ic_h / npsq) if np_sq_raw[h] > 1e-6 else 0.0

        # Fused pass: L1 + IC + Pinball(q10, q90) + Stop-Hazard BCE + all 8 gradients
        var l1_sum: Float64 = 0.0
        var quant_sum: Float64 = 0.0
        var stop_sum: Float64 = 0.0
        var item_scale = inv_tot * rw_m
        var ic_scale = w_ic * inv_m * rw_m
        var mae_scale = w_mae * item_scale
        var q_scale = w_quant * item_scale
        var st_scale = w_stop * 0.5 * item_scale

        for k in range(K):
            var dpk = dp_row.unsafe_offset(k * 8)
            var mv = (
                mask.data[
                    unsafe_offset=(m_base + k) if m_numel == m_expected else ((m_base + k) // m_div)
                ]
                if has_mask
                else Float32(1.0)
            )
            if mv == 0.0:
                unsafe_memset_zero(dpk, 8)
                continue

            var pk = pred.data.unsafe_offset(o_base + k * 8)
            var yk = target.data.unsafe_offset(y_base + k * 6)

            var g = Array[Float64, 4](fill=0.0)
            comptime for h in range(4):
                var pv = Float64(pk[unsafe_offset=h])
                var yv = Float64(yk[unsafe_offset=h])
                var e = pv - yv
                l1_sum += wh[h] * abs(e)
                var sgn: Float64 = 1.0 if e > 0.0 else (-1.0 if e < 0.0 else 0.0)
                var pc = pv - pm[h]
                var tc = yv - tm[h]
                g[h] = (
                    (mae_scale * wh[h]) * sgn
                    - (ic_scale * wh[h]) * (tc * inv_np_nt[h] - ic_over_npsq[h] * pc)
                )

            # Non-crossing Pinball quantiles q10, q90 around horizon 1 (p1, y1)
            var p1 = Float64(pk[unsafe_offset=1])
            var y1 = Float64(yk[unsafe_offset=1])
            var d_lo_raw = Float64(pk[unsafe_offset=4])
            var d_hi_raw = Float64(pk[unsafe_offset=5])
            var sp_lo = d_lo_raw if d_lo_raw > 20.0 else log1p(exp(min(d_lo_raw, 20.0)))
            var sp_hi = d_hi_raw if d_hi_raw > 20.0 else log1p(exp(min(d_hi_raw, 20.0)))
            var sig_lo = 1.0 if d_lo_raw > 20.0 else (1.0 / (1.0 + exp(-d_lo_raw)))
            var sig_hi = 1.0 if d_hi_raw > 20.0 else (1.0 / (1.0 + exp(-d_hi_raw)))

            var q10 = p1 - sp_lo
            var q90 = p1 + sp_hi
            var err10 = y1 - q10
            var err90 = y1 - q90
            var pb10 = max(0.10 * err10, -0.90 * err10)
            var pb90 = max(0.90 * err90, -0.10 * err90)
            quant_sum += pb10 + pb90

            var dq10 = (-0.10 if err10 > 0.0 else 0.90) * q_scale
            var dq90 = (-0.90 if err90 > 0.0 else 0.10) * q_scale
            g[1] += dq10 + dq90
            var g4 = -dq10 * sig_lo
            var g5 = dq90 * sig_hi

            # Stop-Hazard BCE (L & S)
            var sl_l = Float64(pk[unsafe_offset=6])
            var sl_s = Float64(pk[unsafe_offset=7])
            var sl_l_tgt = Float64(yk[unsafe_offset=4])
            var sl_s_tgt = Float64(yk[unsafe_offset=5])
            var bce_l = max(sl_l, 0.0) - sl_l * sl_l_tgt + log1p(exp(-abs(sl_l)))
            var bce_s = max(sl_s, 0.0) - sl_s * sl_s_tgt + log1p(exp(-abs(sl_s)))
            stop_sum += bce_l + bce_s
            var g6 = st_scale * (1.0 / (1.0 + exp(-sl_l)) - sl_l_tgt)
            var g7 = st_scale * (1.0 / (1.0 + exp(-sl_s)) - sl_s_tgt)

            dpk[unsafe_offset=0] = Float32(g[0])
            dpk[unsafe_offset=1] = Float32(g[1])
            dpk[unsafe_offset=2] = Float32(g[2])
            dpk[unsafe_offset=3] = Float32(g[3])
            dpk[unsafe_offset=4] = Float32(g4)
            dpk[unsafe_offset=5] = Float32(g5)
            dpk[unsafe_offset=6] = Float32(g6)
            dpk[unsafe_offset=7] = Float32(g7)

        total_loss += (
            mae_scale * l1_sum
            - ic_scale * ic_total
            + q_scale * quant_sum
            + st_scale * stop_sum
        )

    return Float32(total_loss)


def compute_loss_and_grad_weighted_into(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    row_weights: Tensor,
    has_row_weights: Bool,
    loss_id: Int,
    beta: Float32,
    mut d_out: Tensor,
) -> Float32:
    if d_out.numel != pred.numel or not d_out.owned:
        d_out = Tensor(pred.shape)
    if loss_id == LOSS_MSE:
        return _loss_mse(pred, target, mask, has_mask, row_weights, has_row_weights, d_out)
    elif loss_id == LOSS_SMOOTH_L1:
        return _loss_smooth_l1(pred, target, mask, has_mask, row_weights, has_row_weights, beta, d_out)
    elif loss_id == LOSS_L1:
        return _loss_l1(pred, target, mask, has_mask, row_weights, has_row_weights, d_out)
    elif loss_id == LOSS_BCE_WITH_LOGITS:
        return _loss_bce_with_logits(pred, target, mask, has_mask, row_weights, has_row_weights, d_out)
    elif loss_id == LOSS_CROSS_ENTROPY:
        return _loss_cross_entropy(pred, target, mask, has_mask, row_weights, has_row_weights, d_out)
    elif loss_id == LOSS_CS_MAE_IC:
        return _loss_cs_mae_ic(pred, target, mask, has_mask, row_weights, has_row_weights, beta, d_out)
    elif loss_id == LOSS_TRADING_V3:
        return _loss_trading_v3(pred, target, mask, has_mask, row_weights, has_row_weights, beta, d_out)
    else:
        return _loss_mse(pred, target, mask, has_mask, row_weights, has_row_weights, d_out)


def compute_loss_and_grad_into(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    loss_id: Int,
    beta: Float32,
    mut d_out: Tensor,
) -> Float32:
    return compute_loss_and_grad_weighted_into(
        pred, target, mask, has_mask, mask, False, loss_id, beta, d_out
    )


def compute_loss_and_grad(
    pred: Tensor,
    target: Tensor,
    mask: Tensor,
    has_mask: Bool,
    loss_id: Int,
    beta: Float32 = 1.0,
) -> LossOut:
    var d_out = Tensor(pred.shape)
    var loss = compute_loss_and_grad_into(
        pred, target, mask, has_mask, loss_id, beta, d_out
    )
    return LossOut(loss, d_out^)
