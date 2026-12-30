"""Judge-error-corrected metric estimation and exact log-space binomial power/MDE planner.

Pure Python stdlib only (math.lgamma). Implements Rogan-Gladen correction, exact Clopper-Pearson
confidence intervals with optional finite-sample calibration-uncertainty propagation, exact
one-sided binomial sample-size and MDE planning under noisy judges, and calibration audits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

_LOG_TAIL_CUTOFF = -50.0


def _validate_prob(val: float, name: str) -> float:
    x = float(val)
    if not math.isfinite(x) or x < 0.0 or x > 1.0:
        raise ValueError(f'{name}_must_lie_in_0_1:{val}')
    return x


def _validate_open_prob(val: float, name: str) -> float:
    x = float(val)
    if not math.isfinite(x) or x <= 0.0 or x >= 1.0:
        raise ValueError(f'{name}_must_lie_in_open_0_1:{val}')
    return x


def _validate_judge_params(sensitivity: float, specificity: float) -> tuple[float, float, float]:
    s = _validate_prob(sensitivity, 'sensitivity')
    c = _validate_prob(specificity, 'specificity')
    youden_j = s + c - 1.0
    if youden_j <= 0.0:
        raise ValueError(f'non_informative_judge_youden_j_nonpositive:{youden_j:.6f}')
    return s, c, youden_j


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal quantile (used only for search seeds)."""
    if p <= 0.0:
        return float('-inf')
    if p >= 1.0:
        return float('inf')
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        return num / den
    if p <= p_high:
        q = p - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        return num / den
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
    den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    return -num / den


def binom_log_pmf(k: int, n: int, p: float) -> float:
    """Exact log P(Binomial(n, p) = k) computed via math.lgamma."""
    if n < 0 or k < 0 or k > n:
        return float('-inf')
    if p <= 0.0:
        return 0.0 if k == 0 else float('-inf')
    if p >= 1.0:
        return 0.0 if k == n else float('-inf')
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def _sum_upper_tail(k: int, n: int, p: float) -> float:
    mode = int((n + 1) * p)
    start = max(k, mode)
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_odds = log_p - log_q

    peak_log = binom_log_pmf(start, n, p)
    total = 1.0
    # Step upward from start + 1 to n (strictly decreasing since start >= mode)
    cur = peak_log
    for i in range(start, n):
        cur += math.log(n - i) - math.log(i + 1) + log_odds
        diff = cur - peak_log
        if diff < _LOG_TAIL_CUTOFF:
            break
        total += math.exp(diff)
    # Step downward from start - 1 down to k (if start > k)
    cur = peak_log
    for i in range(start, k, -1):
        cur += math.log(i) - math.log(n - i + 1) - log_odds
        diff = cur - peak_log
        if diff < _LOG_TAIL_CUTOFF:
            break
        total += math.exp(diff)
    return min(1.0, math.exp(peak_log) * total)


def binom_sf(k: int, n: int, p: float) -> float:
    """Exact upper tail P(Binomial(n, p) >= k) in log-space without overflow."""
    if n < 0:
        raise ValueError('negative_n')
    p = _validate_prob(p, 'p')
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if k < (n + 1) * p:
        return max(0.0, min(1.0, 1.0 - _sum_upper_tail(n - k + 1, n, 1.0 - p)))
    return _sum_upper_tail(k, n, p)


def binom_cdf(k: int, n: int, p: float) -> float:
    """Exact lower tail P(Binomial(n, p) <= k) in log-space without overflow."""
    if n < 0:
        raise ValueError('negative_n')
    p = _validate_prob(p, 'p')
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return binom_sf(n - k, n, 1.0 - p)


def observed_rate_from_true(
    true_rate: float,
    sensitivity: float = 1.0,
    specificity: float = 1.0,
) -> float:
    """Expected observed judge positive rate q = p * sensitivity + (1 - p) * (1 - specificity)."""
    p = _validate_prob(true_rate, 'true_rate')
    s = _validate_prob(sensitivity, 'sensitivity')
    c = _validate_prob(specificity, 'specificity')
    return p * s + (1.0 - p) * (1.0 - c)


def corrected_pass_rate(
    observed_rate: float,
    sensitivity: float,
    specificity: float,
    *,
    clamp: bool = True,
) -> float:
    """Rogan-Gladen judge-error-corrected pass rate p_hat = (q_hat + c - 1) / (s + c - 1)."""
    q = _validate_prob(observed_rate, 'observed_rate')
    _, c, youden_j = _validate_judge_params(sensitivity, specificity)
    est = (q + c - 1.0) / youden_j
    return max(0.0, min(1.0, est)) if clamp else est


def clopper_pearson_interval(
    positives: int,
    total: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval in log-space."""
    if type(positives) is not int or type(total) is not int or total < 1:
        raise ValueError('invalid_binomial_counts')
    if positives < 0 or positives > total:
        raise ValueError('positives_out_of_range')
    a = _validate_open_prob(alpha, 'alpha')
    half = 0.5 * a

    if positives == 0:
        lower = 0.0
    else:
        lo, hi = 0.0, positives / float(total)
        for _ in range(72):
            mid = 0.5 * (lo + hi)
            if binom_sf(positives, total, mid) < half:
                lo = mid
            else:
                hi = mid
        lower = 0.5 * (lo + hi)

    if positives == total:
        upper = 1.0
    else:
        lo, hi = positives / float(total), 1.0
        for _ in range(72):
            mid = 0.5 * (lo + hi)
            if binom_cdf(positives, total, mid) > half:
                lo = mid
            else:
                hi = mid
        upper = 0.5 * (lo + hi)

    return max(0.0, lower), min(1.0, upper)


@dataclass(frozen=True)
class CorrectedConfidenceSet:
    """Exact finite-sample confidence interval for true pass rate under an imperfect judge."""

    point_estimate: float
    raw_observed_rate: float
    lower: float
    upper: float
    raw_lower: float
    raw_upper: float
    alpha: float
    sensitivity: float
    specificity: float
    youden_j: float
    calibration_uncertainty_included: bool
    sensitivity_ci: tuple[float, float] | None
    specificity_ci: tuple[float, float] | None
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def corrected_confidence_set(
    positives: int,
    total: int,
    sensitivity: float,
    specificity: float,
    alpha: float = 0.05,
    *,
    calibration_counts: tuple[int, int, int, int] | None = None,
) -> CorrectedConfidenceSet:
    """Invert exact log-space Clopper-Pearson CI for q into a finite-sample CI for true p.

    When `calibration_counts=(tp, fn, tn, fp)` is supplied, propagates finite-sample uncertainty
    in sensitivity and specificity via a Bonferroni union bound (alpha/3 each) and exact
    8-corner fractional-linear bounding over [q_L, q_U] x [s_L, s_U] x [c_L, c_U].
    """
    if type(positives) is not int or type(total) is not int or total < 1:
        raise ValueError('invalid_binomial_counts')
    if positives < 0 or positives > total:
        raise ValueError('positives_out_of_range')
    s, c, youden_j = _validate_judge_params(sensitivity, specificity)
    a = _validate_open_prob(alpha, 'alpha')

    raw_rate = positives / float(total)
    point = corrected_pass_rate(raw_rate, s, c, clamp=True)
    warnings: list[str] = []
    if youden_j <= 0.2:
        warnings.append('low_youden_j_wide_confidence_set')

    if calibration_counts is None:
        q_lo, q_hi = clopper_pearson_interval(positives, total, alpha=a)
        p_lo = corrected_pass_rate(q_lo, s, c, clamp=True)
        p_hi = corrected_pass_rate(q_hi, s, c, clamp=True)
        return CorrectedConfidenceSet(
            point_estimate=point,
            raw_observed_rate=raw_rate,
            lower=p_lo,
            upper=p_hi,
            raw_lower=q_lo,
            raw_upper=q_hi,
            alpha=a,
            sensitivity=s,
            specificity=c,
            youden_j=youden_j,
            calibration_uncertainty_included=False,
            sensitivity_ci=None,
            specificity_ci=None,
            warnings=tuple(warnings),
        )

    if len(calibration_counts) != 4:
        raise ValueError('calibration_counts_must_be_tp_fn_tn_fp')
    tp, fn, tn, fp = calibration_counts
    if any(type(v) is not int or v < 0 for v in (tp, fn, tn, fp)):
        raise ValueError('invalid_calibration_counts')
    n_pos = tp + fn
    n_neg = tn + fp
    if n_pos < 1 or n_neg < 1:
        raise ValueError('calibration_counts_need_positive_and_negative_labels')
    emp_s = tp / float(n_pos)
    emp_c = tn / float(n_neg)
    if abs(s - emp_s) > 1e-6 or abs(c - emp_c) > 1e-6:
        raise ValueError('calibration_counts_mismatch_sensitivity_specificity')

    a_each = a / 3.0
    q_lo, q_hi = clopper_pearson_interval(positives, total, alpha=a_each)
    s_lo, s_hi = clopper_pearson_interval(tp, n_pos, alpha=a_each)
    c_lo, c_hi = clopper_pearson_interval(tn, n_neg, alpha=a_each)

    if s_lo + c_lo - 1.0 <= 0.0:
        warnings.append('calibration_ci_includes_non_informative_judge')
        p_lo, p_hi = 0.0, 1.0
    else:
        corners: list[float] = []
        for q_val in (q_lo, q_hi):
            for s_val in (s_lo, s_hi):
                for c_val in (c_lo, c_hi):
                    corners.append((q_val + c_val - 1.0) / (s_val + c_val - 1.0))
        p_lo = max(0.0, min(1.0, min(corners)))
        p_hi = max(0.0, min(1.0, max(corners)))

    return CorrectedConfidenceSet(
        point_estimate=point,
        raw_observed_rate=raw_rate,
        lower=p_lo,
        upper=p_hi,
        raw_lower=q_lo,
        raw_upper=q_hi,
        alpha=a,
        sensitivity=s,
        specificity=c,
        youden_j=youden_j,
        calibration_uncertainty_included=True,
        sensitivity_ci=(s_lo, s_hi),
        specificity_ci=(c_lo, c_hi),
        warnings=tuple(warnings),
    )


def _critical_k_upper(n: int, q0: float, alpha: float) -> int:
    """Smallest integer k in [0, n + 1] such that P(Binomial(n, q0) >= k) <= alpha."""
    if q0 <= 0.0:
        return 1
    if q0 >= 1.0:
        return n + 1
    z = _norm_ppf(1.0 - alpha)
    guess = int(round(n * q0 + z * math.sqrt(n * q0 * (1.0 - q0))))
    k = max(0, min(n, guess))
    sf = binom_sf(k, n, q0)
    if sf > alpha:
        while k <= n and sf > alpha:
            sf = max(0.0, sf - math.exp(binom_log_pmf(k, n, q0)))
            k += 1
        # Verify exact boundary without floating drift
        while k <= n and binom_sf(k, n, q0) > alpha:
            k += 1
        while k > 0 and binom_sf(k - 1, n, q0) <= alpha:
            k -= 1
    else:
        while k > 0:
            prev_sf = sf + math.exp(binom_log_pmf(k - 1, n, q0))
            if prev_sf <= alpha:
                sf = prev_sf
                k -= 1
            else:
                break
        while k > 0 and binom_sf(k - 1, n, q0) <= alpha:
            k -= 1
        while k <= n and binom_sf(k, n, q0) > alpha:
            k += 1
    return k


@dataclass(frozen=True)
class SampleSizePlan:
    """Exact one-sided binomial power plan accounting for judge sensitivity and specificity."""

    required_n: int
    critical_value: int
    actual_alpha: float
    actual_power: float
    p0: float
    p1: float
    q0: float
    q1: float
    sensitivity: float
    specificity: float
    youden_j: float
    asymptotic_inflation_factor: float
    direction: str = 'increase'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_sample_size(
    p0: float,
    p1: float,
    alpha: float = 0.05,
    power: float = 0.80,
    sensitivity: float = 1.0,
    specificity: float = 1.0,
    *,
    max_n: int = 500_000,
) -> SampleSizePlan:
    """Compute exact minimum sample size for a one-sided binomial test under an imperfect judge."""
    p0_v = _validate_prob(p0, 'p0')
    p1_v = _validate_prob(p1, 'p1')
    a = _validate_open_prob(alpha, 'alpha')
    pw = _validate_open_prob(power, 'power')
    s, c, youden_j = _validate_judge_params(sensitivity, specificity)
    if math.isclose(p0_v, p1_v, abs_tol=1e-12):
        raise ValueError('p0_and_p1_must_differ')
    if max_n < 1:
        raise ValueError('max_n_must_be_positive')

    # Unflipped observed pass rates under H0 and H1
    q0_obs = observed_rate_from_true(p0_v, s, c)
    q1_obs = observed_rate_from_true(p1_v, s, c)
    # Map decrease test (p1 < p0) symmetrically to upper-tail test on failure counts (1 - q)
    is_decrease = p1_v < p0_v
    direction = 'decrease' if is_decrease else 'increase'
    q0 = observed_rate_from_true(1.0 - p0_v, c, s) if is_decrease else q0_obs
    q1 = observed_rate_from_true(1.0 - p1_v, c, s) if is_decrease else q1_obs

    if q1 <= q0:
        raise ValueError('observed_alternative_not_greater_than_null')

    # Normal approximation seed for fast starting point, with conservative backtrack guard
    z_a = _norm_ppf(1.0 - a)
    z_b = _norm_ppf(pw)
    sd0 = math.sqrt(max(0.0, q0 * (1.0 - q0)))
    sd1 = math.sqrt(max(0.0, q1 * (1.0 - q1)))
    n_norm = ((z_a * sd0 + z_b * sd1) / (q1 - q0)) ** 2
    start_n = 1 if n_norm <= 2000.0 else max(1, int(0.75 * n_norm) - 40)

    # Ensure start_n does not overshoot a smaller valid exact n due to discrete sawtooth
    while start_n > 1:
        kc_chk = _critical_k_upper(start_n, q0, a)
        if binom_sf(kc_chk, start_n, q1) >= pw:
            start_n = max(1, start_n // 2)
        else:
            break

    found_n: int | None = None
    found_k = 0
    found_alpha = 0.0
    found_power = 0.0
    for n in range(start_n, max_n + 1):
        kc = _critical_k_upper(n, q0, a)
        actual_pw = binom_sf(kc, n, q1)
        if actual_pw >= pw:
            found_n = n
            found_k = kc
            found_alpha = binom_sf(kc, n, q0)
            found_power = actual_pw
            break

    if found_n is None:
        raise ValueError(f'required_sample_size_exceeds_max_n:{max_n}')

    p_var = p0_v * (1.0 - p0_v)
    q_var = q0_obs * (1.0 - q0_obs)
    inflation = (q_var / (youden_j * youden_j * p_var)) if p_var > 0.0 else (1.0 / (youden_j ** 2))
    # For decrease tests, rejecting on failures >= found_k equals observed positives <= n - found_k
    reported_crit = (found_n - found_k) if is_decrease else found_k
    return SampleSizePlan(
        required_n=found_n,
        critical_value=reported_crit,
        actual_alpha=found_alpha,
        actual_power=found_power,
        p0=p0_v,
        p1=p1_v,
        q0=q0_obs,
        q1=q1_obs,
        sensitivity=s,
        specificity=c,
        youden_j=youden_j,
        asymptotic_inflation_factor=inflation,
        direction=direction,
    )


def required_sample_size(
    p0: float,
    p1: float,
    alpha: float = 0.05,
    power: float = 0.80,
    sensitivity: float = 1.0,
    specificity: float = 1.0,
) -> int:
    """Exact minimum sample size n for one-sided binomial test of p0 vs p1 under noisy judge."""
    return plan_sample_size(
        p0, p1, alpha=alpha, power=power, sensitivity=sensitivity, specificity=specificity,
    ).required_n


def minimum_detectable_effect(
    p0: float,
    n: int,
    alpha: float = 0.05,
    power: float = 0.80,
    sensitivity: float = 1.0,
    specificity: float = 1.0,
) -> float | None:
    """Smallest positive true-rate gain (p1 - p0) achieving exact one-sided power at sample size n.

    Returns None if even true pass rate p1 = 1.0 cannot reach target power at size n.
    """
    p0_v = _validate_prob(p0, 'p0')
    if type(n) is not int or n < 1:
        raise ValueError('n_must_be_positive_int')
    a = _validate_open_prob(alpha, 'alpha')
    pw = _validate_open_prob(power, 'power')
    s, c, _ = _validate_judge_params(sensitivity, specificity)
    if p0_v >= 1.0:
        return None

    q0 = observed_rate_from_true(p0_v, s, c)
    k_crit = _critical_k_upper(n, q0, a)
    if k_crit > n:
        return None
    q_max = observed_rate_from_true(1.0, s, c)
    if binom_sf(k_crit, n, q_max) < pw:
        return None

    lo, hi = p0_v, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        q_mid = observed_rate_from_true(mid, s, c)
        if binom_sf(k_crit, n, q_mid) >= pw:
            hi = mid
        else:
            lo = mid
    return max(0.0, hi - p0_v)


@dataclass(frozen=True)
class JudgeCalibrationReport:
    """Calibration audit of an automated judge against human gold labels."""

    n_samples: int
    tp: int
    fn: int
    tn: int
    fp: int
    sensitivity: float | None
    specificity: float | None
    youden_j: float | None
    cohen_kappa: float
    accuracy: float
    observed_positive_rate: float
    human_positive_rate: float
    bias: float
    effective_sample_inflation: float | None
    sensitivity_ci: tuple[float, float] | None
    specificity_ci: tuple[float, float] | None
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_binary(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int) and val in (0, 1):
        return val
    raise ValueError(f'expected_binary_label:{val}')


def judge_calibration_audit(
    judge_preds: Sequence[int | bool],
    human_labels: Sequence[int | bool],
    *,
    alpha: float = 0.05,
) -> JudgeCalibrationReport:
    """Audit automated judge sensitivity, specificity, Youden J, Cohen kappa, bias, and VIF."""
    if not judge_preds or len(judge_preds) != len(human_labels):
        raise ValueError('matching_non_empty_sequences_required')
    a = _validate_open_prob(alpha, 'alpha')

    tp = fn = tn = fp = 0
    for jp_raw, hl_raw in zip(judge_preds, human_labels):
        jp = _as_binary(jp_raw)
        hl = _as_binary(hl_raw)
        if jp == 1 and hl == 1:
            tp += 1
        elif jp == 0 and hl == 1:
            fn += 1
        elif jp == 0 and hl == 0:
            tn += 1
        else:
            fp += 1

    n = len(human_labels)
    n_pos = tp + fn
    n_neg = tn + fp
    warnings: list[str] = []

    if n_pos == 0 or n_neg == 0:
        warnings.append('single_class_calibration_set')
    sens: float | None = (tp / float(n_pos)) if n_pos > 0 else None
    spec: float | None = (tn / float(n_neg)) if n_neg > 0 else None
    youden_j: float | None = (
        (sens + spec - 1.0) if (sens is not None and spec is not None) else None
    )

    obs_rate = (tp + fp) / float(n)
    human_rate = n_pos / float(n)
    bias = obs_rate - human_rate
    accuracy = (tp + tn) / float(n)

    p_exp = (obs_rate * human_rate) + ((1.0 - obs_rate) * (1.0 - human_rate))
    if math.isclose(1.0 - p_exp, 0.0, abs_tol=1e-15):
        kappa = 1.0 if math.isclose(accuracy, 1.0, abs_tol=1e-15) else 0.0
    else:
        kappa = (accuracy - p_exp) / (1.0 - p_exp)

    inflation: float | None
    if youden_j is None or youden_j <= 0.0:
        inflation = None
        if youden_j is not None:
            warnings.append('non_informative_judge_youden_j_nonpositive')
    else:
        p_var = human_rate * (1.0 - human_rate)
        q_var = obs_rate * (1.0 - obs_rate)
        inflation = (q_var / (youden_j * youden_j * p_var)) if p_var > 0.0 else (1.0 / youden_j**2)
        if youden_j <= 0.2:
            warnings.append('low_youden_j_judge_unreliable')
        if inflation > 4.0:
            warnings.append('high_sample_inflation_over_4x')

    if n < 50:
        warnings.append('small_calibration_set_high_uncertainty')

    sens_ci = clopper_pearson_interval(tp, n_pos, alpha=a) if n_pos > 0 else None
    spec_ci = clopper_pearson_interval(tn, n_neg, alpha=a) if n_neg > 0 else None

    return JudgeCalibrationReport(
        n_samples=n,
        tp=tp,
        fn=fn,
        tn=tn,
        fp=fp,
        sensitivity=sens,
        specificity=spec,
        youden_j=youden_j,
        cohen_kappa=kappa,
        accuracy=accuracy,
        observed_positive_rate=obs_rate,
        human_positive_rate=human_rate,
        bias=bias,
        effective_sample_inflation=inflation,
        sensitivity_ci=sens_ci,
        specificity_ci=spec_ci,
        warnings=tuple(warnings),
    )
