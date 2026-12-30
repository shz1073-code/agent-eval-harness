"""Selective execution with marginal CRC or high-probability conditional LTT.

CRC controls expected loss times the answer indicator under exchangeability.
LTT needs iid pairs, a predeclared test and a grid independent of calibration.
Its familywise bound concerns conditional population risk among answers.
See arXiv:2208.02814 and arXiv:2110.01052, Proposition 1.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import groupby
import math
import random
import sys
from typing import Any, Iterable

from agent_eval_harness.drift_monitor import DriftMonitor, DriftMonitorConfig
from agent_eval_harness.judge_calibration import binom_cdf
from agent_eval_harness.replay import canonical_sha256


def _finite(x: float) -> float:
    if type(x) not in (int, float) or not (abs(x) <= sys.float_info.max):
        raise ValueError('expected finite number')
    return float(x)


@dataclass(frozen=True)
class ConformalCalibrationConfig:
    """Risk targets use original loss units. LTT tests thresholds from high to low."""

    alpha: float = .05
    mode: str = 'crc'
    delta: float = .05
    loss_bound: float = 1.
    thresholds: tuple[float, ...] = ()
    correction: str = 'fixed_sequence'
    test: str = 'binomial'

    def __post_init__(self) -> None:
        for field in ('alpha', 'delta', 'loss_bound'):
            object.__setattr__(self, field, _finite(getattr(self, field)))
        if not 0 <= self.alpha <= self.loss_bound or self.loss_bound <= 0:
            raise ValueError('require B > 0 and 0 <= alpha <= B')
        if not 0 < self.delta < 1 or self.mode not in ('crc', 'ltt'):
            raise ValueError('invalid mode or delta')
        if self.correction not in ('fixed_sequence', 'bonferroni'):
            raise ValueError('invalid FWER correction')
        if self.test not in ('binomial', 'hoeffding_bentkus'):
            raise ValueError('unknown risk test')
        grid = tuple(sorted(set(map(_finite, self.thresholds)), reverse=True))
        if self.mode == 'ltt' and not grid:
            raise ValueError('LTT requires thresholds fixed before calibration')
        object.__setattr__(self, 'thresholds', grid)


@dataclass(frozen=True)
class ConformalRiskThreshold:
    """None denotes abstain-all. Conditional risk is undefined with no answers."""

    threshold: float | None
    mode: str
    risk_bound: float
    n: int
    answered: int
    empirical_risk: float | None
    crc_upper: float | None
    certified: tuple[float, ...]
    p_values: tuple[tuple[float, float], ...]
    calibration_sha256: str

    @property
    def coverage(self) -> float:
        return self.answered / self.n


@dataclass(frozen=True)
class SelectiveDecision:
    """The bound is a population target, never an individual error probability."""

    action: str
    score: float
    threshold: float | None
    risk_bound: float
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _p_value(total: float, m: int, cfg: ConformalCalibrationConfig) -> float:
    """Lower tail conditional on m answers. total is in units of B."""
    a = cfg.alpha / cfg.loss_bound
    if not m or a == 0:
        return 1.
    if cfg.alpha == cfg.loss_bound:
        return 0.
    if a == 1:
        return 1.
    if cfg.test == 'binomial':
        return binom_cdf(int(total), m, a)
    x = min(total / m, a)
    kl = (1 - x) * (math.log1p(-x) - math.log1p(-a))
    if x:
        kl += x * (math.log(x) - math.log(a))
    return min(1., math.exp(-m * max(0., kl)), math.e * binom_cdf(math.ceil(total), m, a))


def calibrate_conformal_risk_threshold(
    pairs: Iterable[tuple[float, float]],
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> ConformalRiskThreshold:
    """Calibrate on (score, loss) pairs. CRC defaults to observed score cutoffs.

    In CRC, among policies on a fixed grid the least restrictive passing one
    controls expected test loss. For any held-out index its corrected sum
    dominates the full sum at every threshold. Its cutoff thus dominates the
    permutation-invariant full-sample oracle cutoff. Average the held-out
    losses using exchangeability. Restricting further to observed cutoffs is
    conservative. Rejecting every score always has zero marginal loss.
    """
    cfg = config
    rows = sorted(((_finite(s), float(v) if type(v) is bool else _finite(v))
                   for s, v in pairs), reverse=True)
    n = len(rows)
    if not n:
        raise ValueError('empty calibration set')
    binary = cfg.mode == 'ltt' and cfg.test == 'binomial'
    for _, loss in rows:
        if not 0 <= loss <= cfg.loss_bound:
            raise ValueError('loss outside [0,B]')
        if binary and loss not in (0., cfg.loss_bound):
            raise ValueError('binomial LTT requires binary losses, use hoeffding_bentkus')
    grid = cfg.thresholds or tuple(s for s, _ in groupby(rows, key=lambda row: row[0]))
    cutoff = cfg.delta / len(grid) if cfg.correction == 'bonferroni' else cfg.delta
    if not cutoff:
        raise ValueError('FWER cutoff below float range')
    certified = []
    tests = []
    selected = None
    answered = 0
    risk = upper = None
    pos = 0
    total = 0.
    for threshold in grid:
        start = pos
        while pos < n and rows[pos][0] >= threshold:
            pos += 1
        total += math.fsum(loss / cfg.loss_bound for _, loss in rows[start:pos])
        if cfg.mode == 'crc':
            # Compare in normalized units. B/(n+1) may underflow to zero.
            normalized = (total + 1) / (n + 1)
            if normalized > cfg.alpha / cfg.loss_bound:
                break
            upper = normalized * cfg.loss_bound
            risk = (total / n) * cfg.loss_bound
        else:
            pv = _p_value(total, pos, cfg)
            tests.append((threshold, pv))
            if pv > cutoff:
                if cfg.correction == 'fixed_sequence':
                    break
                continue
            certified.append(threshold)
            risk = (total / pos) * cfg.loss_bound
        selected, answered = threshold, pos
    if selected is None and cfg.mode == 'crc':
        risk = upper = 0.
    return ConformalRiskThreshold(
        selected, cfg.mode, cfg.alpha, n, answered, risk, upper,
        tuple(certified), tuple(tests), canonical_sha256([asdict(cfg), rows]),
    )


@dataclass(frozen=True)
class ConformalAbstentionGate:
    config: ConformalCalibrationConfig
    calibration: ConformalRiskThreshold

    @classmethod
    def calibrate(
        cls, pairs: Iterable[tuple[float, float]],
        config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
    ) -> ConformalAbstentionGate:
        return cls(config, calibrate_conformal_risk_threshold(pairs, config))

    @property
    def calibration_sha256(self) -> str:
        return self.calibration.calibration_sha256

    def decide(self, score: float) -> SelectiveDecision:
        s = _finite(score)
        t = self.calibration.threshold
        action = 'ANSWER' if t is not None and s >= t else 'ABSTAIN'
        return SelectiveDecision(action, s, t, self.config.alpha, self.config.mode)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return {**data, 'sha256': canonical_sha256(data)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConformalAbstentionGate:
        body = dict(data)
        digest = body.pop('sha256', None)
        if digest != canonical_sha256(body):
            raise ValueError('gate fingerprint mismatch')
        cfg = ConformalCalibrationConfig(**body['config'])
        raw = dict(body['calibration'])
        raw['certified'] = tuple(raw['certified'])
        raw['p_values'] = tuple(tuple(pair) for pair in raw['p_values'])
        cal = ConformalRiskThreshold(**raw)
        if (cal.mode != cfg.mode or cal.risk_bound != cfg.alpha or cal.n < 1
                or not 0 <= cal.answered <= cal.n or len(cal.calibration_sha256) != 64):
            raise ValueError('inconsistent calibration')
        if cal.threshold is not None:
            _finite(cal.threshold)
            if cfg.mode == 'ltt' and cal.threshold not in cal.certified:
                raise ValueError('uncertified threshold')
        return cls(cfg, cal)


_GRID = (0., .25, .5, .75)
_BASE = ((.12, .12, .16, .60), (.65, .20, .06, .004))
_COVARIATE = ((.40, .25, .20, .15), _BASE[1])
_SHIFT = (_COVARIATE[0], (.80, .40, .25, .16))
Population = tuple[tuple[float, ...], tuple[float, ...]]


def _draw(rng: random.Random, n: int, pop: Population) -> list[tuple[float, float]]:
    bins = rng.choices(range(4), weights=pop[0], k=n)
    return [(_GRID[i], float(rng.random() < pop[1][i])) for i in bins]


def _truth(t: float | None, pop: Population) -> tuple[float, float, float | None]:
    start = len(_GRID) if t is None else _GRID.index(t)
    mass = sum(pop[0][start:])
    risk = sum(w * p for w, p in zip(pop[0][start:], pop[1][start:]))
    return mass, risk, risk / mass if mass else None


def _average(rows: list[ConformalRiskThreshold], pop: Population) -> dict[str, Any]:
    truth = [_truth(row.threshold, pop) for row in rows]
    n = len(rows)
    conditional = [v for _, _, v in truth if v is not None]
    out = {
        'coverage': math.fsum(c for c, _, _ in truth) / n,
        'marginal_risk': math.fsum(r for _, r, _ in truth) / n,
        'mean_conditional_risk_if_active': (
            math.fsum(conditional) / len(conditional) if conditional else None
        ),
        'abstain_all_fraction': (n - len(conditional)) / n,
    }
    if rows[0].mode == 'ltt':
        errors = sum(any((_truth(t, pop)[2] or 0.) > row.risk_bound
                         for t in row.certified) for row in rows)
        out['any_unsafe_certification_rate'] = errors / n
    return out


def benchmark_conformal_abstention(
    *, trials: int = 1000, sizes: tuple[int, ...] = (50, 100, 250),
    alpha: float = .05, delta: float = .05, seed: int = 42,
    correction: str = 'fixed_sequence',
) -> dict[str, Any]:
    """Evaluate exact population risks for random fits on a known four-bin law.

    Shifted risk uses frozen gates. Monitor independent labeled traffic including
    abstentions. After the alarm fit on fresh shifted labels, never on alarm data.
    """
    if type(trials) is not int or trials < 1 or not sizes or any(
        type(n) is not int or n < 1 for n in sizes
    ):
        raise ValueError('positive trial count and calibration sizes required')
    base_error = _truth(0., _BASE)[1]
    monitor = DriftMonitor(DriftMonitorConfig(1 - base_error))
    alarm = None
    for i, (_, loss) in enumerate(_draw(random.Random(seed + 1), 1000, _SHIFT), 1):
        if monitor.observe(str(i), 1 - loss).alarm:
            alarm = i
            break
    result: dict[str, Any] = {
        'trials': trials, 'alpha': alpha, 'delta': delta, 'seed': seed, 'correction': correction,
        'scores': _GRID, 'laws_mass_then_error': {
            'exchangeable': _BASE, 'covariate': _COVARIATE, 'combined': _SHIFT,
        },
        'monitor': {'method': 'E-SR', 'arl_floor': 100, 'baseline_accuracy': 1 - base_error,
                    'first_alarm_after_shift': alarm, 'labeled_stream_seed': seed + 1},
        'sizes': {},
    }
    for n in sizes:
        rng = random.Random(seed + n)
        configs = [ConformalCalibrationConfig(alpha, mode, delta, thresholds=_GRID,
                                               correction=correction) for mode in ('crc', 'ltt')]
        rows: dict[str, list[ConformalRiskThreshold]] = {'crc': [], 'ltt': []}
        fresh: dict[str, list[ConformalRiskThreshold]] = {'crc': [], 'ltt': []}
        for _ in range(trials):
            train = _draw(rng, n, _BASE)
            new = _draw(rng, n, _SHIFT) if alarm else []
            for cfg in configs:
                rows[cfg.mode].append(calibrate_conformal_risk_threshold(train, cfg))
                if alarm:
                    fresh[cfg.mode].append(calibrate_conformal_risk_threshold(new, cfg))
        result['sizes'][str(n)] = {
            mode: {
                'exchangeable': _average(fits, _BASE),
                'covariate': _average(fits, _COVARIATE),
                'combined': _average(fits, _SHIFT),
                'recalibrated': _average(fresh[mode], _SHIFT) if alarm else None,
            } for mode, fits in rows.items()
        }
        ltt = result['sizes'][str(n)]['ltt']['exchangeable']
        ltt['empirical_fwer'] = ltt['any_unsafe_certification_rate']
    return result
