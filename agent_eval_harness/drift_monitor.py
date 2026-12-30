"""Bounded-score e-detectors following Shin, Ramdas & Rinaldo (2023).

Under E[X_t | past] >= baseline_mean - delta_tol, each fixed bet has conditional
mean at most one. Consequently SR minus elapsed steps is a supermartingale.
CUSUM is bounded by SR pathwise, including after mixing with fixed weights.
Stopping at threshold h gives h P(T <= n) <= E[min(T,n)] by bounded stopping.
Let n increase to obtain ARL >= h (trivial if T can be infinite). This controls
mean waiting time, not the probability of ever raising an alarm.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import random
import sqlite3
import statistics
import time
from typing import Any, Iterator

from agent_eval_harness.replay import canonical_sha256
from agent_eval_harness.sequential import (
    DuplicateEventConflictError, GateFingerprintError, _logsumexp,
)


def _number(x: float) -> float:
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError('expected finite number')
    return float(x)


@dataclass(frozen=True)
class DriftMonitorConfig:
    """Fractions multiply the maximum safe bet 1 / (1 - baseline_mean + delta_tol)."""

    baseline_mean: float
    delta_tol: float = 0.0
    alpha_arl: float = 0.01
    method: str = 'sr'
    bet_fractions: tuple[float, ...] = (0.05, 0.15, 0.3, 0.5)
    weights: tuple[float, ...] = ()
    monitor_id: str = 'default'

    def __post_init__(self) -> None:
        for field in ('baseline_mean', 'alpha_arl', 'delta_tol'):
            object.__setattr__(self, field, _number(getattr(self, field)))
        if not 0 <= self.delta_tol < self.baseline_mean <= 1 or self.floor >= 1:
            raise ValueError('require 0 <= tolerance < baseline <= 1 and floor < 1')
        if not 0 < self.alpha_arl < 1 or not math.isfinite(1 / self.alpha_arl):
            raise ValueError('invalid alpha_arl')
        if self.method not in ('sr', 'cusum'):
            raise ValueError('method must be sr or cusum')
        if not isinstance(self.monitor_id, str) or not self.monitor_id.strip():
            raise ValueError('empty monitor_id')
        bets = tuple(map(_number, self.bet_fractions))
        weights = tuple(map(_number, self.weights)) or (1.0,) * len(bets)
        if not bets or any(not 0 < f < 1 for f in bets):
            raise ValueError('bet fractions must lie strictly between zero and one')
        total = sum(weights)
        if (len(weights) != len(bets) or not math.isfinite(total)
                or any(w <= 0 or w / total == 0 for w in weights)):
            raise ValueError('invalid mixture weights')
        object.__setattr__(self, 'bet_fractions', bets)
        object.__setattr__(self, 'weights', weights)

    @property
    def floor(self) -> float:
        return self.baseline_mean - self.delta_tol

    @property
    def threshold(self) -> float:
        return 1 / self.alpha_arl

    @property
    def lambdas(self) -> tuple[float, ...]:
        return tuple(f / (1 - self.floor) for f in self.bet_fractions)

    def fingerprint(self) -> str:
        return canonical_sha256(asdict(self))


@dataclass(frozen=True)
class DriftDecision:
    epoch: int
    n: int
    log_statistic: float | None
    threshold: float
    alarm: bool
    deduplicated: bool = False

    @property
    def statistic(self) -> float:
        return 0.0 if self.log_statistic is None else math.exp(self.log_statistic)


class _Detector:
    """One log wealth per fixed bet. Empty logs denote the initial zero wealth."""

    def __init__(self, config: DriftMonitorConfig) -> None:
        self.config = config
        self.log_h = math.log(config.threshold)
        total = sum(config.weights)
        self.log_weights = tuple(math.log(w / total) for w in config.weights)
        self.log_zero = self.increments(0.0)
        self.log_one = self.increments(1.0)

    def increments(self, score: float) -> tuple[float, ...]:
        # Divide first so at score=1 the multiplier is exactly -1 even near the boundary.
        ratio = (self.config.floor - score) / (1 - self.config.floor)
        return tuple(math.log1p(f * ratio) for f in self.config.bet_fractions)

    def advance(self, logs: tuple[float, ...], score: float) -> tuple[float, ...]:
        inc = (self.log_one if score == 1 else self.log_zero if score == 0
               else self.increments(score))
        if not logs:
            return inc
        if self.config.method == 'cusum':
            return tuple(max(0., x) + e for x, e in zip(logs, inc))
        return tuple(max(0., x) + math.log1p(math.exp(-abs(x))) + e for x, e in zip(logs, inc))

    def mixture(self, logs: tuple[float, ...]) -> float:
        if all(x == logs[0] for x in logs):
            return logs[0]
        return _logsumexp([x + w for x, w in zip(logs, self.log_weights)])


@dataclass(frozen=True)
class _State:
    epoch: int = 1
    n: int = 0
    logs: tuple[float, ...] = ()

    def decision(self, detector: _Detector, duplicate: bool = False) -> DriftDecision:
        log_r = detector.mixture(self.logs) if self.logs else None
        alarm = log_r is not None and log_r >= detector.log_h
        return DriftDecision(self.epoch, self.n, log_r, detector.config.threshold, alarm, duplicate)


def _safe_rollback(db: sqlite3.Connection) -> None:
    if db.in_transaction:
        db.execute('ROLLBACK')


def _enable_wal(db: sqlite3.Connection) -> None:
    # Simultaneous first opens can race the journal mode switch before busy_timeout applies.
    deadline = time.monotonic() + 30
    delay = .002
    while True:
        try:
            mode = db.execute('PRAGMA journal_mode=WAL').fetchone()[0]
            if mode != 'wal':
                raise RuntimeError('WAL unavailable')
            return
        except sqlite3.OperationalError as exc:
            if 'locked' not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(.1, delay * 2)


class DriftMonitor:
    """An alarm latches until reset. Event IDs are unique for a monitor across epochs."""

    def __init__(self, config: DriftMonitorConfig, db_path: Path | None = None) -> None:
        self._detector = _Detector(config)
        self._state = _State()
        self._seen: dict[str, float] = {}
        self._history: list[DriftDecision] = []
        # A private SQLite memory database vanishes on each per-operation close.
        self.db_path = None if db_path is None or str(db_path) == ':memory:' else Path(db_path)
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self._transaction(initialize=True) as db:
                db.execute("""CREATE TABLE IF NOT EXISTS drift_epochs (
                    monitor TEXT, epoch INTEGER, config TEXT, fingerprint TEXT,
                    n INTEGER, logs TEXT, PRIMARY KEY (monitor, epoch))""")
                db.execute("""CREATE TABLE IF NOT EXISTS drift_events (
                    monitor TEXT, event_id TEXT, epoch INTEGER, score REAL,
                    PRIMARY KEY (monitor, event_id))""")
                if self._latest(db) is None:
                    self._insert(db, config, self._state)
                self._state = self._load(db, opening=True)

    @property
    def config(self) -> DriftMonitorConfig:
        return self._detector.config

    @contextlib.contextmanager
    def _transaction(self, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        assert self.db_path is not None
        with contextlib.closing(sqlite3.connect(
            self.db_path, timeout=30.0, isolation_level=None,
        )) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA busy_timeout=30000')
            if initialize:
                _enable_wal(db)
            db.execute('BEGIN IMMEDIATE')
            try:
                yield db
                db.execute('COMMIT')
            except BaseException:
                _safe_rollback(db)
                raise

    def _latest(self, db: sqlite3.Connection) -> sqlite3.Row | None:
        return db.execute(
            'SELECT * FROM drift_epochs WHERE monitor=? ORDER BY epoch DESC LIMIT 1',
            (self.config.monitor_id,),
        ).fetchone()

    @staticmethod
    def _insert(db: sqlite3.Connection, cfg: DriftMonitorConfig, state: _State) -> None:
        db.execute('INSERT INTO drift_epochs VALUES (?,?,?,?,0,?)', (
            cfg.monitor_id, state.epoch, json.dumps(asdict(cfg)), cfg.fingerprint(), '[]',
        ))

    @staticmethod
    def _decode(row: sqlite3.Row, cfg: DriftMonitorConfig) -> _State:
        if (row['fingerprint'] != cfg.fingerprint()
                or canonical_sha256(json.loads(row['config'])) != row['fingerprint']):
            raise GateFingerprintError('drift configuration mismatch')
        logs = tuple(map(_number, json.loads(row['logs'])))
        if row['n'] < 0 or len(logs) != (len(cfg.weights) if row['n'] else 0):
            raise ValueError('invalid persisted detector state')
        return _State(row['epoch'], row['n'], logs)

    def _load(self, db: sqlite3.Connection, opening: bool = False) -> _State:
        row = self._latest(db)
        if row is None or (not opening and row['epoch'] != self._state.epoch):
            raise GateFingerprintError('monitor epoch changed, reopen the monitor')
        return self._decode(row, self.config)

    def decision(self) -> DriftDecision:
        if self.db_path is not None:
            with self._transaction() as db:
                self._state = self._load(db)
        return self._state.decision(self._detector)

    def _next(self, state: _State, score: float) -> _State:
        if state.decision(self._detector).alarm:
            raise RuntimeError('alarm latched, reset before monitoring')
        logs = self._detector.advance(state.logs, score)
        # Unit increments give SR_t = t exactly. Avoid delaying an integer threshold
        # by one observation through accumulated log-addition roundoff.
        if (self.config.method == 'sr' and score == self.config.floor
                and all(x == math.log(state.n) for x in state.logs)):
            logs = (math.log(state.n + 1),) * len(logs)
        return _State(state.epoch, state.n + 1, logs)

    def observe(self, event_id: str, score: float) -> DriftDecision:
        score = _number(score)
        if not isinstance(event_id, str) or not event_id.strip() or not 0 <= score <= 1:
            raise ValueError('expected nonempty event_id and score in [0,1]')
        if self.db_path is None:
            if event_id in self._seen:
                if self._seen[event_id] != score:
                    raise DuplicateEventConflictError(event_id)
                return self._state.decision(self._detector, True)
            self._state = self._next(self._state, score)
            self._seen[event_id] = score
            return self.decision()

        key = self.config.monitor_id
        with self._transaction() as db:
            state = self._load(db)
            prior = db.execute('SELECT score FROM drift_events WHERE monitor=? AND event_id=?',
                               (key, event_id)).fetchone()
            if prior is not None:
                if prior['score'] != score:
                    raise DuplicateEventConflictError(event_id)
                return state.decision(self._detector, True)
            state = self._next(state, score)
            db.execute('INSERT INTO drift_events VALUES (?,?,?,?)',
                       (key, event_id, state.epoch, score))
            db.execute('UPDATE drift_epochs SET n=?, logs=? WHERE monitor=? AND epoch=?',
                       (state.n, json.dumps(state.logs, allow_nan=False), key, state.epoch))
        self._state = state
        return state.decision(self._detector)

    def reset_after_alarm(self, new_baseline_mean: float | None = None) -> DriftDecision:
        cfg = self.config if new_baseline_mean is None else replace(
            self.config, baseline_mean=new_baseline_mean,
        )
        fresh = _State(epoch=self._state.epoch + 1)
        if self.db_path is None:
            old = self.decision()
            if not old.alarm:
                raise RuntimeError('no active alarm')
            self._history.append(old)
        else:
            with self._transaction() as db:
                if not self._load(db).decision(self._detector).alarm:
                    raise RuntimeError('no active alarm')
                self._insert(db, cfg, fresh)
        self._state, self._detector = fresh, _Detector(cfg)
        return fresh.decision(self._detector)

    def archived_alarms(self) -> tuple[DriftDecision, ...]:
        if self.db_path is None:
            return tuple(self._history)
        with self._transaction() as db:
            self._load(db)
            rows = db.execute(
                'SELECT * FROM drift_epochs WHERE monitor=? AND epoch<? ORDER BY epoch',
                (self.config.monitor_id, self._state.epoch),
            )
            history = []
            for row in rows:
                cfg = DriftMonitorConfig(**json.loads(row['config']))
                history.append(self._decode(row, cfg).decision(_Detector(cfg)))
            return tuple(history)


def benchmark_arl_and_detection_delay(
    config: DriftMonitorConfig | None = None, *, trials: int = 500, horizon: int = 2000,
    pre_change: int = 25, ramp_steps: int = 100, seed: int = 42,
    drops: tuple[float, ...] = (.02, .05, .10, .15, .20),
) -> dict[str, Any]:
    """Seeded Bernoulli simulation. ADD counts the first affected observation as step one.

    The null uses the boundary mean. Alternatives start at the baseline and decline by
    the designated absolute drop. Discard pre-change alarms from the conditional ADD,
    count them separately, and include right-censored runs in restricted means.
    """
    cfg = config or DriftMonitorConfig(.8)
    if (any(type(v) is not int or v < 1 for v in (trials, horizon, ramp_steps))
            or type(pre_change) is not int or pre_change < 0 or type(seed) is not int):
        raise ValueError('invalid simulation parameters')
    if any(not 0 < _number(d) <= cfg.baseline_mean for d in drops):
        raise ValueError('invalid drift magnitude')
    detector = _Detector(cfg)
    rng = random.Random(seed)

    def step(logs: tuple[float, ...], mean: float) -> tuple[tuple[float, ...], bool]:
        nxt = detector.advance(logs, float(rng.random() < mean))
        crossed = max(nxt) >= detector.log_h and detector.mixture(nxt) >= detector.log_h
        return nxt, crossed

    def simulate(drop: float, ramp: int) -> dict[str, Any]:
        times = []
        early = censored = by_50 = 0
        for _ in range(trials):
            logs: tuple[float, ...] = ()
            alarm = False
            for _ in range(pre_change if drop else 0):
                logs, alarm = step(logs, cfg.baseline_mean)
                if alarm:
                    break
            if alarm:
                early += 1
                continue
            for t in range(1, horizon + 1):
                mean = cfg.baseline_mean - drop * min(1., t / ramp) if drop else cfg.floor
                logs, alarm = step(logs, mean)
                if alarm:
                    by_50 += int(t <= 50)
                    break
            else:
                censored += 1
            times.append(t)
        n = len(times)
        avg = statistics.fmean(times) if n else None
        return {
            'pre_change_alarms': early, 'at_risk': n, 'right_censored': censored,
            'restricted_mean': avg, 'mean': avg if not censored else None,
            'restricted_mean_se': statistics.stdev(times) / math.sqrt(n) if n > 1 else None,
            'alarm_by_50': by_50 / n if n and horizon >= 50 else None,
            'alarm_by_horizon': 1 - censored / n if n else None,
        }

    null = simulate(0., 1)
    return {
        'config': asdict(cfg), 'seed': seed, 'trials': trials, 'horizon': horizon,
        'pre_change': pre_change, 'ramp_steps': ramp_steps, 'arl0_bound': cfg.threshold,
        'arl0': null['mean'], 'null': null,
        'abrupt': {str(d): simulate(d, 1) for d in drops},
        'gradual': {str(d): simulate(d, ramp_steps) for d in drops},
        'interpretation': (
            'Conditional delay includes first affected score. Censored means are reported '
            'only as restricted means. Small shifts may resemble false alarms.'
        ),
    }
