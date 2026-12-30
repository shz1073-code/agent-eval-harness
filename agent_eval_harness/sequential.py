"""Anytime-valid sequential release gate via Waudby-Smith & Ramdas betting e-processes.

Zero external dependencies (Python stdlib only). Guarantees finite-sample anytime-valid
Type-I error <= alpha under continuous peeking via Ville's inequality on a mixture of
log-wealth betting martingales for paired bounded outcomes D_t = Y_t^cand - Y_t^base in [-1, 1].
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable

DEFAULT_BET_FRACTIONS: tuple[float, ...] = (
    0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.14, 0.20,
    0.28, 0.38, 0.50, 0.65, 0.80, 0.92,
)


class GateFingerprintError(ValueError):
    """Raised when reopening a persisted gate with mismatched candidate/baseline/judge/suite."""


class DuplicateEventConflictError(ValueError):
    """Raised when an existing event_id is replayed with a conflicting paired outcome."""


class PopulationExhaustedError(ValueError):
    """Raised when without-replacement observations exceed declared finite population_size."""


def _logsumexp(values: list[float]) -> float:
    if not values:
        return float('-inf')
    peak = max(values)
    if math.isinf(peak):
        return peak
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def _canonical_sha256(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def _validate_unit_diff(diff: float) -> float:
    val = float(diff)
    if not math.isfinite(val) or val < -1.0 - 1e-12 or val > 1.0 + 1e-12:
        raise ValueError(f'paired_diff_out_of_bounds:{val}')
    return max(-1.0, min(1.0, val))


@dataclass(frozen=True)
class ClusterObservation:
    """Cluster-averaged paired observation ensuring independent unit-level martingale updates."""

    cluster_id: str
    event_id: str
    diff: float
    candidate_mean: float | None
    baseline_mean: float | None
    n_items: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_cluster_means(
    rows: Iterable[dict[str, Any]],
    *,
    cluster_key: str,
    candidate_key: str = 'candidate',
    baseline_key: str = 'baseline',
    diff_key: str | None = None,
    event_prefix: str = 'cluster',
) -> list[ClusterObservation]:
    """Average repeated dependent items (clips/turns) to independent cluster-level units in [-1,1].

    Prevents pseudo-replication bias when multiple observations share a rig, user, or session.
    """
    grouped: dict[str, list[tuple[float, float | None, float | None]]] = {}
    for row in rows:
        if cluster_key not in row or row[cluster_key] is None:
            raise ValueError(f'missing_cluster_key:{cluster_key}')
        cid = str(row[cluster_key])
        if diff_key is not None:
            diff = _validate_unit_diff(float(row[diff_key]))
            cand: float | None = None
            base: float | None = None
        else:
            cand = float(row[candidate_key])
            base = float(row[baseline_key])
            if not (math.isfinite(cand) and math.isfinite(base)):
                raise ValueError('non_finite_cluster_score')
            if not (0.0 <= cand <= 1.0 and 0.0 <= base <= 1.0):
                raise ValueError('candidate_and_baseline_scores_must_lie_in_0_1')
            diff = _validate_unit_diff(cand - base)
        grouped.setdefault(cid, []).append((diff, cand, base))

    out: list[ClusterObservation] = []
    for cid in sorted(grouped):
        items = grouped[cid]
        n = len(items)
        mean_diff = _validate_unit_diff(sum(x[0] for x in items) / n)
        c_mean = None if items[0][1] is None else sum(float(x[1]) for x in items) / n
        b_mean = None if items[0][2] is None else sum(float(x[2]) for x in items) / n
        out.append(ClusterObservation(
            cluster_id=cid,
            event_id=f'{event_prefix}:{cid}',
            diff=mean_diff,
            candidate_mean=c_mean,
            baseline_mean=b_mean,
            n_items=n,
        ))
    return out


@dataclass(frozen=True)
class SequentialGateConfig:
    """Immutable specification of a sequential betting-martingale release gate.

    Tests H0_pass: E[D_t | F_{t-1}] <= -delta (crossing E_pass >= 1/alpha yields PASS)
    against H0_harm: E[D_t | F_{t-1}] >= -harm_delta (crossing E_harm >= 1/beta yields BLOCK).
    """

    gate_id: str
    candidate_id: str
    baseline_id: str
    judge_id: str
    suite_sha256: str
    alpha: float = 0.05
    beta: float = 0.05
    delta: float = 0.0
    harm_delta: float | None = None
    max_observations: int | None = None
    population_size: int | None = None
    bet_fractions: tuple[float, ...] = DEFAULT_BET_FRACTIONS
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.gate_id or not self.candidate_id or not self.baseline_id:
            raise ValueError('missing_gate_identity_fields')
        if not self.judge_id or not self.suite_sha256:
            raise ValueError('missing_judge_or_suite_sha256')
        if not (math.isfinite(self.alpha) and 0.0 < self.alpha < 1.0):
            raise ValueError('alpha_must_lie_in_open_0_1')
        if not (math.isfinite(self.beta) and 0.0 < self.beta < 1.0):
            raise ValueError('beta_must_lie_in_open_0_1')
        if not (math.isfinite(self.delta) and -1.0 < self.delta < 1.0):
            raise ValueError('delta_must_lie_in_open_minus1_1')
        hd = self.effective_harm_delta
        if not (math.isfinite(hd) and -1.0 < hd < 1.0):
            raise ValueError('harm_delta_must_lie_in_open_minus1_1')
        if self.max_observations is not None and self.max_observations < 1:
            raise ValueError('max_observations_must_be_positive')
        if self.population_size is not None and self.population_size < 1:
            raise ValueError('population_size_must_be_positive')
        if not self.bet_fractions:
            raise ValueError('empty_bet_fractions')
        for u in self.bet_fractions:
            if not (math.isfinite(u) and 0.0 < u < 1.0):
                raise ValueError(f'invalid_bet_fraction:{u}')
        if self.weights is not None:
            if len(self.weights) != len(self.bet_fractions):
                raise ValueError('weights_length_mismatch')
            if any(not math.isfinite(w) or w <= 0.0 for w in self.weights):
                raise ValueError('weights_must_be_positive_finite')
            if not math.isclose(sum(self.weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError('weights_must_sum_to_one')

    @property
    def effective_harm_delta(self) -> float:
        return self.delta if self.harm_delta is None else self.harm_delta

    @property
    def effective_weights(self) -> tuple[float, ...]:
        if self.weights is not None:
            return self.weights
        m = len(self.bet_fractions)
        return tuple(1.0 / m for _ in range(m))

    @property
    def pass_lambdas(self) -> tuple[float, ...]:
        scale = 1.0 / (1.0 - self.delta)
        return tuple(u * scale for u in self.bet_fractions)

    @property
    def harm_lambdas(self) -> tuple[float, ...]:
        scale = 1.0 / (1.0 + self.effective_harm_delta)
        return tuple(u * scale for u in self.bet_fractions)

    def fingerprint(self) -> str:
        payload = {
            'gate_id': self.gate_id,
            'candidate_id': self.candidate_id,
            'baseline_id': self.baseline_id,
            'judge_id': self.judge_id,
            'suite_sha256': self.suite_sha256,
            'alpha': self.alpha,
            'beta': self.beta,
            'delta': self.delta,
            'harm_delta': self.effective_harm_delta,
            'max_observations': self.max_observations,
            'population_size': self.population_size,
            'bet_fractions': list(self.bet_fractions),
            'weights': list(self.effective_weights),
        }
        return _canonical_sha256(payload)


@dataclass(frozen=True)
class SequentialGateDecision:
    """Snapshot of the sequential gate state after an observation or status check."""

    gate_id: str
    status: str  # 'CONTINUE' | 'PASS' | 'BLOCK'
    stop_reason: str
    n_observations: int
    mean_diff: float
    log_e_pass: float
    e_pass: float
    pass_threshold: float
    anytime_p_pass: float
    log_e_harm: float
    e_harm: float
    harm_threshold: float
    anytime_p_harm: float
    fingerprint_sha256: str
    sampling_mode: str
    sampling_note: str
    deduplicated: bool = False
    accepted: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _martingale_step(
    diff: float,
    log_wealth_pass: list[float],
    log_wealth_harm: list[float],
    pass_falsified: bool,
    harm_falsified: bool,
    *,
    n_prev: int,
    sum_prev: float,
    config: SequentialGateConfig,
) -> tuple[list[float], list[float], bool, bool]:
    """Advance pass and harm log-wealth vectors by one bounded paired outcome in [-1, 1]."""
    u_grid = config.bet_fractions
    pop_n = config.population_size
    harm_delta = config.effective_harm_delta

    new_pass = list(log_wealth_pass)
    new_harm = list(log_wealth_harm)
    p_falsified = pass_falsified
    h_falsified = harm_falsified

    if pop_n is None:
        x_pass = diff + config.delta
        scale_p = 1.0 / (1.0 - config.delta)
        for idx, u in enumerate(u_grid):
            lam = u * scale_p
            new_pass[idx] += math.log1p(lam * x_pass)

        x_harm = -diff - harm_delta
        scale_h = 1.0 / (1.0 + harm_delta)
        for idx, u in enumerate(u_grid):
            lam = u * scale_h
            new_harm[idx] += math.log1p(lam * x_harm)
        return new_pass, new_harm, p_falsified, h_falsified

    # Finite-population without-replacement (WoR) predictable conditional-mean martingale
    remaining = pop_n - n_prev
    if remaining <= 0:
        raise PopulationExhaustedError(f'wor_population_exhausted:{pop_n}')

    # Pass hypothesis H0+: population mean <= -delta => E[D_t | F_{t-1}] <= m_pass
    m_pass = (-pop_n * config.delta - sum_prev) / float(remaining)
    if m_pass < -1.0 - 1e-12:
        p_falsified = True
    elif m_pass <= -1.0 + 1e-12:
        if diff > -1.0 + 1e-12:
            p_falsified = True
    elif m_pass < 1.0 - 1e-12:
        scale_p = 1.0 / (1.0 + m_pass)
        shift_p = diff - m_pass
        for idx, u in enumerate(u_grid):
            lam = u * scale_p
            new_pass[idx] += math.log1p(lam * shift_p)

    # Harm hypothesis H0-: population mean >= -harm_delta => E[D_t | F_{t-1}] >= m_harm
    m_harm = (-pop_n * harm_delta - sum_prev) / float(remaining)
    if m_harm > 1.0 + 1e-12:
        h_falsified = True
    elif m_harm >= 1.0 - 1e-12:
        if diff < 1.0 - 1e-12:
            h_falsified = True
    elif m_harm > -1.0 + 1e-12:
        scale_h = 1.0 / (1.0 - m_harm)
        shift_h = m_harm - diff
        for idx, u in enumerate(u_grid):
            lam = u * scale_h
            new_harm[idx] += math.log1p(lam * shift_h)

    return new_pass, new_harm, p_falsified, h_falsified


class SequentialReleaseGate:
    """SQLite-WAL persistent anytime-valid sequential release gate.

    Supports file-backed SQLite WAL persistence (pass `db_path=Path(...)`) or zero-disk
    in-memory operation (`db_path=None`) using the identical betting-martingale engine.
    """

    def __init__(self, config: SequentialGateConfig, db_path: Path | None = None) -> None:
        self.config = config
        self.db_path = Path(db_path) if db_path is not None else None
        self._fingerprint = config.fingerprint()
        self._log_weights = [math.log(w) for w in config.effective_weights]
        self._log_pass_thresh = -math.log(config.alpha)
        self._log_harm_thresh = -math.log(config.beta)

        m = len(config.bet_fractions)
        self._status = 'CONTINUE'
        self._stop_reason = 'collecting_evidence'
        self._n_obs = 0
        self._sum_diffs = 0.0
        self._log_wealth_pass = [0.0] * m
        self._log_wealth_harm = [0.0] * m
        self._pass_falsified = False
        self._harm_falsified = False
        self._seen_events: dict[str, float] = {}

        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_or_load_sqlite()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA busy_timeout=30000')
        conn.execute('PRAGMA foreign_keys=ON')
        return conn

    @staticmethod
    def _safe_rollback(conn: sqlite3.Connection) -> None:
        if conn.in_transaction:
            conn.execute('ROLLBACK')

    def _sync_from_row(self, row: sqlite3.Row) -> None:
        if str(row['fingerprint_sha256']) != self._fingerprint:
            raise GateFingerprintError(
                f'fingerprint_mismatch_for_gate:{self.config.gate_id}'
            )
        self._status = str(row['status'])
        self._stop_reason = str(row['stop_reason'])
        self._n_obs = int(row['n_observations'])
        self._sum_diffs = float(row['sum_diffs'])
        self._log_wealth_pass = [float(x) for x in json.loads(row['log_wealth_pass_json'])]
        self._log_wealth_harm = [float(x) for x in json.loads(row['log_wealth_harm_json'])]
        self._pass_falsified = bool(row['pass_falsified'])
        self._harm_falsified = bool(row['harm_falsified'])

    def _init_or_load_sqlite(self) -> None:
        now = time.time()
        with contextlib.closing(self._connect()) as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=NORMAL')
            db.execute('BEGIN IMMEDIATE')
            try:
                db.execute('''
                    CREATE TABLE IF NOT EXISTS sequential_gates (
                        gate_id TEXT PRIMARY KEY,
                        fingerprint_sha256 TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        stop_reason TEXT NOT NULL,
                        n_observations INTEGER NOT NULL,
                        sum_diffs REAL NOT NULL,
                        log_wealth_pass_json TEXT NOT NULL,
                        log_wealth_harm_json TEXT NOT NULL,
                        pass_falsified INTEGER NOT NULL,
                        harm_falsified INTEGER NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                ''')
                db.execute('''
                    CREATE TABLE IF NOT EXISTS sequential_observations (
                        gate_id TEXT NOT NULL,
                        event_id TEXT NOT NULL,
                        seq_no INTEGER NOT NULL,
                        diff REAL NOT NULL,
                        candidate_score REAL,
                        baseline_score REAL,
                        cluster_id TEXT,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (gate_id, event_id),
                        FOREIGN KEY (gate_id) REFERENCES sequential_gates (gate_id)
                    )
                ''')
                row = db.execute(
                    'SELECT * FROM sequential_gates WHERE gate_id = ?',
                    (self.config.gate_id,),
                ).fetchone()
                if row is None:
                    cfg_dict = asdict(self.config)
                    cfg_dict['harm_delta'] = self.config.effective_harm_delta
                    cfg_dict['weights'] = list(self.config.effective_weights)
                    cfg_dict['bet_fractions'] = list(self.config.bet_fractions)
                    db.execute(
                        '''INSERT INTO sequential_gates
                           (gate_id, fingerprint_sha256, config_json, status, stop_reason,
                            n_observations, sum_diffs, log_wealth_pass_json, log_wealth_harm_json,
                            pass_falsified, harm_falsified, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                        (
                            self.config.gate_id,
                            self._fingerprint,
                            json.dumps(cfg_dict, sort_keys=True),
                            self._status,
                            self._stop_reason,
                            self._n_obs,
                            self._sum_diffs,
                            json.dumps(self._log_wealth_pass),
                            json.dumps(self._log_wealth_harm),
                            int(self._pass_falsified),
                            int(self._harm_falsified),
                            now,
                            now,
                        ),
                    )
                else:
                    self._sync_from_row(row)
                    obs_rows = db.execute(
                        'SELECT event_id, diff FROM sequential_observations WHERE gate_id = ?',
                        (self.config.gate_id,),
                    ).fetchall()
                    self._seen_events = {str(r['event_id']): float(r['diff']) for r in obs_rows}
                db.execute('COMMIT')
            except Exception:
                self._safe_rollback(db)
                raise

    def _compute_log_e(self) -> tuple[float, float]:
        log_ep = float('inf') if self._pass_falsified else _logsumexp(
            [lw + v for lw, v in zip(self._log_weights, self._log_wealth_pass)]
        )
        log_eh = float('inf') if self._harm_falsified else _logsumexp(
            [lw + v for lw, v in zip(self._log_weights, self._log_wealth_harm)]
        )
        return log_ep, log_eh

    @staticmethod
    def _safe_exp(log_val: float) -> float:
        if math.isinf(log_val) and log_val > 0.0:
            return float('inf')
        if log_val > 700.0:
            return float('inf')
        if log_val < -700.0:
            return 0.0
        return math.exp(log_val)

    def decision(self, *, deduplicated: bool = False, accepted: bool = True) -> (
        SequentialGateDecision
    ):
        log_ep, log_eh = self._compute_log_e()
        e_pass = self._safe_exp(log_ep)
        e_harm = self._safe_exp(log_eh)
        p_pass = 0.0 if math.isinf(e_pass) else min(1.0, 1.0 / max(e_pass, 1e-300))
        p_harm = 0.0 if math.isinf(e_harm) else min(1.0, 1.0 / max(e_harm, 1e-300))
        if self.config.population_size is not None:
            mode = 'finite_population_wor'
            note = (
                f'Without-replacement conditional-mean martingale over N='
                f'{self.config.population_size}; ensure unique cluster/sample draws.'
            )
        else:
            mode = 'iid_martingale_difference'
            note = (
                'Assumes bounded paired units D_t in [-1, 1] with E[D_t|F_{t-1}] under H0; '
                'use aggregate_cluster_means for repeated dependent clips/users.'
            )
        mean_diff = (self._sum_diffs / self._n_obs) if self._n_obs > 0 else 0.0
        return SequentialGateDecision(
            gate_id=self.config.gate_id,
            status=self._status,
            stop_reason=self._stop_reason,
            n_observations=self._n_obs,
            mean_diff=mean_diff,
            log_e_pass=log_ep,
            e_pass=e_pass,
            pass_threshold=1.0 / self.config.alpha,
            anytime_p_pass=p_pass,
            log_e_harm=log_eh,
            e_harm=e_harm,
            harm_threshold=1.0 / self.config.beta,
            anytime_p_harm=p_harm,
            fingerprint_sha256=self._fingerprint,
            sampling_mode=mode,
            sampling_note=note,
            deduplicated=deduplicated,
            accepted=accepted,
        )

    def _evaluate_verdict(self, log_ep: float, log_eh: float) -> tuple[str, str]:
        if log_eh >= self._log_harm_thresh - 1e-12:
            return 'BLOCK', 'harm_e_process_crossed_threshold'
        if log_ep >= self._log_pass_thresh - 1e-12:
            return 'PASS', 'pass_e_process_crossed_threshold'
        if (
            self.config.max_observations is not None
            and self._n_obs >= self.config.max_observations
        ):
            return 'BLOCK', 'max_observations_futility_budget_reached'
        if (
            self.config.population_size is not None
            and self._n_obs >= self.config.population_size
        ):
            return 'BLOCK', 'finite_population_exhausted_without_pass'
        return 'CONTINUE', 'collecting_evidence'

    def observe(
        self,
        event_id: str,
        *,
        diff: float | None = None,
        candidate_score: float | None = None,
        baseline_score: float | None = None,
        cluster_id: str | None = None,
    ) -> SequentialGateDecision:
        """Ingest one paired outcome D_t in [-1, 1] with idempotent event_id deduplication."""
        if not event_id:
            raise ValueError('empty_event_id')
        if diff is None:
            if candidate_score is None or baseline_score is None:
                raise ValueError('provide_diff_or_both_candidate_and_baseline_scores')
            c_val = float(candidate_score)
            b_val = float(baseline_score)
            if not (math.isfinite(c_val) and math.isfinite(b_val)):
                raise ValueError('non_finite_observation_score')
            if not (0.0 <= c_val <= 1.0 and 0.0 <= b_val <= 1.0):
                raise ValueError('candidate_and_baseline_scores_must_lie_in_0_1')
            d_val = _validate_unit_diff(c_val - b_val)
        else:
            d_val = _validate_unit_diff(diff)
            c_val = None if candidate_score is None else float(candidate_score)
            b_val = None if baseline_score is None else float(baseline_score)
            if (c_val is not None and not math.isfinite(c_val)) or (
                b_val is not None and not math.isfinite(b_val)
            ):
                raise ValueError('non_finite_observation_score')

        if self.db_path is not None:
            now = time.time()
            with contextlib.closing(self._connect()) as db:
                db.execute('BEGIN IMMEDIATE')
                try:
                    row = db.execute(
                        'SELECT * FROM sequential_gates WHERE gate_id = ?',
                        (self.config.gate_id,),
                    ).fetchone()
                    if row is None:
                        raise RuntimeError(f'missing_sequential_gate:{self.config.gate_id}')
                    self._sync_from_row(row)
                    dup = db.execute(
                        'SELECT diff FROM sequential_observations '
                        'WHERE gate_id = ? AND event_id = ?',
                        (self.config.gate_id, event_id),
                    ).fetchone()
                    if dup is not None:
                        prev_d = float(dup['diff'])
                        db.execute('COMMIT')
                        self._seen_events[event_id] = prev_d
                        if abs(prev_d - d_val) > 1e-12:
                            raise DuplicateEventConflictError(
                                f'event_id_conflict:{event_id}:{prev_d}!={d_val}'
                            )
                        return self.decision(deduplicated=True, accepted=False)
                    if self._status != 'CONTINUE':
                        db.execute('COMMIT')
                        return self.decision(deduplicated=False, accepted=False)

                    new_pass, new_harm, p_fals, h_fals = _martingale_step(
                        d_val,
                        self._log_wealth_pass,
                        self._log_wealth_harm,
                        self._pass_falsified,
                        self._harm_falsified,
                        n_prev=self._n_obs,
                        sum_prev=self._sum_diffs,
                        config=self.config,
                    )
                    new_n = self._n_obs + 1
                    new_sum = self._sum_diffs + d_val
                    old_state = (
                        self._n_obs, self._sum_diffs, self._log_wealth_pass,
                        self._log_wealth_harm, self._pass_falsified, self._harm_falsified,
                    )
                    self._n_obs = new_n
                    self._sum_diffs = new_sum
                    self._log_wealth_pass = new_pass
                    self._log_wealth_harm = new_harm
                    self._pass_falsified = p_fals
                    self._harm_falsified = h_fals
                    log_ep, log_eh = self._compute_log_e()
                    new_status, new_reason = self._evaluate_verdict(log_ep, log_eh)
                    try:
                        db.execute(
                            '''INSERT INTO sequential_observations
                               (gate_id, event_id, seq_no, diff, candidate_score,
                                baseline_score, cluster_id, created_at)
                               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                            (
                                self.config.gate_id, event_id, new_n, d_val,
                                c_val, b_val, cluster_id, now,
                            ),
                        )
                        db.execute(
                            '''UPDATE sequential_gates
                               SET status = ?, stop_reason = ?, n_observations = ?,
                                   sum_diffs = ?, log_wealth_pass_json = ?,
                                   log_wealth_harm_json = ?, pass_falsified = ?,
                                   harm_falsified = ?, updated_at = ?
                               WHERE gate_id = ?''',
                            (
                                new_status, new_reason, new_n, new_sum,
                                json.dumps(new_pass), json.dumps(new_harm),
                                int(p_fals), int(h_fals), now, self.config.gate_id,
                            ),
                        )
                        db.execute('COMMIT')
                    except Exception:
                        (
                            self._n_obs, self._sum_diffs, self._log_wealth_pass,
                            self._log_wealth_harm, self._pass_falsified, self._harm_falsified,
                        ) = old_state
                        raise
                    self._status = new_status
                    self._stop_reason = new_reason
                    self._seen_events[event_id] = d_val
                    return self.decision(deduplicated=False, accepted=True)
                except Exception:
                    self._safe_rollback(db)
                    raise

        # In-memory mode: idempotent event_id deduplication (and conflict detection)
        if event_id in self._seen_events:
            prev_d = self._seen_events[event_id]
            if abs(prev_d - d_val) > 1e-12:
                raise DuplicateEventConflictError(
                    f'event_id_conflict:{event_id}:{prev_d}!={d_val}'
                )
            return self.decision(deduplicated=True, accepted=False)

        # Preserve frozen terminal verdict once stopped
        if self._status != 'CONTINUE':
            return self.decision(deduplicated=False, accepted=False)

        new_pass, new_harm, p_fals, h_fals = _martingale_step(
            d_val,
            self._log_wealth_pass,
            self._log_wealth_harm,
            self._pass_falsified,
            self._harm_falsified,
            n_prev=self._n_obs,
            sum_prev=self._sum_diffs,
            config=self.config,
        )
        self._n_obs += 1
        self._sum_diffs += d_val
        self._log_wealth_pass = new_pass
        self._log_wealth_harm = new_harm
        self._pass_falsified = p_fals
        self._harm_falsified = h_fals
        log_ep, log_eh = self._compute_log_e()
        self._status, self._stop_reason = self._evaluate_verdict(log_ep, log_eh)
        self._seen_events[event_id] = d_val
        return self.decision(deduplicated=False, accepted=True)

    def observe_batch(
        self,
        observations: Iterable[ClusterObservation | dict[str, Any]],
    ) -> SequentialGateDecision:
        """Process observations sequentially, stopping as soon as PASS or BLOCK triggers."""
        last = self.decision(deduplicated=False, accepted=False)
        for item in observations:
            if isinstance(item, ClusterObservation):
                last = self.observe(
                    item.event_id,
                    diff=item.diff,
                    candidate_score=item.candidate_mean,
                    baseline_score=item.baseline_mean,
                    cluster_id=item.cluster_id,
                )
            else:
                last = self.observe(
                    str(item['event_id']),
                    diff=item.get('diff'),
                    candidate_score=item.get('candidate_score'),
                    baseline_score=item.get('baseline_score'),
                    cluster_id=item.get('cluster_id'),
                )
            if last.status != 'CONTINUE':
                break
        return last
