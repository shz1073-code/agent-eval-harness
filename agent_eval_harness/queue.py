"""Zero-dependency SQLite WAL lease queue with fencing tokens and idempotent outbox."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import time
from typing import Any
import uuid


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    status: str  # queued | leased | completed | failed | lease_expired
    priority: int
    attempts: int
    max_attempts: int
    worker_id: str
    lease_token: str
    lease_expires_at: float | None
    payload: dict[str, Any]
    last_error: str
    created_at: float
    updated_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutboxEntry:
    job_id: str
    artifact_path: str
    artifact_sha256: str
    result: dict[str, Any]
    completed_at: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LeaseQueue:
    """Crash-safe SQLite WAL job queue using BEGIN IMMEDIATE leases and idempotent outbox."""

    def __init__(self, path: Path, busy_timeout_ms: int = 5000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.busy_timeout_ms = busy_timeout_ms
        with self._connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=NORMAL')
            db.execute('''
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    attempts INTEGER NOT NULL,
                    max_attempts INTEGER NOT NULL,
                    worker_id TEXT NOT NULL,
                    lease_token TEXT NOT NULL,
                    lease_expires_at REAL,
                    payload_json TEXT NOT NULL,
                    last_error TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            ''')
            db.execute('''
                CREATE TABLE IF NOT EXISTS job_outbox (
                    job_id TEXT PRIMARY KEY,
                    artifact_path TEXT NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    completed_at REAL NOT NULL
                )
            ''')
            db.execute(
                'CREATE INDEX IF NOT EXISTS idx_jobs_ready '
                'ON jobs (status, priority DESC, created_at ASC)'
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path,
            timeout=self.busy_timeout_ms / 1000.0,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f'PRAGMA busy_timeout={self.busy_timeout_ms}')
        return conn

    def _row_to_job(self, row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row['job_id']),
            status=str(row['status']),
            priority=int(row['priority']),
            attempts=int(row['attempts']),
            max_attempts=int(row['max_attempts']),
            worker_id=str(row['worker_id']),
            lease_token=str(row['lease_token']),
            lease_expires_at=(
                float(row['lease_expires_at']) if row['lease_expires_at'] is not None else None
            ),
            payload=json.loads(row['payload_json']),
            last_error=str(row['last_error']),
            created_at=float(row['created_at']),
            updated_at=float(row['updated_at']),
        )

    def _row_to_outbox(self, row: sqlite3.Row) -> OutboxEntry:
        return OutboxEntry(
            job_id=str(row['job_id']),
            artifact_path=str(row['artifact_path']),
            artifact_sha256=str(row['artifact_sha256']),
            result=json.loads(row['result_json']),
            completed_at=float(row['completed_at']),
        )

    def enqueue(
        self,
        job_id: str,
        payload: dict[str, Any],
        *,
        priority: int = 0,
        max_attempts: int = 3,
        exist_ok: bool = False,
        now: float | None = None,
    ) -> JobRecord:
        if not job_id or max_attempts < 1:
            raise ValueError('invalid_job_spec')
        ts = time.time() if now is None else float(now)
        conn = self._connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            existing = conn.execute(
                'SELECT * FROM jobs WHERE job_id = ?', (job_id,)
            ).fetchone()
            if existing is not None:
                conn.execute('COMMIT')
                if exist_ok:
                    return self._row_to_job(existing)
                raise ValueError(f'job_already_exists:{job_id}')
            conn.execute(
                '''INSERT INTO jobs
                   (job_id, status, priority, attempts, max_attempts, worker_id, lease_token,
                    lease_expires_at, payload_json, last_error, created_at, updated_at)
                   VALUES (?, 'queued', ?, 0, ?, '', '', NULL, ?, '', ?, ?)''',
                (job_id, int(priority), int(max_attempts), json.dumps(payload, sort_keys=True),
                 ts, ts),
            )
            row = conn.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)).fetchone()
            conn.execute('COMMIT')
            return self._row_to_job(row)
        except Exception:
            conn.execute('ROLLBACK')
            raise
        finally:
            conn.close()

    def claim(
        self,
        worker_id: str,
        lease_seconds: float = 30.0,
        *,
        now: float | None = None,
    ) -> JobRecord | None:
        """Atomically claim the highest-priority queued job with a unique fencing token."""
        if not worker_id or lease_seconds <= 0:
            raise ValueError('invalid_claim_params')
        ts = time.time() if now is None else float(now)
        token = uuid.uuid4().hex
        expires = ts + float(lease_seconds)
        conn = self._connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute(
                '''SELECT * FROM jobs
                   WHERE status = 'queued' AND attempts < max_attempts
                   ORDER BY priority DESC, created_at ASC, job_id ASC
                   LIMIT 1'''
            ).fetchone()
            if row is None:
                conn.execute('COMMIT')
                return None
            job_id = str(row['job_id'])
            conn.execute(
                '''UPDATE jobs
                   SET status = 'leased', attempts = attempts + 1, worker_id = ?,
                       lease_token = ?, lease_expires_at = ?, updated_at = ?
                   WHERE job_id = ?''',
                (worker_id, token, expires, ts, job_id),
            )
            updated = conn.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)).fetchone()
            conn.execute('COMMIT')
            return self._row_to_job(updated)
        except Exception:
            conn.execute('ROLLBACK')
            raise
        finally:
            conn.close()

    def heartbeat(
        self,
        job_id: str,
        lease_token: str,
        lease_seconds: float = 30.0,
        *,
        now: float | None = None,
    ) -> bool:
        """Extend an active lease only if the fencing token matches and has not expired."""
        ts = time.time() if now is None else float(now)
        expires = ts + float(lease_seconds)
        conn = self._connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            cur = conn.execute(
                '''UPDATE jobs
                   SET lease_expires_at = ?, updated_at = ?
                   WHERE job_id = ? AND status = 'leased'
                     AND lease_token = ? AND lease_expires_at >= ?''',
                (expires, ts, job_id, lease_token, ts),
            )
            ok = cur.rowcount == 1
            conn.execute('COMMIT')
            return ok
        except Exception:
            conn.execute('ROLLBACK')
            raise
        finally:
            conn.close()

    def complete(
        self,
        job_id: str,
        lease_token: str,
        *,
        artifact_path: str = '',
        artifact_sha256: str = '',
        result: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> OutboxEntry:
        """Complete a leased job atomically with an idempotent outbox digest check."""
        ts = time.time() if now is None else float(now)
        payload = result or {}
        conn = self._connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)).fetchone()
            if row is None:
                raise KeyError(f'job_not_found:{job_id}')
            if row['status'] == 'completed':
                out = conn.execute(
                    'SELECT * FROM job_outbox WHERE job_id = ?', (job_id,)
                ).fetchone()
                if out is not None and (
                    str(out['artifact_path']) == artifact_path
                    and str(out['artifact_sha256']) == artifact_sha256
                ):
                    conn.execute('COMMIT')
                    return self._row_to_outbox(out)
                raise ValueError(f'outbox_digest_conflict:{job_id}')
            if (
                row['status'] != 'leased'
                or str(row['lease_token']) != lease_token
                or row['lease_expires_at'] is None
                or float(row['lease_expires_at']) < ts
            ):
                raise PermissionError(f'invalid_or_expired_lease:{job_id}')
            conn.execute(
                '''UPDATE jobs
                   SET status = 'completed', lease_expires_at = NULL, updated_at = ?
                   WHERE job_id = ?''',
                (ts, job_id),
            )
            conn.execute(
                '''INSERT INTO job_outbox
                   (job_id, artifact_path, artifact_sha256, result_json, completed_at)
                   VALUES (?, ?, ?, ?, ?)''',
                (job_id, artifact_path, artifact_sha256, json.dumps(payload, sort_keys=True), ts),
            )
            out = conn.execute(
                'SELECT * FROM job_outbox WHERE job_id = ?', (job_id,)
            ).fetchone()
            conn.execute('COMMIT')
            return self._row_to_outbox(out)
        except Exception:
            conn.execute('ROLLBACK')
            raise
        finally:
            conn.close()

    def fail(
        self,
        job_id: str,
        lease_token: str,
        error: str,
        *,
        requeue: bool = True,
        now: float | None = None,
    ) -> JobRecord:
        ts = time.time() if now is None else float(now)
        conn = self._connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)).fetchone()
            if row is None:
                raise KeyError(f'job_not_found:{job_id}')
            if row['status'] != 'leased' or str(row['lease_token']) != lease_token:
                raise PermissionError(f'invalid_lease:{job_id}')
            next_status = (
                'queued' if requeue and int(row['attempts']) < int(row['max_attempts'])
                else 'failed'
            )
            conn.execute(
                '''UPDATE jobs
                   SET status = ?, worker_id = '', lease_token = '',
                       lease_expires_at = NULL, last_error = ?, updated_at = ?
                   WHERE job_id = ?''',
                (next_status, str(error)[:400], ts, job_id),
            )
            updated = conn.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)).fetchone()
            conn.execute('COMMIT')
            return self._row_to_job(updated)
        except Exception:
            conn.execute('ROLLBACK')
            raise
        finally:
            conn.close()

    def reap_expired(
        self,
        *,
        now: float | None = None,
        requeue: bool = False,
    ) -> list[str]:
        """Reap expired leases fail-closed (`lease_expired`) or explicitly requeue them."""
        ts = time.time() if now is None else float(now)
        conn = self._connect()
        try:
            conn.execute('BEGIN IMMEDIATE')
            rows = conn.execute(
                '''SELECT job_id, attempts, max_attempts FROM jobs
                   WHERE status = 'leased' AND lease_expires_at IS NOT NULL
                     AND lease_expires_at < ?''',
                (ts,),
            ).fetchall()
            reaped: list[str] = []
            for row in rows:
                jid = str(row['job_id'])
                next_status = (
                    'queued' if requeue and int(row['attempts']) < int(row['max_attempts'])
                    else 'lease_expired'
                )
                conn.execute(
                    '''UPDATE jobs
                       SET status = ?, worker_id = '', lease_token = '',
                           lease_expires_at = NULL, last_error = 'lease_expired', updated_at = ?
                       WHERE job_id = ?''',
                    (next_status, ts, jid),
                )
                reaped.append(jid)
            conn.execute('COMMIT')
            return reaped
        except Exception:
            conn.execute('ROLLBACK')
            raise
        finally:
            conn.close()

    def get(self, job_id: str) -> JobRecord:
        conn = self._connect()
        try:
            row = conn.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,)).fetchone()
            if row is None:
                raise KeyError(f'job_not_found:{job_id}')
            return self._row_to_job(row)
        finally:
            conn.close()

    def outbox(self, job_id: str) -> OutboxEntry | None:
        conn = self._connect()
        try:
            row = conn.execute(
                'SELECT * FROM job_outbox WHERE job_id = ?', (job_id,)
            ).fetchone()
            return self._row_to_outbox(row) if row is not None else None
        finally:
            conn.close()

    def status_summary(self) -> dict[str, int]:
        conn = self._connect()
        try:
            rows = conn.execute(
                'SELECT status, COUNT(*) AS n FROM jobs GROUP BY status ORDER BY status'
            ).fetchall()
            return {str(r['status']): int(r['n']) for r in rows}
        finally:
            conn.close()
