"""P0 hardening tests for queue, ledger, gate, statistics, flywheel, runner, and leakage."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig
from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate
from agent_eval_harness.leakage import check_directory
from agent_eval_harness.ledger import EvalRunRecord, RunLedger
from agent_eval_harness.queue import LeaseQueue
from agent_eval_harness.runner import atomic_json, compare_runs, run_suite
from agent_eval_harness.statistics import exact_mcnemar, macro_f1, percentile


def test_queue_rollback_guard_fencing_migration_and_replay(tmp_path: Path) -> None:
    db_path = tmp_path / 'legacy_queue.sqlite'
    conn = sqlite3.connect(db_path)
    conn.execute('''
        CREATE TABLE jobs (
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
    conn.execute(
        '''INSERT INTO jobs VALUES
           ('legacy-1', 'queued', 5, 0, 3, '', '', NULL, '{"k": 1}', '', 1.0, 1.0)'''
    )
    conn.commit()
    conn.close()

    q = LeaseQueue(db_path)
    # exist_ok=False must raise ValueError, never OperationalError
    with pytest.raises(ValueError, match='job_already_exists:legacy-1'):
        q.enqueue('legacy-1', {'k': 2}, exist_ok=False, now=2.0)
    assert q.enqueue('legacy-1', {'k': 2}, exist_ok=True, now=2.0).job_id == 'legacy-1'

    q.enqueue('j-2', {'k': 2}, priority=1, max_attempts=3, now=2.0)

    c1 = q.claim('w1', lease_seconds=10.0, now=10.0)
    assert c1 is not None and c1.job_id == 'legacy-1' and c1.fencing_token == 1

    # heartbeat validates lease_seconds > 0
    with pytest.raises(ValueError, match='invalid_lease_seconds'):
        q.heartbeat(c1.job_id, c1.lease_token, lease_seconds=0.0, now=11.0)
    with pytest.raises(ValueError, match='invalid_lease_seconds'):
        q.heartbeat(c1.job_id, c1.lease_token, lease_seconds=-5.0, now=11.0)

    # fail() checks lease_expires_at >= ts
    with pytest.raises(PermissionError, match='invalid_or_expired_lease'):
        q.fail(c1.job_id, c1.lease_token, 'too_late', now=25.0)

    # Valid fail before expiry requeues; re-claim gets strictly higher fencing_token
    failed = q.fail(c1.job_id, c1.lease_token, 'transient', requeue=True, now=15.0)
    assert failed.status == 'queued'
    c1_retry = q.claim('w2', lease_seconds=10.0, now=16.0)
    assert c1_retry is not None and c1_retry.job_id == 'legacy-1'
    assert c1_retry.fencing_token > c1.fencing_token

    c2 = q.claim('w3', lease_seconds=10.0, now=16.0)
    assert c2 is not None and c2.fencing_token > c1_retry.fencing_token

    dig = hashlib.sha256(b'ok').hexdigest()
    out1 = q.complete(
        c1_retry.job_id, c1_retry.lease_token,
        artifact_path='res.json', artifact_sha256=dig, result={'acc': 0.9}, now=18.0,
    )
    # Exact replay with same lease_token and result succeeds
    out2 = q.complete(
        c1_retry.job_id, c1_retry.lease_token,
        artifact_path='res.json', artifact_sha256=dig, result={'acc': 0.9}, now=19.0,
    )
    assert out1 == out2

    # Stale or rogue worker token on already completed job MUST raise PermissionError
    with pytest.raises(PermissionError, match='invalid_lease_token'):
        q.complete(
            c1_retry.job_id, c1.lease_token,
            artifact_path='res.json', artifact_sha256=dig, result={'acc': 0.9}, now=19.0,
        )
    # Same token but different result payload MUST raise ValueError
    with pytest.raises(ValueError, match='outbox_digest_conflict'):
        q.complete(
            c1_retry.job_id, c1_retry.lease_token,
            artifact_path='res.json', artifact_sha256=dig, result={'acc': 0.1}, now=19.0,
        )

    # SQLITE_BUSY must not be masked by OperationalError('cannot rollback')
    q_fast = LeaseQueue(db_path, busy_timeout_ms=10)
    blocker = sqlite3.connect(db_path, isolation_level=None)
    try:
        blocker.execute('BEGIN EXCLUSIVE')
        with pytest.raises(sqlite3.OperationalError) as exc_info:
            q_fast.enqueue('blocked-job', {'k': 9}, now=30.0)
        assert 'locked' in str(exc_info.value).lower()
        assert 'rollback' not in str(exc_info.value).lower()
    finally:
        blocker.execute('ROLLBACK')
        blocker.close()


def test_ledger_non_finite_streaming_sha_and_evidence_root(tmp_path: Path) -> None:
    ledger = RunLedger(tmp_path / 'ledger.sqlite')
    for bad in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError, match='non_finite_metric'):
            ledger.record_run('bad', 's', 'a' * 64, 'v1', {'f1': bad})

    # > 1.5 MiB JSON artifact exercises chunked SHA-256 streaming
    art_dir = tmp_path / 'orig_artifacts'
    art_dir.mkdir()
    art_file = art_dir / 'big_metrics.json'
    big_payload = {'metrics': {'f1': 0.77}, 'blob': 'x' * (1500 * 1024)}
    art_file.write_text(json.dumps(big_payload), encoding='utf-8')
    rec = ledger.record_run(
        'r_big', 's', 'a' * 64, 'v1', {'f1': 0.77}, source_path=art_file,
    )
    assert rec.evidence['source_sha256'] == hashlib.sha256(art_file.read_bytes()).hexdigest()
    assert ledger.verify_evidence('r_big') == (True, 'ok')

    # Relocate evidence file and verify via evidence_root fallback
    moved_dir = tmp_path / 'relocated'
    moved_dir.mkdir()
    moved_file = moved_dir / 'big_metrics.json'
    art_file.rename(moved_file)
    assert ledger.verify_evidence('r_big') == (False, 'evidence_file_missing')
    assert ledger.verify_evidence('r_big', evidence_root=moved_dir) == (True, 'ok')


def test_concurrent_sqlite_wal_writes_queue_and_ledger(tmp_path: Path) -> None:
    q = LeaseQueue(tmp_path / 'concurrent_q.sqlite')
    ledger = RunLedger(tmp_path / 'concurrent_ledger.sqlite')

    def queue_worker(idx: int) -> str:
        jid = f'job-{idx}'
        q.enqueue(jid, {'idx': idx}, now=100.0 + idx)
        claimed = q.claim(f'w-{idx}', lease_seconds=60.0, now=200.0 + idx)
        assert claimed is not None
        q.complete(
            claimed.job_id, claimed.lease_token,
            artifact_path=f'{claimed.job_id}.json', artifact_sha256='a' * 64,
            result={'done': True}, now=210.0 + idx,
        )
        return claimed.job_id

    def ledger_worker(idx: int) -> str:
        rec = ledger.record_run(
            f'run-{idx}', 'suite', 'b' * 64, f'v{idx}', {'score': idx / 100.0},
        )
        return rec.run_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        q_done = list(pool.map(queue_worker, range(24)))
        l_done = list(pool.map(ledger_worker, range(24)))

    assert len(set(q_done)) == 24
    assert q.status_summary() == {'completed': 24}
    assert len(set(l_done)) == 24
    assert len(ledger.list_runs('suite')) == 24


def test_gate_blocks_all_five_false_pass_cases_and_forged_records(tmp_path: Path) -> None:
    # 1. Empty policy.rules raises ValueError
    with pytest.raises(ValueError, match='empty_gate_policy_rules'):
        GatePolicy('empty', 'suite', ())

    base_file = tmp_path / 'base.json'
    cand_file = tmp_path / 'cand.json'
    base_file.write_text(json.dumps({'f1': 0.50}), encoding='utf-8')
    cand_file.write_text(json.dumps({'f1': 0.65}), encoding='utf-8')

    ledger = RunLedger(tmp_path / 'gate_ledger.sqlite')
    base_verified = ledger.record_run(
        'base_v', 'suite', 's' * 64, 'v1', {'f1': 0.50}, is_baseline=True, source_path=base_file,
    )
    cand_verified = ledger.record_run(
        'cand_v', 'suite', 's' * 64, 'v2', {'f1': 0.65}, source_path=cand_file,
    )
    base_unverified = ledger.record_run(
        'base_raw', 'suite', 's' * 64, 'v0', {'f1': 0.40},
    )

    # 2. NaN / Inf in candidate metrics, baseline metrics, or p_values -> BLOCK
    nan_gate = ReleaseGate(GatePolicy('p_nan', 'suite', (
        GateRule('f1', 'higher_is_better', min_value=0.5, max_p_value=0.05),
    )))
    nan_cand = EvalRunRecord(
        'nan_c', 'suite', 's' * 64, 'v', 'g', '', {'f1': float('nan')},
        None, None, None, False, '', 1.0, {},
    )
    inf_base = EvalRunRecord(
        'inf_b', 'suite', 's' * 64, 'v', 'g', '', {'f1': float('inf')},
        None, None, None, True, '', 1.0, {},
    )
    assert nan_gate.evaluate(nan_cand, base_verified, p_values={'f1': 0.01}).verdict == 'BLOCK'
    assert nan_gate.evaluate(cand_verified, inf_base, p_values={'f1': 0.01}).verdict == 'BLOCK'
    assert nan_gate.evaluate(
        cand_verified, base_verified, p_values={'f1': float('nan')},
    ).verdict == 'BLOCK'
    assert nan_gate.evaluate(
        cand_verified, base_verified, p_values={'f1': float('inf')},
    ).verdict == 'BLOCK'

    # 3. require_improvement or max_regression with missing baseline / missing baseline metric
    imp_gate = ReleaseGate(GatePolicy('p_imp', 'suite', (
        GateRule('f1', 'higher_is_better', require_improvement=True),
    )))
    reg_gate = ReleaseGate(GatePolicy('p_reg', 'suite', (
        GateRule('f1', 'higher_is_better', max_regression=0.01),
    )))
    base_other = EvalRunRecord(
        'base_other', 'suite', 's' * 64, 'v1', 'g', '', {'other': 0.5},
        None, None, None, True, '', 1.0, {},
    )
    assert imp_gate.evaluate(cand_verified, None).verdict == 'BLOCK'
    assert reg_gate.evaluate(cand_verified, None).verdict == 'BLOCK'
    assert imp_gate.evaluate(cand_verified, base_other).verdict == 'BLOCK'
    assert reg_gate.evaluate(cand_verified, base_other).verdict == 'BLOCK'

    # 4. require_verified_evidence=True blocks unverified empty-evidence baseline
    strict_gate = ReleaseGate(GatePolicy('p_strict', 'suite', (
        GateRule('f1', 'higher_is_better', min_value=0.55, require_improvement=True),
    ), require_verified_evidence=True))
    assert strict_gate.evaluate(cand_verified, base_verified, ledger=ledger).verdict == 'PASS'
    unver_dec = strict_gate.evaluate(cand_verified, base_unverified, ledger=ledger)
    assert unver_dec.verdict == 'BLOCK'
    assert 'baseline:no_evidence_recorded' in unver_dec.rules[0].reason

    # 5. Forged in-memory EvalRunRecord metrics pointing to verified DB run_id -> BLOCK
    forged_cand = EvalRunRecord(
        cand_verified.run_id, 'suite', 's' * 64, 'v2', 'g', '', {'f1': 0.99},
        None, None, None, False, '', 1.0, cand_verified.evidence,
    )
    forged_dec = strict_gate.evaluate(forged_cand, base_verified, ledger=ledger)
    assert forged_dec.verdict == 'BLOCK'
    assert 'forged_record_mismatch' in forged_dec.rules[0].reason

    forged_base = EvalRunRecord(
        base_verified.run_id, 'suite', 's' * 64, 'v1', 'g', '', {'f1': 0.10},
        None, None, None, True, '', 1.0, base_verified.evidence,
    )
    forged_b_dec = strict_gate.evaluate(cand_verified, forged_base, ledger=ledger)
    assert forged_b_dec.verdict == 'BLOCK'
    assert 'baseline:forged_record_mismatch' in forged_b_dec.rules[0].reason


def test_statistics_logspace_mcnemar_percentile_and_macro_f1() -> None:
    # Exact small-N parity
    assert exact_mcnemar(0, 4) == pytest.approx(0.125)
    assert exact_mcnemar(1, 3) == pytest.approx(0.625)
    assert exact_mcnemar(2, 8) == pytest.approx((2 * (1 + 10 + 45)) / (2 ** 10))
    # Large N >= 1024 up to N=10000 never raises OverflowError
    p_5k_extreme = exact_mcnemar(0, 5000)
    assert 0.0 <= p_5k_extreme < 1e-100
    p_5k_close = exact_mcnemar(2400, 2600)
    assert 0.004 < p_5k_close < 0.006
    p_10k_close = exact_mcnemar(4900, 5100)
    assert 0.04 < p_10k_close < 0.05
    assert exact_mcnemar(5000, 5000) == pytest.approx(1.0)

    # percentile validates 0 <= probability <= 1
    with pytest.raises(ValueError, match='invalid_percentile_probability'):
        percentile([1.0, 2.0], -0.1)
    with pytest.raises(ValueError, match='invalid_percentile_probability'):
        percentile([1.0, 2.0], 1.1)
    with pytest.raises(ValueError, match='invalid_percentile_probability'):
        percentile([], float('nan'))

    # macro_f1 supports arbitrary string labels and preserves num_classes compatibility
    str_rows = [
        {'label': 'cat', 'prediction': 'cat'},
        {'label': 'dog', 'prediction': 'dog'},
        {'label': 'bird', 'prediction': 'dog'},
    ]
    # cat: 1.0, dog: 2/3, bird: 0.0 => mean = 5/9
    assert macro_f1(str_rows) == pytest.approx(5.0 / 9.0)
    assert macro_f1([{'label': 0, 'prediction': 0}], num_classes=4) == pytest.approx(0.25)


def test_flywheel_deep_nested_conflicts_dual_allowlist_and_codes(tmp_path: Path) -> None:
    fw = BadcaseFlywheel(FlywheelConfig(
        frozen_sample_ids=frozenset({'frozen-s'}),
        frozen_video_ids=frozenset({'frozen-v'}),
        allowed_dev_sample_ids=frozenset({'dev-s1', 'dev-s2'}),
        allowed_dev_video_ids=frozenset({'dev-v1', 'dev-v2'}),
    ))
    stats = fw.ingest_rows('run1', [
        # Deeply nested frozen video_id inside list inside arbitrary keys
        {
            'id': 'dev-s1', 'video_id': 'dev-v1',
            'trace': {'steps': [{'obs': {'deep': {'video_id': 'frozen-v'}}}]},
            'passed': False, 'question': 'deep nested frozen', 'failure_codes': 'DEEP_LEAK',
        },
        # Conflicting sample_ids across nested metadata
        {
            'id': 'dev-s1', 'video_id': 'dev-v1',
            'payload': {'inner': {'sample_id': 'dev-s2'}},
            'passed': False, 'question': 'conflict sample', 'failure_codes': ['CONFLICT_S'],
        },
        # Dual allowlist bypass attempt: valid sample_id + unverified video_id
        {
            'id': 'dev-s1', 'video_id': 'unverified-v99',
            'passed': False, 'question': 'bypass v', 'failure_codes': ['BYPASS_V'],
        },
        # Dual allowlist bypass attempt: unverified sample_id + valid video_id
        {
            'id': 'unverified-s99', 'video_id': 'dev-v1',
            'passed': False, 'question': 'bypass s', 'failure_codes': ['BYPASS_S'],
        },
        # Legitimate allowed dev row with string failure_codes
        {
            'id': 'dev-s2', 'video_id': 'dev-v2',
            'passed': False, 'question': 'legit failure', 'failure_codes': 'TIMEOUT',
        },
    ])
    assert stats['added_to_train_pool'] == 1
    assert stats['quarantined_eval_only'] == 4

    summary = fw.export(tmp_path / 'fw_out')
    assert summary['quarantine_reasons']['frozen_eval_match'] == 1
    assert summary['quarantine_reasons']['conflicting_source_id'] == 1
    assert summary['quarantine_reasons']['unverified_development_origin'] == 2
    assert 'TIMEOUT' in summary['failure_buckets']
    assert 'T' not in summary['failure_buckets']
    assert not list((tmp_path / 'fw_out').glob('*.tmp'))


def test_runner_atomic_staging_metadata_propagation_and_leakage_self_scan(tmp_path: Path) -> None:
    # atomic_json cleans up temp file on serialization error (NaN)
    bad_json_path = tmp_path / 'bad.json'
    with pytest.raises(ValueError):
        atomic_json(bad_json_path, {'x': float('nan')})
    assert not bad_json_path.exists()
    assert not list(tmp_path.glob('*.tmp'))

    # Suite placed INSIDE source_dir to verify self-scan exclusion in leakage.check_directory
    src_dir = tmp_path / 'repo'
    src_dir.mkdir()
    suite_path = src_dir / 'suite.json'
    atomic_json(suite_path, {
        'suite_name': 'meta_suite',
        'samples': [
            {'id': 's1', 'video_id': 'v1', 'cluster_id': 'c1', 'question': 'Alpha beta gamma delta',
             'case_id': 'case-secret-1'},
            {'id': 's2', 'video_id': 'v1', 'cluster_id': 'c1', 'question': 'Epsilon zeta eta theta',
             'case_id': 'case-secret-2'},
            {'id': 's3', 'video_id': 'v2', 'cluster_id': 'c2', 'question': 'Iota kappa lambda mu',
             'case_id': 'case-secret-3'},
        ],
    })
    (src_dir / 'clean.py').write_text('MSG = "harmless"\n', encoding='utf-8')
    report = check_directory(src_dir, [suite_path])
    assert report['passed'] is True
    assert report['files_scanned'] == 1

    # Mid-suite failure must not leave partial results.jsonl blocking re-runs
    run_a = tmp_path / 'run_a'

    def crashing_eval(sample: dict[str, Any]) -> dict[str, Any]:
        if sample['id'] == 's2':
            raise RuntimeError('transient crash')
        return {'correct': True, 'score': 1.0}

    with pytest.raises(RuntimeError, match='transient crash'):
        run_suite(suite_path, {'v': 1}, crashing_eval, run_a)
    assert not (run_a / 'results.jsonl').exists()
    assert not (run_a / 'run.json').exists()
    assert not list(run_a.glob('*.tmp'))

    # Re-run into same run_a succeeds and propagates video_id/cluster_id
    run_suite(suite_path, {'v': 1}, lambda s: {'correct': s['id'] == 's1'}, run_a)
    run_b = tmp_path / 'run_b'
    run_suite(suite_path, {'v': 2}, lambda s: {'correct': True}, run_b)

    # Inject blank lines in results.jsonl; compare_runs ignores them and clusters on video_id
    with (run_a / 'results.jsonl').open('a', encoding='utf-8') as f:
        f.write('\n   \n')
    cmp_res = compare_runs(run_a, run_b, tmp_path / 'cmp', cluster_key='video_id')
    assert cmp_res['paired']['bootstrap_unit'] == 'video_id'
    assert cmp_res['paired']['units'] == 2

    # compare_runs rejects incomplete run status
    meta_a = json.loads((run_a / 'run.json').read_text(encoding='utf-8'))
    meta_a['status'] = 'running'
    atomic_json(run_a / 'run.json', meta_a)
    with pytest.raises(ValueError, match='incomplete_eval_run'):
        compare_runs(run_a, run_b, tmp_path / 'cmp2')
