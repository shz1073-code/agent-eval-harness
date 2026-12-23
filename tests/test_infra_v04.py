"""Tests for v0.4.0 infra upgrades: hardened firewall, verified evidence gate, and LeaseQueue."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest

from agent_eval_harness.cli import main as cli_main
from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig
from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate
from agent_eval_harness.ledger import RunLedger
from agent_eval_harness.queue import LeaseQueue


def test_flywheel_nested_conflicting_and_dev_whitelist(tmp_path: Path) -> None:
    fw = BadcaseFlywheel(FlywheelConfig(
        frozen_sample_ids=frozenset({'frozen-s1'}),
        frozen_video_ids=frozenset({'frozen-v9'}),
        allowed_dev_video_ids=frozenset({'dev-v1', 'dev-v2'}),
    ))
    stats = fw.ingest_rows('r1', [
        # Nested frozen video ID spoofed behind dev top-level video_id
        {'id': 'x1', 'video_id': 'dev-v1', 'source_clip': {'video_id': 'frozen-v9'},
         'passed': False, 'question': 'q1', 'failure_codes': ['SPOOF']},
        # Conflicting non-frozen video IDs across top-level and nested metadata
        {'id': 'x2', 'video_id': 'dev-v1', 'metadata': {'video_id': 'dev-v2'},
         'passed': False, 'question': 'q2', 'failure_codes': ['CONFLICT']},
        # Unverified origin not in dev whitelist
        {'id': 'x3', 'video_id': 'unknown-v7', 'passed': False,
         'question': 'q3', 'failure_codes': ['UNKNOWN']},
        # Clean allowed dev failure
        {'id': 'x4', 'video_id': 'dev-v1', 'source_clip': {'video_id': 'dev-v1'},
         'passed': False, 'question': 'q4', 'failure_codes': ['MISS']},
    ])
    assert stats['added_to_train_pool'] == 1
    assert stats['quarantined_eval_only'] == 3
    summary = fw.export(tmp_path / 'fw')
    assert summary['quarantine_reasons']['frozen_eval_match'] == 1
    assert summary['quarantine_reasons']['conflicting_source_id'] == 1
    assert summary['quarantine_reasons']['unverified_development_origin'] == 1


def test_ledger_verified_evidence_and_tamper_blocking(tmp_path: Path) -> None:
    base_file = tmp_path / 'base.json'
    cand_file = tmp_path / 'cand.json'
    base_file.write_text(json.dumps({'nested': {'f1': 0.50}}), encoding='utf-8')
    cand_file.write_text(json.dumps({'nested': {'f1': 0.62}}), encoding='utf-8')

    ledger = RunLedger(tmp_path / 'ledger.sqlite')
    base = ledger.record_run(
        'r_base', 'suite', 'b' * 64, 'v1', {'f1': 0.50},
        is_baseline=True, source_path=base_file, metric_paths={'f1': ('nested', 'f1')},
    )
    cand = ledger.record_run(
        'r_cand', 'suite', 'b' * 64, 'v2', {'f1': 0.62},
        source_path=cand_file, metric_paths={'f1': ('nested', 'f1')},
    )
    unverified = ledger.record_run('r_raw', 'suite', 'b' * 64, 'v2-raw', {'f1': 0.65})

    gate = ReleaseGate(GatePolicy(
        'strict', 'suite',
        (GateRule('f1', 'higher_is_better', min_value=0.55, require_improvement=True),),
        require_verified_evidence=True,
    ))
    assert gate.evaluate(cand, base, ledger=ledger).verdict == 'PASS'
    assert gate.evaluate(unverified, base, ledger=ledger).verdict == 'BLOCK'

    # Tamper with candidate artifact file after recording -> gate must fail closed!
    cand_file.write_text(json.dumps({'nested': {'f1': 0.99}}), encoding='utf-8')
    decision = gate.evaluate(cand, base, ledger=ledger)
    assert decision.verdict == 'BLOCK'
    assert 'evidence_sha256_tampered' in decision.rules[0].reason


def test_lease_queue_fencing_reap_and_idempotent_outbox(tmp_path: Path) -> None:
    q = LeaseQueue(tmp_path / 'q.sqlite')
    q.enqueue('j-low', {'x': 1}, priority=1, now=10.0)
    q.enqueue('j-high', {'x': 2}, priority=10, now=10.0)

    c1 = q.claim('w1', lease_seconds=20.0, now=11.0)
    c2 = q.claim('w2', lease_seconds=5.0, now=11.0)
    assert c1 is not None and c1.job_id == 'j-high'
    assert c2 is not None and c2.job_id == 'j-low'
    assert q.claim('w3', lease_seconds=10.0, now=12.0) is None

    # Wrong fencing token cannot heartbeat or complete
    assert q.heartbeat('j-high', 'wrong-token', now=15.0) is False
    assert q.heartbeat('j-high', c1.lease_token, lease_seconds=20.0, now=15.0) is True

    # Stale lease reaped fail-closed
    reaped = q.reap_expired(now=17.0, requeue=False)
    assert reaped == ['j-low']
    assert q.get('j-low').status == 'lease_expired'
    with pytest.raises(PermissionError):
        q.complete('j-low', c2.lease_token, now=18.0)

    # Idempotent completion succeeds for same digest, rejects conflicting digest
    dig = hashlib.sha256(b'payload').hexdigest()
    o1 = q.complete('j-high', c1.lease_token, artifact_path='a.json', artifact_sha256=dig, now=20.0)
    o2 = q.complete('j-high', c1.lease_token, artifact_path='a.json', artifact_sha256=dig, now=21.0)
    assert o1 == o2
    with pytest.raises(ValueError, match='outbox_digest_conflict'):
        q.complete('j-high', c1.lease_token, artifact_path='a.json', artifact_sha256='0' * 64,
                   now=22.0)


def test_cli_gate_and_queue_demos(tmp_path: Path) -> None:
    cli_main(['gate-demo', '--output', str(tmp_path / 'g')])
    cli_main(['queue-demo', '--output', str(tmp_path / 'q')])
    assert (tmp_path / 'g' / 'ledger.sqlite').exists()
    assert (tmp_path / 'q' / 'queue.sqlite').exists()
