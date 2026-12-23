"""CLI entrypoint: `aeh demo`, `aeh gate-demo`, `aeh queue-demo`, `aeh compare`, `aeh leakcheck`."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig
from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate
from agent_eval_harness.leakage import check_directory
from agent_eval_harness.ledger import RunLedger
from agent_eval_harness.queue import LeaseQueue
from agent_eval_harness.runner import atomic_json, compare_runs, run_suite


def _run_demo(output_dir: Path) -> dict[str, Any]:
    suite_path = output_dir / 'demo_suite.json'
    samples = [
        {'id': f'q-{i:02d}', 'group': 'general',
         'question': f'Explain calibration principle {i} for 2D projection.',
         'case_id': f'demo-case-{i:02d}'}
        for i in range(16)
    ]
    atomic_json(suite_path, {'suite_name': 'synthetic_demo', 'samples': samples})

    def baseline(sample: dict[str, Any]) -> dict[str, Any]:
        idx = int(sample['id'].split('-')[1])
        ok = idx < 10
        return {'correct': ok, 'score': float(ok), 'tokens': 120,
                'latency_ms': 42.0, 'failure_codes': [] if ok else ['KNOWLEDGE_MISS']}

    def candidate(sample: dict[str, Any]) -> dict[str, Any]:
        idx = int(sample['id'].split('-')[1])
        ok = idx < 15
        return {'correct': ok, 'score': float(ok), 'tokens': 135,
                'latency_ms': 38.0, 'failure_codes': [] if ok else ['KNOWLEDGE_MISS']}

    run_suite(suite_path, {'name': 'baseline'}, baseline, output_dir / 'run_baseline')
    run_suite(suite_path, {'name': 'candidate'}, candidate, output_dir / 'run_candidate')
    return compare_runs(output_dir / 'run_baseline', output_dir / 'run_candidate',
                        output_dir / 'comparison')


def _run_gate_demo(out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    db = out / 'ledger.sqlite'
    if db.exists():
        db.unlink()
    base_json = out / 'base_metrics.json'
    good_json = out / 'good_metrics.json'
    bad_json = out / 'bad_metrics.json'
    atomic_json(base_json, {'metrics': {'macro_f1': 0.448, 'unsafe_miss': 0.0}})
    atomic_json(good_json, {'metrics': {'macro_f1': 0.488, 'unsafe_miss': 0.0}})
    atomic_json(bad_json, {'metrics': {'macro_f1': 0.410, 'unsafe_miss': 0.05}})

    ledger = RunLedger(db)
    base = ledger.record_run('v1_base', 'golden', 'a' * 64, 'v1',
                             {'macro_f1': 0.448, 'unsafe_miss': 0.0},
                             is_baseline=True, source_path=base_json)
    good = ledger.record_run('v2_cand', 'golden', 'a' * 64, 'v2',
                             {'macro_f1': 0.488, 'unsafe_miss': 0.0},
                             source_path=good_json)
    bad = ledger.record_run('v2_drift', 'golden', 'a' * 64, 'v2-bad',
                            {'macro_f1': 0.410, 'unsafe_miss': 0.05},
                            source_path=bad_json)
    gate = ReleaseGate(GatePolicy('prod_gate', 'golden', (
        GateRule('macro_f1', 'higher_is_better', min_value=0.45,
                 require_improvement=True, max_p_value=0.01),
        GateRule('unsafe_miss', 'lower_is_better', max_value=0.0),
    ), require_verified_evidence=True))
    fw = BadcaseFlywheel(FlywheelConfig(
        frozen_sample_ids=frozenset({'test-1'}),
        frozen_video_ids=frozenset({'frozen-vid-9'}),
        allowed_dev_video_ids=frozenset({'dev-vid-1'}),
    ))
    fw.ingest_rows('v2_drift', [
        {'id': 'test-1', 'video_id': 'dev-vid-1', 'passed': False, 'question': 'frozen q',
         'failure_codes': ['UNSAFE_MISS']},
        {'id': 'spoof-2', 'video_id': 'dev-vid-1',
         'source_clip': {'video_id': 'frozen-vid-9'}, 'passed': False,
         'question': 'nested frozen leak', 'failure_codes': ['SPOOFED_ID']},
        {'id': 'dev-7', 'video_id': 'dev-vid-1', 'passed': False, 'question': 'dev q',
         'failure_codes': ['KNOWLEDGE_MISS']},
    ])
    return {
        'good_verdict': gate.evaluate(good, base, {'macro_f1': 0.00014}, ledger=ledger).verdict,
        'bad_verdict': gate.evaluate(bad, base, {'macro_f1': 0.4}, ledger=ledger).verdict,
        'flywheel': fw.export(out / 'flywheel'),
    }


def _run_queue_demo(out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    db = out / 'queue.sqlite'
    if db.exists():
        db.unlink()
    q = LeaseQueue(db)
    q.enqueue('eval-high', {'suite': 'golden'}, priority=10, now=100.0)
    q.enqueue('eval-stale', {'suite': 'night'}, priority=1, now=100.0)
    first = q.claim('worker-a', lease_seconds=30.0, now=101.0)
    second = q.claim('worker-b', lease_seconds=5.0, now=101.0)
    assert first is not None and second is not None
    hb_ok = q.heartbeat(first.job_id, first.lease_token, lease_seconds=30.0, now=110.0)
    reaped = q.reap_expired(now=112.0, requeue=False)
    digest = hashlib.sha256(b'eval-high-artifact').hexdigest()
    outbox = q.complete(
        first.job_id, first.lease_token, artifact_path='artifacts/eval-high.json',
        artifact_sha256=digest, result={'macro_f1': 0.488}, now=115.0,
    )
    retry = q.complete(
        first.job_id, first.lease_token, artifact_path='artifacts/eval-high.json',
        artifact_sha256=digest, result={'macro_f1': 0.488}, now=116.0,
    )
    return {
        'claimed_first': first.job_id,
        'heartbeat_ok': hb_ok,
        'reaped_fail_closed': reaped,
        'idempotent_outbox_match': outbox.artifact_sha256 == retry.artifact_sha256,
        'status_summary': q.status_summary(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='aeh')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo')
    demo.add_argument('--output', type=Path, required=True)
    gd = sub.add_parser('gate-demo')
    gd.add_argument('--output', type=Path, default=Path('/tmp/aeh_gate_demo'))
    qd = sub.add_parser('queue-demo')
    qd.add_argument('--output', type=Path, default=Path('/tmp/aeh_queue_demo'))
    cmp_cmd = sub.add_parser('compare')
    cmp_cmd.add_argument('run_a', type=Path)
    cmp_cmd.add_argument('run_b', type=Path)
    cmp_cmd.add_argument('--output', type=Path, required=True)
    cmp_cmd.add_argument('--cluster-key', default=None)
    leak = sub.add_parser('leakcheck')
    leak.add_argument('--source', type=Path, required=True)
    leak.add_argument('--suites', type=Path, nargs='+', required=True)
    args = parser.parse_args(argv)
    if args.command == 'gate-demo':
        print(json.dumps(_run_gate_demo(args.output), indent=2))
        return
    if args.command == 'queue-demo':
        print(json.dumps(_run_queue_demo(args.output), indent=2))
        return
    if args.command == 'demo':
        result = _run_demo(args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == 'compare':
        result = compare_runs(args.run_a, args.run_b, args.output,
                              cluster_key=args.cluster_key)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        result = check_directory(args.source, args.suites)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(not result['passed'])


if __name__ == '__main__':
    main()
