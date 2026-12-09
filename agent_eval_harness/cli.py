"""CLI entrypoint: `aeh demo`, `aeh compare`, and `aeh leakcheck`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig
from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate
from agent_eval_harness.leakage import check_directory
from agent_eval_harness.ledger import RunLedger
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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='aeh')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo')
    demo.add_argument('--output', type=Path, required=True)
    gd = sub.add_parser('gate-demo')
    gd.add_argument('--output', type=Path, default=Path('/tmp/aeh_gate_demo'))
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
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        db = out / 'ledger.sqlite'
        if db.exists():
            db.unlink()
        ledger = RunLedger(db)
        base = ledger.record_run('v1_base', 'golden', 'a' * 64, 'v1',
                                 {'macro_f1': 0.448, 'unsafe_miss': 0.0},
                                 is_baseline=True)
        good = ledger.record_run('v2_cand', 'golden', 'a' * 64, 'v2',
                                 {'macro_f1': 0.488, 'unsafe_miss': 0.0})
        bad = ledger.record_run('v2_drift', 'golden', 'a' * 64, 'v2-bad',
                                {'macro_f1': 0.410, 'unsafe_miss': 0.05})
        gate = ReleaseGate(GatePolicy('prod_gate', 'golden', (
            GateRule('macro_f1', 'higher_is_better', min_value=0.45,
                     require_improvement=True, max_p_value=0.01),
            GateRule('unsafe_miss', 'lower_is_better', max_value=0.0),
        )))
        fw = BadcaseFlywheel(FlywheelConfig(frozen_sample_ids=frozenset({'test-1'})))
        fw.ingest_rows('v2_drift', [
            {'id': 'test-1', 'passed': False, 'question': 'frozen q',
             'failure_codes': ['UNSAFE_MISS']},
            {'id': 'dev-7', 'passed': False, 'question': 'dev q',
             'failure_codes': ['KNOWLEDGE_MISS']},
        ])
        print(json.dumps({
            'good_verdict': gate.evaluate(good, base, {'macro_f1': 0.00014}).verdict,
            'bad_verdict': gate.evaluate(bad, base, {'macro_f1': 0.4}).verdict,
            'flywheel': fw.export(out / 'flywheel'),
        }, indent=2))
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
