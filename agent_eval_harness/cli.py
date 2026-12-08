"""CLI entrypoint: `aeh demo`, `aeh compare`, and `aeh leakcheck`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agent_eval_harness.leakage import check_directory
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
    cmp_cmd = sub.add_parser('compare')
    cmp_cmd.add_argument('run_a', type=Path)
    cmp_cmd.add_argument('run_b', type=Path)
    cmp_cmd.add_argument('--output', type=Path, required=True)
    cmp_cmd.add_argument('--cluster-key', default=None)
    leak = sub.add_parser('leakcheck')
    leak.add_argument('--source', type=Path, required=True)
    leak.add_argument('--suites', type=Path, nargs='+', required=True)
    args = parser.parse_args(argv)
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
