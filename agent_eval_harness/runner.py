"""Immutable provenance-bound eval runs and paired statistical comparisons."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable

from agent_eval_harness.statistics import (
    ComparisonConfig, exact_mcnemar, mean_field, paired_bootstrap, percentile
)


_RESERVED_RESULT_KEYS = frozenset({
    'id', 'group', 'score', 'correct', 'latency_ms', 'tokens', 'failure_codes',
})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=path.parent,
            prefix=f'.{path.name}.',
            suffix='.tmp',
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_json(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    _atomic_write_text(path, text)


def run_suite(suite_path: Path, profile: dict[str, Any],
              evaluator: Callable[[dict[str, Any]], dict[str, Any]],
              output_dir: Path) -> dict[str, Any]:
    if (output_dir / 'run.json').exists() or (output_dir / 'results.jsonl').exists():
        raise ValueError('immutable_run_already_exists')
    suite = json.loads(suite_path.read_text(encoding='utf-8'))
    samples = suite['samples']
    ids = [row['id'] for row in samples]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('duplicate_or_empty_suite_ids')
    suite_sha = sha256_file(suite_path)
    profile_sha = hashlib.sha256(
        json.dumps(profile, sort_keys=True, ensure_ascii=False).encode('utf-8')
    ).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    tmp_results: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            dir=output_dir,
            prefix='.results.jsonl.',
            suffix='.tmp',
            delete=False,
        ) as stream:
            tmp_results = Path(stream.name)
            for sample in samples:
                started = time.perf_counter()
                outcome = evaluator(sample)
                latency_ms = outcome.get(
                    'latency_ms', (time.perf_counter() - started) * 1000.0
                )
                sample_meta = {
                    k: v for k, v in sample.items()
                    if k not in _RESERVED_RESULT_KEYS and k not in outcome
                }
                outcome_extra = {
                    k: v for k, v in outcome.items() if k not in _RESERVED_RESULT_KEYS
                }
                row = {
                    **sample_meta,
                    'id': sample['id'],
                    'group': sample.get('group', 'all'),
                    'score': float(
                        outcome.get('score', int(bool(outcome.get('correct', False))))
                    ),
                    'correct': bool(outcome.get('correct', False)),
                    'latency_ms': float(latency_ms),
                    'tokens': int(outcome.get('tokens', 0)),
                    'failure_codes': list(outcome.get('failure_codes', [])),
                    **outcome_extra,
                }
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        latencies = [row['latency_ms'] for row in rows]
        summary = {
            'status': 'completed',
            'suite_name': suite.get('suite_name', suite_path.stem),
            'suite_sha256': suite_sha,
            'profile_sha256': profile_sha,
            'profile': profile,
            'count': len(rows),
            'main_metric': mean_field(rows, 'score'),
            'latency_ms': {'p50': percentile(latencies, 0.5), 'p95': percentile(latencies, 0.95)},
            'total_tokens': sum(row['tokens'] for row in rows),
        }
        summary_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        os.replace(tmp_results, output_dir / 'results.jsonl')
        tmp_results = None
        _atomic_write_text(output_dir / 'run.json', summary_text)
        return summary
    except BaseException:
        if tmp_results is not None:
            tmp_results.unlink(missing_ok=True)
        raise


def compare_runs(run_a: Path, run_b: Path, output_dir: Path,
                 config: ComparisonConfig = ComparisonConfig(),
                 cluster_key: str | None = None) -> dict[str, Any]:
    meta_a = json.loads((run_a / 'run.json').read_text(encoding='utf-8'))
    meta_b = json.loads((run_b / 'run.json').read_text(encoding='utf-8'))
    if meta_a.get('status') != 'completed' or meta_b.get('status') != 'completed':
        raise ValueError('incomplete_eval_run')
    if meta_a.get('suite_sha256') != meta_b.get('suite_sha256'):
        raise ValueError('suite_sha256_mismatch')
    rows_a = [
        json.loads(line)
        for line in (run_a / 'results.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    rows_b = [
        json.loads(line)
        for line in (run_b / 'results.jsonl').read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    by_b = {row['id']: row for row in rows_b}
    if [row['id'] for row in rows_a] != [row['id'] for row in rows_b]:
        if set(by_b) != {row['id'] for row in rows_a}:
            raise ValueError('sample_id_set_mismatch')
        rows_b = [by_b[row['id']] for row in rows_a]

    paired = paired_bootstrap(rows_a, rows_b, lambda r: mean_field(r, 'score'),
                              config=config, cluster_key=cluster_key)
    a_pass_b_fail = [
        {'id': left['id'], 'b_failure_codes': right.get('failure_codes', [])}
        for left, right in zip(rows_a, rows_b) if left['correct'] and not right['correct']
    ]
    a_fail_b_pass = [
        {'id': left['id'], 'a_failure_codes': left.get('failure_codes', [])}
        for left, right in zip(rows_a, rows_b) if not left['correct'] and right['correct']
    ]
    p_value = exact_mcnemar(len(a_pass_b_fail), len(a_fail_b_pass))
    lat_a = [row['latency_ms'] for row in rows_a]
    lat_b = [row['latency_ms'] for row in rows_b]
    report = {
        'suite_sha256': meta_a['suite_sha256'],
        'count': len(rows_a),
        'metric_a': mean_field(rows_a, 'score'),
        'metric_b': mean_field(rows_b, 'score'),
        'paired': paired,
        'mcnemar_exact_two_sided_p': p_value,
        'a_pass_b_fail': a_pass_b_fail,
        'a_fail_b_pass': a_fail_b_pass,
        'delta_latency_p50_ms': (percentile(lat_b, 0.5) or 0.0) -
                                (percentile(lat_a, 0.5) or 0.0),
        'delta_tokens': sum(r['tokens'] for r in rows_b) - sum(r['tokens'] for r in rows_a),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / 'compare.json', report)
    ci = paired['ci95']
    md = [
        '# Paired Evaluation Comparison',
        '',
        f"- Suite SHA256: `{report['suite_sha256']}` (`N={report['count']}`)",
        f"- Metric A -> B: `{report['metric_a']:.4f}` -> `{report['metric_b']:.4f}` "
        f"(Delta `{paired['delta_b_minus_a']:+.4f}`, 95% CI `[{ci[0]:+.4f}, {ci[1]:+.4f}]`)",
        f"- Exact McNemar p-value: `{p_value:.6g}` "
        f"(Improved: `{len(a_fail_b_pass)}`, Regressed: `{len(a_pass_b_fail)}`)",
        f"- Delta P50 latency: `{report['delta_latency_p50_ms']:+.2f} ms` | "
        f"Delta tokens: `{report['delta_tokens']:+d}`",
        '',
    ]
    _atomic_write_text(output_dir / 'compare.md', '\n'.join(md))
    return report
