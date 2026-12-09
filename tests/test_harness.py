"""Comprehensive zero-dependency tests for stats, leakage lint, retrieval, and runner."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from agent_eval_harness.leakage import check_directory, fingerprints, scan_source
from agent_eval_harness.retrieval import (
    SparseConfig, SparseIndex, mrr_at_k, recall_at_k, tokens, weighted_rrf
)
from agent_eval_harness.runner import atomic_json, compare_runs, run_suite
from agent_eval_harness.statistics import (
    exact_mcnemar, macro_f1, mean_field, paired_bootstrap, percentile
)


def test_exact_mcnemar_and_bootstrap_determinism() -> None:
    assert exact_mcnemar(0, 0) == 1.0
    assert exact_mcnemar(0, 4) == pytest.approx(0.125)
    assert exact_mcnemar(1, 3) == pytest.approx(0.625)
    assert exact_mcnemar(0, 1000) >= 0.0
    with pytest.raises(ValueError):
        exact_mcnemar(-1, 0)
    a = [{'score': 0, 'group': 'g1'}, {'score': 0, 'group': 'g1'}, {'score': 1, 'group': 'g2'}]
    b = [{'score': 1, 'group': 'g1'}, {'score': 1, 'group': 'g1'}, {'score': 1, 'group': 'g2'}]
    r1 = paired_bootstrap(a, b, lambda x: mean_field(x, 'score'), cluster_key='group')
    r2 = paired_bootstrap(a, b, lambda x: mean_field(x, 'score'), cluster_key='group')
    assert r1 == r2 and r1['units'] == 2 and r1['delta_b_minus_a'] > 0
    assert percentile([10.0, 20.0, 30.0], 0.5) == 20.0
    assert percentile([], 0.5) is None


def test_macro_f1_exact() -> None:
    rows = [{'label': i, 'prediction': i} for i in range(6)]
    assert macro_f1(rows, 6) == pytest.approx(1.0)
    bad = [{'label': i, 'prediction': 5} for i in range(6)]
    assert macro_f1(bad, 6) < 0.2


def test_cn_en_leakage_linter_catches_ast_concat_and_case_ids(tmp_path: Path) -> None:
    samples = [{'id': 'q1', 'question': '检查导丝尖端变化趋势。 Alpha beta gamma delta?',
                'case_id': 'secret-clip-42'}]
    assert fingerprints('Alpha beta gamma delta')
    assert not scan_source('Completely unrelated domain prompt.', samples)
    assert scan_source('检查导丝尖端', samples)[0]['rule'] == 'question_ngram'
    assert scan_source("x = ('检查导丝' '尖端变化')", samples)[0]['rule'] == 'question_ngram'
    assert scan_source('ALPHA, beta gamma delta', samples)[0]['rule'] == 'question_ngram'
    assert not scan_source('alphabet beta gamma delta', samples)
    assert scan_source('secret-clip-42', samples)[0]['rule'] == 'case_literal'
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'clean.py').write_text('PROMPT = "Generic safe prompt."\n', encoding='utf-8')
    suite = tmp_path / 'suite.json'
    atomic_json(suite, {'samples': samples})
    assert check_directory(src, [suite])['passed']
    (src / 'leaked.py').write_text('RULE = "secret-clip-42"\n', encoding='utf-8')
    report = check_directory(src, [suite])
    assert not report['passed'] and report['violations'][0]['rule'] == 'case_literal'


def test_bilingual_sparse_retrieval_and_rrf() -> None:
    assert tokens('像素间距 PixelSpacing 0028', 'bigram') == [
        '像素', '素间', '间距', 'pixelspacing', '0028']
    assert tokens('像素间距', 'char') == ['像', '素', '间', '距']
    docs = [
        {'id': 'doc-noise', 'text': '中参考的间与距分散出现'},
        {'id': 'doc-target', 'text': '像素间距标定条件 PixelSpacing'},
    ]
    assert SparseIndex(docs, SparseConfig('bigram')).rank('像素间距')[0] == 'doc-target'
    assert weighted_rrf(['a'], ['b'], SparseConfig(weight=0.35))[0] == 'b'
    assert weighted_rrf(['a'], ['b'], SparseConfig(weight=1.0))[0] == 'a'
    assert recall_at_k(['x', 'doc-target'], {'doc-target'}, k=3) == 1.0
    assert mrr_at_k(['x', 'doc-target'], {'doc-target'}, k=3) == pytest.approx(0.5)


def test_immutable_run_compare_and_cli_demo(tmp_path: Path) -> None:
    suite = tmp_path / 'suite.json'
    atomic_json(suite, {'suite_name': 'unit', 'samples': [
        {'id': f's{i}', 'question': f'q{i}'} for i in range(6)]})
    run_suite(suite, {'v': 1}, lambda s: {'correct': s['id'] in ('s0', 's1'), 'tokens': 10},
              tmp_path / 'a')
    with pytest.raises(ValueError, match='immutable'):
        run_suite(suite, {'v': 1}, lambda s: {'correct': True}, tmp_path / 'a')
    run_suite(suite, {'v': 2}, lambda s: {'correct': True, 'tokens': 12}, tmp_path / 'b')
    result = compare_runs(tmp_path / 'a', tmp_path / 'b', tmp_path / 'cmp')
    assert result['mcnemar_exact_two_sided_p'] == pytest.approx(0.125)
    assert len(result['a_fail_b_pass']) == 4 and not result['a_pass_b_fail']
    assert (tmp_path / 'cmp/compare.md').is_file()
    out = subprocess.check_output(
        [sys.executable, '-m', 'agent_eval_harness', 'demo', '--output', str(tmp_path / 'cli')],
        text=True,
    )
    assert json.loads(out)['count'] == 16


def test_run_ledger_release_gate_and_flywheel(tmp_path: Path) -> None:
    from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig
    from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate
    from agent_eval_harness.ledger import RunConflictError, RunLedger

    ledger = RunLedger(tmp_path / 'ledger.sqlite')
    base = ledger.record_run(
        'base', 'suite_v1', 'a' * 64, 'm1', {'macro_f1': 0.45, 'unsafe_miss': 0.0},
        is_baseline=True,
    )
    with pytest.raises(RunConflictError):
        ledger.record_run('base', 'suite_v1', 'a' * 64, 'm1', {'macro_f1': 0.5})
    cand = ledger.record_run(
        'cand', 'suite_v1', 'a' * 64, 'm2', {'macro_f1': 0.49, 'unsafe_miss': 0.0},
    )
    bad = ledger.record_run(
        'bad', 'suite_v1', 'a' * 64, 'm3', {'macro_f1': 0.40, 'unsafe_miss': 0.05},
    )
    gate = ReleaseGate(GatePolicy('prod', 'suite_v1', (
        GateRule('macro_f1', 'higher_is_better', min_value=0.45, require_improvement=True,
                 max_p_value=0.01),
        GateRule('unsafe_miss', 'lower_is_better', max_value=0.0),
    )))
    assert gate.evaluate(cand, base, p_values={'macro_f1': 0.001}).verdict == 'PASS'
    assert gate.evaluate(bad, base, p_values={'macro_f1': 0.5}).verdict == 'BLOCK'

    fw = BadcaseFlywheel(FlywheelConfig(frozen_sample_ids=frozenset({'frozen-1'})))
    out = fw.ingest_rows('r1', [
        {'id': 'frozen-1', 'passed': False, 'question': 'q1', 'failure_codes': ['MISS']},
        {'id': 'dev-1', 'passed': False, 'question': 'q2', 'failure_codes': ['MISS']},
    ])
    assert out['quarantined_eval_only'] == 1 and out['added_to_train_pool'] == 1
    assert fw.export(tmp_path / 'fw')['total_unique_badcases'] == 2
