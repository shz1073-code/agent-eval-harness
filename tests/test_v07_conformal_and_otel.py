"""Finite-sample risk checks and offline OTLP wire-format regression tests."""
from __future__ import annotations

import ast
from copy import deepcopy
import itertools
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

import agent_eval_harness as aeh

Config = aeh.ConformalCalibrationConfig
Gate = aeh.ConformalAbstentionGate


def test_every_import_is_stdlib_or_local() -> None:
    for path in Path(aeh.__file__).parent.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or '']
            else:
                continue
            for name in names:
                assert name.split('.')[0] in sys.stdlib_module_names | {'agent_eval_harness'}


def test_crc_tied_scores_and_fingerprint() -> None:
    pairs = [(3., 0.), (2., .5), (2., 1.), (1., 0.)]
    gate = Gate.calibrate(pairs, Config(alpha=.35))
    assert gate.calibration.threshold == 3
    assert gate.calibration.coverage == .25
    assert gate.calibration.crc_upper == .2
    assert gate.decide(3).action == 'ANSWER'
    assert gate.decide(2).action == 'ABSTAIN'
    assert gate.decide(2).risk_bound == .35
    assert Gate.calibrate(reversed(pairs), gate.config) == gate
    assert len(gate.calibration_sha256) == 64
    data = json.loads(json.dumps(gate.to_dict(), allow_nan=False))
    assert Gate.from_dict(data) == gate
    data['calibration']['threshold'] = 1.
    with pytest.raises(ValueError, match='fingerprint'):
        Gate.from_dict(data)
    fit = Gate.calibrate(pairs, Config(alpha=.5, thresholds=(2., 3.)))
    assert fit.calibration.threshold == 2.
    assert fit.calibration.crc_upper == .5
    assert fit.calibration.empirical_risk == .375


def test_crc_finite_exchangeable_leave_one_out() -> None:
    # Conditional on this unordered multiset every held-out index is equally likely.
    for losses in itertools.product([0., .5, 2.], repeat=5):
        pairs = list(zip([.1, .2, .2, .3, .4], losses))
        for alpha in (.1, .4, .8):
            config = Config(alpha=alpha, loss_bound=2)
            total = 0.
            for i, (s, loss) in enumerate(pairs):
                gate = Gate.calibrate(pairs[:i] + pairs[i + 1:], config)
                total += loss * (gate.decide(s).action == 'ANSWER')
            assert total / 5 <= alpha


@pytest.mark.parametrize('kwargs', [
    {'loss_bound': 0.}, {'alpha': math.nan}, {'delta': 0.}, {'mode': 'ltt'},
    {'thresholds': (math.inf,)}, {'correction': 'none'}, {'mode': 'bad'},
])
def test_config_errors(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_fails_closed() -> None:
    for rows in ([], [(math.nan, 0.)], [(1., -1.)], [(0., math.inf)], [(1., 1.1)]):
        with pytest.raises(ValueError):
            Gate.calibrate(rows)
    for cfg in (Config(), Config(mode='ltt', thresholds=(0., 2.))):
        gate = Gate.calibrate([(1., False)], cfg)
        assert gate.calibration.threshold is None
        assert gate.decide(1e90).action == 'ABSTAIN'
        with pytest.raises(ValueError):
            gate.decide(math.nan)
        assert Gate.from_dict(json.loads(json.dumps(gate.to_dict()))) == gate


def test_ltt_binomial_fixed_sequence_and_bonferroni() -> None:
    pairs = [(3., 1.)] + [(2., 0.)] * 99
    fixed = Config(.1, mode='ltt', thresholds=(2., 3.))
    assert Gate.calibrate(pairs, fixed).calibration.p_values == ((3., 1.),)
    bon = Config(.1, mode='ltt', thresholds=(2., 3.), correction='bonferroni')
    gate = Gate.calibrate(pairs, bon)
    assert gate.calibration.certified == (2.,)
    assert gate.calibration.empirical_risk == .01
    expected = .9 ** 100 + 10 * .9 ** 99
    assert gate.calibration.p_values[-1][1] == pytest.approx(expected)
    assert Gate.from_dict(json.loads(json.dumps(gate.to_dict()))) == gate
    with pytest.raises(ValueError, match='binary'):
        Gate.calibrate([(3., .2)], bon)
    hb = Config(.2, 'ltt', thresholds=(0.,), test='hoeffding_bentkus')
    assert Gate.calibrate([(1., .02)] * 100, hb).decide(1.).action == 'ANSWER'
    assert Gate.calibrate([(1., .25)] * 100, hb).decide(1.).action == 'ABSTAIN'


@pytest.mark.parametrize('alpha', [.05, .10])
def test_exact_population_risks_over_random_fits(alpha: float) -> None:
    result = aeh.benchmark_conformal_abstention(alpha=alpha, sizes=(100,), trials=1000)
    row = result['sizes']['100']
    assert row['crc']['exchangeable']['marginal_risk'] <= alpha
    ltt = row['ltt']['exchangeable']
    assert ltt['any_unsafe_certification_rate'] <= .05
    assert 0 < ltt['coverage'] < 1
    assert row['crc']['combined']['marginal_risk'] > alpha
    assert row['crc']['covariate']['coverage'] < row['crc']['exchangeable']['coverage']
    assert row['ltt']['combined']['any_unsafe_certification_rate'] > .05
    assert result['monitor']['first_alarm_after_shift'] > 0
    assert row['crc']['recalibrated']['marginal_risk'] <= alpha


def _turn() -> aeh.AgentTrace:
    rec = aeh.TraceRecorder('turn', 'task', metadata={'start_time_unix_nano': 123456789})
    rec.record('model_call', 'tiny', {'prompt': 'do not export'}, {}, tokens=12,
               latency_ms=1.234567, metadata={'output_tokens': 8})
    rec.record('tool_invocation', 'lookup', {}, {}, latency_ms=.000002, status='timeout')
    return rec.finalize({}, False)


def _spans(data: dict[str, Any]) -> list[dict[str, Any]]:
    return data['resourceSpans'][0]['scopeSpans'][0]['spans']


def test_otlp_types_and_duration() -> None:
    attrs = {'count': 3, 'enabled': True, 'ratio': .5, 'tags': ['one', {'raw': b'x'}]}
    payload = aeh.trace_to_otlp_json(_turn(), resource_attributes=attrs)
    assert aeh.validate_otlp_payload(payload)
    assert payload == aeh.trace_to_otlp_json(_turn(), resource_attributes=attrs)
    assert 'do not export' not in json.dumps(payload)
    root, model, tool = _spans(payload)
    assert re.fullmatch('[0-9a-f]{32}', root['traceId'])
    assert re.fullmatch('[0-9a-f]{16}', root['spanId'])
    assert model['parentSpanId'] == tool['parentSpanId'] == root['spanId']
    assert root['startTimeUnixNano'] == '123456789'
    assert root['endTimeUnixNano'] == tool['endTimeUnixNano'] == '124691358'
    assert tool['startTimeUnixNano'] == model['endTimeUnixNano']
    assert tool['status']['code'] == 2 and model['status']['code'] == 1
    summary = aeh.otlp_json_to_trace_summary(payload)
    assert summary['total_latency_ns'] == 1234569
    assert summary['total_tokens'] == 12 and summary['output_tokens'] == 8
    assert summary['error_count'] == 2 and summary['step_errors'] == 1


def test_mcp_and_atomic_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trace = aeh.mcp_transcript_to_trace([
        {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'lookup'}},
        {'jsonrpc': '2.0', 'id': 1, 'result': {'content': [], 'isError': True}},
    ], trace_id='mcp', task_id='t')
    path = tmp_path / 'data' / 'otlp.json'
    exported = aeh.export_otlp_json([trace, _turn()], path)
    assert exported == json.loads(path.read_text())
    assert 'gen_ai.tool.name' in json.dumps(exported)
    assert aeh.otlp_json_to_trace_summary(exported)['span_count'] == 6
    assert _spans(exported)[-1]['status']['code'] == 2
    before = path.read_bytes()
    with pytest.raises(ValueError):
        aeh.export_otlp_json([trace], path, resource_attributes={'x': math.nan})

    def fail(*args: Any) -> None:
        raise OSError('simulated rename failure')

    monkeypatch.setattr(os, 'replace', fail)
    with pytest.raises(OSError):
        aeh.export_otlp_json([trace], path)
    assert path.read_bytes() == before and list(path.parent.iterdir()) == [path]


def test_id_graph_and_wire_rejections() -> None:
    original = aeh.trace_to_otlp_json(_turn())
    for field, v in [
        ('traceId', '0' * 32), ('spanId', 'g' * 16), ('parentSpanId', '1' * 16),
        ('startTimeUnixNano', 123), ('endTimeUnixNano', '1'), ('status', {'code': True}),
        ('attributes', [{'key': 'k', 'value': {'intValue': 7}}]),
        ('attributes', [{'key': 'k', 'value': {'intValue': '4', 'boolValue': False}}]),
        ('attributes', [{'key': 'k', 'value': {'doubleValue': math.nan}}]),
        ('attributes', [{'key': 'k', 'value': {'bad': 1}}]),
    ]:
        data = deepcopy(original)
        _spans(data)[1][field] = v
        with pytest.raises(ValueError):
            aeh.validate_otlp_payload(data)
    _, a, b = _spans(original)
    a['parentSpanId'], b['parentSpanId'] = b['spanId'], a['spanId']
    with pytest.raises(ValueError, match='cycle'):
        aeh.validate_otlp_payload(original)


def test_offline_clis(tmp_path: Path) -> None:
    def run(*args: str) -> dict[str, Any]:
        # Source CI also checks stdlib-only execution. Installed wheels require site.
        flags = ['-S'] if Path('agent_eval_harness/__init__.py').exists() else []
        cmd = [sys.executable, *flags, '-m', 'agent_eval_harness', *args]
        return json.loads(subprocess.check_output(cmd, text=True))

    assert run('conformal-demo', '--trials', '5')['trials'] == 5
    path = tmp_path / 'demo.json'
    result = run('otlp-export-demo', '--output', str(path))
    assert result['roundtrip'] and result['mcp_replay']
    assert aeh.validate_otlp_payload(json.loads(path.read_text()))


def test_zero_budget_subnormal_bound() -> None:
    gate = Gate.calibrate([(1., 0.)], Config(alpha=0., loss_bound=5e-324))
    assert gate.decide(1.).action == 'ABSTAIN'


def test_absolute_event_times_out_of_recording_order() -> None:
    rec = aeh.TraceRecorder('parallel', 'task')
    for start in (300, 100):
        rec.record('model_call', 'local', {}, {}, latency_ms=.001,
                   metadata={'start_time_unix_nano': start})
    summary = aeh.otlp_json_to_trace_summary(aeh.trace_to_otlp_json(rec.finalize({}, True)))
    assert summary['total_latency_ns'] == 1200
