"""V9-2 offline protocol, detector and durable state checks."""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any

import pytest

import agent_eval_harness as aeh

SCHEMA = {
    'type': 'object', 'required': ['q', 'limit'], 'additionalProperties': False,
    'properties': {
        'q': {'oneOf': [{'type': 'null'}, {'type': 'string', 'enum': ['a', 'b']}]},
        'limit': {'type': 'integer', 'minimum': 1, 'maximum': 5},
        'x': {'anyOf': [{'type': 'number'}, {'type': 'integer'}, {'type': 'null'}]},
        'options': {'type': 'object', 'additionalProperties': {'type': ['string', 'null']}},
        'choices': {'type': 'array', 'items': {'enum': [1, 2]}},
    },
}
TOOLS = [{'name': 'lookup', 'inputSchema': SCHEMA}]
CALL = {'jsonrpc': '2.0', 'method': 'tools/call', 'id': 0,
        'params': {'name': 'lookup', 'arguments': {'q': None, 'limit': 2}}}
REPLY = {'jsonrpc': '2.0', 'id': 0, 'result': {
    'content': [{'type': 'text', 'text': 'café'}], 'structuredContent': {'value': 7},
    'isError': False, '_meta': {'extra': [1, None]},
}}


def test_package_imports_are_stdlib_only() -> None:
    for path in Path(aeh.__file__).parent.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf8'))):
            if isinstance(node, ast.Import):
                imports = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                imports = [node.module or '']
            else:
                continue
            for module in imports:
                assert module.split('.')[0] in sys.stdlib_module_names | {'agent_eval_harness'}


@pytest.mark.parametrize('suffix', ['json', 'jsonl'])
def test_interleaved_mcp_sha_roundtrip(tmp_path: Path, suffix: str) -> None:
    rows = [
        {'jsonrpc': '2.0', 'id': '0', 'method': 'tools/list'},
        {'jsonrpc': '2.0', 'id': '0', 'result': {'tools': TOOLS}},
        CALL,
        {'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'},
        {'jsonrpc': '2.0', 'id': 7, 'method': 'resources/read', 'params': {'uri': 'data://a'}},
        {'jsonrpc': '2.0', 'id': 8, 'method': 'prompts/get', 'params': {'name': 'caption'}},
        {'jsonrpc': '2.0', 'id': 8, 'result': {'messages': []}},
        {'jsonrpc': '2.0', 'id': 7, 'result': {'contents': []}},
        REPLY,
    ]
    path = tmp_path / f'envelopes.{suffix}'
    path.write_text(json.dumps(rows) if suffix == 'json' else '\n'.join(map(json.dumps, rows)))
    transcript = aeh.parse_mcp_transcript(path)
    assert transcript[-1].method == 'tools/call'
    assert transcript[-1].id == 0
    assert aeh.MCPToolContractValidator(transcript[1].result).validate_call(transcript[2])
    trace = aeh.mcp_transcript_to_trace(transcript, trace_id='t', task_id='s')
    assert trace.succeeded and trace.tool_call_count() == 1
    trace.save(tmp_path / 'trace.json')
    restored = aeh.AgentTrace.load(tmp_path / 'trace.json')
    assert aeh.ReplayEngine().replay_exact(restored).matched
    assert aeh.trace_to_mcp_transcript(restored) == rows
    restored.events[-1].outputs['result']['content'][0]['text'] = 'changed'
    assert not aeh.ReplayEngine().replay_exact(restored).matched
    assert aeh.trace_to_mcp_transcript(trace) == rows


@pytest.mark.parametrize('rows', [
    [], [CALL], [REPLY], [CALL, CALL], [CALL, REPLY, CALL], [CALL, REPLY, REPLY],
    [CALL, {**REPLY, 'id': '0'}], [{**CALL, 'jsonrpc': '1.0'}, REPLY],
    [{**CALL, 'id': True}, REPLY], [{**CALL, 'id': None}], [{**CALL, 'params': []}],
    [{**CALL, 'result': {}}], [CALL, {**REPLY, 'result': {'content': 'oops'}}],
    [CALL, {**REPLY, 'error': {'code': -1, 'message': 'bad'}}],
    [CALL, {'jsonrpc': '2.0', 'id': 0, 'error': {'code': False, 'message': 'bad'}}],
    [CALL, {**REPLY, 'result': {'content': [], 'isError': 1}}],
    [CALL, {**REPLY, 'extra': math.inf}], [CALL, {'jsonrpc': '2.0', 'id': 0}],
])
def test_bad_wire_records(rows: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        aeh.parse_mcp_transcript(rows)


def test_contract_and_json_equality() -> None:
    v = aeh.MCPToolContractValidator(TOOLS)
    for q in ('a', None):
        assert v.validate('lookup', {'q': q, 'limit': 1, 'x': 3, 'options': {'k': None}})
    assert not v.validate('unknown', {})
    for change in ({'limit': 0}, {'limit': True}, {'limit': 6}, {'x': False}, {'q': 'c'},
                   {'q': 0}, {'options': {'k': 1}}, {'extra': 1}, {'choices': [True]}):
        assert not v.validate('lookup', {'q': 'a', 'limit': 5, **change})
    assert not v.validate('lookup', {'limit': 3})
    schema = deepcopy(SCHEMA)
    x = schema['properties']['x']
    x['oneOf'] = x.pop('anyOf')
    assert not aeh.MCPToolContractValidator({'lookup': schema}).validate(
        'lookup', {'q': None, 'limit': 1, 'x': 1},
    )


@pytest.mark.parametrize('kind', sorted(aeh.MCPFaultSpec.supported_types))
def test_native_faults(kind: str) -> None:
    traces = [aeh.mcp_transcript_to_trace([CALL, REPLY], trace_id=str(i), task_id='t')
              for i in range(3)]
    spec = aeh.MCPFaultSpec(kind, target_tool='lookup', params={'code': -32000})
    schedule = aeh.FaultSchedule('campaign', (spec,))
    report = aeh.MCPFaultAdapter.run_fault_campaign(traces, schedule)
    recovered = kind in ('timeout', 'jsonrpc_error')
    silent = kind in ('stale_resource', 'prompt_injection_content')
    assert report.per_fault_type[kind]['n_triggered'] == 3
    assert report.recovery_rate == float(recovered)
    assert report.incorrect_success_rate == float(silent)
    assert report.fault_impact == float(not recovered)
    assert report.mean_extra_calls == float(recovered)
    payload = report.results[0].replayed_events[1].outputs
    assert payload['id'] == 0
    if kind == 'jsonrpc_error':
        assert payload['error']['code'] == -32000
    if kind in ('jsonrpc_error', 'mcp_is_error'):
        messages = aeh.parse_mcp_transcript([CALL, payload])
        assert messages[-1].is_error
        trace = aeh.mcp_transcript_to_trace(messages, trace_id='error', task_id='t')
        assert not trace.succeeded and aeh.ReplayEngine().replay_exact(trace).matched
        assert aeh.trace_to_mcp_transcript(trace) == [CALL, payload]
    assert aeh.ReplayEngine().replay_exact(traces[0]).matched


@pytest.mark.parametrize('method', ['cusum', 'sr'])
def test_mixture_recurrence_and_stationary_null(method: str) -> None:
    cfg = aeh.DriftMonitorConfig(.85, .05, method=method, bet_fractions=(.1, .6), weights=(2, 3))
    monitor = aeh.DriftMonitor(cfg)
    assert monitor.decision().statistic == 0
    m = [0., 0.]
    for i, score in enumerate([1., 0., 1., .7, .5, 1., 1., 0.]):
        for j, bet in enumerate(cfg.lambdas):
            assert 0 < bet < 1 / (1 - cfg.floor)
            increment = 1 + bet * (cfg.floor - score)
            m[j] = increment * (max(1, m[j]) if method == 'cusum' else m[j] + 1)
        assert monitor.observe(str(i), score).statistic == pytest.approx(.4*m[0] + .6*m[1])
    bench = aeh.benchmark_arl_and_detection_delay(cfg, trials=80, horizon=10000,
                                                 drops=(.02, .15, .20))
    assert bench['null']['restricted_mean'] >= cfg.threshold
    for shape in ('abrupt', 'gradual'):
        delays = bench[shape]
        assert delays['0.2']['restricted_mean'] < delays['0.02']['restricted_mean']
        assert delays['0.15']['restricted_mean'] < delays['0.02']['restricted_mean']
    assert bench['abrupt']['0.2']['restricted_mean'] < 100
    assert bench['gradual']['0.15']['restricted_mean'] > bench['abrupt']['0.15']['restricted_mean']


def test_exact_threshold_and_censoring() -> None:
    monitor = aeh.DriftMonitor(aeh.DriftMonitorConfig(.8))
    for i in range(100):
        d = monitor.observe(str(i), .8)
        assert d.alarm == (i == 99)
        assert d.statistic == pytest.approx(i + 1)
    assert monitor.reset_after_alarm().n == 0
    assert monitor.archived_alarms()[0].n == 100
    bench = aeh.benchmark_arl_and_detection_delay(trials=3, horizon=1)
    assert bench['arl0'] is None and bench['null']['right_censored'] == 3


@pytest.mark.parametrize('val', [math.inf, -math.inf, math.nan, True])
def test_invalid_numbers(val: float) -> None:
    cfg = aeh.DriftMonitorConfig(.8)
    for params in ({'baseline_mean': val}, {'alpha_arl': val}, {'delta_tol': val},
                   {'weights': (val,) * 4}, {'bet_fractions': (val,) * 4}):
        with pytest.raises(ValueError):
            replace(cfg, **params)
    m = aeh.DriftMonitor(cfg)
    with pytest.raises(ValueError):
        m.observe('bad', val)
    assert m.decision().n == 0


def test_concurrent_writers_and_reopening(tmp_path: Path) -> None:
    cfg = aeh.DriftMonitorConfig(.8, alpha_arl=.001)
    path = tmp_path / 'monitor.db'
    writers = [aeh.DriftMonitor(cfg, path) for _ in range(2)]

    def write(index: int) -> None:
        for i in range(32):
            writers[index].observe(f'{index}-{i}', .9)
            writers[index].observe('common', .9)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(write, (0, 1)))
    reference = aeh.DriftMonitor(cfg)
    for i in range(65):
        reference.observe(str(i), .9)
    assert all(w.decision() == reference.decision() for w in writers)
    assert writers[0].observe('common', .9).deduplicated
    with pytest.raises(aeh.DuplicateEventConflictError):
        writers[1].observe('common', .8)
    with pytest.raises(aeh.GateFingerprintError):
        aeh.DriftMonitor(replace(cfg, alpha_arl=.2), path)
    assert aeh.DriftMonitor(cfg, path).decision() == reference.decision()
    db = sqlite3.connect(path)
    try:
        assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
    finally:
        db.close()


def test_latch_archive_and_stale_writer(tmp_path: Path) -> None:
    cfg = aeh.DriftMonitorConfig(.8)
    path = tmp_path / 'drift.db'
    m = aeh.DriftMonitor(cfg, path)
    other = aeh.DriftMonitor(cfg, path)
    with pytest.raises(RuntimeError):
        m.reset_after_alarm()
    for i in range(100):
        d = m.observe(str(i), 0)
        if d.alarm:
            break
    assert d.alarm
    with pytest.raises(RuntimeError):
        other.observe('latched', .5)
    assert m.reset_after_alarm(new_baseline_mean=.7).epoch == 2
    with pytest.raises(aeh.GateFingerprintError):
        other.observe('old', .1)
    new = aeh.DriftMonitor(replace(cfg, baseline_mean=.7), path)
    assert new.archived_alarms() == (d,)
    assert new.observe('0', 0).deduplicated and new.decision().n == 0
    assert new.observe('fresh', .8).n == 1


def test_cli_demos() -> None:
    def run(*args: str) -> dict[str, Any]:
        return json.loads(subprocess.check_output([sys.executable, '-m', 'agent_eval_harness',
                                                   *args], text=True))

    mcp = run('mcp-replay-demo')
    assert mcp['matched'] and mcp['roundtrip'] and len(mcp['campaigns']) == 6
    drift = run('drift-monitor-demo', '--trials', '10')
    assert drift['arl0_bound'] == 100 and '0.15' in drift['gradual']


def test_racing_first_opens_and_closed_connections(tmp_path: Path) -> None:
    cfg = aeh.DriftMonitorConfig(.8)
    fd_dir = Path('/proc/self/fd')
    with ThreadPoolExecutor(4) as pool:
        for i in range(8):
            path = tmp_path / f'stream-{i}.db'

            def open_and_write(j: int) -> int:
                return aeh.DriftMonitor(cfg, path).observe(str(j), 1.).n

            assert sorted(pool.map(open_and_write, range(4))) == [1, 2, 3, 4]
    if fd_dir.exists():
        assert not any(p.resolve().parent == tmp_path for p in fd_dir.iterdir())


@pytest.mark.parametrize('schema', [
    {'type': 'bogus'}, {'type': 'object', 'required': 'name'}, {'oneOf': []},
    {'properties': {'x': {'pattern': 'unsupported'}}}, {'minimum': '3'},
])
def test_bad_or_unsupported_schema_fails_closed(schema: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        aeh.MCPToolContractValidator({'lookup': schema})


def test_memory_database_and_malformed_contract_envelopes() -> None:
    monitor = aeh.DriftMonitor(aeh.DriftMonitorConfig(.8), Path(':memory:'))
    assert monitor.observe('a', .7).n == 1
    assert monitor.observe('b', .7).n == 2
    assert monitor.observe('a', .7).deduplicated
    v = aeh.MCPToolContractValidator(TOOLS)
    for override in ({'id': None}, {'id': True}, {'error': {}}, {'jsonrpc': '1.0'}):
        assert not v.validate_call({**CALL, **override})
    with pytest.raises(ValueError):
        aeh.MCPToolContractValidator({'jsonrpc': '2.0', 'id': 1, 'result': {}, 'error': {}})
