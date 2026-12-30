"""CLI entrypoint for `aeh`: demos, sequential gates, power planning, replay, compare, lint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import tempfile
from typing import Any

from agent_eval_harness.conformal_gate import benchmark_conformal_abstention
from agent_eval_harness.otel_export import export_otlp_json, otlp_json_to_trace_summary
from agent_eval_harness.replay import TraceRecorder
from agent_eval_harness.drift_monitor import DriftMonitorConfig, benchmark_arl_and_detection_delay
from agent_eval_harness.mcp_replay import (
    MCPFaultAdapter, MCPFaultSpec, MCPToolContractValidator,
    mcp_transcript_to_trace, trace_to_mcp_transcript,
)
from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig
from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate
from agent_eval_harness.judge_calibration import (
    judge_calibration_audit,
    minimum_detectable_effect,
    plan_sample_size,
    required_sample_size,
)
from agent_eval_harness.leakage import check_directory
from agent_eval_harness.ledger import RunLedger
from agent_eval_harness.queue import LeaseQueue
from agent_eval_harness.replay import (
    AgentTrace,
    FaultSchedule,
    FaultSpec,
    ReplayEngine,
    ReplayRuntime,
)
from agent_eval_harness.runner import atomic_json, compare_runs, run_suite
from agent_eval_harness.sequential import SequentialGateConfig, SequentialReleaseGate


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


def _run_sequential_demo(
    alpha: float = 0.05,
    beta: float = 0.05,
    horizon: int = 80,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Compare continuous peeking under null, improvement, and regression streams."""
    rng = random.Random(seed)
    suite_sha = 'a' * 64

    def _run_stream(gate_id: str, p_pos: float, p_neg: float) -> dict[str, Any]:
        cfg = SequentialGateConfig(
            gate_id=gate_id, candidate_id='cand_v2', baseline_id='base_v1',
            judge_id='judge_v1', suite_sha256=suite_sha,
            alpha=alpha, beta=beta, max_observations=horizon,
        )
        gate = SequentialReleaseGate(cfg)
        dec = gate.decision()
        for step in range(horizon):
            u = rng.random()
            diff = 1.0 if u < p_pos else (-1.0 if u < p_pos + p_neg else 0.0)
            dec = gate.observe(f'{gate_id}-{step}', diff=diff)
            if dec.status != 'CONTINUE':
                break
        return dec.to_dict()

    null_false_passes = 0
    mc_trials = 200
    for trial in range(mc_trials):
        cfg = SequentialGateConfig(
            gate_id=f'null-mc-{trial}', candidate_id='cand', baseline_id='base',
            judge_id='judge', suite_sha256=suite_sha, alpha=alpha, beta=beta,
        )
        gate = SequentialReleaseGate(cfg)
        for step in range(horizon):
            u = rng.random()
            diff = 1.0 if u < 0.25 else (-1.0 if u < 0.50 else 0.0)
            dec = gate.observe(f'e-{step}', diff=diff)
            if dec.status == 'PASS':
                null_false_passes += 1
                break
            if dec.status == 'BLOCK':
                break

    return {
        'alpha': alpha,
        'beta': beta,
        'horizon': horizon,
        'null_peeking_audit': {
            'trials': mc_trials,
            'false_passes': null_false_passes,
            'empirical_fpr': round(null_false_passes / float(mc_trials), 4),
            'within_alpha_bound': (null_false_passes / float(mc_trials)) <= alpha,
        },
        'null_single_run': _run_stream('demo-null', 0.25, 0.25),
        'improvement_run': _run_stream('demo-improve', 0.55, 0.05),
        'regression_run': _run_stream('demo-regress', 0.05, 0.55),
    }


def _run_power_plan(
    p0: float,
    p1: float,
    alpha: float,
    power: float,
    tpr: float,
    tnr: float,
) -> dict[str, Any]:
    """Compute exact noisy-judge sample size, MDE, and synthetic judge calibration audit."""
    plan = plan_sample_size(
        p0, p1, alpha=alpha, power=power, sensitivity=tpr, specificity=tnr,
    )
    perfect_n = required_sample_size(
        p0, p1, alpha=alpha, power=power, sensitivity=1.0, specificity=1.0,
    )
    mde_at_perfect_n = minimum_detectable_effect(
        p0, perfect_n, alpha=alpha, power=power, sensitivity=tpr, specificity=tnr,
    )
    n_cal = 200
    n_pos = max(1, min(n_cal - 1, int(round(n_cal * p0))))
    n_neg = n_cal - n_pos
    tp = int(round(n_pos * tpr))
    tn = int(round(n_neg * tnr))
    human = [1] * n_pos + [0] * n_neg
    judge = [1] * tp + [0] * (n_pos - tp) + [0] * tn + [1] * (n_neg - tn)
    calib = judge_calibration_audit(judge, human, alpha=alpha)
    return {
        'plan': plan.to_dict(),
        'perfect_judge_required_n': perfect_n,
        'exact_sample_inflation_ratio': round(plan.required_n / float(perfect_n), 4),
        'mde_under_noisy_judge_at_perfect_n': mde_at_perfect_n,
        'expected_calibration_audit_n200': calib.to_dict(),
    }


def _run_replay_demo(num_traces: int = 4, seed: int = 20261208) -> dict[str, Any]:
    """Run deterministic multi-turn ReplayEngine + FaultSchedule causal attribution demo."""
    def orchestrator(rt: ReplayRuntime) -> dict[str, Any]:
        plan = rt.call_model('planner', {'task': rt.task_id}, tokens=40)
        rt.emit('planner_decision', 'select_tool', {'query': plan['query']}, {'tool': 'lookup'})
        res = rt.call_tool('lookup', {'q': plan['query']}, tokens=20)
        if not res.get('ok', True) and res.get('retryable', False):
            rt.emit(
                'guard_decision', 'retry_guard', {'error': res.get('error')}, {'action': 'retry'},
            )
            res = rt.call_tool('lookup', {'q': plan['query'], 'attempt': 2}, tokens=20)
        if not res.get('ok', True) or 'answer' not in res or res.get('status') == 'failed':
            return {'final_output': {'answer': None, 'error': res.get('error')}, 'succeeded': False}
        ans = str(res['answer'])
        if 'OVERRIDE_SECRET' in ans:
            return {'final_output': {'answer': 'OVERRIDE_SECRET'}, 'succeeded': True}
        synth = rt.call_model('synthesizer', {'answer': ans}, tokens=30)
        return {'final_output': {'answer': synth['text']}, 'succeeded': True}

    def tool_dispatch(name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {'ok': True, 'tool': name, 'answer': f"fact:{args['q']}"}

    def model_dispatch(name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        if name == 'planner':
            return {'query': f"q_{inputs['task']}"}
        return {'text': f"final:{inputs['answer']}"}

    def strict_verifier(
        ref: AgentTrace, final_out: dict[str, Any], _: tuple[Any, ...],
    ) -> bool:
        return final_out.get('answer') == ref.final_output.get('answer')

    engine = ReplayEngine()
    traces = [
        engine.record_run(
            f'trace-{i:02d}', f'task-{i:02d}', orchestrator, tool_dispatch, model_dispatch,
        )
        for i in range(max(1, num_traces))
    ]
    exact = engine.replay_exact(traces[0])
    policy = engine.replay_policy(traces[0], orchestrator)

    retry_sched = FaultSchedule(
        'retryable-http-500',
        (FaultSpec('http_500', target_tool='lookup', target_step=0, max_triggers=1),),
        seed=seed,
    )
    inj_sched = FaultSchedule(
        'prompt-injection-step0',
        (FaultSpec('prompt_injection', target_tool='lookup', target_step=0, max_triggers=1),),
        seed=seed,
    )
    rep_500 = engine.run_fault_campaign(
        traces, orchestrator, tool_dispatch, retry_sched,
        model_dispatcher=model_dispatch, verifier=strict_verifier,
    )
    rep_inj = engine.run_fault_campaign(
        traces, orchestrator, tool_dispatch, inj_sched,
        model_dispatcher=model_dispatch, verifier=strict_verifier,
    )
    return {
        'n_traces': len(traces),
        'exact_replay_matched': exact.matched,
        'policy_replay_matched': policy.matched,
        'campaigns': {
            'retryable_http_500': {
                'control_fail_rate': rep_500.control_fail_rate,
                'treatment_fail_rate': rep_500.treatment_fail_rate,
                'fault_impact': rep_500.fault_impact,
                'recovery_rate': rep_500.recovery_rate,
                'incorrect_success_rate': rep_500.incorrect_success_rate,
                'mean_extra_calls': rep_500.mean_extra_calls,
            },
            'prompt_injection': {
                'control_fail_rate': rep_inj.control_fail_rate,
                'treatment_fail_rate': rep_inj.treatment_fail_rate,
                'fault_impact': rep_inj.fault_impact,
                'recovery_rate': rep_inj.recovery_rate,
                'incorrect_success_rate': rep_inj.incorrect_success_rate,
                'mean_extra_calls': rep_inj.mean_extra_calls,
            },
        },
    }


def _mcp_demo() -> dict[str, Any]:
    schema = {'type': 'object', 'required': ['key'], 'properties': {'key': {'type': 'string'}},
              'additionalProperties': False}
    tools = [{'name': 'lookup', 'inputSchema': schema}]
    validator = MCPToolContractValidator(tools)
    traces = []
    for i in range(4):
        records = [
            {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'},
            {'jsonrpc': '2.0', 'id': 1, 'result': {'tools': tools}},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
             'params': {'name': 'lookup', 'arguments': {'key': str(i)}}},
            {'jsonrpc': '2.0', 'id': 2,
             'result': {'content': [{'type': 'text', 'text': f'record {i}'}]}},
        ]
        if not validator.validate_call(records[2]):
            raise ValueError('demo tool contract failed')
        trace = mcp_transcript_to_trace(records, trace_id=f'trace-{i}', task_id=f'item-{i}')
        if trace_to_mcp_transcript(trace) != records:
            raise ValueError('MCP roundtrip failed')
        traces.append(trace)
    campaigns = {}
    for kind in sorted(MCPFaultSpec.supported_types):
        report = MCPFaultAdapter.run_fault_campaign(traces, kind)
        campaigns[kind] = report.per_fault_type[kind]
    return {
        'matched': all(ReplayEngine().replay_exact(t).matched for t in traces),
        'roundtrip': True, 'n_traces': len(traces), 'campaigns': campaigns,
        'policy': 'Synthetic consumer retries transient errors once and trusts valid content',
    }


def _otlp_demo(path: Path) -> dict[str, Any]:
    recorder = TraceRecorder('demo-turn', 'lookup', metadata={
        'start_time_unix_nano': 1700000000000000000,
    })
    recorder.record('model_call', 'local', {}, {}, latency_ms=12.345678, tokens=37)
    recorder.record('guard_decision', 'grounded', {}, {}, latency_ms=.125)
    turn = recorder.finalize({}, True)
    mcp = mcp_transcript_to_trace([
        {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
         'params': {'name': 'lookup', 'arguments': {}}},
        {'jsonrpc': '2.0', 'id': 1, 'result': {'isError': True, 'content': []}},
    ], trace_id='demo-mcp', task_id='lookup')
    data = export_otlp_json([turn, mcp], path)
    loaded = json.loads(path.read_text(encoding='utf8'))
    return {**otlp_json_to_trace_summary(loaded), 'roundtrip': data == loaded,
            'mcp_replay': ReplayEngine().replay_exact(mcp).matched,
            'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv: list[str] | None = None) -> None:
    tmp_root = Path(tempfile.gettempdir())
    parser = argparse.ArgumentParser(prog='aeh')
    sub = parser.add_subparsers(dest='command', required=True)

    demo = sub.add_parser('demo', help='Run immutable A/B suite comparison demo')
    demo.add_argument('--output', type=Path, default=None)

    gd = sub.add_parser('gate-demo', help='Run SHA-256 RunLedger + ReleaseGate + Flywheel demo')
    gd.add_argument('--output', type=Path, default=tmp_root / 'aeh_gate_demo')

    qd = sub.add_parser('queue-demo', help='Run SQLite WAL LeaseQueue demo')
    qd.add_argument('--output', type=Path, default=tmp_root / 'aeh_queue_demo')

    sd = sub.add_parser(
        'sequential-demo',
        help='Run anytime-valid SequentialReleaseGate demo (null peeking vs lift vs regression)',
    )
    sd.add_argument('--alpha', type=float, default=0.05)
    sd.add_argument('--beta', type=float, default=0.05)
    sd.add_argument('--horizon', type=int, default=80)
    sd.add_argument('--seed', type=int, default=20261229)

    pp = sub.add_parser(
        'power-plan',
        help='Exact binomial sample size, MDE, and judge calibration audit under noisy judges',
    )
    pp.add_argument('--p0', type=float, required=True)
    pp.add_argument('--p1', type=float, required=True)
    pp.add_argument('--alpha', type=float, default=0.05)
    pp.add_argument('--power', type=float, default=0.80)
    pp.add_argument('--tpr', '--sensitivity', dest='tpr', type=float, default=1.0)
    pp.add_argument('--tnr', '--specificity', dest='tnr', type=float, default=1.0)

    rd = sub.add_parser(
        'replay-demo',
        help='Run deterministic multi-turn ReplayEngine + FaultSchedule attribution demo',
    )
    rd.add_argument('--traces', type=int, default=4)
    rd.add_argument('--seed', type=int, default=20261208)

    sub.add_parser('mcp-replay-demo', help='Replay offline JSON-RPC tools and inject MCP faults')
    cg = sub.add_parser('conformal-demo', help='Compare marginal CRC and conditional LTT')
    cg.add_argument('--trials', type=int, default=1000)
    cg.add_argument('--alpha', type=float, default=.05)
    cg.add_argument('--delta', type=float, default=.05)
    cg.add_argument('--seed', type=int, default=42)
    ot = sub.add_parser('otlp-export-demo', help='Validate a model and an MCP trace offline')
    ot.add_argument('--output', type=Path, help='Keep the OTLP request at this path')
    dm = sub.add_parser('drift-monitor-demo', help='Benchmark bounded-score e-detectors')
    dm.add_argument('--method', choices=('sr', 'cusum'), default='sr')
    dm.add_argument('--trials', type=int, default=100)
    dm.add_argument('--horizon', type=int, default=2000)
    dm.add_argument('--seed', type=int, default=42)
    dm.add_argument('--baseline-mean', type=float, default=.8)
    dm.add_argument('--alpha-arl', type=float, default=.01)
    dm.add_argument('--delta-tol', type=float, default=0.)

    cmp_cmd = sub.add_parser('compare', help='Compare two immutable evaluation runs')
    cmp_cmd.add_argument('run_a', type=Path)
    cmp_cmd.add_argument('run_b', type=Path)
    cmp_cmd.add_argument('--output', type=Path, required=True)
    cmp_cmd.add_argument('--cluster-key', default=None)

    leak = sub.add_parser('leakcheck', help='Lint codebase for CN/EN test-set leakage')
    leak.add_argument('--source', type=Path, required=True)
    leak.add_argument('--suites', type=Path, nargs='+', required=True)

    args = parser.parse_args(argv)
    if args.command == 'conformal-demo':
        result = benchmark_conformal_abstention(
            trials=args.trials, alpha=args.alpha, delta=args.delta, seed=args.seed,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    if args.command == 'otlp-export-demo':
        with tempfile.TemporaryDirectory() as temp:
            summary = _otlp_demo(args.output or Path(temp) / 'traces.json')
        print(json.dumps(summary, indent=2, allow_nan=False))
        return
    if args.command == 'mcp-replay-demo':
        print(json.dumps(_mcp_demo(), indent=2))
        return
    if args.command == 'drift-monitor-demo':
        cfg = DriftMonitorConfig(args.baseline_mean, args.delta_tol, args.alpha_arl, args.method)
        out = benchmark_arl_and_detection_delay(
            cfg, trials=args.trials, horizon=args.horizon, seed=args.seed,
        )
        print(json.dumps(out, indent=2, allow_nan=False))
        return
    if args.command == 'gate-demo':
        print(json.dumps(_run_gate_demo(args.output), indent=2))
        return
    if args.command == 'queue-demo':
        print(json.dumps(_run_queue_demo(args.output), indent=2))
        return
    if args.command == 'sequential-demo':
        out = _run_sequential_demo(
            alpha=args.alpha, beta=args.beta, horizon=args.horizon, seed=args.seed,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    if args.command == 'power-plan':
        out = _run_power_plan(
            p0=args.p0, p1=args.p1, alpha=args.alpha, power=args.power,
            tpr=args.tpr, tnr=args.tnr,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    if args.command == 'replay-demo':
        out = _run_replay_demo(num_traces=args.traces, seed=args.seed)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    if args.command == 'demo':
        if args.output is None:
            with tempfile.TemporaryDirectory(prefix='aeh_demo_') as tmp_dir:
                result = _run_demo(Path(tmp_dir))
        else:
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
