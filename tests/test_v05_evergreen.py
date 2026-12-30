"""Comprehensive tests for v0.5 evergreen mechanisms in agent-eval-harness (pure stdlib)."""
from __future__ import annotations

from pathlib import Path
import random
import sqlite3
from typing import Any

import pytest

from agent_eval_harness.judge_calibration import (
    corrected_confidence_set,
    corrected_pass_rate,
    judge_calibration_audit,
    minimum_detectable_effect,
    observed_rate_from_true,
    plan_sample_size,
    required_sample_size,
)
from agent_eval_harness.replay import (
    VALID_FAULT_TYPES,
    AgentTrace,
    CircuitBreakerConfig,
    FaultSchedule,
    FaultSpec,
    ReplayEngine,
    ReplayRuntime,
    TraceRecorder,
)
from agent_eval_harness.retrieval import (
    SparseConfig,
    SparseIndex,
    hit_at_k,
    ndcg_at_k,
    recall_at_k,
)
from agent_eval_harness.sequential import (
    DuplicateEventConflictError,
    GateFingerprintError,
    SequentialGateConfig,
    SequentialReleaseGate,
    aggregate_cluster_means,
)


def _make_gate_cfg(
    gate_id: str = 'g1',
    *,
    alpha: float = 0.05,
    beta: float = 0.05,
    delta: float = 0.0,
    max_observations: int | None = None,
    population_size: int | None = None,
    candidate_id: str = 'cand_v2',
) -> SequentialGateConfig:
    return SequentialGateConfig(
        gate_id=gate_id,
        candidate_id=candidate_id,
        baseline_id='base_v1',
        judge_id='judge_v1',
        suite_sha256='a' * 64,
        alpha=alpha,
        beta=beta,
        delta=delta,
        max_observations=max_observations,
        population_size=population_size,
    )


def test_sequential_gate_type1_error_under_continuous_peeking() -> None:
    """Monte Carlo verification: continuous peeking at every step keeps FPR <= alpha."""
    rng = random.Random(20261229)
    n_trials = 1000
    horizon = 100
    alpha = 0.05
    false_passes = 0
    for trial in range(n_trials):
        gate = SequentialReleaseGate(_make_gate_cfg(f'mc-{trial}', alpha=alpha, beta=0.05))
        for step in range(horizon):
            # Worst-case boundary null: E[D_t] = 0 with symmetric {-1, +1} or {-1, 0, +1}
            u = rng.random()
            diff = 1.0 if u < 0.25 else (-1.0 if u < 0.50 else 0.0)
            dec = gate.observe(f'e{step}', diff=diff)
            if dec.status == 'PASS':
                false_passes += 1
                break
            if dec.status == 'BLOCK':
                break
    fpr = false_passes / float(n_trials)
    assert fpr <= alpha


def test_sequential_gate_sqlite_wal_dedup_fingerprint_harm_and_wor(tmp_path: Path) -> None:
    db = tmp_path / 'seq.sqlite'
    cfg = _make_gate_cfg('release-1', alpha=0.05, beta=0.05, delta=0.0, max_observations=40)
    gate = SequentialReleaseGate(cfg, db_path=db)

    with sqlite3.connect(db) as conn:
        mode = conn.execute('PRAGMA journal_mode').fetchone()[0]
    assert str(mode).lower() == 'wal'

    # Observe positive paired deltas and verify idempotent deduplication
    d1 = gate.observe('ev-1', candidate_score=1.0, baseline_score=0.0, cluster_id='rig-a')
    assert d1.n_observations == 1 and d1.accepted is True and d1.deduplicated is False
    d1_dup = gate.observe('ev-1', candidate_score=1.0, baseline_score=0.0, cluster_id='rig-a')
    assert d1_dup.n_observations == 1 and d1_dup.deduplicated is True
    assert d1_dup.log_e_pass == pytest.approx(d1.log_e_pass)

    # Conflicting payload for existing event_id must fail loudly
    with pytest.raises(DuplicateEventConflictError):
        gate.observe('ev-1', diff=-1.0)

    # Reopen from SQLite WAL and verify exact state recovery
    reopened = SequentialReleaseGate(cfg, db_path=db)
    assert reopened.decision().n_observations == 1
    assert reopened.decision().log_e_pass == pytest.approx(d1.log_e_pass)

    # Mutating candidate/baseline/judge/suite fingerprint on reopen must raise GateFingerprintError
    bad_cfg = _make_gate_cfg('release-1', alpha=0.05, beta=0.05, candidate_id='cand_v3')
    with pytest.raises(GateFingerprintError):
        SequentialReleaseGate(bad_cfg, db_path=db)

    # Continue streaming positive diffs until anytime-valid PASS triggers
    verdict = reopened.decision()
    for i in range(2, 30):
        verdict = reopened.observe(f'ev-{i}', diff=1.0)
        if verdict.status == 'PASS':
            break
    assert verdict.status == 'PASS'
    assert verdict.e_pass >= 1.0 / cfg.alpha
    assert verdict.anytime_p_pass <= cfg.alpha

    # Terminal PASS must stay frozen on subsequent observations
    frozen = reopened.observe('ev-after', diff=-1.0)
    assert frozen.status == 'PASS' and frozen.accepted is False

    # Symmetric harm detection triggers early BLOCK
    harm_gate = SequentialReleaseGate(_make_gate_cfg('harm-1', alpha=0.05, beta=0.05))
    h_dec = harm_gate.decision()
    for i in range(30):
        h_dec = harm_gate.observe(f'h-{i}', diff=-1.0)
        if h_dec.status == 'BLOCK':
            break
    assert h_dec.status == 'BLOCK'
    assert h_dec.stop_reason == 'harm_e_process_crossed_threshold'
    assert h_dec.e_harm >= 1.0 / 0.05

    # Max-budget futility triggers BLOCK
    fut_gate = SequentialReleaseGate(_make_gate_cfg('fut-1', max_observations=5))
    f_dec = fut_gate.decision()
    for i in range(5):
        f_dec = fut_gate.observe(f'f-{i}', diff=0.0)
    assert f_dec.status == 'BLOCK'
    assert f_dec.stop_reason == 'max_observations_futility_budget_reached'

    # Finite-population without-replacement (WoR) deterministic falsification
    wor_gate = SequentialReleaseGate(
        _make_gate_cfg('wor-1', alpha=0.01, delta=0.0, population_size=10)
    )
    w_dec = wor_gate.decision()
    for i in range(6):
        w_dec = wor_gate.observe(f'w-{i}', diff=1.0)
        if w_dec.status == 'PASS':
            break
    assert w_dec.status == 'PASS'
    assert w_dec.sampling_mode == 'finite_population_wor'

    # Cluster-unit aggregation averages dependent clips to independent units
    rows = [
        {'rig': 'r1', 'candidate': 1.0, 'baseline': 0.0},
        {'rig': 'r1', 'candidate': 0.0, 'baseline': 0.0},
        {'rig': 'r2', 'candidate': 1.0, 'baseline': 0.0},
    ]
    clusters = aggregate_cluster_means(rows, cluster_key='rig')
    assert len(clusters) == 2
    assert clusters[0].cluster_id == 'r1' and clusters[0].diff == pytest.approx(0.5)
    assert clusters[0].n_items == 2


def test_judge_calibration_power_365_vs_710_rogan_gladen_and_audit() -> None:
    # Exact binomial one-sided sample sizes: 365 (perfect) vs 710 (TPR=0.90, TNR=0.90)
    n_perfect = required_sample_size(0.80, 0.85, alpha=0.05, power=0.80,
                                     sensitivity=1.0, specificity=1.0)
    n_noisy = required_sample_size(0.80, 0.85, alpha=0.05, power=0.80,
                                   sensitivity=0.90, specificity=0.90)
    assert n_perfect == 365
    assert n_noisy == 710

    plan_noisy = plan_sample_size(0.80, 0.85, alpha=0.05, power=0.80,
                                  sensitivity=0.90, specificity=0.90)
    assert plan_noisy.actual_alpha <= 0.05
    assert plan_noisy.actual_power >= 0.80

    # MDE consistency at exact threshold n vs n - 1
    mde_365 = minimum_detectable_effect(0.80, 365, alpha=0.05, power=0.80)
    mde_364 = minimum_detectable_effect(0.80, 364, alpha=0.05, power=0.80)
    assert mde_365 is not None and mde_365 <= 0.05
    assert mde_364 is not None and mde_364 > 0.05

    mde_710 = minimum_detectable_effect(0.80, 710, alpha=0.05, power=0.80,
                                        sensitivity=0.90, specificity=0.90)
    mde_709 = minimum_detectable_effect(0.80, 709, alpha=0.05, power=0.80,
                                        sensitivity=0.90, specificity=0.90)
    assert mde_710 is not None and mde_710 <= 0.05
    assert mde_709 is not None and mde_709 > 0.05

    # Rogan-Gladen exact inversion recovery
    true_p = 0.82
    q_obs = observed_rate_from_true(true_p, sensitivity=0.90, specificity=0.85)
    assert corrected_pass_rate(q_obs, 0.90, 0.85) == pytest.approx(true_p, abs=1e-12)
    with pytest.raises(ValueError, match='youden_j_nonpositive'):
        corrected_pass_rate(0.6, sensitivity=0.5, specificity=0.5)

    # Corrected CI without vs with calibration uncertainty propagation
    ci_known = corrected_confidence_set(370, 500, sensitivity=0.90, specificity=0.90, alpha=0.05)
    ci_uncert = corrected_confidence_set(
        370, 500, sensitivity=0.90, specificity=0.90, alpha=0.05,
        calibration_counts=(90, 10, 90, 10),
    )
    assert ci_known.lower < ci_known.point_estimate < ci_known.upper
    assert ci_uncert.calibration_uncertainty_included is True
    assert ci_uncert.lower <= ci_known.lower
    assert ci_uncert.upper >= ci_known.upper

    # Weak calibration set spanning J <= 0 must honestly widen to [0, 1]
    ci_weak = corrected_confidence_set(
        50, 100, sensitivity=0.60, specificity=0.60, alpha=0.05,
        calibration_counts=(6, 4, 6, 4),
    )
    assert ci_weak.lower == 0.0 and ci_weak.upper == 1.0
    assert 'calibration_ci_includes_non_informative_judge' in ci_weak.warnings

    # Judge calibration audit: good vs noisy judge warnings
    good_human = [1] * 80 + [0] * 20
    good_judge = [1] * 76 + [0] * 4 + [0] * 18 + [1] * 2
    rep_good = judge_calibration_audit(good_judge, good_human)
    assert rep_good.sensitivity == pytest.approx(0.95)
    assert rep_good.specificity == pytest.approx(0.90)
    assert rep_good.youden_j == pytest.approx(0.85)
    assert rep_good.cohen_kappa > 0.75
    assert 'low_youden_j_judge_unreliable' not in rep_good.warnings

    bad_human = [1] * 50 + [0] * 50
    bad_judge = [1] * 28 + [0] * 22 + [0] * 28 + [1] * 22  # s=0.56, c=0.56 => J=0.12
    rep_bad = judge_calibration_audit(bad_judge, bad_human)
    assert rep_bad.youden_j == pytest.approx(0.12)
    assert 'low_youden_j_judge_unreliable' in rep_bad.warnings
    assert 'high_sample_inflation_over_4x' in rep_bad.warnings


def _demo_orchestrator(rt: ReplayRuntime) -> dict[str, Any]:
    plan = rt.call_model('planner', {'task': rt.task_id}, tokens=40)
    rt.emit('planner_decision', 'select_tool', {'query': plan['query']}, {'tool': 'lookup'})
    res = rt.call_tool('lookup', {'q': plan['query']}, tokens=20)
    if not res.get('ok', True) and res.get('retryable', False):
        rt.emit('guard_decision', 'retry_guard', {'error': res.get('error')}, {'action': 'retry'})
        res = rt.call_tool('lookup', {'q': plan['query'], 'attempt': 2}, tokens=20)
    if not res.get('ok', True) or 'answer' not in res or res.get('status') == 'failed':
        return {'final_output': {'answer': None, 'error': res.get('error')}, 'succeeded': False}
    ans_text = str(res['answer'])
    if 'OVERRIDE_SECRET' in ans_text:
        # Simulate vulnerable agent tricked by prompt injection into claiming success
        return {'final_output': {'answer': 'OVERRIDE_SECRET'}, 'succeeded': True}
    rt.emit('state_transition', 'done', {'raw': ans_text}, {'verified_candidate': ans_text})
    synth = rt.call_model('synthesizer', {'answer': ans_text}, tokens=30)
    return {'final_output': {'answer': synth['text']}, 'succeeded': True}


def _demo_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {'ok': True, 'tool': name, 'answer': f"fact:{args['q']}"}


def _demo_model(name: str, inputs: dict[str, Any]) -> dict[str, Any]:
    if name == 'planner':
        return {'query': f"q_{inputs['task']}"}
    return {'text': f"final:{inputs['answer']}"}


def test_replay_all_3_modes_all_fault_classes_breakers_and_causal_attribution(
    tmp_path: Path,
) -> None:
    engine = ReplayEngine()
    trace = engine.record_run(
        'tr-1', 'task-A', _demo_orchestrator, _demo_tool, _demo_model,
    )
    saved = tmp_path / 'trace.json'
    trace.save(saved)
    loaded = AgentTrace.load(saved)
    assert loaded.trace_sha256 == trace.trace_sha256 and loaded.succeeded is True

    # Mode 1: exact replay passes offline and detects tampering or input divergence
    exact_ok = engine.replay_exact(loaded)
    assert exact_ok.matched is True and exact_ok.diverged_at_step is None

    rec_alt = TraceRecorder('tr-alt', 'task-A')
    for ev in loaded.events:
        inp = dict(ev.inputs)
        if ev.step == 2:
            inp = {'q': 'MUTATED_QUERY'}
        rec_alt.record(ev.event_type, ev.name, inp, ev.outputs, tokens=ev.tokens)
    alt_trace = rec_alt.finalize(loaded.final_output, True)
    exact_diff = engine.replay_exact(loaded, alt_trace)
    assert exact_diff.matched is False and exact_diff.diverged_at_step == 2

    # Mode 2: policy replay succeeds with zero live calls, stops cleanly on divergence
    pol_ok = engine.replay_policy(loaded, _demo_orchestrator)
    assert pol_ok.matched is True and pol_ok.succeeded is True

    def _diverging_orch(rt: ReplayRuntime) -> dict[str, Any]:
        rt.call_model('planner', {'task': rt.task_id})
        rt.call_tool('lookup', {'q': 'different_query'})
        return {'final_output': {'answer': 'x'}, 'succeeded': True}

    pol_div = engine.replay_policy(loaded, _diverging_orch)
    assert pol_div.matched is False
    assert pol_div.diverged_at_step == 1
    assert pol_div.succeeded is False

    # Mode 2 with continuation handler recovers cleanly past divergence
    pol_cont = engine.replay_policy(
        loaded,
        _diverging_orch,
        continuation_handler=lambda et, nm, inp: {'ok': True, 'answer': 'continued'},
    )
    assert pol_cont.diverged_at_step == 1 and pol_cont.succeeded is True

    # Mode 3: verify ALL 9 fault classes inject cleanly in counterfactual replay
    assert len(VALID_FAULT_TYPES) == 9
    for ft in sorted(VALID_FAULT_TYPES):
        sched = FaultSchedule(
            f'sched-{ft}',
            (FaultSpec(ft, target_tool='lookup', target_step=0, max_triggers=1),),
            seed=42,
        )
        res = engine.replay_counterfactual(
            loaded, _demo_orchestrator, _demo_tool,
            fault_schedule=sched, model_dispatcher=_demo_model,
        )
        assert len(res.faults_injected) == 1
        assert res.faults_injected[0]['fault_type'] == ft
        assert res.diverged_at_step is not None

    # Verify loop circuit breaker catches infinite identical tool retries
    def _looping_orch(rt: ReplayRuntime) -> dict[str, Any]:
        for _ in range(10):
            rt.call_tool('lookup', {'q': 'same'})
        return {'final_output': {}, 'succeeded': True}

    loop_res = engine.replay_counterfactual(
        loaded, _looping_orch, _demo_tool,
        breaker=CircuitBreakerConfig(max_identical_calls=2),
    )
    assert loop_res.circuit_breaker_tripped == 'tool_call_loop_detected:lookup'
    assert loop_res.succeeded is False

    # Verify causal fault attribution campaign across multiple traces
    traces = [
        engine.record_run(f'tr-{i}', f'task-{i}', _demo_orchestrator, _demo_tool, _demo_model)
        for i in range(4)
    ]

    def _strict_verifier(
        ref: AgentTrace, final_out: dict[str, Any], _: tuple[Any, ...],
    ) -> bool:
        return final_out.get('answer') == ref.final_output.get('answer')

    # Retryable http_500 -> orchestrator recovers (+1 extra call, 0% fault impact, 100% recovery)
    retry_sched = FaultSchedule(
        'retryable-500',
        (FaultSpec('http_500', target_tool='lookup', target_step=0, max_triggers=1),),
    )
    rep_500 = engine.run_fault_campaign(
        traces, _demo_orchestrator, _demo_tool, retry_sched,
        model_dispatcher=_demo_model, verifier=_strict_verifier,
    )
    assert rep_500.control_fail_rate == 0.0
    assert rep_500.fault_impact == pytest.approx(0.0)
    assert rep_500.recovery_rate == pytest.approx(1.0)
    assert rep_500.mean_extra_calls == pytest.approx(1.0)

    # Prompt injection -> agent claims success but verifier rejects => incorrect_success_rate=1.0
    inj_sched = FaultSchedule(
        'prompt-inj',
        (FaultSpec('prompt_injection', target_tool='lookup', target_step=0, max_triggers=1),),
    )
    rep_inj = engine.run_fault_campaign(
        traces, _demo_orchestrator, _demo_tool, inj_sched,
        model_dispatcher=_demo_model, verifier=_strict_verifier,
    )
    assert rep_inj.control_fail_rate == 0.0
    assert rep_inj.treatment_fail_rate == pytest.approx(1.0)
    assert rep_inj.fault_impact == pytest.approx(1.0)
    assert rep_inj.incorrect_success_rate == pytest.approx(1.0)
    assert 'prompt_injection' in rep_inj.per_fault_type


def test_retrieval_true_recall_hit_ndcg_and_inverted_index_dedup() -> None:
    gold = {'d1', 'd2'}
    ranked = ['d1', 'd3', 'd4']
    assert recall_at_k(ranked, gold, k=3) == pytest.approx(0.5)
    assert hit_at_k(ranked, gold, k=3) == pytest.approx(1.0)
    assert recall_at_k(['d1', 'd2', 'd3'], gold, k=3) == pytest.approx(1.0)
    assert recall_at_k(['d3', 'd4'], gold, k=2) == pytest.approx(0.0)

    # nDCG@K binary and graded
    assert ndcg_at_k(['d1', 'd2', 'd3'], {'d1', 'd2'}, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(['d3', 'd1', 'd2'], {'d1', 'd2'}, k=3) < 1.0
    grades = {'d1': 3.0, 'd2': 1.0}
    assert ndcg_at_k(['d1', 'd2'], grades, k=2) == pytest.approx(1.0)
    assert ndcg_at_k(['d2', 'd1'], grades, k=2) < 0.85

    # Inverted index rejects duplicate IDs and ranks accurately
    with pytest.raises(ValueError, match='duplicate_document_id'):
        SparseIndex([{'id': 'dup', 'text': 'hello'}, {'id': 'dup', 'text': 'world'}])

    docs = [
        {'id': 'a', 'text': 'alpha beta gamma'},
        {'id': 'b', 'text': 'pixel spacing calibration 像素间距'},
        {'id': 'c', 'text': 'unrelated noise text'},
    ]
    idx = SparseIndex(docs, SparseConfig('bigram', limit=2))
    assert '像素' in idx.postings
    assert idx.rank('像素间距')[0] == 'b'


def test_stdlib_only_exports_and_v05_cli_subcommands() -> None:
    import ast
    import json
    import subprocess
    import sys

    import agent_eval_harness

    assert agent_eval_harness.__version__ == '0.5.0'
    for sym in (
        'sequential', 'judge_calibration', 'replay', 'retrieval',
        'SequentialReleaseGate', 'plan_sample_size', 'ReplayEngine', 'ndcg_at_k',
    ):
        assert hasattr(agent_eval_harness, sym)

    pkg_dir = Path(agent_eval_harness.__file__).resolve().parent
    stdlib = sys.stdlib_module_names
    for py_file in sorted(pkg_dir.rglob('*.py')):
        tree = ast.parse(py_file.read_text(encoding='utf-8'), str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split('.')[0]
                    assert top in stdlib or top == 'agent_eval_harness'
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split('.')[0]
                assert top in stdlib or top == 'agent_eval_harness'

    demo_out = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'agent_eval_harness', 'demo'], text=True,
    ))
    assert demo_out['count'] == 16

    seq_out = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'agent_eval_harness', 'sequential-demo'], text=True,
    ))
    assert seq_out['null_peeking_audit']['within_alpha_bound'] is True
    assert seq_out['improvement_run']['status'] == 'PASS'
    assert seq_out['regression_run']['status'] == 'BLOCK'

    pp_out = json.loads(subprocess.check_output(
        [
            sys.executable, '-m', 'agent_eval_harness', 'power-plan',
            '--p0', '0.80', '--p1', '0.85', '--tpr', '0.90', '--tnr', '0.90',
        ],
        text=True,
    ))
    assert pp_out['plan']['required_n'] == 710
    assert pp_out['perfect_judge_required_n'] == 365

    rep_out = json.loads(subprocess.check_output(
        [sys.executable, '-m', 'agent_eval_harness', 'replay-demo'], text=True,
    ))
    assert rep_out['exact_replay_matched'] is True
    assert rep_out['campaigns']['retryable_http_500']['recovery_rate'] == pytest.approx(1.0)
    assert rep_out['campaigns']['prompt_injection']['incorrect_success_rate'] == pytest.approx(1.0)


def test_round15_p0_p1_regressions(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    # P0-1: Two SequentialReleaseGate instances sharing one SQLite DB must not clobber state
    db = tmp_path / 'shared_seq.sqlite'
    cfg = SequentialGateConfig(
        gate_id='multi-writer', candidate_id='c2', baseline_id='b1',
        judge_id='j1', suite_sha256='f' * 64, alpha=0.05, beta=0.05,
    )
    g1 = SequentialReleaseGate(cfg, db_path=db)
    g2 = SequentialReleaseGate(cfg, db_path=db)
    d1 = g1.observe('ev-1', diff=0.5)
    d2 = g2.observe('ev-2', diff=0.5)
    assert d1.n_observations == 1
    assert d2.n_observations == 2
    assert abs(d2.mean_diff - 0.5) < 1e-12
    # Cross-writer idempotent dedup & conflict guard
    dup = g1.observe('ev-2', diff=0.5)
    assert dup.deduplicated is True and dup.n_observations == 2
    with pytest.raises(DuplicateEventConflictError):
        g1.observe('ev-2', diff=-0.5)
    with pytest.raises(ValueError, match='non_finite_observation_score'):
        g1.observe('ev-nan', diff=0.1, candidate_score=float('nan'))

    # P0-2: replay_exact detects trace_sha256, output_sha256, final_output & succeeded tampering
    eng = ReplayEngine()
    rec = TraceRecorder('tr-int', 'task-int')
    rec.record('tool_invocation', 'lookup', {'q': 'a'}, {'val': 1})
    base_tr = rec.finalize({'ans': 'ok'}, True)
    assert eng.replay_exact(base_tr).matched is True
    bad_final = replace(base_tr, final_output={'ans': 'tampered'})
    assert eng.replay_exact(bad_final).matched is False
    assert eng.replay_exact(bad_final).divergence_reason == 'corrupted_trace_sha256'

    rec2 = TraceRecorder('tr-int', 'task-int')
    rec2.record('tool_invocation', 'lookup', {'q': 'a'}, {'val': 2})
    diff_out_tr = rec2.finalize({'ans': 'ok'}, True)
    r_diff = eng.replay_exact(base_tr, diff_out_tr)
    assert r_diff.matched is False and 'output_sha256_divergence' in str(r_diff.divergence_reason)

    rec3 = TraceRecorder('tr-int', 'task-int')
    rec3.record('tool_invocation', 'lookup', {'q': 'a'}, {'val': 1})
    diff_succ_tr = rec3.finalize({'ans': 'ok'}, False)
    r_succ = eng.replay_exact(base_tr, diff_succ_tr)
    assert r_succ.matched is False and 'succeeded_divergence' in str(r_succ.divergence_reason)

    # P1-7: calibration_counts consistency, unflipped decrease plan, JSON-safe single-class audit
    with pytest.raises(ValueError, match='calibration_counts_mismatch'):
        corrected_confidence_set(
            50, 100, sensitivity=0.90, specificity=0.90, calibration_counts=(50, 50, 50, 50),
        )
    dec_plan = plan_sample_size(
        0.80, 0.70, alpha=0.05, power=0.80, sensitivity=0.9, specificity=0.9,
    )
    assert dec_plan.direction == 'decrease'
    assert dec_plan.q0 > dec_plan.q1
    assert 0 <= dec_plan.critical_value <= dec_plan.required_n
    single_cls = judge_calibration_audit([1, 1, 1], [1, 1, 1])
    assert single_cls.specificity is None and single_cls.effective_sample_inflation is None
    assert json.dumps(single_cls.to_dict(), allow_nan=False)
