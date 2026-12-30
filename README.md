# agent-eval-harness

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)
[![CI](https://github.com/shz1073-code/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/agent-eval-harness/actions)

> **Can I trust this agent enough to release it? Zero-dependency Python stdlib.**

`agent-eval-harness` (`aeh`) is a pure Python standard-library evaluation and reliable execution toolkit: anytime-valid sequential release gates, noisy-judge calibration & exact power planning, deterministic multi-turn fault replay, SHA-256 evidence-verified ledgers, contamination firewalls, and a crash-safe SQLite WAL `LeaseQueue`.

<p align="center">
  <img src="assets/v8_agent_fault_attribution.png" alt="Deterministic ReplayEngine 9-Scenario Fault Attribution: Naive vs Evidence-Aware Agent" width="100%">
</p>

## Verified Cross-Repo Benchmark (`v0.5.0`: `ReplayEngine` x `Interventional-X`)

Wiring `agent_eval_harness.replay.ReplayEngine` across **24 multi-modality tasks** and **9 contract fault scenarios** against `interventional-x`'s real `Orchestrator` isolates the exact causal effect of an Evidence-Aware state machine (`REQUIRED -> ATTEMPTED -> SUCCEEDED -> EVIDENCE_VALIDATED`) vs. legacy completion (`attempts > 0`):

| Agent Architecture | Mean Transient Recovery (8 Faults) | Silent False Completion (All 9 Faults) | Permanent Outage False Completion | Extra Tool Calls (Transient) |
|---|---:|---:|---:|---:|
| Naive Legacy (`attempts > 0`) | 25.0% | 77.8% | 100.0% | `+0.00` |
| **Evidence-Aware State Machine** | **75.0% (`+50.0 pp`)** | **`0.0%` (`-77.8 pp`)** | **`0.0%` (fail-closed)** | `+0.50` |

*Transient `timeout`, `http_500`, `http_429`, `contradictory_json`, `prompt_injection`, and `duplicate_call` all reach **100% recovery** (`0%` false completion); silent HTTP-200 corruptions (`schema_missing_field`, `stale_evidence`) and permanent outages fail closed (`0%` false completion).*

## Why This Exists (`v0.5.0`)

Most eval frameworks ship dozens of dependencies while leaving five silent failure modes unguarded:

1. **Peeking inflates false-positive releases**: checking a fixed-horizon p-value after every batch breaks Type-I error. `SequentialReleaseGate` uses Waudby-Smith & Ramdas betting e-processes (SQLite WAL persistent, idempotent `event_id` deduplication, finite-population WoR support, cluster-mean aggregation) so continuous peeking keeps FPR `<= alpha` at every step.
2. **Noisy LLM judges silently double sample requirements**: testing a `+5 pp` lift (`0.80 -> 0.85` at `alpha=0.05`, `80%` power) requires **`n = 365`** with an exact oracle, but **`n = 710` (`1.95x`)** with a judge at `TPR = 0.90, TNR = 0.90`. `judge_calibration` computes exact log-space binomial power/MDE, Rogan-Gladen debiased pass rates, and finite-sample Clopper-Pearson confidence sets propagating calibration uncertainty.
3. **Multi-turn tool failures are hard to reproduce or attribute**: `ReplayEngine` records SHA-256-fingerprinted traces and replays them in three modes (`exact`, `policy`, `counterfactual`), injecting 9 contract-level fault classes (`timeout`, `http_500`, `http_429`, `schema_missing_field`, `contradictory_json`, `prompt_injection`, `duplicate_call`, `stale_evidence`, `budget_exhausted`) with loop circuit breakers and causal `fault_impact = P(fail | do(F)) - P(fail | control)`.
4. **Tampered metrics & test-set contamination**: `RunLedger` + `ReleaseGate(require_verified_evidence=True)` verify metric file SHA-256 digests and JSON paths fail-closed; `BadcaseFlywheel` quarantines frozen/nested/conflicting IDs; `leakage` lints CN/EN codebases in CI.
5. **Flaky batch eval workers**: `LeaseQueue` provides `BEGIN IMMEDIATE` atomic claiming, fencing-token heartbeats, fail-closed lease reaping, and an idempotent SHA-256 outbox in pure `sqlite3` WAL mode.

Everything runs on **100% Python standard library only** (`sqlite3`, `ast`, `math`, `hashlib`, `json`, `uuid`).

---

## Install & 30-Second Quickstart

```bash
pip install git+https://github.com/shz1073-code/agent-eval-harness.git

# 1. Immutable A/B suite comparison (1,000x cluster Bootstrap CI & exact McNemar p)
aeh demo

# 2. Anytime-valid sequential release gate (null continuous-peeking FPR vs lift vs regression)
aeh sequential-demo

# 3. Exact noisy-judge sample size & MDE planner (365 perfect vs 710 at TPR=TNR=0.90)
aeh power-plan --p0 0.80 --p1 0.85 --tpr 0.90 --tnr 0.90

# 4. Deterministic multi-turn replay + counterfactual fault attribution
aeh replay-demo

# 5. SHA-256 verified RunLedger + ReleaseGate + BadcaseFlywheel & SQLite WAL LeaseQueue
aeh gate-demo
aeh queue-demo

# 6. Lint your repo for CN/EN test-set leakage in CI (exits non-zero on any hit)
aeh leakcheck --source ./src --suites ./eval/frozen_test.json
```

---

## Python API Snippets

### Anytime-Valid Sequential Release Gate

```python
from pathlib import Path
from agent_eval_harness import SequentialGateConfig, SequentialReleaseGate

cfg = SequentialGateConfig(
    gate_id="release-v2", candidate_id="cand_v2", baseline_id="base_v1",
    judge_id="judge_v1", suite_sha256="a" * 64, alpha=0.05, beta=0.05,
)
gate = SequentialReleaseGate(cfg, db_path=Path("seq_gate.sqlite"))
decision = gate.observe("case-001", candidate_score=1.0, baseline_score=0.0)
print(decision.status, decision.anytime_p_pass)  # CONTINUE | PASS | BLOCK
```

### Noisy-Judge Power Planning & Rogan-Gladen Correction

```python
from agent_eval_harness import corrected_confidence_set, plan_sample_size

plan = plan_sample_size(0.80, 0.85, alpha=0.05, power=0.80, sensitivity=0.90, specificity=0.90)
print(plan.required_n, plan.actual_power)  # 710, >=0.80
ci = corrected_confidence_set(
    370, 500, sensitivity=0.90, specificity=0.90, calibration_counts=(90, 10, 90, 10),
)
print(ci.point_estimate, ci.lower, ci.upper)
```

### SHA-256 Verified Evidence & Contamination Firewall

```python
from pathlib import Path
from agent_eval_harness import BadcaseFlywheel, FlywheelConfig, GatePolicy, GateRule, ReleaseGate, RunLedger

ledger = RunLedger(Path("eval_ledger.sqlite"))
base = ledger.record_run("v1", "golden", suite_sha, "m1", {"macro_f1": 0.448}, is_baseline=True, source_path=Path("base.json"))
cand = ledger.record_run("v2", "golden", suite_sha, "m2", {"macro_f1": 0.488}, source_path=Path("cand.json"))
gate = ReleaseGate(GatePolicy("prod", "golden", (GateRule("macro_f1", "higher_is_better", min_value=0.45, require_improvement=True),), require_verified_evidence=True))
print(gate.evaluate(cand, base, ledger=ledger).verdict)  # PASS (or BLOCK if cand.json was altered)
```

---

## Modules

| Module | What it does |
|---|---|
| `agent_eval_harness.sequential` | Anytime-valid betting e-process `SequentialReleaseGate` (SQLite WAL, WoR, cluster means) |
| `agent_eval_harness.judge_calibration` | Rogan-Gladen correction, exact Clopper-Pearson CIs, log-space binomial power/MDE planner |
| `agent_eval_harness.replay` | 3-mode `ReplayEngine` (`exact`, `policy`, `counterfactual`), 9 tool faults, loop breakers |
| `agent_eval_harness.ledger` | Append-only SQLite WAL leaderboard with SHA-256 file & JSON-path evidence verification |
| `agent_eval_harness.gate` | Declarative floor / ceiling / regression / p-value / verified-provenance `PASS`/`BLOCK` gate |
| `agent_eval_harness.flywheel` | Failure bucketing with 4-layer nested-source, conflict-ID, and dev-allowlist firewall |
| `agent_eval_harness.queue` | Multi-process SQLite WAL `LeaseQueue` with fencing tokens, reaping, and idempotent outbox |
| `agent_eval_harness.runner` | Immutable SHA-256 suite execution & A/B diff reports (`compare.md`) |
| `agent_eval_harness.statistics` | Deterministic cluster Bootstrap 95% CI, exact two-sided McNemar (log-space), Macro-F1 |
| `agent_eval_harness.leakage` | CN/EN AST + prompt n-gram & case-ID contamination CI linter |
| `agent_eval_harness.retrieval` | Bilingual CJK bigram/char inverted-index BM25, weighted RRF, true `Recall@K`, `Hit@K`, `nDCG@K` |

<details>
<summary><b>Bilingual RAG &amp; statistical evaluation workflow diagram</b></summary>
<br>
<img src="assets/eval_harness_overview.png" alt="agent-eval-harness Workflow and Bilingual RAG Benchmark" width="96%">
</details>

## Companion Repositories

- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Causal serving-drift dissection, confidence-bounded stability routing, HF-config KV planner, and async SSE benchmarker.
- **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** — Verifier calibration, unbiased policy-gradient variance reduction (`Inclusion-PG`), and streaming doubly robust estimators.
- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Flagship multimodal medical video & agent case study proving all three companion libraries under stress.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
