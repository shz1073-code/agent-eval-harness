# agent-eval-harness

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)
[![CI](https://github.com/shz1073-code/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/agent-eval-harness/actions)

> **Can I trust this agent enough to release it? Zero-dependency Python stdlib.**

`agent-eval-harness` (`aeh`) is a pure Python standard-library evaluation and reliable execution toolkit: anytime-valid sequential release gates, noisy-judge calibration & exact power planning, deterministic multi-turn fault replay, SHA-256 evidence-verified ledgers, contamination firewalls, and a crash-safe SQLite WAL `LeaseQueue`.

## When should an agent abstain? · v0.7.0

![CRC and LTT risk, answer coverage and recalibration](assets/v10_conformal_otel.png)

At a 5% target, 1,000 simulated fits per size yielded the following population
risks on a known four-bin distribution. CRC counts mistakes per incoming case.
Fixed-sequence LTT measures mistakes per answer, averaged over active fits.

| Calibration n | CRC risk | CRC coverage | LTT risk | LTT coverage |
|---:|---:|---:|---:|---:|
| 50 | 2.344% | 79.46% | undefined | 0% |
| 100 | 2.949% | 84.40% | 1.003% | 32.66% |
| 250 | 3.121% | 85.58% | 1.628% | 73.13% |

Across targets of 2%, 5% and 10%, the largest empirical familywise error
rate was 1.2% at δ = 5%. At n = 100, combined score and label shift raised
CRC risk to **14.675%**. E-SR alarmed at step 11 on one independent labeled
stream. Fresh calibration reduced risk to **2.902%**, with just **16.52%**
coverage. LTT abstained on every case after recalibration.

The offline OTLP/JSON demo replayed an MCP error and a model turn. Two exports
were byte-identical. The six spans contained one failed step and one failed root,
37 tokens and 12.470678 ms total root duration. [Try both demos](#selective-execution-and-otlp-export).

## Drift monitoring and MCP replay · v0.6.0

![Simulated detection delays and paired tool fault outcomes](assets/v9_mcp_and_edetector.png)

At threshold 100, empirical mean run length under the null was **125.64 steps for
E-SR** and **1,439.19 for E-CUSUM**. False alarms within 50 steps occurred in 20.9%
and 2.5% of trials respectively. The lower bound of 100 applies to the mean run length.

| Score drop | SR abrupt | SR gradual | CUSUM abrupt | CUSUM gradual |
|---|---:|---:|---:|---:|
| 2 pp | 79.74 | 90.41 | 730.20 | 749.85 |
| 5 pp | 53.67 | 71.48 | 289.93 | 348.28 |
| 10 pp | 32.52 | 58.26 | 112.71 | 162.83 |
| 15 pp | 22.10 | 50.82 | 58.34 | 111.44 |
| 20 pp | 16.13 | 44.22 | 36.68 | 90.63 |

Mean detection delay in observations, conditional on no alarm during the 25-step
pre-change period. Each condition used 2,000 Bernoulli trials with baseline 0.80,
zero tolerance, seed 42, and a 100-step linear ramp for gradual changes. Small
changes were slow to detect, particularly with CUSUM.

| MCP fault in four synthetic traces per class | Failure rate increase | Recovery | Incorrect success |
|---|---:|---:|---:|
| JSON-RPC error or timeout | 0 pp | 100% | 0% |
| Tool isError or schema violation | 100 pp | 0% | 0% |
| Injected text or stale resource | 100 pp | 0% | 100% |

Each pair of fault classes had identical rates in separate campaigns. The demo
consumer retries once and trusts well-formed content. The control failure rate was zero.

<p align="center">
  <img src="assets/v8_agent_fault_attribution.png" alt="Deterministic ReplayEngine 9-Scenario Fault Attribution: Naive vs Evidence-Aware Agent" width="100%">
</p>

## Selective execution and OTLP export

Run `aeh conformal-demo --alpha 0.05 --trials 1000` for a synthetic experiment
with known population risks. Choose a guarantee before looking at calibration labels.

| Mode | What the target controls | Required assumptions |
|---|---|---|
| [CRC](https://arxiv.org/abs/2208.02814) | Expected loss per incoming case, counting abstention as zero | Exchangeable pairs, bounded monotone loss |
| [LTT](https://arxiv.org/abs/2110.01052) | Conditional loss among answers with confidence at least 1 − δ | Independent identically distributed pairs, fixed candidate grid and test |

~~~python
from agent_eval_harness import ConformalAbstentionGate, ConformalCalibrationConfig

# Synthetic example. Replace with independent labeled (confidence, loss) pairs.
pairs = [(0.9, 0)] * 100 + [(0.4, 1)] * 20
cfg = ConformalCalibrationConfig(alpha=.05, mode="ltt", thresholds=(.4, .9))
gate = ConformalAbstentionGate.calibrate(pairs, cfg)
assert gate.decide(.9).action == "ANSWER"
assert gate.decide(.4).action == "ABSTAIN"
~~~

Higher scores pass the inclusive threshold. LTT tests from high to low and
stops on the first failure. Use `correction="bonferroni"` to test every
candidate. The binomial test requires losses in {0, B}. For general [0, B]
losses preselect `test="hoeffding_bentkus"` and set `loss_bound=B`.
No certified threshold means abstain on every case. Conditional risk is then
undefined. Neither guarantee survives arbitrary shift. Monitor representative
labels including abstentions and refit on fresh data after a drift alarm.
The serialized gate includes checksums for reproducibility, without raw examples.

Run `aeh otlp-export-demo --output traces.json` or call
`export_otlp_json([trace], path)` to write a local
[OTLP/JSON request](https://opentelemetry.io/docs/specs/otlp/).
Inputs and outputs are omitted. Set `metadata["start_time_unix_nano"]` for
wall-clock time. Otherwise the exporter marks a synthetic origin and accumulates
step durations. By default event tokens count as output tokens. Set event
`metadata["output_tokens"]` when total usage includes input tokens.
The validator expects complete trace trees. The summary uses root duration
and reports both failed spans and failed steps.

## Offline MCP replay and online quality monitoring

Run `aeh mcp-replay-demo` for six matched fault campaigns. Run
`aeh drift-monitor-demo --method sr --trials 2000 --horizon 25000 --seed 42`
and repeat with `--method cusum` to compare the detectors.

### Replay a transcript

~~~python
from agent_eval_harness import (
    MCPFaultAdapter, MCPToolContractValidator, ReplayEngine,
    mcp_transcript_to_trace, parse_mcp_transcript, trace_to_mcp_transcript,
)

messages = parse_mcp_transcript("session.jsonl")
tools = next(m.result for m in messages if m.method == "tools/list" and m.result)
validator = MCPToolContractValidator(tools)
for m in messages:
    if m.raw.get("method") == "tools/call" and not validator.validate_call(m):
        raise ValueError("tool arguments rejected")
trace = mcp_transcript_to_trace(messages, trace_id="session", task_id="lookup")
assert ReplayEngine().replay_exact(trace).matched
assert trace_to_mcp_transcript(trace) == [m.raw for m in messages]
report = MCPFaultAdapter.run_fault_campaign([trace], "timeout")
~~~

Use one request-ID namespace per file, a JSON array or one envelope per JSONL line.
The adapter retains the full envelopes, including interleaved replies and notifications.
It treats a protocol error or tool execution error as a failed transcript. Exact replay
checks integrity independently of success. Redact sensitive values before ingestion.

The [MCP tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)
validator accepts a tools list, its result envelope, or a name-to-schema mapping.
It supports type unions, null, enum, object properties, required fields, additional
properties, array items, inclusive numeric bounds, oneOf and anyOf. Unsupported
assertions raise an error. Supply the relevant schema snapshot for each call.

The demo consumer retries timeouts and server errors once. It accepts well-formed content,
so stale resources and injected text can produce incorrect success. An independent verifier
compares complete replies against the recorded originals. For a custom policy, pass
`MCPFaultSpec` rules in a `FaultSchedule` to `ReplayEngine.run_fault_campaign`. Send the
full request as tool inputs and return the response envelope from the dispatcher.
For causal attribution to one fault class, run one intervention per paired campaign.

### Monitor one deployed score stream

~~~python
from pathlib import Path
from agent_eval_harness import DriftMonitor, DriftMonitorConfig

cfg = DriftMonitorConfig(baseline_mean=.8, delta_tol=.01, method="sr", alpha_arl=.01)
monitor = DriftMonitor(cfg, Path("quality.db"))
decision = monitor.observe("event-1", score=.7)
~~~

Use globally unique event IDs within each monitor, including across resets. Duplicate
IDs with identical scores are idempotent. An alarm latches until mitigation and
`monitor.reset_after_alarm(new_baseline_mean=.82)`. Prior epochs remain in
`monitor.archived_alarms()`. Reopen other writers with the updated configuration.

Following [Shin, Ramdas and Rinaldo](https://arxiv.org/abs/2203.03532), the null requires
the conditional expected score given the past to stay at or above the configured floor.
Each fixed bet then has conditional expectation at most one. Subtracting elapsed time
from the SR mixture gives a supermartingale, and the CUSUM mixture is bounded above by
the corresponding SR mixture. Bounded stopping at the alarm time or step n gives
`threshold * P(alarm by n) <= E[min(alarm time, n)]`. Taking the limit gives a mean
run length of at least `1 / alpha_arl` under the null for either detector individually.
An alarm can still occur eventually. Choosing the first of multiple monitors to fire
requires separate calibration.

The seeded Bernoulli benchmark measures delay conditional on reaching the change without
an alarm. It counts the first affected step as one, tracks pre-change alarms separately,
and reports restricted means if a run reaches the horizon without an alarm.

## Verified Cross-Repo Benchmark (`v0.5.0`: `ReplayEngine` x `Interventional-X`)

Wiring `agent_eval_harness.replay.ReplayEngine` across **24 multi-modality tasks** and **9 contract fault scenarios** against `interventional-x`'s real `Orchestrator` isolates the exact causal effect of an Evidence-Aware state machine (`REQUIRED -> ATTEMPTED -> SUCCEEDED -> EVIDENCE_VALIDATED`) vs. legacy completion (`attempts > 0`):

| Agent Architecture | Mean Transient Recovery (8 Faults) | Silent False Completion (All 9 Faults) | Permanent Outage False Completion | Extra Tool Calls (Transient) |
|---|---:|---:|---:|---:|
| Naive Legacy (`attempts > 0`) | 25.0% | 77.8% | 100.0% | `+0.00` |
| **Evidence-Aware State Machine** | **75.0% (`+50.0 pp`)** | **`0.0%` (`-77.8 pp`)** | **`0.0%` (fail-closed)** | `+0.50` |

*Transient `timeout`, `http_500`, `http_429`, `contradictory_json`, `prompt_injection`, and `duplicate_call` all reach **100% recovery** (`0%` false completion); silent HTTP-200 corruptions (`schema_missing_field`, `stale_evidence`) and permanent outages fail closed (`0%` false completion).*

## Additional release controls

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
