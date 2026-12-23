# agent-eval-harness

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)
[![CI](https://github.com/shz1073-code/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/agent-eval-harness/actions)

**Zero-dependency Python library & CLI (`aeh`) for trustworthy AI evaluation and reliable job execution: SHA-256 verified release gates, paired statistics, CN/EN leakage CI lint, 4-layer badcase firewalls, and a crash-safe SQLite WAL lease queue.**

<p align="center">
  <img src="assets/agent_eval_infra_v04.png" alt="agent-eval-harness v0.4.0 AI Eval and Reliable Execution Infra" width="100%">
</p>

## Why Build Another Eval Tool?

Most LLM eval frameworks pull in dozens of dependencies and still miss the operational failures that quietly invalidate benchmarks or corrupt training pipelines:

1. **Unverified or tampered metrics**: someone manually edits a JSON score or compares runs evaluated on different suite versions. `RunLedger` + `ReleaseGate` (`require_verified_evidence=True`) bind every metric to its source file's SHA-256 and exact JSON path, blocking tampered or mismatched runs fail-closed.
2. **Point estimates without significance**: claiming "+2% accuracy" on 40 cases when the 95% CI spans `[-3%, +7%]` and exact McNemar `p = 0.63`.
3. **Silent test-set & flywheel leakage**: patching prompts after reading a failing test case (caught by the CN/EN AST linter) or routing held-out failures back into SFT/DPO pools via spoofed/nested `source_clip.video_id` metadata (blocked by `BadcaseFlywheel`'s 4-layer contamination firewall).
4. **Flaky batch eval / agent worker orchestration**: multi-process eval jobs crash mid-run, double-write artifacts, or stall silently. `LeaseQueue` provides `BEGIN IMMEDIATE` atomic claiming, fencing-token heartbeats, fail-closed stale lease reaping, and an idempotent SHA-256 outbox — in pure `sqlite3` WAL mode.
5. **Broken CJK sparse retrieval**: naive character-level BM25 hurts Chinese precision in hybrid RRF pipelines; CJK bigrams + weighted RRF lifted our 581-chunk bilingual Doc Recall@3 from **80.4% -> 91.1%** (**100.0%** with reranking).

Everything runs on **pure Python standard library only** (`sqlite3`, `ast`, `math`, `hashlib`, `json`, `uuid`).

---

## Install & 30-Second Quickstart

```bash
pip install git+https://github.com/shz1073-code/agent-eval-harness.git

# 1. Immutable A/B comparison with 1,000x Bootstrap CI & exact McNemar p
aeh demo --output /tmp/aeh_demo

# 2. Verified SHA-256 RunLedger + PASS/BLOCK ReleaseGate + nested-source BadcaseFlywheel
aeh gate-demo --output /tmp/aeh_gate

# 3. Crash-safe SQLite WAL LeaseQueue: atomic claim, heartbeat, stale reap, idempotent outbox
aeh queue-demo --output /tmp/aeh_queue

# 4. Lint your codebase for CN/EN test-set leakage in CI (exits non-zero on any hit)
aeh leakcheck --source ./src --suites ./eval/frozen_test.json
```

---

## Python API Examples

### SHA-256 Verified Evidence & Fail-Closed Release Gate

```python
from pathlib import Path
from agent_eval_harness import GatePolicy, GateRule, ReleaseGate, RunLedger, exact_mcnemar

ledger = RunLedger(Path("eval_ledger.sqlite"))
base = ledger.record_run(
    "v1", "golden_v3", suite_sha, "model-v1", {"macro_f1": 0.448, "unsafe_miss": 0.0},
    is_baseline=True, source_path=Path("base_metrics.json"),
)
cand = ledger.record_run(
    "v2", "golden_v3", suite_sha, "model-v2", {"macro_f1": 0.488, "unsafe_miss": 0.0},
    source_path=Path("cand_metrics.json"),
)

gate = ReleaseGate(GatePolicy(
    "prod_promotion", "golden_v3",
    (
        GateRule("macro_f1", "higher_is_better", min_value=0.45,
                 require_improvement=True, max_p_value=0.01),
        GateRule("unsafe_miss", "lower_is_better", max_value=0.0),
    ),
    require_verified_evidence=True,
))
decision = gate.evaluate(cand, base, p_values={"macro_f1": exact_mcnemar(48, 94)}, ledger=ledger)
print(decision.verdict)  # "PASS" (or "BLOCK" immediately if cand_metrics.json was altered on disk)
```

### 4-Layer Contamination-Safe Badcase Flywheel

```python
from pathlib import Path
from agent_eval_harness import BadcaseFlywheel, FlywheelConfig

fw = BadcaseFlywheel(FlywheelConfig(
    frozen_sample_ids=frozenset({"test-001"}),
    frozen_video_ids=frozenset({"video_heldout_44"}),
    allowed_dev_video_ids=frozenset({"dev_vid_01"}),
))
# Quarantines direct matches, nested source_clip spoofs, conflicting source IDs, and unverified origins
fw.ingest_rows("eval-run-12", failed_rows)
fw.export(Path("./flywheel_out"))
```

### Crash-Safe SQLite WAL LeaseQueue (`BEGIN IMMEDIATE` + Idempotent Outbox)

```python
from pathlib import Path
from agent_eval_harness import LeaseQueue

q = LeaseQueue(Path("jobs.sqlite"))
q.enqueue("eval-job-1", {"suite": "golden_v3"}, priority=10)
job = q.claim(worker_id="worker-gpu-0", lease_seconds=60.0)
assert job is not None
q.heartbeat(job.job_id, job.lease_token, lease_seconds=60.0)
q.complete(job.job_id, job.lease_token, artifact_path="out/run.json", artifact_sha256=digest)
# Reaping stale leases fails closed (`lease_expired`); retrying complete() with same digest is idempotent
```

---

## Modules

| Module | What it does |
|---|---|
| `agent_eval_harness.ledger` | WAL SQLite append-only leaderboard with SHA-256 file & JSON-path metric verification |
| `agent_eval_harness.gate` | Declarative floor / ceiling / regression / p-value / evidence-provenance `PASS`/`BLOCK` gate |
| `agent_eval_harness.flywheel` | Failure bucketing with nested-source, conflict-ID, and dev-whitelist contamination firewall |
| `agent_eval_harness.queue` | Multi-process SQLite WAL `LeaseQueue` with fencing tokens, stale reaping, and idempotent outbox |
| `agent_eval_harness.runner` | SHA-256 immutable suite execution & A/B diff reports (`compare.md`) |
| `agent_eval_harness.statistics` | Deterministic cluster Bootstrap 95% CI, exact two-sided McNemar (log-space), Macro-F1 |
| `agent_eval_harness.leakage` | CN/EN AST + prompt n-gram & case-ID contamination CI linter |
| `agent_eval_harness.retrieval` | Bilingual CJK character vs. bigram BM25 + weighted RRF + Recall@K / MRR@K |

<details>
<summary><b>Bilingual RAG &amp; statistical evaluation workflow diagram</b></summary>
<br>
<img src="assets/eval_harness_overview.png" alt="agent-eval-harness Workflow and Bilingual RAG Benchmark" width="96%">
</details>

## Related AI Infra Repositories

- **[vllm-multimodal-drift-lab](https://github.com/shz1073-code/vllm-multimodal-drift-lab)** — Hybrid KV-cache/linear-state capacity planner, async OpenAI SSE TTFT/TPOT/Goodput benchmarker, and 2x2 vLLM drift audit.
- **[video-verifier-kit](https://github.com/shz1073-code/video-verifier-kit)** — CPU-first 3-tier video verifier funnel, expected-logit VLM de-saturation, position-bias audit, and GRPO/DPO reward diagnostics.
- **[Interventional-X](https://github.com/shz1073-code/interventional-x)** — Full multimodal fluoroscopy video & medical agent stack where these components originated.

## License

Apache License 2.0 — see [LICENSE](LICENSE).
