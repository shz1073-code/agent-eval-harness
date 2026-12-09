# agent-eval-harness

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)
[![CI](https://github.com/shz1073-code/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/agent-eval-harness/actions)

**Zero-dependency Python library & CLI (`aeh`) for trustworthy LLM/Agent evaluation: paired statistics, CN/EN test-leakage CI lint, SQLite run ledgers, declarative release gates, and contamination-safe badcase flywheels.**

<p align="center">
  <img src="assets/eval_harness_overview.png" alt="agent-eval-harness Workflow and Bilingual RAG Benchmark" width="100%">
</p>

## Why Build Another Eval Tool?

Most LLM eval frameworks pull in dozens of dependencies and still miss the four failure modes that actually invalidate real benchmarks:

1. **Point estimates without significance**: claiming "+2% accuracy" on 40 test cases when the 95% CI spans `[-3%, +7%]` and McNemar `p = 0.63`.
2. **Silent test-set leakage**: someone patches a prompt or regex after reading a failing test case, and CI never catches it (especially across Chinese + English text or Python AST string concatenation).
3. **Broken CJK sparse retrieval**: naive character-level BM25 destroys Chinese precision in hybrid RRF pipelines; switching to CJK bigrams + weighted RRF jumped our 581-chunk bilingual Doc Recall@3 from **80.4% -> 91.1%** (and **100.0%** with reranking).
4. **Data-flywheel contamination**: blindly exporting eval failures into an SFT/DPO dataset leaks held-out test questions straight into training.

`agent-eval-harness` solves all four using **pure Python standard library only** (`sqlite3`, `ast`, `math`, `hashlib`, `json`).

---

## Install & 30-Second Quickstart

```bash
pip install git+https://github.com/shz1073-code/agent-eval-harness.git

# 1. Run an immutable A/B comparison with 1,000x Bootstrap CI & exact McNemar p
aeh demo --output /tmp/aeh_demo

# 2. Run SQLite RunLedger + PASS/BLOCK ReleaseGate + BadcaseFlywheel firewall demo
aeh gate-demo --output /tmp/aeh_gate

# 3. Lint your codebase for test-set leakage in CI (exits non-zero on any hit)
aeh leakcheck --source ./src --suites ./eval/frozen_test.json
```

---

## Python API Examples

### Paired Bootstrap 95% CI, Exact McNemar & Release Gate

```python
from pathlib import Path
from agent_eval_harness.statistics import exact_mcnemar, paired_bootstrap, mean_field
from agent_eval_harness.ledger import RunLedger
from agent_eval_harness.gate import GatePolicy, GateRule, ReleaseGate

# 1. Exact paired statistics on cluster-grouped outputs
stats = paired_bootstrap(rows_a, rows_b, lambda r: mean_field(r, "correct"), cluster_key="video_id")
p_val = exact_mcnemar(a_wins=48, b_wins=94)  # -> 0.000141

# 2. Record immutable runs in SQLite and enforce a release gate in CI
ledger = RunLedger(Path("eval_ledger.sqlite"))
base = ledger.record_run("v1", "golden_v3", suite_sha, "model-v1", {"macro_f1": 0.448, "unsafe_miss": 0.0}, is_baseline=True)
cand = ledger.record_run("v2", "golden_v3", suite_sha, "model-v2", {"macro_f1": 0.488, "unsafe_miss": 0.0})

gate = ReleaseGate(GatePolicy("prod_promotion", "golden_v3", (
    GateRule("macro_f1", "higher_is_better", min_value=0.45, require_improvement=True, max_p_value=0.01),
    GateRule("unsafe_miss", "lower_is_better", max_value=0.0),
)))
decision = gate.evaluate(cand, base, p_values={"macro_f1": p_val})
print(decision.verdict)        # "PASS" (or "BLOCK" if any floor, regression, SHA, or p-value fails)
print(decision.to_markdown())  # Paste directly into a GitHub PR comment
```

### Contamination-Safe Badcase Flywheel

```python
from pathlib import Path
from agent_eval_harness.flywheel import BadcaseFlywheel, FlywheelConfig

fw = BadcaseFlywheel(FlywheelConfig(
    frozen_sample_ids=frozenset({"test-001", "test-002"}),
    frozen_video_ids=frozenset({"video_heldout_44"}),
))
fw.ingest_rows("eval-run-12", failed_rows)
fw.export(Path("./flywheel_out"))
# -> sft_dpo_review_pool.jsonl        (clean dev/prod failures safe for training review)
# -> quarantined_eval_badcases.jsonl  (frozen test matches strictly isolated from training)
```

---

## Modules

| Module | What it does |
|---|---|
| `agent_eval_harness.runner` | SHA-256 immutable suite execution & A/B diff reports (`compare.md`) |
| `agent_eval_harness.statistics` | Deterministic cluster Bootstrap 95% CI, exact two-sided McNemar (log-space), Macro-F1 |
| `agent_eval_harness.leakage` | CN/EN AST + prompt n-gram & case-ID contamination CI linter |
| `agent_eval_harness.retrieval` | Bilingual CJK character vs. bigram BM25 + weighted RRF + Recall@K / MRR@K |
| `agent_eval_harness.ledger` | WAL SQLite append-only run leaderboard & baseline registry |
| `agent_eval_harness.gate` | Declarative floor / ceiling / regression / p-value `PASS`/`BLOCK` release gate |
| `agent_eval_harness.flywheel` | Failure bucketing with a hard frozen-test contamination firewall |

## Origin

Extracted and generalized from [Interventional-X](https://github.com/shz1073-code/interventional-x). Licensed under Apache-2.0.
