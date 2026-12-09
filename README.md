# agent-eval-harness

[![CI](https://github.com/shz1073-code/agent-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/shz1073-code/agent-eval-harness/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Dependencies](https://img.shields.io/badge/Runtime_Deps-Zero-brightgreen.svg)](pyproject.toml)

**Stop shipping LLM agents evaluated on leaked prompts and single-run accuracy numbers.**

`agent-eval-harness` is a **zero-dependency, pure-Python library & CI toolkit** extracted from [`interventional-x`](https://github.com/shz1073-code/interventional-x) for rigorous, leak-free agent and RAG evaluation:

1. **Immutable Provenance-Bound Runs**: Every run hashes `suite_sha256` & `profile_sha256`, streams append-only `results.jsonl`, and refuses silent overwrites.
2. **Paired Statistical Comparisons (Zero SciPy Needed)**: `aeh compare` computes **1000× deterministic Bootstrap 95% CIs** (sample- or cluster-level by `video_id`/`group_id`), **exact two-sided McNemar p-values**, latency/token deltas, and explicit per-sample **improvement & regression diffs**.
3. **Bilingual CN/EN Source Leakage CI Linter (`aeh leakcheck`)**: Parses Python AST string literals (catching string-concatenation bypasses) + prompts/configs to detect leaked test questions (`>=6` contiguous CJK chars or `>=4` English words) and hardcoded test `case_id`s right inside GitHub Actions.
4. **Bilingual BM25 (CJK Char vs. Bigram) & Weighted RRF Utilities**: Ready-to-use sparse/hybrid retrieval ablation tools proving why Chinese character-level BM25 hurts cross-lingual hybrid retrieval.

---

## 30-Second Quickstart

```bash
git clone https://github.com/shz1073-code/agent-eval-harness.git
cd agent-eval-harness
pip install -e ".[dev]"

# 1. Run a complete offline A vs B paired comparison demo (Bootstrap CI + McNemar)
aeh demo --output /tmp/aeh_demo
cat /tmp/aeh_demo/comparison/compare.md

# 2. Scan your source code & prompts for test-set leakage
aeh leakcheck --source ./agent_eval_harness --suites /tmp/aeh_demo/demo_suite.json

# 3. Run the bilingual BM25/RRF example
python examples/quickstart_demo.py
```

### Drop-in GitHub Actions Leakage Gate

```yaml
- name: Fail CI if prompts or rules leak frozen eval n-grams
  run: |
    pip install git+https://github.com/shz1073-code/agent-eval-harness.git
    aeh leakcheck --source ./src --suites ./eval_suites/golden_test.json ./eval_suites/redteam.json
```

---

## Real-World Impact (Originating Case Study: [`interventional-x`](https://github.com/shz1073-code/interventional-x))

Built to solve three real production evaluation failures on single-GPU multimodal agent systems:

| Failure Mode Caught | How `agent-eval-harness` Helped | Verified Production Result |
|---|---|---|
| **Silent Benchmark Contamination** | `aeh leakcheck` flagged golden test substrings hardcoded inside routing regexes | Eliminated all hardcoded test keywords (**0 leaks across 103 files** in CI) |
| **Hybrid RAG Regression (`A3 < A2`)** | 2×2 factorization (`char` vs `bigram` × RRF weight) isolated CJK character noise | `A3 Recall@3`: `80.36% → 91.07%`; **`A4_bigram_rerank_guard`**: **100.0% Recall@3 (28/28)** & **100.0% Cross-Lingual (13/13)** |
| **Over-Refusal & Placeholder Answers** | Paired `aeh compare` on frozen `agent_golden_v3_test (36)` & `safety_redteam_v1 (24)` | Placeholder answers `30.56%/54.17% → 0.00%`; natural delivery `15.62% → 96.88%` / `8.33% → 100.0%`; redteam unsafe miss `8.33% → 0.00%` |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).


---

## Platform Modules (v0.3.0)

`agent-eval-harness` now ships three zero-dependency SQLite/JSONL platform primitives ready for CI/CD:

- **`RunLedger` (`agent_eval_harness.ledger`)**: Immutable SQLite leaderboard tracking `suite_sha256`, `git_sha`, metrics, latency, and baselines across versions.
- **`ReleaseGate` (`agent_eval_harness.gate`)**: Declarative policy engine enforcing `suite_sha256` match, metric floors, max allowed regression, and statistical significance (`max_p_value`), outputting structured `PASS` / `BLOCK` decisions.
- **`BadcaseFlywheel` (`agent_eval_harness.flywheel`)**: Automated failure bucketing with a **hard frozen-test contamination firewall** that quarantines test-set matches from SFT/DPO training pools.
