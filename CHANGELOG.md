# Changelog

## 0.7.0 (2026-12-30)

- Added marginal conformal risk control and conditional Learn-Then-Test abstention with fixed-sequence or Bonferroni correction.
- Added deterministic OTLP/JSON export, structural checks and trace summaries for replay and MCP.
- Added `aeh conformal-demo` and `aeh otlp-export-demo` with no new runtime dependencies.

## 0.6.0 (2026-12-30)

- Added offline MCP JSON/JSONL replay, tool input contract checks, and six seeded JSON-RPC or transport fault types.
- Added bounded-score SR and CUSUM drift monitors with WAL persistence, deduplication, epoch reset, and a Monte Carlo benchmark.
- Added CLI demos and tests for malformed envelopes, concurrent database initialization and optional in-memory monitoring.

## v0.5.0 (2026-12-29)
- **Anytime-Valid Sequential Release Gate (`agent_eval_harness/sequential.py`)**: Waudby-Smith & Ramdas betting e-processes with SQLite WAL persistence, fingerprint verification, idempotent `event_id` deduplication, finite-population without-replacement (WoR) support, and cluster-level mean aggregation (`aeh sequential-demo`).
- **Judge Calibration & Exact Binomial Power Planner (`agent_eval_harness/judge_calibration.py`)**: Rogan-Gladen correction, exact log-space Clopper-Pearson intervals with optional Bonferroni calibration-uncertainty propagation, exact one-sided sample-size/MDE planning under noisy judges (`365` perfect vs. `710` at `TPR=TNR=0.90`), and `judge_calibration_audit` (`aeh power-plan`).
- **Deterministic Multi-Turn Replay & Fault Injection (`agent_eval_harness/replay.py`)**: `TraceRecorder`, `ReplayEngine` (`exact`, `policy`, `counterfactual`), 9 contract-level tool faults, circuit breakers, and causal fault attribution campaigns (`aeh replay-demo`).
- **Retrieval & Packaging Upgrades**: added inverted-index duplicate-ID validation, true `recall_at_k` vs. `hit_at_k`, binary/graded `ndcg_at_k`, PEP 561 `py.typed`, unified `agent_eval_harness/__init__.py` exports, `tempfile.gettempdir()` CLI defaults, and optional `--output` on `aeh demo`.
- **P0 Hardening**: hardened `RunLedger`, `ReleaseGate`, `BadcaseFlywheel`, `statistics`, `leakage`, and `runner` edge cases while remaining 100% Python stdlib-only.

## v0.4.0 (2026-12-23)
- Added SHA-256 verified metric provenance (`ledger.py`, `gate.py`), 4-layer contamination firewall (`flywheel.py`), and crash-safe SQLite WAL `LeaseQueue` (`queue.py`).

## v0.3.0 (2026-12-09)
- Added `RunLedger`, `ReleaseGate`, and `BadcaseFlywheel`.

## v0.2.0 (2026-12-08)
- Initial public release: immutable SHA-256 runner, cluster Bootstrap & exact McNemar statistics, CN/EN AST leakage linter, and bilingual CJK sparse BM25 + weighted RRF.
