# Changelog

## v0.4.0 (2026-12-23)
- **SHA-256 Verified Metric Provenance (`ledger.py`, `gate.py`)**: `RunLedger.record_run()` now supports `source_path` + `metric_paths` binding to file SHA-256 digests with `verify_evidence()`; `GatePolicy(require_verified_evidence=True)` blocks missing or silently tampered metric artifacts fail-closed.
- **4-Layer Contamination Firewall (`flywheel.py`)**: scans top-level and nested (`source`, `source_clip`, `metadata`, `meta`, `provenance`) IDs, quarantines conflicting source video IDs (`conflicting_source_id`), and supports strict dev allowlists (`allowed_dev_sample_ids`, `allowed_dev_video_ids`).
- **Crash-Safe SQLite WAL `LeaseQueue` (`queue.py`)**: zero-dependency multi-process job queue with `BEGIN IMMEDIATE` atomic claiming, fencing-token heartbeats, fail-closed stale lease reaping (`lease_expired`), and transactional idempotent SHA-256 outbox (`aeh queue-demo`).

## v0.3.0 (2026-12-09)
- Added zero-dependency **Evaluation & Data-Flywheel Platform** modules:
  - `agent_eval_harness.ledger.RunLedger` (append-only SQLite cross-version leaderboard & baseline ledger)
  - `agent_eval_harness.gate.ReleaseGate` (declarative floor/regression/p-value `PASS`/`BLOCK` release gate)
  - `agent_eval_harness.flywheel.BadcaseFlywheel` (failure triage with hard frozen-test contamination firewall)

## v0.2.0 (2026-12-08)
- Initial public release of zero-dependency `agent-eval-harness` (`aeh` CLI):
  - Immutable SHA-256 suite evaluation runs (`runner.py`)
  - Paired 1,000x cluster Bootstrap 95% CI and exact two-sided McNemar test (`statistics.py`)
  - CN/EN AST + prompt test-set leakage CI linter (`leakage.py`)
  - Bilingual CJK character vs. bigram BM25 + weighted RRF ablation (`retrieval.py`)
