# Changelog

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
