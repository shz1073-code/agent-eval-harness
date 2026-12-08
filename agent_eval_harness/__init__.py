"""Zero-dependency eval harness, paired significance, and CN/EN leakage CI linter."""
from __future__ import annotations

from agent_eval_harness.leakage import check_directory, fingerprints, scan_source
from agent_eval_harness.retrieval import SparseConfig, SparseIndex, tokens, weighted_rrf
from agent_eval_harness.runner import compare_runs, run_suite
from agent_eval_harness.statistics import (
    ComparisonConfig, exact_mcnemar, macro_f1, mean_field, paired_bootstrap, percentile
)

__all__ = [
    'ComparisonConfig', 'SparseConfig', 'SparseIndex', 'check_directory',
    'compare_runs', 'exact_mcnemar', 'fingerprints', 'macro_f1', 'mean_field',
    'paired_bootstrap', 'percentile', 'run_suite', 'scan_source', 'tokens',
    'weighted_rrf',
]
