"""Evaluation metrics, cost estimation, statistical tests, and figure generation."""

from ace.evaluation.cost import (
    DEFAULT_H100_HOURLY_RATE_USD,
    estimate_cost_per_million,
    estimate_hybrid_cost,
)
from ace.evaluation.metrics import (
    bootstrap_confidence_interval,
    compute_binary_metrics,
    compute_fine_grained_error_metrics,
    evaluate_inference_logs,
    paired_bootstrap_difference,
)
from ace.evaluation.plotting import (
    plot_fine_grained_error_performance,
    plot_risk_coverage_tradeoff,
    plot_roc_curves,
)

__all__ = [
    "DEFAULT_H100_HOURLY_RATE_USD",
    "bootstrap_confidence_interval",
    "compute_binary_metrics",
    "compute_fine_grained_error_metrics",
    "estimate_cost_per_million",
    "estimate_hybrid_cost",
    "evaluate_inference_logs",
    "paired_bootstrap_difference",
    "plot_fine_grained_error_performance",
    "plot_risk_coverage_tradeoff",
    "plot_roc_curves",
]
