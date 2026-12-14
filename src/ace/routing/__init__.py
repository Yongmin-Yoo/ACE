"""Uncertainty quantification, Risk-Coverage calibration, and ACE Hybrid routing."""

from ace.routing.calibration import (
    CalibrationResult,
    calibrate_routing_threshold,
    compute_aurc,
    simulate_ecological_imbalance,
    threshold_sensitivity_sweep,
)
from ace.routing.entropy import (
    compare_binary_vs_k_plus_1_entropy,
    compute_binary_entropy,
    compute_k_plus_1_entropy,
    marginalize_validity_probs,
)
from ace.routing.pipeline import ACEHybridPipeline

__all__ = [
    "ACEHybridPipeline",
    "CalibrationResult",
    "calibrate_routing_threshold",
    "compare_binary_vs_k_plus_1_entropy",
    "compute_aurc",
    "compute_binary_entropy",
    "compute_k_plus_1_entropy",
    "marginalize_validity_probs",
    "simulate_ecological_imbalance",
    "threshold_sensitivity_sweep",
]
