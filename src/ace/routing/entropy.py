"""Predictive entropy quantification from Unified K+1 Gatekeeper probabilities.

Implements:
- Eq. (3): P_valid = p_dist^(0),  P_inv = sum_{c=1}^K p_dist^(c)
- Eq. (4): U = -[P_valid log P_valid + P_inv log P_inv]
- Appendix H (Table 14): Full K+1 entropy ablation and Spearman rank correlation.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr


def marginalize_validity_probs(
    p_dist: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct global validity probabilities (P_valid, P_inv) via Eq. (3).

    Works identically for both K+1 = 6 unified models and 2-class binary models.
    """
    arr = np.asarray(p_dist, dtype=np.float64)
    if arr.ndim == 1:
        if arr.shape[0] < 2:
            raise ValueError("p_dist must have at least 2 classes.")
        p_valid = np.clip(arr[0], 0.0, 1.0)
        p_inv = np.clip(np.sum(arr[1:]), 0.0, 1.0)
        return np.asarray(p_valid), np.asarray(p_inv)
    if arr.ndim == 2:
        if arr.shape[1] < 2:
            raise ValueError("p_dist must have at least 2 classes along axis 1.")
        p_valid = np.clip(arr[:, 0], 0.0, 1.0)
        p_inv = np.clip(np.sum(arr[:, 1:], axis=1), 0.0, 1.0)
        return p_valid, p_inv
    raise ValueError(f"Expected 1D or 2D p_dist array, got shape {arr.shape}.")


def _safe_x_log_x(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute p * ln(p) with 0 * ln(0) = 0 cleanly without NaN."""
    clipped = np.clip(probs, 0.0, 1.0)
    out = np.zeros_like(clipped, dtype=np.float64)
    mask = clipped > eps
    out[mask] = clipped[mask] * np.log(clipped[mask])
    return out


def compute_binary_entropy(
    p_valid: np.ndarray,
    p_inv: np.ndarray,
    eps: float = 1e-12,
    log_base: Optional[float] = None,
) -> np.ndarray:
    """Compute binary predictive entropy U (Eq. 4; natural log by default)."""
    pv = np.asarray(p_valid, dtype=np.float64)
    pi = np.asarray(p_inv, dtype=np.float64)
    entropy = -(_safe_x_log_x(pv, eps=eps) + _safe_x_log_x(pi, eps=eps))
    if log_base is not None:
        entropy = entropy / np.log(log_base)
    return np.maximum(entropy, 0.0)


def compute_k_plus_1_entropy(
    p_dist: np.ndarray,
    eps: float = 1e-12,
    log_base: Optional[float] = None,
) -> np.ndarray:
    """Compute full K+1 categorical entropy over p_dist in R^{K+1} (Appendix H)."""
    arr = np.asarray(p_dist, dtype=np.float64)
    entropy = -np.sum(_safe_x_log_x(arr, eps=eps), axis=-1)
    if log_base is not None:
        entropy = entropy / np.log(log_base)
    return np.maximum(entropy, 0.0)


def compare_binary_vs_k_plus_1_entropy(p_dist: np.ndarray) -> Dict[str, float]:
    """Quantify rank correlation between binary and full K+1 entropy (Table 14)."""
    p_valid, p_inv = marginalize_validity_probs(p_dist)
    u_bin = compute_binary_entropy(p_valid, p_inv)
    u_full = compute_k_plus_1_entropy(p_dist)
    rho, pvalue = spearmanr(u_bin, u_full)
    return {
        "spearman_rho": float(rho) if np.isfinite(rho) else 0.0,
        "p_value": float(pvalue) if np.isfinite(pvalue) else 1.0,
        "mean_binary_entropy": float(np.mean(u_bin)),
        "mean_k_plus_1_entropy": float(np.mean(u_full)),
    }
