"""Risk-Coverage Trade-off calibration, sensitivity sweeps, and ecological simulation.

Implements:
- Section 4.2 Eq. (5): gamma* = argmax_{gamma in [0, 1]} (F(gamma) - lambda * gamma),
  calibrating threshold tau so the top gamma* uncertain claims escalate (U > tau).
- Appendix I (Table 15): Threshold sensitivity analysis across 10%-50% escalation ratios.
- Appendix J: AURC calculation and 9:1 Pass:Fail industrial distribution simulation
  with fixed threshold tau.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from ace.evaluation.cost import estimate_hybrid_cost


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


@dataclass
class CalibrationResult:
    """Calibrated ACE routing operating point and Risk-Coverage diagnostics."""

    optimal_gamma: float
    threshold_tau: float
    retained_f1_at_optimal: float
    retained_accuracy_at_optimal: float
    objective_value: float
    tradeoff_lambda: float
    aurc_error: float
    aurc_f1_risk: float
    curve_points: List[Dict[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_aurc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainties: np.ndarray,
) -> Tuple[float, float]:
    """Compute Area Under the Risk-Coverage Curve (AURC) for selective prediction.

    Returns:
        (aurc_error, aurc_f1_risk):
            - aurc_error: exact discrete selective-classification AURC using
              0-1 error risk across coverages 1/N .. N/N (Appendix J).
            - aurc_f1_risk: trapezoidal area of (1 - Retained Macro-F1) across
              coverages in [0.05, 1.0].
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    u = np.asarray(uncertainties, dtype=np.float64)
    n = len(yt)
    if n == 0:
        return 0.0, 0.0

    order = np.argsort(u, kind="mergesort")
    errors_sorted = (yt[order] != yp[order]).astype(np.float64)
    cum_errors = np.cumsum(errors_sorted)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    selective_risks = cum_errors / ranks
    aurc_error = float(np.mean(selective_risks))

    # Macro-F1 risk curve over a dense coverage grid
    coverages = np.linspace(0.05, 1.0, 20)
    f1_risks = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        idx = order[:k]
        f1 = f1_score(yt[idx], yp[idx], average="macro", zero_division=0)
        f1_risks.append(1.0 - float(f1))
    aurc_f1_risk = _trapz(np.asarray(f1_risks), coverages) / float(coverages[-1] - coverages[0])
    return aurc_error, aurc_f1_risk


def threshold_for_escalation_rate(
    uncertainties: np.ndarray, escalation_rate: float
) -> float:
    """Compute threshold tau so that fraction ``escalation_rate`` has U > tau."""
    u = np.asarray(uncertainties, dtype=np.float64)
    if len(u) == 0:
        return 0.0
    gamma = float(np.clip(escalation_rate, 0.0, 1.0))
    if gamma <= 0.0:
        return float(np.max(u))
    if gamma >= 1.0:
        return float(np.min(u) - 1e-12)
    sorted_u = np.sort(u)
    n = len(sorted_u)
    n_retained = max(1, min(n, int(round((1.0 - gamma) * n))))
    return float(sorted_u[n_retained - 1])


def calibrate_routing_threshold(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    uncertainties: Sequence[float] | np.ndarray,
    tradeoff_lambda: float = 0.25,
    gamma_min: float = 0.0,
    gamma_max: float = 0.50,
    gamma_step: float = 0.01,
    target_escalation_rate: Optional[float] = None,
) -> CalibrationResult:
    """Calibrate optimal escalation rate gamma* and threshold tau via Eq. (5).

    Maximizes J(gamma) = F(gamma) - lambda * gamma, where F(gamma) is the
    Gatekeeper's Macro-F1 on the retained (1 - gamma) lowest-entropy claims.
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    u = np.asarray(uncertainties, dtype=np.float64)
    n = len(yt)
    if n == 0:
        raise ValueError("Cannot calibrate threshold on empty validation data.")

    order = np.argsort(u, kind="mergesort")
    u_sorted = u[order]
    yt_sorted = yt[order]
    yp_sorted = yp[order]

    n_steps = int(round((gamma_max - gamma_min) / gamma_step)) + 1
    gammas = [
        round(gamma_min + i * gamma_step, 6)
        for i in range(max(1, n_steps))
        if gamma_min + i * gamma_step <= min(0.99, gamma_max + 1e-9)
    ]

    curve_points: List[Dict[str, float]] = []
    best_point: Optional[Dict[str, float]] = None

    for gamma in gammas:
        n_retained = max(1, min(n, int(round((1.0 - gamma) * n))))
        ret_true = yt_sorted[:n_retained]
        ret_pred = yp_sorted[:n_retained]
        tau = float(u_sorted[n_retained - 1]) if n_retained < n else float(u_sorted[-1])
        ret_acc = float(accuracy_score(ret_true, ret_pred))
        ret_f1 = float(f1_score(ret_true, ret_pred, average="macro", zero_division=0))
        obj = ret_f1 - tradeoff_lambda * gamma

        point = {
            "escalation_rate": float(gamma),
            "coverage": float(n_retained / n),
            "threshold_tau": tau,
            "retained_count": float(n_retained),
            "retained_accuracy": ret_acc,
            "retained_f1": ret_f1,
            "objective": float(obj),
        }
        curve_points.append(point)
        if best_point is None or point["objective"] > best_point["objective"]:
            best_point = point

    assert best_point is not None
    if target_escalation_rate is not None:
        gamma_star = float(np.clip(target_escalation_rate, 0.0, 0.99))
        n_retained = max(1, min(n, int(round((1.0 - gamma_star) * n))))
        tau_star = (
            float(u_sorted[n_retained - 1]) if n_retained < n else float(u_sorted[-1])
        )
        ret_acc = float(accuracy_score(yt_sorted[:n_retained], yp_sorted[:n_retained]))
        ret_f1 = float(
            f1_score(yt_sorted[:n_retained], yp_sorted[:n_retained], average="macro", zero_division=0)
        )
        obj_star = ret_f1 - tradeoff_lambda * gamma_star
    else:
        gamma_star = best_point["escalation_rate"]
        tau_star = best_point["threshold_tau"]
        ret_f1 = best_point["retained_f1"]
        ret_acc = best_point["retained_accuracy"]
        obj_star = best_point["objective"]

    aurc_error, aurc_f1_risk = compute_aurc(yt, yp, u)
    return CalibrationResult(
        optimal_gamma=gamma_star,
        threshold_tau=tau_star,
        retained_f1_at_optimal=ret_f1,
        retained_accuracy_at_optimal=ret_acc,
        objective_value=obj_star,
        tradeoff_lambda=tradeoff_lambda,
        aurc_error=aurc_error,
        aurc_f1_risk=aurc_f1_risk,
        curve_points=curve_points,
    )


def threshold_sensitivity_sweep(
    calib_uncertainties: Sequence[float] | np.ndarray,
    eval_y_true: Sequence[int] | np.ndarray,
    eval_gk_pred: Sequence[int] | np.ndarray,
    eval_llm_pred: Sequence[int] | np.ndarray,
    eval_uncertainties: Sequence[float] | np.ndarray,
    escalation_ratios: Sequence[float] = (0.10, 0.20, 0.30, 0.40, 0.50),
    gatekeeper_latency_sec: float = 0.12,
    llm_latency_sec: float = 6.88,
    hourly_rate_usd: float = 3.00,
) -> List[Dict[str, Any]]:
    """Zero-recalibration threshold sensitivity sweep (Appendix I, Table 15).

    Calibrates each percentile cutoff on ``calib_uncertainties`` (ACE-40k valid)
    and applies it unchanged to the evaluation set (e.g., ACE-Real112b).
    """
    calib_u = np.asarray(calib_uncertainties, dtype=np.float64)
    yt = np.asarray(eval_y_true, dtype=int)
    gk = np.asarray(eval_gk_pred, dtype=int)
    llm = np.asarray(eval_llm_pred, dtype=int)
    eu = np.asarray(eval_uncertainties, dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for ratio in escalation_ratios:
        tau = threshold_for_escalation_rate(calib_u, ratio)
        escalated = eu > tau
        hybrid_pred = np.where(escalated, llm, gk)
        actual_rate = float(np.mean(escalated)) if len(escalated) else 0.0
        invalid_mask = yt == 1
        recall_invalid = (
            float(np.mean(hybrid_pred[invalid_mask] == 1))
            if np.any(invalid_mask)
            else 0.0
        )
        rows.append(
            {
                "target_escalation_ratio": float(ratio),
                "threshold_tau": tau,
                "stage2_samples": int(np.sum(escalated)),
                "actual_escalation_rate": actual_rate,
                "recall_invalid": recall_invalid,
                "accuracy": float(accuracy_score(yt, hybrid_pred)),
                "macro_f1": float(
                    f1_score(yt, hybrid_pred, average="macro", zero_division=0)
                ),
                "estimated_cost_per_million_usd": estimate_hybrid_cost(
                    gatekeeper_latency_sec=gatekeeper_latency_sec,
                    llm_latency_sec=llm_latency_sec,
                    escalation_rate=ratio,
                    hourly_rate_usd=hourly_rate_usd,
                ),
                "observed_cost_per_million_usd": estimate_hybrid_cost(
                    gatekeeper_latency_sec=gatekeeper_latency_sec,
                    llm_latency_sec=llm_latency_sec,
                    escalation_rate=actual_rate,
                    hourly_rate_usd=hourly_rate_usd,
                ),
            }
        )
    return rows


def simulate_ecological_imbalance(
    y_true: Sequence[int] | np.ndarray,
    gk_pred: Sequence[int] | np.ndarray,
    llm_pred: Sequence[int] | np.ndarray,
    uncertainties: Sequence[float] | np.ndarray,
    threshold_tau: float,
    pass_to_fail_ratio: float = 9.0,
    num_resamples: int = 100,
    gatekeeper_latency_sec: float = 0.12,
    llm_latency_sec: float = 6.88,
    hourly_rate_usd: float = 3.00,
    seed: int = 42,
) -> Dict[str, Any]:
    """Simulate skewed industrial class prevalence (9:1 Pass:Fail) with fixed tau (Appendix J)."""
    yt = np.asarray(y_true, dtype=int)
    gk = np.asarray(gk_pred, dtype=int)
    llm = np.asarray(llm_pred, dtype=int)
    u = np.asarray(uncertainties, dtype=np.float64)

    pass_idx = np.where(yt == 0)[0]
    fail_idx = np.where(yt == 1)[0]
    if len(pass_idx) == 0 or len(fail_idx) == 0:
        raise ValueError("Ecological simulation requires both Pass (0) and Fail (1) samples.")

    n_pass = len(pass_idx)
    n_fail = max(1, int(round(n_pass / pass_to_fail_ratio)))
    replace_fail = n_fail > len(fail_idx)

    rng = np.random.default_rng(seed)
    esc_rates: List[float] = []
    macro_f1s: List[float] = []
    costs: List[float] = []

    for _ in range(num_resamples):
        sampled_fail = rng.choice(fail_idx, size=n_fail, replace=replace_fail)
        idx = np.concatenate([pass_idx, sampled_fail])
        esc = u[idx] > threshold_tau
        pred = np.where(esc, llm[idx], gk[idx])
        rate = float(np.mean(esc))
        esc_rates.append(rate)
        macro_f1s.append(float(f1_score(yt[idx], pred, average="macro", zero_division=0)))
        costs.append(
            estimate_hybrid_cost(
                gatekeeper_latency_sec=gatekeeper_latency_sec,
                llm_latency_sec=llm_latency_sec,
                escalation_rate=rate,
                hourly_rate_usd=hourly_rate_usd,
            )
        )

    standalone_llm_cost = estimate_hybrid_cost(
        gatekeeper_latency_sec=0.0,
        llm_latency_sec=llm_latency_sec,
        escalation_rate=1.0,
        hourly_rate_usd=hourly_rate_usd,
    )
    mean_cost = float(np.mean(costs))
    cost_reduction_pct = (
        100.0 * (1.0 - mean_cost / standalone_llm_cost) if standalone_llm_cost > 0 else 0.0
    )

    return {
        "pass_to_fail_ratio": pass_to_fail_ratio,
        "threshold_tau": float(threshold_tau),
        "n_pass_per_draw": int(n_pass),
        "n_fail_per_draw": int(n_fail),
        "num_resamples": int(num_resamples),
        "escalation_rate_mean": float(np.mean(esc_rates)),
        "escalation_rate_std": float(np.std(esc_rates)),
        "hybrid_macro_f1_mean": float(np.mean(macro_f1s)),
        "hybrid_macro_f1_std": float(np.std(macro_f1s)),
        "estimated_cost_per_million_mean_usd": mean_cost,
        "estimated_cost_per_million_std_usd": float(np.std(costs)),
        "cost_reduction_vs_standalone_llm_pct": float(cost_reduction_pct),
    }
