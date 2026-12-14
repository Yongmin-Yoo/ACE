"""Evaluation metrics, fine-grained error breakdowns, and bootstrap inference.

Implements all metrics reported in Section 5 and Appendices E, H, I, J:
- Table 2: Accuracy, Macro-F1, ROC-AUC, Latency, Estimated Cost ($/M)
- Table 3 & 4: Recall on ACE-Real112b, Precision & FPR on balanced extension
- Section 5.1: 10,000-resample bootstrap 95% confidence intervals
- Table 9 & Figure 4: Fine-grained Gatekeeper Recall & F1 across 5 error categories
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ace.evaluation.cost import DEFAULT_H100_HOURLY_RATE_USD, estimate_cost_per_million
from ace.taxonomy import BINARY_LABEL_TO_ID, ERROR_TYPES, LABEL_TO_ID


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    probs_invalid: Optional[Sequence[float] | np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute binary patent claim validation metrics (0=Pass, 1=Fail)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if len(yt) == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "precision_invalid": 0.0,
            "recall_invalid": 0.0,
            "fpr": 0.0,
            "roc_auc": None,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    roc_auc: Optional[float] = None
    if probs_invalid is not None and len(np.unique(yt)) == 2:
        roc_auc = float(roc_auc_score(yt, np.asarray(probs_invalid, dtype=np.float64)))

    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
        "precision_invalid": precision,
        "recall_invalid": recall,
        "fpr": fpr,
        "roc_auc": roc_auc,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_fine_grained_error_metrics(
    y_true_class: Sequence[int] | np.ndarray,
    y_pred_class: Sequence[int] | np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class Precision, Recall, and F1 across Pass + 5 error types (Table 9)."""
    yt = np.asarray(y_true_class, dtype=int)
    yp = np.asarray(y_pred_class, dtype=int)
    results: Dict[str, Dict[str, float]] = {}

    for label_name, class_id in LABEL_TO_ID.items():
        tp = int(np.sum((yt == class_id) & (yp == class_id)))
        fp = int(np.sum((yt != class_id) & (yp == class_id)))
        fn = int(np.sum((yt == class_id) & (yp != class_id)))
        support = int(np.sum(yt == class_id))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        results[label_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return results


def _metric_recall_invalid(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true == 1
    if not np.any(mask):
        return 0.0
    return float(np.mean(y_pred[mask] == 1))


def _metric_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _metric_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred))


METRIC_REGISTRY: Dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "recall_invalid": _metric_recall_invalid,
    "macro_f1": _metric_macro_f1,
    "accuracy": _metric_accuracy,
}


def bootstrap_confidence_interval(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "recall_invalid",
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric percentile bootstrap CI (Section 5.1: 10,000 resamples)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if len(yt) == 0:
        raise ValueError("Cannot bootstrap an empty array.")

    metric_fn = METRIC_REGISTRY[metric] if isinstance(metric, str) else metric
    point = float(metric_fn(yt, yp))

    rng = np.random.default_rng(seed)
    n = len(yt)
    samples = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[b] = metric_fn(yt[idx], yp[idx])

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point_estimate": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std": float(np.std(samples)),
        "confidence_level": confidence_level,
        "n_resamples": n_resamples,
    }


def paired_bootstrap_difference(
    y_true: Sequence[int] | np.ndarray,
    y_pred_a: Sequence[int] | np.ndarray,
    y_pred_b: Sequence[int] | np.ndarray,
    metric: str | Callable[[np.ndarray, np.ndarray], float] = "recall_invalid",
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap comparison of System A minus System B."""
    yt = np.asarray(y_true, dtype=int)
    ya = np.asarray(y_pred_a, dtype=int)
    yb = np.asarray(y_pred_b, dtype=int)
    metric_fn = METRIC_REGISTRY[metric] if isinstance(metric, str) else metric

    diff_point = float(metric_fn(yt, ya) - metric_fn(yt, yb))
    rng = np.random.default_rng(seed)
    n = len(yt)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[b] = metric_fn(yt[idx], ya[idx]) - metric_fn(yt[idx], yb[idx])

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value
    p_two_sided = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    p_two_sided = min(1.0, p_two_sided)

    return {
        "diff_point": diff_point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_two_sided": p_two_sided,
        "n_resamples": n_resamples,
    }


def evaluate_inference_logs(
    logs: Sequence[Dict[str, Any]],
    hourly_rate_usd: float = DEFAULT_H100_HOURLY_RATE_USD,
) -> Dict[str, Any]:
    """Pure-CPU evaluation directly from stored ACE JSONL inference logs."""
    if not logs:
        raise ValueError("Cannot evaluate empty inference logs.")

    y_true = np.array([BINARY_LABEL_TO_ID[row["gold_label"]] for row in logs], dtype=int)
    y_hybrid = np.array(
        [BINARY_LABEL_TO_ID[row["final_verdict"]] for row in logs], dtype=int
    )
    y_gk = np.array(
        [BINARY_LABEL_TO_ID[row["gatekeeper_pred"]] for row in logs], dtype=int
    )
    p_inv = np.array([float(row["p_inv"]) for row in logs], dtype=np.float64)
    routed = np.array([bool(row["routed_to_llm"]) for row in logs], dtype=bool)
    latencies = np.array(
        [float(row["total_latency_sec"]) for row in logs], dtype=np.float64
    )

    hybrid_metrics = compute_binary_metrics(y_true, y_hybrid)
    gk_metrics = compute_binary_metrics(y_true, y_gk, probs_invalid=p_inv)

    fine_grained: Optional[Dict[str, Dict[str, float]]] = None
    if all(row.get("gold_error_type") in LABEL_TO_ID for row in logs) and all(
        row.get("gatekeeper_error_type") in LABEL_TO_ID for row in logs
    ):
        yt_cls = np.array([LABEL_TO_ID[row["gold_error_type"]] for row in logs], dtype=int)
        yp_cls = np.array(
            [LABEL_TO_ID[row["gatekeeper_error_type"]] for row in logs], dtype=int
        )
        fine_grained = compute_fine_grained_error_metrics(yt_cls, yp_cls)

    mean_lat = float(np.mean(latencies))
    return {
        "num_samples": len(logs),
        "escalation_rate": float(np.mean(routed)),
        "escalated_samples": int(np.sum(routed)),
        "mean_latency_sec": mean_lat,
        "total_time_sec": float(np.sum(latencies)),
        "estimated_cost_per_million_usd": estimate_cost_per_million(
            mean_lat, hourly_rate_usd=hourly_rate_usd
        ),
        "hybrid_metrics": hybrid_metrics,
        "gatekeeper_standalone_metrics": gk_metrics,
        "fine_grained_gatekeeper_metrics": fine_grained,
        "error_types_order": list(ERROR_TYPES),
    }
