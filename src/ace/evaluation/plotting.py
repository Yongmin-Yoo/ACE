"""Publication-ready matplotlib figure generators matching Figures 3, 4, and 5."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from ace.evaluation.cost import estimate_hybrid_cost


def plot_roc_curves(
    y_true: Sequence[int] | np.ndarray,
    model_scores: Mapping[str, Sequence[float] | np.ndarray],
    output_path: str | Path,
) -> Path:
    """Generate ROC curves comparing ACE Gatekeeper against baselines (Figure 3)."""
    yt = np.asarray(y_true, dtype=int)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray", label="Random Guess (AUC=0.5000)")

    for name, scores in model_scores.items():
        fpr, tpr, _ = roc_curve(yt, np.asarray(scores, dtype=np.float64))
        roc_auc = auc(fpr, tpr)
        linewidth = 2.4 if "ACE" in name else 1.5
        ax.plot(fpr, tpr, linewidth=linewidth, label=f"{name} (AUC={roc_auc:.4f})")

    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title("ROC Curves for Patent Claim Validity Discrimination")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_fine_grained_error_performance(
    fine_grained_metrics: Mapping[str, Mapping[str, float]],
    output_path: str | Path,
) -> Path:
    """Generate grouped bar chart of Gatekeeper Precision/Recall/F1 by error type (Figure 4)."""
    categories = [
        k
        for k in ("None", "Dependency", "Ambiguity", "Syntax", "Logical", "Antecedent")
        if k in fine_grained_metrics
    ]
    display = ["Pass (Valid)" if c == "None" else c for c in categories]

    precisions = [100.0 * fine_grained_metrics[c]["precision"] for c in categories]
    recalls = [100.0 * fine_grained_metrics[c]["recall"] for c in categories]
    f1s = [100.0 * fine_grained_metrics[c]["f1"] for c in categories]

    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.bar(x - width, precisions, width, label="Precision")
    ax.bar(x, recalls, width, label="Recall")
    ax.bar(x + width, f1s, width, label="F1-Score")

    ax.set_xticks(x)
    ax.set_xticklabels(display, rotation=15, ha="right")
    ax.set_ylabel("Performance (%)")
    ax.set_title("Fine-Grained Gatekeeper Performance by Error Type")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_risk_coverage_tradeoff(
    curve_points: Sequence[Mapping[str, float]],
    output_path: str | Path,
    optimal_gamma: Optional[float] = None,
    gatekeeper_latency_sec: float = 0.12,
    llm_latency_sec: float = 6.88,
    hourly_rate_usd: float = 3.00,
) -> Path:
    """Plot Retained F1 and Estimated Cost ($/1M) vs Escalation Rate (Figure 5)."""
    gammas = [100.0 * p["escalation_rate"] for p in curve_points]
    retained_f1 = [100.0 * p["retained_f1"] for p in curve_points]
    costs = [
        estimate_hybrid_cost(
            gatekeeper_latency_sec=gatekeeper_latency_sec,
            llm_latency_sec=llm_latency_sec,
            escalation_rate=p["escalation_rate"],
            hourly_rate_usd=hourly_rate_usd,
        )
        for p in curve_points
    ]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.bar(gammas, costs, width=2.0, alpha=0.45, color="#5b9bd5", label="Estimated Cost ($/1M)")
    ax1.set_xlabel("Escalation Rate (%)")
    ax1.set_ylabel("Estimated Cost ($ / 1M Claims)", color="#2f6ea5")

    ax2 = ax1.twinx()
    ax2.plot(gammas, retained_f1, color="#c0392b", marker="o", linewidth=2.0, label="Retained F1 (%)")
    ax2.set_ylabel("Retained F1-Score (%)", color="#c0392b")

    if optimal_gamma is not None:
        opt_pct = 100.0 * optimal_gamma
        nearest = min(curve_points, key=lambda p: abs(p["escalation_rate"] - optimal_gamma))
        ax2.scatter(
            [opt_pct],
            [100.0 * nearest["retained_f1"]],
            marker="*",
            s=180,
            color="#f1c40f",
            edgecolor="black",
            zorder=5,
            label=f"Optimal Operating Point ({opt_pct:.1f}%)",
        )

    ax1.set_title("Risk-Coverage Trade-off: Accuracy vs. Operational Cost")
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out
