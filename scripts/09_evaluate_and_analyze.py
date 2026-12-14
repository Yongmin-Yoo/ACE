#!/usr/bin/env python3
"""Step 9: Pure-CPU analysis from raw ACE JSONL logs (Tables 2-4, 9, 14, 15, CIs, Figures)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.schemas import read_jsonl
from ace.evaluation.metrics import (
    bootstrap_confidence_interval,
    evaluate_inference_logs,
    paired_bootstrap_difference,
)
from ace.evaluation.plotting import (
    plot_fine_grained_error_performance,
    plot_roc_curves,
)
from ace.routing.calibration import (
    simulate_ecological_imbalance,
    threshold_sensitivity_sweep,
)
from ace.routing.entropy import compare_binary_vs_k_plus_1_entropy
from ace.taxonomy import BINARY_LABEL_TO_ID


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pure-CPU statistical analysis and plotting from ACE raw prediction logs."
    )
    parser.add_argument("--hybrid_logs", type=Path, required=True, help="predictions_hybrid.jsonl")
    parser.add_argument("--stage2_logs", type=Path, default=None, help="Optional standalone Expert LLM logs for paired CIs & sweeps.")
    parser.add_argument("--calib_entropies", type=Path, default=None, help="valid_entropies.jsonl for Appendix I sensitivity sweep.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--bootstrap_resamples", type=int, default=10000)
    parser.add_argument("--hourly_rate_usd", type=float, default=3.00)
    parser.add_argument("--run_ecological_9to1", action="store_true", help="Run Appendix J 9:1 Pass:Fail simulation.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hybrid_logs = read_jsonl(args.hybrid_logs)
    report = evaluate_inference_logs(hybrid_logs, hourly_rate_usd=args.hourly_rate_usd)

    y_true = np.array([BINARY_LABEL_TO_ID[r["gold_label"]] for r in hybrid_logs], dtype=int)
    y_hybrid = np.array([BINARY_LABEL_TO_ID[r["final_verdict"]] for r in hybrid_logs], dtype=int)
    y_gk = np.array([BINARY_LABEL_TO_ID[r["gatekeeper_pred"]] for r in hybrid_logs], dtype=int)
    u_bin = np.array([float(r["entropy_binary"]) for r in hybrid_logs], dtype=np.float64)
    p_dist = np.array([r["p_dist"] for r in hybrid_logs], dtype=np.float64)
    p_inv = np.array([float(r["p_inv"]) for r in hybrid_logs], dtype=np.float64)

    report["entropy_comparison"] = compare_binary_vs_k_plus_1_entropy(p_dist)
    report["bootstrap_hybrid_recall"] = bootstrap_confidence_interval(
        y_true, y_hybrid, metric="recall_invalid", n_resamples=args.bootstrap_resamples, seed=args.seed
    )
    report["bootstrap_hybrid_macro_f1"] = bootstrap_confidence_interval(
        y_true, y_hybrid, metric="macro_f1", n_resamples=args.bootstrap_resamples, seed=args.seed
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage2_logs is not None:
        s2_logs = read_jsonl(args.stage2_logs)
        s2_by_id = {r["item_id"]: r for r in s2_logs}
        aligned_s2 = [
            BINARY_LABEL_TO_ID[s2_by_id[r["item_id"]]["final_verdict"]]
            for r in hybrid_logs
            if r["item_id"] in s2_by_id
        ]
        if len(aligned_s2) == len(hybrid_logs):
            y_llm = np.array(aligned_s2, dtype=int)
            report["bootstrap_expert_recall"] = bootstrap_confidence_interval(
                y_true, y_llm, metric="recall_invalid", n_resamples=args.bootstrap_resamples, seed=args.seed
            )
            report["paired_recall_hybrid_minus_expert"] = paired_bootstrap_difference(
                y_true, y_hybrid, y_llm, metric="recall_invalid", n_resamples=args.bootstrap_resamples, seed=args.seed
            )

            if args.calib_entropies is not None:
                cal_rows = read_jsonl(args.calib_entropies)
                cal_u = np.array([float(r["entropy_binary"]) for r in cal_rows], dtype=np.float64)
                report["threshold_sensitivity_sweep"] = threshold_sensitivity_sweep(
                    calib_uncertainties=cal_u,
                    eval_y_true=y_true,
                    eval_gk_pred=y_gk,
                    eval_llm_pred=y_llm,
                    eval_uncertainties=u_bin,
                    hourly_rate_usd=args.hourly_rate_usd,
                )

            if args.run_ecological_9to1 and len(np.unique(y_true)) == 2:
                tau = float(hybrid_logs[0]["threshold_tau"])
                report["ecological_validity_9to1"] = simulate_ecological_imbalance(
                    y_true=y_true,
                    gk_pred=y_gk,
                    llm_pred=y_llm,
                    uncertainties=u_bin,
                    threshold_tau=tau,
                    pass_to_fail_ratio=9.0,
                    hourly_rate_usd=args.hourly_rate_usd,
                    seed=args.seed,
                )

    if len(np.unique(y_true)) == 2:
        plot_roc_curves(
            y_true,
            {"ACE Gatekeeper": p_inv},
            output_path=args.output_dir / "roc_curve.png",
        )
    if report.get("fine_grained_gatekeeper_metrics"):
        plot_fine_grained_error_performance(
            report["fine_grained_gatekeeper_metrics"],
            output_path=args.output_dir / "fine_grained_error_performance.png",
        )

    out_path = args.output_dir / "analysis_report.json"
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Saved full analysis report to {out_path}")


if __name__ == "__main__":
    main()
