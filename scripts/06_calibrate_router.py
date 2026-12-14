#!/usr/bin/env python3
"""Step 6: Calibrate entropy routing threshold tau via Risk-Coverage Trade-off (Eq. 5)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.datasets import ACEGatekeeperDataset
from ace.data.schemas import load_claim_records, write_jsonl
from ace.evaluation.plotting import plot_risk_coverage_tradeoff
from ace.models.gatekeeper import ACEGatekeeper, predict_gatekeeper
from ace.routing.calibration import calibrate_routing_threshold
from ace.routing.entropy import compare_binary_vs_k_plus_1_entropy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate ACE uncertainty threshold tau.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "routing.yaml")
    parser.add_argument("--gatekeeper_dir", type=Path, required=True)
    parser.add_argument("--valid_file", type=Path, required=True, help="ACE-40k validation JSONL.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--entropy_mode", choices=["binary", "k_plus_1"], default=None)
    parser.add_argument("--tradeoff_lambda", type=float, default=None)
    parser.add_argument("--target_escalation_rate", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    r_cfg = cfg["routing"]
    c_cfg = cfg["cost"]

    entropy_mode = args.entropy_mode or r_cfg.get("entropy_mode", "binary")
    tradeoff_lambda = (
        args.tradeoff_lambda
        if args.tradeoff_lambda is not None
        else float(r_cfg.get("tradeoff_lambda", 0.25))
    )
    target_rate = (
        args.target_escalation_rate
        if args.target_escalation_rate is not None
        else r_cfg.get("target_escalation_rate")
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ACEGatekeeper.load_checkpoint(args.gatekeeper_dir, map_location=device)
    tokenizer = AutoTokenizer.from_pretrained(args.gatekeeper_dir)

    valid_records = load_claim_records(args.valid_file)
    is_longformer = "longformer" in model.config.base_model.lower()
    ds = ACEGatekeeperDataset(
        valid_records,
        tokenizer=tokenizer,
        max_length=model.config.max_length,
        mode=model.config.mode,
        is_longformer=is_longformer,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    preds = predict_gatekeeper(model, loader, device=device, use_bf16=(device.type == "cuda"))

    uncertainties = (
        preds["entropy_binary"] if entropy_mode == "binary" else preds["entropy_k_plus_1"]
    )
    calib = calibrate_routing_threshold(
        y_true=preds["gold_binary"],
        y_pred=preds["pred_binary"],
        uncertainties=uncertainties,
        tradeoff_lambda=tradeoff_lambda,
        gamma_min=float(r_cfg.get("gamma_min", 0.0)),
        gamma_max=float(r_cfg.get("gamma_max", 0.50)),
        gamma_step=float(r_cfg.get("gamma_step", 0.01)),
        target_escalation_rate=target_rate,
    )
    entropy_corr = compare_binary_vs_k_plus_1_entropy(preds["p_dist"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    calib_payload = {
        "entropy_mode": entropy_mode,
        "calibration": calib.to_dict(),
        "binary_vs_k_plus_1_entropy": entropy_corr,
        "gatekeeper_mean_latency_sec": preds["mean_latency_sec"],
    }
    with (args.output_dir / "calibration.json").open("w", encoding="utf-8") as handle:
        json.dump(calib_payload, handle, indent=2)

    # Save raw validation entropy scores for zero-recalibration sweeps (Appendix I)
    val_rows = [
        {
            "item_id": preds["item_ids"][i],
            "gold_binary": int(preds["gold_binary"][i]),
            "pred_binary": int(preds["pred_binary"][i]),
            "p_valid": float(preds["p_valid"][i]),
            "p_inv": float(preds["p_inv"][i]),
            "entropy_binary": float(preds["entropy_binary"][i]),
            "entropy_k_plus_1": float(preds["entropy_k_plus_1"][i]),
        }
        for i in range(len(valid_records))
    ]
    write_jsonl(args.output_dir / "valid_entropies.jsonl", val_rows)

    plot_risk_coverage_tradeoff(
        calib.curve_points,
        output_path=args.output_dir / "risk_coverage_tradeoff.png",
        optimal_gamma=calib.optimal_gamma,
        gatekeeper_latency_sec=preds["mean_latency_sec"] or 0.12,
        hourly_rate_usd=float(c_cfg.get("hourly_rate_usd", 3.00)),
    )
    print(
        f"Calibrated gamma*={calib.optimal_gamma:.3f}, tau={calib.threshold_tau:.6f}, "
        f"Retained F1={calib.retained_f1_at_optimal:.4f}, AURC={calib.aurc_error:.4f}, "
        f"Spearman(bin vs K+1)={entropy_corr['spearman_rho']:.4f}"
    )


if __name__ == "__main__":
    main()
