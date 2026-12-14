#!/usr/bin/env python3
"""Step 4: Train Stage 1 ACE Gatekeeper (Unified K+1 or Binary Ablation / 5-Fold CV)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.schemas import load_claim_records
from ace.models.gatekeeper import (
    ACEGatekeeper,
    GatekeeperConfig,
    GatekeeperTrainConfig,
    run_stratified_kfold_gatekeeper,
    train_gatekeeper,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 1 ACE Gatekeeper.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "gatekeeper.yaml")
    parser.add_argument("--train_file", type=Path, required=True, help="ACE-40k train JSONL.")
    parser.add_argument("--valid_file", type=Path, default=None, help="ACE-40k valid JSONL.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--base_model", type=str, default=None, help="Override HF encoder model.")
    parser.add_argument("--mode", type=str, choices=["unified", "binary"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--kfold", type=int, default=0, help="Run stratified K-fold CV (e.g., 5).")
    parser.add_argument("--tradeoff_lambda", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        cfg_raw = yaml.safe_load(handle)

    m_cfg = cfg_raw["model"]
    t_cfg = cfg_raw["training"]

    gk_config = GatekeeperConfig(
        base_model=args.base_model or m_cfg["base_model"],
        mode=args.mode or m_cfg.get("mode", "unified"),
        num_classes=int(m_cfg.get("num_classes", 6)),
        dropout=float(m_cfg.get("dropout", 0.1)),
        max_length=args.max_length or int(m_cfg.get("max_length", 512)),
    )
    train_config = GatekeeperTrainConfig(
        batch_size=args.batch_size or int(t_cfg.get("batch_size", 32)),
        learning_rate=args.learning_rate or float(t_cfg.get("learning_rate", 2e-5)),
        epochs=args.epochs or int(t_cfg.get("epochs", 5)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.1)),
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        bf16=bool(t_cfg.get("bf16", True)),
        seed=args.seed if args.seed is not None else int(t_cfg.get("seed", 42)),
        num_workers=int(t_cfg.get("num_workers", 4)),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(gk_config.base_model)
    train_records = load_claim_records(args.train_file)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.kfold and args.kfold >= 2:
        all_records = list(train_records)
        if args.valid_file is not None:
            all_records.extend(load_claim_records(args.valid_file))
        cv_summary = run_stratified_kfold_gatekeeper(
            records=all_records,
            model_factory=lambda: ACEGatekeeper(gk_config),
            tokenizer=tokenizer,
            train_config=train_config,
            device=device,
            n_folds=args.kfold,
            tradeoff_lambda=args.tradeoff_lambda,
            save_root=args.output_dir,
        )
        with (args.output_dir / "kfold_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(cv_summary, handle, indent=2)
        print(
            f"Completed {args.kfold}-fold CV | AURC={cv_summary['aurc_mean']:.4f} "
            f"+/- {cv_summary['aurc_std']:.4f} | gamma*={cv_summary['gamma_star_mean']:.3f}"
        )
        return

    if args.valid_file is None:
        raise ValueError("--valid_file is required when --kfold is not set.")
    valid_records = load_claim_records(args.valid_file)

    model = ACEGatekeeper(gk_config)
    result = train_gatekeeper(
        model=model,
        train_records=train_records,
        valid_records=valid_records,
        tokenizer=tokenizer,
        train_config=train_config,
        device=device,
        save_dir=args.output_dir,
    )
    with (args.output_dir / "train_history.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"Training complete. Best epoch={result['best_epoch']} | "
        f"Valid Macro-F1={result['best_valid_macro_f1']:.4f} | Saved to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
