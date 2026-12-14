#!/usr/bin/env python3
"""Step 8: Run Baseline Benchmarks (Table 2 & Appendix H)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.schemas import load_claim_records, write_jsonl
from ace.evaluation.cost import estimate_cost_per_million
from ace.models.baselines import (
    FrozenEncoderLogisticBaseline,
    OpenAIZeroShotBaseline,
    TfidfLogisticBaseline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ACE baseline models.")
    parser.add_argument(
        "--baseline",
        choices=["tfidf_lr", "frozen_bert_lr", "vanilla_encoder", "gpt4o_zeroshot"],
        required=True,
    )
    parser.add_argument("--train_file", type=Path, default=None, help="Required for LR baselines.")
    parser.add_argument("--test_file", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--encoder_model", type=str, default="bert-base-uncased")
    parser.add_argument("--openai_model", type=str, default="gpt-4o")
    parser.add_argument("--hourly_rate_usd", type=float, default=3.00)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    test_records = load_claim_records(args.test_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.baseline == "tfidf_lr":
        if args.train_file is None:
            raise ValueError("--train_file is required for tfidf_lr.")
        train_records = load_claim_records(args.train_file)
        model = TfidfLogisticBaseline().fit(train_records)
        res = model.evaluate(test_records)
        summary = {
            "baseline": "tfidf_lr",
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "roc_auc": res["roc_auc"],
            "mean_latency_sec": res["mean_latency_sec"],
            "estimated_cost_per_million_usd": estimate_cost_per_million(
                res["mean_latency_sec"], hourly_rate_usd=args.hourly_rate_usd
            ),
        }
    elif args.baseline == "frozen_bert_lr":
        if args.train_file is None:
            raise ValueError("--train_file is required for frozen_bert_lr.")
        train_records = load_claim_records(args.train_file)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = FrozenEncoderLogisticBaseline(model_name=args.encoder_model).fit(
            train_records, device=device
        )
        res = model.evaluate(test_records, device=device)
        summary = {
            "baseline": f"frozen_{args.encoder_model}_lr",
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "roc_auc": res["roc_auc"],
            "mean_latency_sec": res["mean_latency_sec"],
            "estimated_cost_per_million_usd": estimate_cost_per_million(
                res["mean_latency_sec"], hourly_rate_usd=args.hourly_rate_usd
            ),
        }
    elif args.baseline == "vanilla_encoder":
        from torch.utils.data import DataLoader
        from transformers import AutoTokenizer

        from ace.data.datasets import ACEGatekeeperDataset
        from ace.models.gatekeeper import ACEGatekeeper, GatekeeperConfig, evaluate_gatekeeper

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(args.encoder_model)
        cfg = GatekeeperConfig(
            base_model=args.encoder_model,
            mode="unified",
            max_length=4096 if "longformer" in args.encoder_model.lower() else 512,
        )
        model = ACEGatekeeper(cfg)
        ds = ACEGatekeeperDataset(
            test_records,
            tokenizer=tokenizer,
            max_length=cfg.max_length,
            mode="unified",
            is_longformer=("longformer" in args.encoder_model.lower()),
        )
        loader = DataLoader(ds, batch_size=16, shuffle=False)
        res = evaluate_gatekeeper(model, loader, device=device, use_bf16=(device.type == "cuda"))["metrics"]
        summary = {
            "baseline": f"vanilla_{args.encoder_model}",
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "roc_auc": res["roc_auc"],
            "mean_latency_sec": res["mean_latency_sec"],
            "estimated_cost_per_million_usd": estimate_cost_per_million(
                res["mean_latency_sec"], hourly_rate_usd=args.hourly_rate_usd
            ),
        }
    else:
        evaluator = OpenAIZeroShotBaseline(model=args.openai_model)
        res = evaluator.evaluate(test_records)
        write_jsonl(args.output_dir / "gpt4o_predictions.jsonl", res["logs"])
        summary = {
            "baseline": f"openai_{args.openai_model}_zeroshot",
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "recall_invalid": res["recall_invalid"],
            "mean_latency_sec": res["mean_latency_sec"],
        }

    out_json = args.output_dir / f"baseline_{args.baseline}.json"
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
