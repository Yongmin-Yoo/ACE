#!/usr/bin/env python3
"""Step 7: Run ACE Hybrid Inference (Stage 1 Gatekeeper + Selective Stage 2 CoPT)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.schemas import load_claim_records, write_jsonl
from ace.models.expert_llm import ExpertLLMEvaluator
from ace.models.gatekeeper import ACEGatekeeper
from ace.routing.pipeline import ACEHybridPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ACE Hybrid or standalone inference.")
    parser.add_argument("--input_file", type=Path, required=True, help="Test claims JSONL (ACE-40k or ACE-Real112b).")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--gatekeeper_dir", type=Path, required=True)
    parser.add_argument("--calibration_file", type=Path, default=None, help="calibration.json from step 06.")
    parser.add_argument("--threshold_tau", type=float, default=None, help="Manual tau override (paper: ~0.0762).")
    parser.add_argument("--entropy_mode", choices=["binary", "k_plus_1"], default="binary")
    parser.add_argument("--mode", choices=["hybrid", "stage1_only", "stage2_only"], default="hybrid")
    parser.add_argument("--expert_base_model", type=str, default="meta-llama/Meta-Llama-3-70B-Instruct")
    parser.add_argument("--expert_adapter_dir", type=Path, default=None, help="QLoRA adapter directory.")
    parser.add_argument(
        "--expert_protocol",
        choices=["copt", "sft_zeroshot", "base_zeroshot", "base_fewshot"],
        default="copt",
    )
    parser.add_argument("--no_4bit", action="store_true", help="Load expert LLM in BF16 instead of 4-bit NF4.")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hourly_rate_usd", type=float, default=3.00)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    tau = args.threshold_tau
    if tau is None and args.calibration_file is not None:
        with args.calibration_file.open("r", encoding="utf-8") as handle:
            calib_data = json.load(handle)
        tau = float(calib_data["calibration"]["threshold_tau"])
    if tau is None:
        tau = 0.0762  # Reference calibrated threshold reported in Section 5.3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gatekeeper = ACEGatekeeper.load_checkpoint(args.gatekeeper_dir, map_location=device)
    tokenizer = AutoTokenizer.from_pretrained(args.gatekeeper_dir)

    expert_llm = None
    if args.mode != "stage1_only":
        expert_llm = ExpertLLMEvaluator.from_pretrained(
            base_model=args.expert_base_model,
            adapter_path=args.expert_adapter_dir,
            protocol=args.expert_protocol,
            load_in_4bit=not args.no_4bit,
            max_new_tokens=args.max_new_tokens,
        )

    pipeline = ACEHybridPipeline(
        gatekeeper=gatekeeper,
        tokenizer=tokenizer,
        expert_llm=expert_llm,
        threshold_tau=tau,
        entropy_mode=args.entropy_mode,
        device=device,
        batch_size=args.batch_size,
        use_bf16=(device.type == "cuda"),
        hourly_rate_usd=args.hourly_rate_usd,
    )

    records = load_claim_records(args.input_file)
    logs, summary = pipeline.run(
        records,
        stage1_only=(args.mode == "stage1_only"),
        stage2_only=(args.mode == "stage2_only"),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / f"predictions_{args.mode}.jsonl"
    write_jsonl(log_path, (row.to_dict() for row in logs))
    with (args.output_dir / f"summary_{args.mode}.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(
        f"[{args.mode}] N={summary['num_samples']} | Acc={summary['accuracy']*100:.2f}% | "
        f"Macro-F1={summary['macro_f1']*100:.2f}% | Recall={summary['recall_invalid']*100:.2f}% | "
        f"Escalation={summary['escalation_rate']*100:.2f}% | "
        f"Est. Cost=${summary['estimated_cost_per_million_usd']:,.2f}/1M"
    )


if __name__ == "__main__":
    main()
