#!/usr/bin/env python3
"""Step 5: Train Stage 2 Expert LLM with 4-bit NF4 QLoRA & response-only masking (Table 8)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.schemas import load_claim_records
from ace.models.expert_llm import ExpertQLoRAConfig, train_expert_qlora


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Stage 2 Llama-3 QLoRA Expert Evaluator.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "expert_qlora.yaml")
    parser.add_argument("--train_file", type=Path, required=True, help="ACE-40k train JSONL.")
    parser.add_argument("--valid_file", type=Path, default=None, help="Optional ACE-40k valid JSONL.")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--base_model", type=str, default=None, help="Override Llama-3 base model.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--include_error_type_aux", action="store_true", help="Include K+1 error_type auxiliary target.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    m_cfg = raw["model"]
    l_cfg = raw["lora"]
    t_cfg = raw["training"]

    qlora_cfg = ExpertQLoRAConfig(
        base_model=args.base_model or m_cfg["base_model"],
        max_length=int(m_cfg.get("max_length", 4096)),
        load_in_4bit=bool(m_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=str(m_cfg.get("bnb_4bit_quant_type", "nf4")),
        bnb_4bit_compute_dtype=str(m_cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        bnb_4bit_use_double_quant=bool(m_cfg.get("bnb_4bit_use_double_quant", True)),
        lora_r=int(l_cfg.get("r", 16)),
        lora_alpha=int(l_cfg.get("lora_alpha", 32)),
        lora_dropout=float(l_cfg.get("lora_dropout", 0.05)),
        target_modules=l_cfg.get("target_modules", "all-linear"),
        per_device_train_batch_size=int(t_cfg.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(t_cfg.get("gradient_accumulation_steps", 24)),
        learning_rate=float(t_cfg.get("learning_rate", 2e-4)),
        optim=str(t_cfg.get("optim", "paged_adamw_32bit")),
        bf16=bool(t_cfg.get("bf16", True)),
        epochs=args.epochs or int(t_cfg.get("epochs", 3)),
        warmup_ratio=float(t_cfg.get("warmup_ratio", 0.03)),
        lr_scheduler_type=str(t_cfg.get("lr_scheduler_type", "cosine")),
        logging_steps=int(t_cfg.get("logging_steps", 10)),
        save_strategy=str(t_cfg.get("save_strategy", "epoch")),
        include_error_type_aux=args.include_error_type_aux,
        seed=int(t_cfg.get("seed", 42)),
    )

    train_records = load_claim_records(args.train_file)
    valid_records = load_claim_records(args.valid_file) if args.valid_file else None

    adapter_dir = train_expert_qlora(
        train_records=train_records,
        valid_records=valid_records,
        config=qlora_cfg,
        output_dir=args.output_dir,
    )
    print(f"Saved Stage 2 QLoRA adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
