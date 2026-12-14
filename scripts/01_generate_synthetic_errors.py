#!/usr/bin/env python3
"""Step 1: Rule-driven synthetic error injection for ACE-40k (Section 3.1, Appendix C).

Reads valid USPTO granted patent claims (CSV or JSONL with columns `publication_number`
and `claims` / `claim_text`) and injects targeted MPEP errors using Qwen/Qwen3-32B
or google/gemma-3-27b-it via vLLM. Resumes automatically from existing JSONL outputs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.error_injection import (
    InjectionConfig,
    create_vllm_generator,
    load_processed_keys,
    prepare_injection_tasks,
    run_injection_with_backend,
)
from ace.data.schemas import read_jsonl
from ace.taxonomy import ERROR_TYPES


def load_anchor_claims(path: Path, max_samples: int | None = None) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        rows = read_jsonl(path)
    else:
        df = pd.read_csv(path)
        rows = df.to_dict(orient="records")
    if max_samples is not None:
        rows = rows[:max_samples]
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic MPEP error claims.")
    parser.add_argument("--input", type=Path, required=True, help="CSV or JSONL of valid USPTO claims.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path (appended/resumed).")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-32B", help="Generator HF model ID.")
    parser.add_argument("--error_types", nargs="+", default=list(ERROR_TYPES), choices=list(ERROR_TYPES))
    parser.add_argument("--max_samples", type=int, default=None, help="Cap number of anchor claims.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--max_input_tokens", type=int, default=7400)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--no_clean", action="store_true", help="Disable V3 <think>/preamble cleaning.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer

    anchors = load_anchor_claims(args.input, max_samples=args.max_samples)
    print(f"Loaded {len(anchors)} valid anchor claims from {args.input}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    already_done = load_processed_keys(args.output)
    tasks = prepare_injection_tasks(
        anchor_claims=anchors,
        error_types=args.error_types,
        tokenizer=tokenizer,
        max_input_tokens=args.max_input_tokens,
        already_done=already_done,
        model_id=args.model_id,
    )
    print(f"Already processed: {len(already_done)} | Remaining tasks: {len(tasks)}")
    if not tasks:
        print("Nothing left to generate.")
        return

    cfg = InjectionConfig(
        model_id=args.model_id,
        error_types=args.error_types,
        max_model_len=args.max_model_len,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        clean_outputs=not args.no_clean,
    )
    generator = create_vllm_generator(cfg)
    written = run_injection_with_backend(
        tasks=tasks,
        generate_fn=generator,
        output_path=args.output,
        batch_size=args.batch_size,
        clean_outputs=cfg.clean_outputs,
    )
    print(f"Generated and saved {written} corrupted claims to {args.output}")


if __name__ == "__main__":
    main()
