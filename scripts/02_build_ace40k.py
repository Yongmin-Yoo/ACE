#!/usr/bin/env python3
"""Step 2: Clean, balance (1:1), and split ACE-40k into 8:1:1 JSONL files (Section 3, Table 1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.cleaning import clean_claim_records
from ace.data.dataset_builder import (
    assemble_balanced_ace40k,
    stratified_split_records,
    summarize_dataset_distribution,
)
from ace.data.schemas import ClaimRecord, read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build balanced ACE-40k splits.")
    parser.add_argument("--pass_input", type=Path, required=True, help="CSV or JSONL of valid USPTO claims.")
    parser.add_argument(
        "--fail_inputs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more JSONL files of synthetically corrupted claims (e.g., Qwen3 + Gemma3).",
    )
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for train/valid/test JSONL.")
    parser.add_argument("--pass_count", type=int, default=20000, help="Target valid samples (Table 1: 20,000).")
    parser.add_argument("--per_error_count", type=int, default=4000, help="Target per error type (Table 1: 4,000).")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--valid_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--drop_malformed", action="store_true", help="Drop claims failing numbering validation.")
    parser.add_argument("--group_by_publication", action="store_true", help="Prevent patent overlap across splits.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_pass_records(path: Path) -> List[ClaimRecord]:
    if path.suffix.lower() == ".jsonl":
        raw_rows = read_jsonl(path)
    else:
        raw_rows = pd.read_csv(path).to_dict(orient="records")
    records: List[ClaimRecord] = []
    for idx, row in enumerate(raw_rows):
        row = dict(row)
        row.setdefault("label", "Pass")
        row.setdefault("error_type", "None")
        records.append(ClaimRecord.from_dict(row, index=idx))
    return records


def main() -> None:
    args = parse_args()
    pass_records = load_pass_records(args.pass_input)

    raw_fail_rows = []
    for fpath in args.fail_inputs:
        raw_fail_rows.extend(read_jsonl(fpath))

    cleaned_rows, clean_report = clean_claim_records(
        raw_fail_rows,
        text_field="generated_claim",
        drop_malformed=args.drop_malformed,
    )
    print(f"Cleaning report: {clean_report}")
    fail_records = [ClaimRecord.from_dict(r, index=i) for i, r in enumerate(cleaned_rows)]

    balanced = assemble_balanced_ace40k(
        pass_records=pass_records,
        fail_records=fail_records,
        pass_count=args.pass_count,
        per_error_count=args.per_error_count,
        seed=args.seed,
        balance_generators=True,
    )
    splits = stratified_split_records(
        balanced,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        group_by_publication=args.group_by_publication,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"full": summarize_dataset_distribution(balanced), "splits": {}}
    for name, items in splits.items():
        out_file = args.output_dir / f"ace_{name}.jsonl"
        write_jsonl(out_file, (item.to_dict() for item in items))
        summary["splits"][name] = summarize_dataset_distribution(items)
        print(f"Wrote {len(items)} records -> {out_file}")

    with (args.output_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
