#!/usr/bin/env python3
"""Step 3: Construct ACE-Real112b and its 408-claim class-balanced extension from HUPD (Section 5.1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.dataset_builder import (
    build_real112b_from_hupd_records,
    summarize_dataset_distribution,
)
from ace.data.schemas import read_jsonl, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ACE-Real112b (204 rejections + 204 valid = 408 claims) from HUPD."
    )
    parser.add_argument(
        "--hupd_jsonl",
        type=Path,
        default=None,
        help="Pre-extracted local HUPD JSONL with claims & office-action §112(b) metadata.",
    )
    parser.add_argument(
        "--hf_dataset",
        type=str,
        default="HUPD/hupd",
        help="HuggingFace dataset ID when --hupd_jsonl is omitted.",
    )
    parser.add_argument("--hf_name", type=str, default="sample", help="HUPD HF config name.")
    parser.add_argument("--hf_split", type=str, default="train")
    parser.add_argument("--filing_year", type=int, default=2016)
    parser.add_argument("--target_rejected", type=int, default=204)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.hupd_jsonl is not None:
        source_records = read_jsonl(args.hupd_jsonl)
    else:
        from datasets import load_dataset

        ds = load_dataset(args.hf_dataset, name=args.hf_name, split=args.hf_split, streaming=True)
        source_records = ds

    positive_only, balanced = build_real112b_from_hupd_records(
        hupd_records=source_records,
        filing_year=args.filing_year,
        target_rejected=args.target_rejected,
        include_balanced_valid=True,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pos_path = args.output_dir / "ace_real112b_positive.jsonl"
    bal_path = args.output_dir / "ace_real112b_balanced.jsonl"
    write_jsonl(pos_path, (r.to_dict() for r in positive_only))
    write_jsonl(bal_path, (r.to_dict() for r in balanced))

    summary = {
        "positive_only": summarize_dataset_distribution(positive_only),
        "balanced_extension": summarize_dataset_distribution(balanced),
    }
    with (args.output_dir / "real112b_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Wrote {len(positive_only)} positive-only rejections -> {pos_path}")
    print(f"Wrote {len(balanced)} balanced claims -> {bal_path}")


if __name__ == "__main__":
    main()
