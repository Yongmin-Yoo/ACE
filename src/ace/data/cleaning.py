"""Post-processing and strict format validation for LLM-generated claims.

Strips reasoning tags (e.g., ``<think>...</think>`` emitted by Qwen3 models),
markdown code fences, and conversational preambles prior to the first numbered
patent claim (e.g., ``1. A semiconductor device...``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*|```")
_CLAIM_START_RE = re.compile(r"(?:^|\n)\s*(\d+[.:)\-]\s*)", flags=re.MULTILINE)
_STRICT_START_RE = re.compile(r"^\s*\d+[.:)\-]\s*")


def clean_generated_claim(claim_text: str | None) -> str:
    """Remove ``<think>`` blocks, fences, and preambles before claim numbering."""
    if not claim_text:
        return ""
    processed = _THINK_TAG_RE.sub("", claim_text)
    processed = _CODE_FENCE_RE.sub("", processed)
    match = _CLAIM_START_RE.search(processed)
    if match:
        # Advance to the start of the captured claim number group
        processed = processed[match.start(1) :]
    return processed.strip()


def has_claim_numbering_error(claim_text: str | None) -> bool:
    """Return True if text does not start with a valid patent claim number."""
    if not claim_text:
        return True
    return _STRICT_START_RE.match(claim_text) is None


@dataclass
class CleaningReport:
    """Summary statistics produced while cleaning a synthetic JSONL dataset."""

    total_records: int
    initial_format_errors: int
    fixed_errors: int
    remaining_format_errors: int


def clean_claim_records(
    records: Iterable[Dict[str, Any]],
    text_field: str = "generated_claim",
    drop_malformed: bool = False,
) -> Tuple[List[Dict[str, Any]], CleaningReport]:
    """Apply ``clean_generated_claim`` across records and report format audit stats."""
    cleaned_records: List[Dict[str, Any]] = []
    total = 0
    initial_errors = 0
    remaining_errors = 0

    for rec in records:
        total += 1
        out = dict(rec)
        raw_text = out.get(text_field) or out.get("claim_text") or ""
        if has_claim_numbering_error(raw_text):
            initial_errors += 1

        cleaned = clean_generated_claim(raw_text)
        has_err = has_claim_numbering_error(cleaned)
        if has_err:
            remaining_errors += 1
            if drop_malformed:
                continue

        if text_field in out or "claim_text" not in out:
            out[text_field] = cleaned
        if "claim_text" in out:
            out["claim_text"] = cleaned
        cleaned_records.append(out)

    report = CleaningReport(
        total_records=total,
        initial_format_errors=initial_errors,
        fixed_errors=max(0, initial_errors - remaining_errors),
        remaining_format_errors=remaining_errors,
    )
    return cleaned_records, report
