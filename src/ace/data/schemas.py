"""Structured record schemas and JSONL serialization utilities."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ace.taxonomy import (
    BINARY_LABEL_TO_ID,
    LABEL_TO_ID,
    normalize_binary_label,
    normalize_error_type,
)


@dataclass
class ClaimRecord:
    """Canonical patent claim instance used across ACE-40k and ACE-Real112b."""

    claim_id: str
    claim_text: str
    label: str  # "Pass" or "Fail"
    error_type: str = "None"  # One of LABEL_TO_ID keys
    publication_number: str = ""
    original_claim: Optional[str] = None
    generator_model: Optional[str] = None
    source: str = "ACE-40k"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.label = normalize_binary_label(self.label)
        self.error_type = normalize_error_type(self.error_type)
        if self.label == "Pass" and self.error_type != "None":
            self.error_type = "None"

    @property
    def binary_id(self) -> int:
        return BINARY_LABEL_TO_ID[self.label]

    @property
    def class_id(self) -> int:
        return LABEL_TO_ID[self.error_type]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], index: int = 0) -> "ClaimRecord":
        text = (
            raw.get("claim_text")
            or raw.get("generated_claim")
            or raw.get("claims")
            or raw.get("text")
            or ""
        )
        pub_num = str(
            raw.get("publication_number")
            or raw.get("application_number")
            or raw.get("patent_id")
            or ""
        ).strip()
        claim_id = str(
            raw.get("claim_id")
            or raw.get("unique_key")
            or raw.get("id")
            or (f"{pub_num}_{index}" if pub_num else f"claim_{index}")
        )
        raw_err = raw.get("error_type")
        raw_label = raw.get("label")
        if raw_label is None:
            norm_err = normalize_error_type(raw_err)
            raw_label = "Pass" if norm_err == "None" else "Fail"
        if raw_err is None:
            raw_err = "None" if normalize_binary_label(raw_label) == "Pass" else "Ambiguity"
        return cls(
            claim_id=claim_id,
            claim_text=str(text),
            label=normalize_binary_label(raw_label),
            error_type=normalize_error_type(raw_err),
            publication_number=pub_num,
            original_claim=raw.get("original_claim"),
            generator_model=raw.get("generator_model"),
            source=str(raw.get("source", "ACE-40k")),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass
class InferenceLogRecord:
    """Rich raw prediction log enabling pure-CPU reanalysis and auditing."""

    item_id: str
    claim_text: str
    gold_label: Optional[str]
    gold_error_type: Optional[str]
    p_dist: List[float]
    p_valid: float
    p_inv: float
    entropy_binary: float
    entropy_k_plus_1: float
    gatekeeper_pred: str
    gatekeeper_error_type: str
    routed_to_llm: bool
    threshold_tau: float
    final_verdict: str
    gatekeeper_latency_sec: float
    llm_latency_sec: float
    total_latency_sec: float
    llm_raw_output: Optional[str] = None
    copt_reasoning: Optional[str] = None
    copt_parse_status: Optional[str] = None
    gen_token_count: int = 0
    finish_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file, skipping blank lines."""
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def write_jsonl(path: str | Path, records: Iterable[Dict[str, Any]]) -> int:
    """Write an iterable of dictionaries to a UTF-8 JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_claim_records(path: str | Path) -> List[ClaimRecord]:
    """Load and normalize a JSONL file into ``ClaimRecord`` objects."""
    raw_items = read_jsonl(path)
    return [ClaimRecord.from_dict(item, index=i) for i, item in enumerate(raw_items)]
