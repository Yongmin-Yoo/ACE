"""Dataset assembly and deterministic splitting for ACE-40k and ACE-Real112b.

Implements:
- Section 3 (Table 1): Balanced 1:1 ACE-40k assembly (20,000 Pass + 20,000 Fail,
  4,000 per error category across Antecedent, Dependency, Logical, Ambiguity, Syntax)
  with stratified 8:1:1 train/valid/test splits.
- Section 5.1: ACE-Real112b extraction from the Harvard USPTO Patent Dataset (HUPD)
  2016 filings (204 genuine §112(b) rejections + 204 matched valid claims = 408 total).
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ace.data.schemas import ClaimRecord
from ace.taxonomy import ERROR_TYPES

_SECTION_112B_RE = re.compile(
    r"(?:35\s*u\.?\s*s\.?\s*c\.?\s*§?\s*112\s*\(\s*b\s*\)|112\s*\(\s*b\s*\)|"
    r"112\s*,?\s*(?:second|2nd)\s*paragraph|indefinite(?:ness)?)",
    flags=re.IGNORECASE,
)


def assemble_balanced_ace40k(
    pass_records: Sequence[ClaimRecord],
    fail_records: Sequence[ClaimRecord],
    pass_count: int = 20000,
    per_error_count: int = 4000,
    seed: int = 42,
    balance_generators: bool = True,
) -> List[ClaimRecord]:
    """Assemble a strictly balanced 1:1 Pass/Fail dataset matching Table 1.

    When multiple LLM generators are present in ``fail_records`` (e.g., Qwen3-32B
    and Gemma-3-27B-IT) and ``balance_generators=True``, samples evenly across
    generators within each error category to mitigate single-model bias.
    """
    rng = random.Random(seed)

    valid_pool = [r for r in pass_records if r.label == "Pass" and r.claim_text.strip()]
    if len(valid_pool) < pass_count:
        raise ValueError(
            f"Requested {pass_count} Pass records, but only {len(valid_pool)} available."
        )
    valid_pool = list(valid_pool)
    rng.shuffle(valid_pool)
    selected: List[ClaimRecord] = valid_pool[:pass_count]

    by_error: Dict[str, List[ClaimRecord]] = defaultdict(list)
    for rec in fail_records:
        if rec.label == "Fail" and rec.error_type in ERROR_TYPES and rec.claim_text.strip():
            by_error[rec.error_type].append(rec)

    for et in ERROR_TYPES:
        pool = by_error.get(et, [])
        if len(pool) < per_error_count:
            raise ValueError(
                f"Requested {per_error_count} Fail records for {et!r}, "
                f"but only {len(pool)} available."
            )
        if balance_generators:
            by_gen: Dict[str, List[ClaimRecord]] = defaultdict(list)
            for rec in pool:
                by_gen[rec.generator_model or "default"].append(rec)
            gen_names = sorted(by_gen.keys())
            for g in gen_names:
                rng.shuffle(by_gen[g])

            chosen: List[ClaimRecord] = []
            quotas = [per_error_count // len(gen_names)] * len(gen_names)
            for i in range(per_error_count % len(gen_names)):
                quotas[i] += 1

            leftover: List[ClaimRecord] = []
            for g, q in zip(gen_names, quotas):
                take = min(q, len(by_gen[g]))
                chosen.extend(by_gen[g][:take])
                leftover.extend(by_gen[g][take:])

            if len(chosen) < per_error_count:
                rng.shuffle(leftover)
                chosen.extend(leftover[: per_error_count - len(chosen)])
            selected.extend(chosen[:per_error_count])
        else:
            pool_copy = list(pool)
            rng.shuffle(pool_copy)
            selected.extend(pool_copy[:per_error_count])

    rng.shuffle(selected)
    return selected


def stratified_split_records(
    records: Sequence[ClaimRecord],
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    group_by_publication: bool = False,
) -> Dict[str, List[ClaimRecord]]:
    """Split records into train/valid/test while stratifying by K+1 error_type.

    If ``group_by_publication=True`` and ``publication_number`` is populated,
    keeps minimal valid/invalid pairs from the same patent inside the same split
    to prevent cross-split leakage.
    """
    ratio_sum = train_ratio + valid_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}.")

    rng = random.Random(seed)
    splits: Dict[str, List[ClaimRecord]] = {"train": [], "valid": [], "test": []}

    if group_by_publication:
        groups: Dict[str, List[ClaimRecord]] = defaultdict(list)
        for idx, rec in enumerate(records):
            key = rec.publication_number or f"__solo_{idx}"
            groups[key].append(rec)
        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        n_groups = len(group_keys)
        n_train = int(round(n_groups * train_ratio))
        n_valid = int(round(n_groups * valid_ratio))
        for k in group_keys[:n_train]:
            splits["train"].extend(groups[k])
        for k in group_keys[n_train : n_train + n_valid]:
            splits["valid"].extend(groups[k])
        for k in group_keys[n_train + n_valid :]:
            splits["test"].extend(groups[k])
    else:
        buckets: Dict[str, List[ClaimRecord]] = defaultdict(list)
        for rec in records:
            buckets[rec.error_type].append(rec)

        for err_type in sorted(buckets.keys()):
            items = list(buckets[err_type])
            rng.shuffle(items)
            n = len(items)
            n_train = int(round(n * train_ratio))
            n_valid = int(round(n * valid_ratio))
            # Ensure train + valid <= n
            if n_train + n_valid > n:
                n_valid = max(0, n - n_train)
            splits["train"].extend(items[:n_train])
            splits["valid"].extend(items[n_train : n_train + n_valid])
            splits["test"].extend(items[n_train + n_valid :])

    for split_name in ("train", "valid", "test"):
        rng.shuffle(splits[split_name])
    return splits


def summarize_dataset_distribution(
    records: Sequence[ClaimRecord],
) -> Dict[str, Any]:
    """Compute binary and K+1 class distribution counts for verification."""
    binary_counts = Counter(r.label for r in records)
    error_counts = Counter(r.error_type for r in records)
    generator_counts = Counter(r.generator_model or "none" for r in records)
    return {
        "total": len(records),
        "binary_counts": dict(binary_counts),
        "error_type_counts": dict(error_counts),
        "generator_counts": dict(generator_counts),
    }


def _extract_first_or_full_claim(raw_claims: Any) -> str:
    """Normalize HUPD claim field (string or list of claim strings)."""
    if isinstance(raw_claims, str):
        return raw_claims.strip()
    if isinstance(raw_claims, list):
        cleaned = [str(c).strip() for c in raw_claims if str(c).strip()]
        return "\n".join(cleaned)
    return ""


def _has_112b_rejection(record: Dict[str, Any]) -> bool:
    """Detect whether a HUPD application record received a 35 U.S.C. §112(b) rejection."""
    for flag_key in ("has_112b_rejection", "rejection_112b", "is_112b_rejected"):
        if flag_key in record and record[flag_key] is not None:
            return bool(record[flag_key])

    for list_key in ("rejections", "office_action_rejections", "rejection_types"):
        val = record.get(list_key)
        if isinstance(val, (list, tuple)):
            joined = " ".join(str(x) for x in val)
            if _SECTION_112B_RE.search(joined):
                return True
        elif isinstance(val, str) and _SECTION_112B_RE.search(val):
            return True

    oa_text = str(record.get("office_action_text") or record.get("rejection_text") or "")
    if oa_text and _SECTION_112B_RE.search(oa_text):
        return True
    return False


def build_real112b_from_hupd_records(
    hupd_records: Iterable[Dict[str, Any]],
    filing_year: int = 2016,
    target_rejected: int = 204,
    include_balanced_valid: bool = True,
    seed: int = 42,
) -> Tuple[List[ClaimRecord], List[ClaimRecord]]:
    """Construct ACE-Real112b (positive-only) and its class-balanced extension (Section 5.1).

    Extracts one claim per HUPD application filed in ``filing_year`` that received
    a 35 U.S.C. §112(b) indefiniteness rejection, and optionally pairs them with
    an equal number of genuine granted/non-rejected claims from the same filing year.

    Returns:
        (positive_only_records, balanced_extension_records)
    """
    rng = random.Random(seed)
    rejected_pool: List[ClaimRecord] = []
    valid_pool: List[ClaimRecord] = []
    seen_apps: set[str] = set()

    for idx, row in enumerate(hupd_records):
        filing_date = str(row.get("filing_date") or row.get("filing_year") or "")
        if filing_year is not None and filing_date and not filing_date.startswith(str(filing_year)):
            continue

        app_id = str(
            row.get("application_number")
            or row.get("patent_number")
            or row.get("publication_number")
            or f"hupd_{idx}"
        ).strip()
        if app_id in seen_apps:
            continue

        claim_text = _extract_first_or_full_claim(row.get("claims") or row.get("claim_text"))
        if not claim_text:
            continue

        seen_apps.add(app_id)
        if _has_112b_rejection(row):
            rejected_pool.append(
                ClaimRecord(
                    claim_id=f"real112b_fail_{app_id}",
                    claim_text=claim_text,
                    label="Fail",
                    error_type="Ambiguity",  # §112(b) indefiniteness umbrella
                    publication_number=app_id,
                    source="ACE-Real112b",
                    metadata={"filing_date": filing_date, "statutory_basis": "35 U.S.C. §112(b)"},
                )
            )
        else:
            decision = str(row.get("decision") or "").upper()
            if decision in {"", "ACCEPTED", "GRANTED", "PATENTED"}:
                valid_pool.append(
                    ClaimRecord(
                        claim_id=f"real112b_pass_{app_id}",
                        claim_text=claim_text,
                        label="Pass",
                        error_type="None",
                        publication_number=app_id,
                        source="ACE-Real112b-Valid",
                        metadata={"filing_date": filing_date, "decision": decision or "ACCEPTED"},
                    )
                )

    rng.shuffle(rejected_pool)
    n_rej = min(target_rejected, len(rejected_pool))
    positive_only = rejected_pool[:n_rej]

    if not include_balanced_valid:
        return positive_only, list(positive_only)

    rng.shuffle(valid_pool)
    n_val = min(n_rej, len(valid_pool))
    balanced = list(positive_only) + valid_pool[:n_val]
    rng.shuffle(balanced)
    return positive_only, balanced
