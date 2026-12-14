"""Canonical K+1 legal error taxonomy grounded in USPTO MPEP standards.

Matches Section 3 (Table 1), Section 4.1 (Equations 1-2), and Appendix B.
Class c = 0 denotes a valid claim ("None" / "Pass"), and classes c = 1..5
denote the five statutory rejection categories under 35 U.S.C. §112 and MPEP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

ERROR_TYPES: Tuple[str, ...] = (
    "Antecedent",
    "Dependency",
    "Logical",
    "Ambiguity",
    "Syntax",
)

NUM_ERROR_TYPES: int = len(ERROR_TYPES)  # K = 5
NUM_CLASSES: int = NUM_ERROR_TYPES + 1   # K + 1 = 6

# Unified K+1 categorical mapping (Section 4.1)
LABEL_TO_ID: Dict[str, int] = {
    "None": 0,
    "Antecedent": 1,
    "Dependency": 2,
    "Logical": 3,
    "Ambiguity": 4,
    "Syntax": 5,
}
ID_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_ID.items()}

# Aliases accepted during ingestion of heterogeneous dataset schemas
_ERROR_ALIASES: Dict[str, str] = {
    "none": "None",
    "pass": "None",
    "valid": "None",
    "ok": "None",
    "": "None",
    "antecedent": "Antecedent",
    "antecedent basis": "Antecedent",
    "fail: antecedent": "Antecedent",
    "fail_antecedent": "Antecedent",
    "dependency": "Dependency",
    "dependency ref": "Dependency",
    "dependency ref.": "Dependency",
    "dependency reference": "Dependency",
    "fail: dependency": "Dependency",
    "fail_dependency": "Dependency",
    "logical": "Logical",
    "logical conflict": "Logical",
    "fail: logical": "Logical",
    "fail_logical": "Logical",
    "ambiguity": "Ambiguity",
    "indefiniteness": "Ambiguity",
    "fail: ambiguity": "Ambiguity",
    "fail_ambiguity": "Ambiguity",
    "syntax": "Syntax",
    "syntax violation": "Syntax",
    "fail: syntax": "Syntax",
    "fail_syntax": "Syntax",
}

BINARY_LABEL_TO_ID: Dict[str, int] = {"Pass": 0, "Fail": 1}
ID_TO_BINARY_LABEL: Dict[int, str] = {0: "Pass", 1: "Fail"}


@dataclass(frozen=True)
class ErrorCategorySpec:
    """Statutory specification for an MPEP error category (Appendix B)."""

    name: str
    class_id: int
    mpep_section: str
    nature: str
    description: str
    minimal_example: str


MPEP_DEFINITIONS: Dict[str, ErrorCategorySpec] = {
    "Antecedent": ErrorCategorySpec(
        name="Antecedent",
        class_id=1,
        mpep_section="MPEP §2173.05(e)",
        nature="Structural Verification (Long-Range Reference)",
        description=(
            "Referencing an element using a definite article without prior "
            "introduction."
        ),
        minimal_example='Ex: "The sensor..." appearing without a prior "a sensor".',
    ),
    "Dependency": ErrorCategorySpec(
        name="Dependency",
        class_id=2,
        mpep_section="MPEP §608.01(n)",
        nature="Structural Verification (Claim Hierarchy)",
        description=(
            "Invalid claim references, including forward referencing or "
            "circular dependencies."
        ),
        minimal_example=(
            'Ex: Claim 2 citing "The device of claim 5" '
            "(where claim 5 is subsequent)."
        ),
    ),
    "Logical": ErrorCategorySpec(
        name="Logical",
        class_id=3,
        mpep_section="35 U.S.C. §112(b)",
        nature="Semantic Reasoning (Inferential Reasoning)",
        description=(
            "Internal contradictions or physically impossible functional "
            "relationships."
        ),
        minimal_example='Ex: "A transparent layer made of opaque metal".',
    ),
    "Ambiguity": ErrorCategorySpec(
        name="Ambiguity",
        class_id=4,
        mpep_section="MPEP §2173.05(b)",
        nature="Semantic Reasoning (Semantic Interpretation)",
        description=(
            "Use of subjective or undefined degree terms that obscure the "
            "scope of the claim."
        ),
        minimal_example='Ex: "Heating to a substantially high temperature".',
    ),
    "Syntax": ErrorCategorySpec(
        name="Syntax",
        class_id=5,
        mpep_section="35 U.S.C. §112",
        nature="Structural Verification (Grammatical Structure)",
        description=(
            "Violations of formal grammatical structure or required patent "
            "formatting."
        ),
        minimal_example=(
            'Ex: Missing the transitional phrase "comprising" or incorrect '
            "punctuation."
        ),
    ),
}


def normalize_error_type(raw: str | None) -> str:
    """Normalize a raw error type string to a canonical key in LABEL_TO_ID."""
    if raw is None:
        return "None"
    key = raw.strip().lower()
    if key in _ERROR_ALIASES:
        return _ERROR_ALIASES[key]
    raise ValueError(
        f"Unknown error type {raw!r}. Expected one of {list(LABEL_TO_ID.keys())}."
    )


def normalize_binary_label(raw: str | int | bool) -> str:
    """Normalize a binary validity label to 'Pass' or 'Fail'."""
    if isinstance(raw, bool):
        return "Fail" if raw else "Pass"
    if isinstance(raw, int):
        if raw in ID_TO_BINARY_LABEL:
            return ID_TO_BINARY_LABEL[raw]
        raise ValueError(f"Invalid integer binary label: {raw}")
    cleaned = str(raw).strip().lower()
    if cleaned in {"pass", "valid", "0", "none", "accepted"}:
        return "Pass"
    if cleaned in {"fail", "invalid", "1", "rejected"}:
        return "Fail"
    raise ValueError(f"Unknown binary label: {raw!r}")


def class_id_to_binary_id(class_id: int) -> int:
    """Map K+1 class index (0=Pass, 1..K=Fail) to binary validity (0=Pass, 1=Fail)."""
    if class_id < 0 or class_id >= NUM_CLASSES:
        raise ValueError(f"class_id {class_id} out of range [0, {NUM_CLASSES - 1}].")
    return 0 if class_id == 0 else 1


def target_names_k_plus_1() -> List[str]:
    """Ordered human-readable display names for the K+1 taxonomy."""
    return [
        "Pass (None)",
        "Antecedent",
        "Dependency",
        "Logical",
        "Ambiguity",
        "Syntax",
    ]
