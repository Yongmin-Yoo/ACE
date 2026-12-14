"""Exact prompt templates and Llama-3 chat formatters from the ACE paper.

Includes:
- Appendix C.1: Rule-driven synthetic error injection prompts for all 5 MPEP categories.
- Appendix F.1 (Table 10): Standard SFT prompt template.
- Appendix F.2 (Table 11): Chain of Patent Thought (CoPT) System Prompt Override
  and 2-shot in-context demonstrations.
- Section 5.4 / Table 2: Zero-shot and 2-shot LLM baseline prompts.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from ace.taxonomy import normalize_error_type

# ---------------------------------------------------------------------------
# Appendix C.1: Synthetic Error Injection Prompts with In-Context Examples
# ---------------------------------------------------------------------------
ERROR_INJECTION_SYSTEM_PROMPT = (
    "You are a Senior Patent Prosecutor expert in USPTO patent claim drafting "
    "and MPEP examination standards."
)

ERROR_INJECTION_PROMPTS: Dict[str, str] = {
    "Antecedent": """ROLE: Senior Patent Prosecutor
TASK: Rewrite the provided claim set to introduce 5-15 Antecedent Basis Errors.
DEFINITION: An antecedent error occurs when a claim element is introduced with a definite article (e.g., "the lever", "said lever") without having been previously introduced with an indefinite article (e.g., "a lever").
EXAMPLE:
[Original] A device comprising a sensor; wherein the sensor captures data.
[Error] A device comprising a processor; wherein the sensor captures data. ("the sensor" lacks a precedent "a sensor")
REQUIREMENTS:
1. Preserve claim structure and numbering.
2. Replace valid references with unmatched elements (e.g., "the handle" when no handle exists).
3. Output ONLY the revised claims.
TARGET CLAIMS: {claim_text}""",
    "Dependency": """ROLE: Senior Patent Prosecutor
TASK: Rewrite the claim set to introduce 5-15 Dependency Errors.
DEFINITION: A dependency error involves incorrect cross-referencing, such as referencing a non-existent claim or a future claim (forward referencing).
EXAMPLE:
[Original] The method of claim 1, further comprising...
[Error] The method of claim 8, further comprising... (If claim 8 does not exist or is subsequent).
REQUIREMENTS:
1. Modify the "claim X" references to invalid numbers.
2. Create circular dependencies (e.g., Claim 2 cites Claim 3, Claim 3 cites Claim 2).
3. Output ONLY the revised claims.
TARGET CLAIMS: {claim_text}""",
    "Logical": """ROLE: Senior Patent Prosecutor
TASK: Rewrite the claim set to introduce 5-15 Logical Errors.
DEFINITION: Logical errors include internal contradictions, physical impossibilities, or inconsistent element properties.
EXAMPLE:
[Original] A transparent glass layer acting as a window.
[Error] A transparent glass layer made of opaque steel. (Contradiction: transparent vs. opaque steel).
REQUIREMENTS:
1. Insert conflicting adjectives or impossible functional relationships.
2. Do not alter the grammatical structure, only the semantic logic.
3. Output ONLY the revised claims.
TARGET CLAIMS: {claim_text}""",
    "Ambiguity": """ROLE: Senior Patent Prosecutor
TASK: Rewrite the claim set to introduce 5-15 Ambiguity (Indefiniteness) Errors.
DEFINITION: Claims must be definite. Errors involve subjective terms of degree without metric definitions.
EXAMPLE:
[Original] Heating the water to 100 degrees Celsius.
[Error] Heating the water to a substantially high temperature. ("Substantially high" is indefinite).
REQUIREMENTS:
1. Replace precise numerical values with vague terms (e.g., "about", "approximately", "strong", "large").
2. Output ONLY the revised claims.
TARGET CLAIMS: {claim_text}""",
    "Syntax": """ROLE: Senior Patent Prosecutor
TASK: Rewrite the claim set to introduce 5-15 Syntax Errors.
DEFINITION: Violations of formal claim formatting, punctuation, or missing transitional phrases.
EXAMPLE:
[Original] A system comprising: a processor; and a memory.
[Error] A system includes a processor a memory (Missing "comprising", missing semicolons/commas).
REQUIREMENTS:
1. Remove or corrupt transitional phrases (comprising, consisting of).
2. Delete necessary punctuation (semicolons, periods).
3. Output ONLY the revised claims.
TARGET CLAIMS: {claim_text}""",
}


# ---------------------------------------------------------------------------
# Appendix F.1 (Table 10): Standard SFT Prompt Template
# ---------------------------------------------------------------------------
STANDARD_SFT_SYSTEM_PROMPT = (
    "You are a Senior Patent Attorney.\n"
    "Your task is to evaluate the validity of a patent claim based on specific error types.\n"
    'If ANY error exists, output {"verdict": "Fail"}. '
    'If NO error, output {"verdict": "Pass"}.'
)

# ---------------------------------------------------------------------------
# Appendix F.2 (Table 11): Chain of Patent Thought (CoPT) Protocol Prompt
# ---------------------------------------------------------------------------
COPT_SYSTEM_PROMPT = """You are a Senior Patent Attorney.
Your task is to evaluate the validity of a patent claim based on specific error types.

[Special Instruction]: To ensure strict adherence to 35 U.S.C. § 112, you must explicitly document your reasoning process using the Chain of Patent Thought (CoPT) protocol before concluding.

1. [Element Parsing]: Identify preamble, transition, and body elements.
2. [Statutory Compliance]: Check for Antecedent Basis errors, Indefinite terms, and Logical Contradictions.
3. [Verdict]: Determine if the claim passes or fails based strictly on the above.

Output Requirement:
You must return a JSON object containing a "reasoning" field (for the step-by-step analysis) and a "verdict" field ("Pass" or "Fail").
Format: {"reasoning": "Step 1... Step 2...", "verdict": "Pass/Fail"}"""

COPT_SHOT_1_CLAIM = (
    "A semiconductor device comprising a substrate, a gate structure formed "
    "over the substrate, and a spacer adjacent to the gate structure."
)
COPT_SHOT_1_RESPONSE = json.dumps(
    {
        "reasoning": (
            "Step 1 [Element Parsing]: The claim includes a substrate, a gate "
            "structure, and a spacer. Step 2 [Statutory Compliance]: 'the "
            "substrate' and 'the gate structure' have clear antecedent bases "
            "from the preamble. No indefinite terms or logical conflicts found. "
            "Step 3 [Verdict]: The claim meets all 35 U.S.C. § 112 requirements."
        ),
        "verdict": "Pass",
    },
    ensure_ascii=False,
)

COPT_SHOT_2_CLAIM = (
    "A device comprising a processor; wherein the sensor captures data based on input."
)
COPT_SHOT_2_RESPONSE = json.dumps(
    {
        "reasoning": (
            "Step 1 [Element Parsing]: The claim introduces a processor but "
            "explicitly recites 'the sensor' in the body. Step 2 [Statutory "
            "Compliance]: The term 'the sensor' lacks a proper antecedent basis "
            "(i.e., 'a sensor' was never introduced). This is a violation of "
            "35 U.S.C. § 112(b). Step 3 [Verdict]: The claim is invalid due to "
            "lack of antecedent basis."
        ),
        "verdict": "Fail",
    },
    ensure_ascii=False,
)

LLAMA3_ASSISTANT_HEADER = "<|start_header_id|>assistant<|end_header_id|>\n\n"


def build_error_injection_messages(
    claim_text: str, error_type: str
) -> List[Dict[str, str]]:
    """Build chat messages for rule-driven synthetic error injection (Appendix C.1)."""
    canonical = normalize_error_type(error_type)
    if canonical not in ERROR_INJECTION_PROMPTS:
        raise ValueError(
            f"Error injection requires a failure category, got {error_type!r}."
        )
    return [
        {"role": "system", "content": ERROR_INJECTION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ERROR_INJECTION_PROMPTS[canonical].format(
                claim_text=claim_text.strip()
            ),
        },
    ]


def build_sft_messages(
    claim_text: str,
    verdict: Optional[str] = None,
    error_type: Optional[str] = None,
    include_error_type_aux: bool = False,
) -> List[Dict[str, str]]:
    """Build chat messages for Standard SFT training / inference (Table 10).

    When ``verdict`` is provided, appends the assistant supervision target.
    If ``include_error_type_aux=True`` and ``error_type`` is supplied, embeds
    the fine-grained error type as auxiliary supervision (Section 4.1).
    """
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": STANDARD_SFT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Claim: {claim_text.strip()}"},
    ]
    if verdict is not None:
        payload: Dict[str, Any] = {"verdict": verdict}
        if include_error_type_aux and error_type is not None:
            payload["error_type"] = normalize_error_type(error_type)
        messages.append(
            {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}
        )
    return messages


def build_few_shot_messages(claim_text: str) -> List[Dict[str, str]]:
    """Build 2-shot baseline prompt (1 Pass, 1 Fail; Section 5.4, Table 2)."""
    return [
        {"role": "system", "content": STANDARD_SFT_SYSTEM_PROMPT},
        {"role": "user", "content": f'Claim: "{COPT_SHOT_1_CLAIM}"'},
        {"role": "assistant", "content": json.dumps({"verdict": "Pass"})},
        {"role": "user", "content": f'Claim: "{COPT_SHOT_2_CLAIM}"'},
        {"role": "assistant", "content": json.dumps({"verdict": "Fail"})},
        {"role": "user", "content": f'Claim: "{claim_text.strip()}"'},
    ]


def build_copt_messages(
    claim_text: str,
    gatekeeper_hint: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build the full Stage 2 CoPT prompt with 2-shot demonstrations (Table 11).

    Optionally appends a diagnostic hint from the Stage 1 K+1 Gatekeeper if
    requested in experimental ablations; by default matches Table 11 verbatim.
    """
    target_user = f'Claim: "{claim_text.strip()}"'
    if gatekeeper_hint:
        canonical = normalize_error_type(gatekeeper_hint)
        if canonical != "None":
            target_user += f"\n[Gatekeeper Diagnostic Hint: suspected {canonical} defect]"

    return [
        {"role": "system", "content": COPT_SYSTEM_PROMPT},
        {"role": "user", "content": f'Claim: "{COPT_SHOT_1_CLAIM}"'},
        {"role": "assistant", "content": COPT_SHOT_1_RESPONSE},
        {"role": "user", "content": f'Claim: "{COPT_SHOT_2_CLAIM}"'},
        {"role": "assistant", "content": COPT_SHOT_2_RESPONSE},
        {"role": "user", "content": target_user},
    ]


def format_llama3_chat(
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool = True,
    tokenizer: Any = None,
) -> str:
    """Format messages with Llama-3 chat headers (Appendix F).

    Uses ``tokenizer.apply_chat_template`` when a tokenizer with a chat template
    is available; otherwise falls back to the exact Llama-3-Instruct template.
    """
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    parts: List[str] = ["<|begin_of_text|>"]
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(
            f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
        )
    if add_generation_prompt:
        parts.append(LLAMA3_ASSISTANT_HEADER)
    return "".join(parts)
