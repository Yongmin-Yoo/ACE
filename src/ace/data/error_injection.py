"""Multi-LLM rule-driven synthetic error injection pipeline (Section 3.1, Appendix C).

Supports resumable batch generation with vLLM (recommended on H100 GPUs) or
HuggingFace Transformers using the exact MPEP error injection prompts for
``Qwen/Qwen3-32B`` and ``google/gemma-3-27b-it``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from ace.data.cleaning import clean_generated_claim
from ace.prompts import build_error_injection_messages, format_llama3_chat
from ace.taxonomy import ERROR_TYPES

DEFAULT_GENERATOR_MODELS: Sequence[str] = (
    "Qwen/Qwen3-32B",
    "google/gemma-3-27b-it",
)


@dataclass
class InjectionConfig:
    """Configuration for synthetic negative claim generation."""

    model_id: str = "Qwen/Qwen3-32B"
    error_types: Sequence[str] = ERROR_TYPES
    max_model_len: int = 8192
    max_input_tokens: int = 7400
    template_token_buffer: int = 600
    max_new_tokens: int = 4096
    temperature: float = 0.3
    top_p: float = 0.95
    batch_size: int = 32
    gpu_memory_utilization: float = 0.90
    tensor_parallel_size: int = 1
    clean_outputs: bool = True


def load_processed_keys(output_path: str | Path) -> Set[str]:
    """Load already-generated ``unique_key`` entries for safe resumption."""
    path = Path(output_path)
    processed: Set[str] = set()
    if not path.exists():
        return processed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                key = row.get("unique_key") or (
                    f"{row['publication_number']}_{row['error_type']}"
                )
                processed.add(str(key))
            except (json.JSONDecodeError, KeyError):
                continue
    return processed


def prepare_injection_tasks(
    anchor_claims: Iterable[Dict[str, Any]],
    error_types: Sequence[str] = ERROR_TYPES,
    tokenizer: Any = None,
    max_input_tokens: int = 7400,
    template_token_buffer: int = 600,
    already_done: Optional[Set[str]] = None,
    model_id: str = "Qwen/Qwen3-32B",
) -> List[Dict[str, Any]]:
    """Expand valid USPTO anchor claims into prompt tasks for each error type."""
    done = already_done or set()
    tasks: List[Dict[str, Any]] = []

    for idx, row in enumerate(anchor_claims):
        pub_num = str(
            row.get("publication_number") or row.get("patent_id") or f"patent_{idx}"
        ).strip()
        original_claim = str(
            row.get("claims") or row.get("claim_text") or ""
        ).strip()
        if not original_claim:
            continue

        if tokenizer is not None:
            token_len = len(tokenizer(original_claim, add_special_tokens=False).input_ids)
            if token_len + template_token_buffer > max_input_tokens:
                continue

        for error_type in error_types:
            unique_key = f"{pub_num}_{error_type}_{model_id.split('/')[-1]}"
            legacy_key = f"{pub_num}_{error_type}"
            if unique_key in done or legacy_key in done:
                continue

            messages = build_error_injection_messages(original_claim, error_type)
            prompt = format_llama3_chat(
                messages, add_generation_prompt=True, tokenizer=tokenizer
            )
            tasks.append(
                {
                    "unique_key": unique_key,
                    "publication_number": pub_num,
                    "original_claim": original_claim,
                    "error_type": error_type,
                    "generator_model": model_id,
                    "prompt": prompt,
                }
            )
    return tasks


def run_injection_with_backend(
    tasks: Sequence[Dict[str, Any]],
    generate_fn: Callable[[List[str]], List[str]],
    output_path: str | Path,
    batch_size: int = 32,
    clean_outputs: bool = True,
) -> int:
    """Execute batched generation using any callable ``prompts -> texts`` backend."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out_path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            prompts = [t["prompt"] for t in batch]
            generations = generate_fn(prompts)
            if len(generations) != len(batch):
                raise RuntimeError(
                    f"Backend returned {len(generations)} texts for batch of {len(batch)}."
                )
            for task, raw_text in zip(batch, generations):
                cleaned = (
                    clean_generated_claim(raw_text) if clean_outputs else raw_text.strip()
                )
                record = {
                    "claim_id": task["unique_key"],
                    "unique_key": task["unique_key"],
                    "publication_number": task["publication_number"],
                    "label": "Fail",
                    "error_type": task["error_type"],
                    "original_claim": task["original_claim"],
                    "claim_text": cleaned,
                    "generated_claim": cleaned,
                    "raw_generation": raw_text,
                    "generator_model": task["generator_model"],
                    "source": "ACE-40k-synthetic",
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
            handle.flush()
    return written


def create_vllm_generator(config: InjectionConfig) -> Callable[[List[str]], List[str]]:
    """Build a batched vLLM generation callable for high-throughput GPU synthesis."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError(
            "vLLM is required for GPU synthetic error generation. "
            "Install it with: pip install vllm"
        ) from exc

    llm = LLM(
        model=config.model_id,
        tensor_parallel_size=config.tensor_parallel_size,
        dtype="bfloat16",
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_new_tokens,
        stop=["<|im_end|>", "<|eot_id|>", "<end_of_turn>"],
    )

    def _generate(prompts: List[str]) -> List[str]:
        outputs = llm.generate(prompts, sampling_params)
        return [out.outputs[0].text.strip() for out in outputs]

    return _generate
