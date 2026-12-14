"""Stage 2 Expert LLM: QLoRA Instruction Tuning and Chain-of-Patent-Thought (CoPT).

Implements:
- Section 4.1 Stage 2 & Appendix D.2 (Table 8): 4-bit NF4 QLoRA fine-tuning of
  Llama-3-70B-Instruct (or Llama-3-8B-Instruct for Appendix H) with r=16, alpha=32,
  dropout=0.05, lr=2e-4, paged_adamw_32bit, bf16, batch_size=1, grad_accum=24,
  and response-only loss masking.
- Section 4.2 Stage 2 & Appendix F.2 (Table 11): CoPT schema-constrained protocol
  producing auditable 3-step reasoning + verdict JSON.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ace.data.datasets import ACESFTDataset, ResponseOnlyDataCollator
from ace.data.schemas import ClaimRecord
from ace.prompts import (
    build_copt_messages,
    build_few_shot_messages,
    build_sft_messages,
    format_llama3_chat,
)
from ace.taxonomy import normalize_binary_label

_JSON_BLOCK_RE = re.compile(r"\{.*\}", flags=re.DOTALL)
_VERDICT_RE = re.compile(
    r'"?verdict"?\s*[:=]\s*"?(Pass|Fail|Valid|Invalid)"?',
    flags=re.IGNORECASE,
)


@dataclass
class ExpertQLoRAConfig:
    """Hyperparameters matching Appendix D.2 Table 8."""

    base_model: str = "meta-llama/Meta-Llama-3-70B-Instruct"
    max_length: int = 4096
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str | List[str] = "all-linear"
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 24
    learning_rate: float = 2e-4
    optim: str = "paged_adamw_32bit"
    bf16: bool = True
    epochs: int = 3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_strategy: str = "epoch"
    include_error_type_aux: bool = False
    seed: int = 42


@dataclass
class ParsedCoPTOutput:
    """Structured result extracted from an Expert LLM completion."""

    verdict: str  # "Pass" or "Fail"
    reasoning: str
    parse_status: str  # "ok", "regex_fallback", or "failed"


@dataclass
class ExpertPrediction:
    """Full Stage 2 Expert LLM inference record including timing & token count."""

    verdict: str
    reasoning: str
    raw_output: str
    parse_status: str
    latency_sec: float
    gen_token_count: int
    finish_reason: str


def parse_copt_response(raw_text: str, default_verdict: str = "Fail") -> ParsedCoPTOutput:
    """Parse JSON verdict & CoPT reasoning robustly from LLM text output."""
    text = (raw_text or "").strip()
    if not text:
        return ParsedCoPTOutput(verdict=default_verdict, reasoning="", parse_status="failed")

    # Strip optional markdown code fences
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()

    candidates = [cleaned]
    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        candidates.append(match.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "verdict" in obj:
                verdict = normalize_binary_label(obj["verdict"])
                reasoning = str(obj.get("reasoning", "")).strip()
                return ParsedCoPTOutput(
                    verdict=verdict, reasoning=reasoning, parse_status="ok"
                )
        except (json.JSONDecodeError, ValueError):
            continue

    # Regex fallback when JSON contains unescaped quotes or trailing tokens
    v_match = _VERDICT_RE.search(cleaned)
    if v_match:
        verdict = normalize_binary_label(v_match.group(1))
        return ParsedCoPTOutput(
            verdict=verdict, reasoning=cleaned, parse_status="regex_fallback"
        )

    lowered = cleaned.lower()
    if "fail" in lowered and "pass" not in lowered:
        return ParsedCoPTOutput(
            verdict="Fail", reasoning=cleaned, parse_status="regex_fallback"
        )
    if "pass" in lowered and "fail" not in lowered:
        return ParsedCoPTOutput(
            verdict="Pass", reasoning=cleaned, parse_status="regex_fallback"
        )

    return ParsedCoPTOutput(
        verdict=default_verdict, reasoning=cleaned, parse_status="failed"
    )


def train_expert_qlora(
    train_records: Sequence[ClaimRecord],
    valid_records: Optional[Sequence[ClaimRecord]],
    config: ExpertQLoRAConfig,
    output_dir: str | Path,
) -> Path:
    """Fine-tune Llama-3 Expert Evaluator with 4-bit NF4 QLoRA and response-only masking."""
    try:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise ImportError(
            "Stage 2 QLoRA training requires `peft`, `bitsandbytes`, and `accelerate`. "
            "Install with: pip install peft bitsandbytes accelerate"
        ) from exc

    compute_dtype = (
        torch.bfloat16 if config.bnb_4bit_compute_dtype == "bfloat16" else torch.float16
    )
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.load_in_4bit,
        bnb_4bit_quant_type=config.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        config.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=compute_dtype,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    train_dataset = ACESFTDataset(
        train_records,
        tokenizer=tokenizer,
        max_length=config.max_length,
        include_error_type_aux=config.include_error_type_aux,
    )
    eval_dataset = (
        ACESFTDataset(
            valid_records,
            tokenizer=tokenizer,
            max_length=config.max_length,
            include_error_type_aux=config.include_error_type_aux,
        )
        if valid_records
        else None
    )

    collator = ResponseOnlyDataCollator(pad_token_id=int(tokenizer.pad_token_id))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        optim=config.optim,
        bf16=config.bf16,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.lr_scheduler_type,
        logging_steps=config.logging_steps,
        save_strategy=config.save_strategy,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        gradient_checkpointing=True,
        report_to="none",
        seed=config.seed,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    trainer.train()

    adapter_dir = out_path / "qlora_adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    return adapter_dir


class ExpertLLMEvaluator:
    """Stage 2 Expert Evaluator executing CoPT or baseline prompting protocols."""

    def __init__(
        self,
        protocol: str = "copt",
        generate_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
        tokenizer: Any = None,
        model: Any = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        use_gatekeeper_hint: bool = False,
    ) -> None:
        if protocol not in {"copt", "sft_zeroshot", "base_zeroshot", "base_fewshot"}:
            raise ValueError(f"Unsupported protocol: {protocol!r}")
        self.protocol = protocol
        self.generate_fn = generate_fn
        self.tokenizer = tokenizer
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.use_gatekeeper_hint = use_gatekeeper_hint

    @classmethod
    def from_pretrained(
        cls,
        base_model: str,
        adapter_path: Optional[str | Path] = None,
        protocol: str = "copt",
        load_in_4bit: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        use_gatekeeper_hint: bool = False,
    ) -> "ExpertLLMEvaluator":
        """Load Llama-3 base model with optional QLoRA adapter for Stage 2 inference."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {"device_map": "auto"}
        if load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = torch.bfloat16

        model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
        if adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError(
                    "Loading a QLoRA adapter requires `peft`: pip install peft"
                ) from exc
            model = PeftModel.from_pretrained(model, str(adapter_path))
        model.eval()

        return cls(
            protocol=protocol,
            tokenizer=tokenizer,
            model=model,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            use_gatekeeper_hint=use_gatekeeper_hint,
        )

    def build_prompt(
        self, claim_text: str, gatekeeper_hint: Optional[str] = None
    ) -> str:
        """Build the formatted Llama-3 prompt for the configured protocol."""
        if self.protocol == "copt":
            hint = gatekeeper_hint if self.use_gatekeeper_hint else None
            messages = build_copt_messages(claim_text, gatekeeper_hint=hint)
        elif self.protocol in {"sft_zeroshot", "base_zeroshot"}:
            messages = build_sft_messages(claim_text, verdict=None)
        elif self.protocol == "base_fewshot":
            messages = build_few_shot_messages(claim_text)
        else:
            raise ValueError(f"Unsupported protocol: {self.protocol!r}")
        return format_llama3_chat(
            messages, add_generation_prompt=True, tokenizer=self.tokenizer
        )

    @torch.no_grad()
    def evaluate_claim(
        self, claim_text: str, gatekeeper_hint: Optional[str] = None
    ) -> ExpertPrediction:
        """Run Stage 2 inference for a single claim and parse structured CoPT output."""
        prompt = self.build_prompt(claim_text, gatekeeper_hint=gatekeeper_hint)
        t0 = time.perf_counter()

        if self.generate_fn is not None:
            gen = self.generate_fn(prompt)
            raw_text = str(gen.get("text", ""))
            gen_tokens = int(gen.get("gen_token_count", len(raw_text.split())))
            finish_reason = str(gen.get("finish_reason", "stop"))
        elif self.model is not None and self.tokenizer is not None:
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            prompt_len = inputs["input_ids"].shape[1]
            do_sample = self.temperature > 0.0
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = self.temperature
            output_ids = self.model.generate(**inputs, **gen_kwargs)
            new_tokens = output_ids[0, prompt_len:]
            gen_tokens = int(new_tokens.shape[0])
            finish_reason = (
                "length" if gen_tokens >= self.max_new_tokens else "stop"
            )
            raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        else:
            raise RuntimeError(
                "ExpertLLMEvaluator requires either `generate_fn` or (`model` and `tokenizer`)."
            )

        latency_sec = time.perf_counter() - t0
        parsed = parse_copt_response(raw_text)
        return ExpertPrediction(
            verdict=parsed.verdict,
            reasoning=parsed.reasoning,
            raw_output=raw_text,
            parse_status=parsed.parse_status,
            latency_sec=latency_sec,
            gen_token_count=gen_tokens,
            finish_reason=finish_reason,
        )
