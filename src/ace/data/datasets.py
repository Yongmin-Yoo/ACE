"""PyTorch Dataset classes for Stage 1 Gatekeeper and Stage 2 Expert LLM SFT."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from ace.data.schemas import ClaimRecord
from ace.prompts import build_sft_messages, format_llama3_chat


class ACEGatekeeperDataset(Dataset):
    """Dataset for Stage 1 PatentBERT / encoder Gatekeeper training & evaluation.

    Supports both the main Unified K+1 Categorical formulation (``mode="unified"``)
    and the binary-only ablation (``mode="binary"``, Appendix H Table 14).
    """

    def __init__(
        self,
        records: Sequence[ClaimRecord],
        tokenizer: Any,
        max_length: int = 512,
        mode: str = "unified",
        is_longformer: bool = False,
    ) -> None:
        if mode not in {"unified", "binary"}:
            raise ValueError(f"mode must be 'unified' or 'binary', got {mode!r}.")
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mode = mode
        self.is_longformer = is_longformer

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        encoding = self.tokenizer(
            rec.claim_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        label_id = rec.class_id if self.mode == "unified" else rec.binary_id
        sample: Dict[str, Any] = {
            "item_id": rec.claim_id,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(label_id, dtype=torch.long),
            "binary_label": torch.tensor(rec.binary_id, dtype=torch.long),
            "error_type_label": torch.tensor(rec.class_id, dtype=torch.long),
        }
        if "token_type_ids" in encoding:
            sample["token_type_ids"] = encoding["token_type_ids"].squeeze(0)
        if self.is_longformer:
            global_mask = torch.zeros_like(input_ids)
            global_mask[0] = 1
            sample["global_attention_mask"] = global_mask
        return sample


class ACESFTDataset(Dataset):
    """Tokenized Supervised Fine-Tuning dataset for Stage 2 Expert LLM (Table 10).

    Applies response-only loss masking (Section 4.1 Stage 2): prompt tokens up to
    the assistant response header receive ``label = -100`` so cross-entropy loss
    is computed exclusively on the generated completion tokens.
    """

    def __init__(
        self,
        records: Sequence[ClaimRecord],
        tokenizer: Any,
        max_length: int = 4096,
        include_error_type_aux: bool = False,
    ) -> None:
        self.records = list(records)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_error_type_aux = include_error_type_aux

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        prompt_messages = build_sft_messages(rec.claim_text, verdict=None)
        full_messages = build_sft_messages(
            rec.claim_text,
            verdict=rec.label,
            error_type=rec.error_type,
            include_error_type_aux=self.include_error_type_aux,
        )

        prompt_text = format_llama3_chat(
            prompt_messages, add_generation_prompt=True, tokenizer=self.tokenizer
        )
        full_text = format_llama3_chat(
            full_messages, add_generation_prompt=False, tokenizer=self.tokenizer
        )
        completion_text = full_text[len(prompt_text) :]

        prompt_ids: List[int] = list(
            self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        )
        completion_ids: List[int] = list(
            self.tokenizer(completion_text, add_special_tokens=False)["input_ids"]
        )

        # Preserve completion tokens even when a patent claim exceeds max_length
        max_prompt_len = max(0, self.max_length - len(completion_ids))
        if len(prompt_ids) > max_prompt_len:
            prompt_ids = prompt_ids[:max_prompt_len]
        if len(completion_ids) > self.max_length:
            completion_ids = completion_ids[: self.max_length]

        input_ids: List[int] = prompt_ids + completion_ids
        attention_mask: List[int] = [1] * len(input_ids)
        labels: List[int] = ([-100] * len(prompt_ids)) + list(completion_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class ResponseOnlyDataCollator:
    """Dynamic padding collator preserving ``-100`` ignore index for SFT labels."""

    def __init__(self, pad_token_id: int, label_pad_token_id: int = -100) -> None:
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(f["input_ids"].size(0) for f in features)
        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for feat in features:
            seq_len = feat["input_ids"].size(0)
            pad_len = max_len - seq_len
            if pad_len > 0:
                input_ids = torch.cat(
                    [feat["input_ids"], torch.full((pad_len,), self.pad_token_id, dtype=torch.long)]
                )
                attention_mask = torch.cat(
                    [feat["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]
                )
                labels = torch.cat(
                    [
                        feat["labels"],
                        torch.full((pad_len,), self.label_pad_token_id, dtype=torch.long),
                    ]
                )
            else:
                input_ids = feat["input_ids"]
                attention_mask = feat["attention_mask"]
                labels = feat["labels"]

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": torch.stack(batch_input_ids, dim=0),
            "attention_mask": torch.stack(batch_attention_mask, dim=0),
            "labels": torch.stack(batch_labels, dim=0),
        }
