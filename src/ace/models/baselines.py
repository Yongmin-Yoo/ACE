"""Baseline models benchmarked in Table 2 and Appendix H.

Includes:
- TF-IDF + Logistic Regression
- Frozen Encoder (BERT) + Logistic Regression
- Proprietary Zero-Shot LLM Baseline (GPT-4o via OpenAI API, Appendix H)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

from ace.data.schemas import ClaimRecord
from ace.models.expert_llm import parse_copt_response
from ace.prompts import build_sft_messages
from ace.taxonomy import BINARY_LABEL_TO_ID


class TfidfLogisticBaseline:
    """Lexical baseline: TF-IDF features + L2 Logistic Regression (Table 2)."""

    def __init__(
        self,
        max_features: int = 50000,
        ngram_range: tuple[int, int] = (1, 2),
        max_iter: int = 1000,
        seed: int = 42,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )
        self.clf = LogisticRegression(
            max_iter=max_iter, random_state=seed, class_weight="balanced"
        )

    def fit(self, train_records: Sequence[ClaimRecord]) -> "TfidfLogisticBaseline":
        texts = [r.claim_text for r in train_records]
        y = np.array([r.binary_id for r in train_records], dtype=int)
        x = self.vectorizer.fit_transform(texts)
        self.clf.fit(x, y)
        return self

    def evaluate(self, test_records: Sequence[ClaimRecord]) -> Dict[str, Any]:
        texts = [r.claim_text for r in test_records]
        y_true = np.array([r.binary_id for r in test_records], dtype=int)

        t0 = time.perf_counter()
        x = self.vectorizer.transform(texts)
        probs = self.clf.predict_proba(x)[:, 1]
        y_pred = (probs >= 0.5).astype(int)
        elapsed = time.perf_counter() - t0

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, probs))
            if len(np.unique(y_true)) == 2
            else None,
            "mean_latency_sec": float(elapsed / max(1, len(test_records))),
            "probs_invalid": probs,
            "y_pred": y_pred,
            "y_true": y_true,
        }


class FrozenEncoderLogisticBaseline:
    """Frozen BERT [CLS] representation + Logistic Regression baseline (Table 2)."""

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 512,
        batch_size: int = 32,
        seed: int = 42,
        encoder: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.clf = LogisticRegression(max_iter=1000, random_state=seed)

    def _ensure_loaded(self, device: torch.device) -> None:
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.encoder is None:
            self.encoder = AutoModel.from_pretrained(self.model_name)
        self.encoder.to(device)
        self.encoder.eval()

    @torch.no_grad()
    def encode(self, texts: Sequence[str], device: torch.device) -> np.ndarray:
        self._ensure_loaded(device)
        chunks: List[np.ndarray] = []
        for i in range(0, len(texts), self.batch_size):
            batch_texts = list(texts[i : i + self.batch_size])
            enc = self.tokenizer(
                batch_texts,
                max_length=self.max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            out = self.encoder(**enc)
            cls_emb = out.last_hidden_state[:, 0, :].float().cpu().numpy()
            chunks.append(cls_emb)
        return np.vstack(chunks) if chunks else np.zeros((0, 0))

    def fit(
        self, train_records: Sequence[ClaimRecord], device: torch.device
    ) -> "FrozenEncoderLogisticBaseline":
        x = self.encode([r.claim_text for r in train_records], device=device)
        y = np.array([r.binary_id for r in train_records], dtype=int)
        self.clf.fit(x, y)
        return self

    def evaluate(
        self, test_records: Sequence[ClaimRecord], device: torch.device
    ) -> Dict[str, Any]:
        y_true = np.array([r.binary_id for r in test_records], dtype=int)
        t0 = time.perf_counter()
        x = self.encode([r.claim_text for r in test_records], device=device)
        probs = self.clf.predict_proba(x)[:, 1]
        y_pred = (probs >= 0.5).astype(int)
        elapsed = time.perf_counter() - t0
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, probs))
            if len(np.unique(y_true)) == 2
            else None,
            "mean_latency_sec": float(elapsed / max(1, len(test_records))),
            "probs_invalid": probs,
            "y_pred": y_pred,
            "y_true": y_true,
        }


class OpenAIZeroShotBaseline:
    """Proprietary zero-shot baseline (GPT-4o on ACE-Real112b, Appendix H)."""

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.0,
        max_tokens: int = 128,
        client: Any = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise ImportError(
                    "GPT-4o baseline requires `openai`: pip install openai"
                ) from exc
            self._client = OpenAI()
        return self._client

    def evaluate(self, records: Sequence[ClaimRecord]) -> Dict[str, Any]:
        client = self._get_client()
        y_true: List[int] = []
        y_pred: List[int] = []
        raw_logs: List[Dict[str, Any]] = []
        latencies: List[float] = []

        for rec in records:
            messages = build_sft_messages(rec.claim_text, verdict=None)
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            elapsed = time.perf_counter() - t0
            raw_text = resp.choices[0].message.content or ""
            parsed = parse_copt_response(raw_text)

            y_true.append(rec.binary_id)
            y_pred.append(BINARY_LABEL_TO_ID[parsed.verdict])
            latencies.append(elapsed)
            raw_logs.append(
                {
                    "item_id": rec.claim_id,
                    "gold_label": rec.label,
                    "pred_label": parsed.verdict,
                    "raw_output": raw_text,
                    "parse_status": parsed.parse_status,
                    "latency_sec": elapsed,
                }
            )

        y_true_arr = np.array(y_true, dtype=int)
        y_pred_arr = np.array(y_pred, dtype=int)
        return {
            "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
            "macro_f1": float(
                f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
            ),
            "recall_invalid": float(
                np.mean(y_pred_arr[y_true_arr == 1] == 1)
                if np.any(y_true_arr == 1)
                else 0.0
            ),
            "mean_latency_sec": float(np.mean(latencies)) if latencies else 0.0,
            "logs": raw_logs,
        }
