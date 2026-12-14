"""Stage 1 Gatekeeper via Unified Multitask Categorical Projection (Section 4.1).

Implements:
- Eq. (1): p_dist = softmax(W_e h + b_e) in R^{K+1}
- Eq. (2): L_GK = -sum_{c=0}^K y_c log p_dist^(c)
- Appendix D.1 (Table 7): PatentBERT-base training protocol (max_len=512, bs=32,
  lr=2e-5, epochs=5, weight_decay=0.01).
- Appendix H (Table 14): Binary-only Gatekeeper head ablation (mode="binary").
- Appendix J: Stratified 5-fold cross-validation stability evaluation.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModel, get_linear_schedule_with_warmup

from ace.data.datasets import ACEGatekeeperDataset
from ace.data.schemas import ClaimRecord
from ace.routing.entropy import (
    compute_binary_entropy,
    compute_k_plus_1_entropy,
    marginalize_validity_probs,
)
from ace.taxonomy import ID_TO_BINARY_LABEL, ID_TO_LABEL, NUM_CLASSES


@dataclass
class GatekeeperConfig:
    """Architecture configuration for Stage 1 ACE Gatekeeper."""

    base_model: str = "anferico/bert-for-patents"
    mode: str = "unified"  # "unified" (K+1 = 6) or "binary" (2)
    num_classes: int = NUM_CLASSES
    dropout: float = 0.1
    max_length: int = 512

    def __post_init__(self) -> None:
        if self.mode == "binary":
            self.num_classes = 2
        elif self.mode == "unified":
            if self.num_classes < 2:
                raise ValueError("num_classes must be >= 2 for unified mode.")
        else:
            raise ValueError(f"Unsupported mode: {self.mode!r}")


@dataclass
class GatekeeperTrainConfig:
    """Training hyperparameters matching Appendix D.1 Table 7."""

    batch_size: int = 32
    learning_rate: float = 2e-5
    epochs: int = 5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    bf16: bool = True
    seed: int = 42
    num_workers: int = 0


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ACEGatekeeper(nn.Module):
    """Encoder Gatekeeper with Unified Categorical Projection (Eq. 1-2)."""

    def __init__(
        self,
        config: GatekeeperConfig,
        encoder: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = AutoModel.from_pretrained(config.base_model)

        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(hidden_size, config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        global_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        encoder_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None and "token_type_ids" in self.encoder.forward.__code__.co_varnames:
            encoder_kwargs["token_type_ids"] = token_type_ids
        if (
            global_attention_mask is not None
            and "global_attention_mask" in self.encoder.forward.__code__.co_varnames
        ):
            encoder_kwargs["global_attention_mask"] = global_attention_mask

        outputs = self.encoder(**encoder_kwargs)
        # Latent claim representation h from [CLS] token (Section 4.1)
        hidden_cls = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(self.dropout(hidden_cls))
        probs = F.softmax(logits, dim=-1)

        result: Dict[str, torch.Tensor] = {
            "logits": logits,
            "probs": probs,
            "embeddings": hidden_cls,
        }
        if labels is not None:
            # Eq. (2): standard cross-entropy over K+1 classes (or 2 in binary ablation)
            result["loss"] = F.cross_entropy(logits, labels)
        return result

    def save_checkpoint(
        self,
        save_dir: str | Path,
        tokenizer: Any = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist model weights, config JSON, and optionally tokenizer."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), out_dir / "gatekeeper.pt")
        payload = asdict(self.config)
        if extra_metadata:
            payload["metadata"] = extra_metadata
        with (out_dir / "gatekeeper_config.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(out_dir)
        return out_dir

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        encoder: Optional[nn.Module] = None,
        map_location: str | torch.device = "cpu",
    ) -> "ACEGatekeeper":
        """Restore a saved ACEGatekeeper checkpoint from disk."""
        ckpt_path = Path(checkpoint_dir)
        with (ckpt_path / "gatekeeper_config.json").open("r", encoding="utf-8") as handle:
            raw_cfg = json.load(handle)
        raw_cfg.pop("metadata", None)
        config = GatekeeperConfig(**raw_cfg)
        model = cls(config=config, encoder=encoder)
        state = torch.load(ckpt_path / "gatekeeper.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state)
        return model


@torch.no_grad()
def predict_gatekeeper(
    model: ACEGatekeeper,
    data_loader: DataLoader,
    device: torch.device,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Run Gatekeeper inference and compute probabilities, entropies, and latency."""
    model.eval()
    model.to(device)

    item_ids: List[str] = []
    all_probs: List[np.ndarray] = []
    all_binary_labels: List[int] = []
    all_error_labels: List[int] = []
    per_sample_latencies: List[float] = []

    autocast_enabled = use_bf16 and device.type == "cuda"

    for batch in data_loader:
        batch_size = batch["input_ids"].size(0)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        token_type_ids = batch.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        global_attention_mask = batch.get("global_attention_mask")
        if global_attention_mask is not None:
            global_attention_mask = global_attention_mask.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                global_attention_mask=global_attention_mask,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        per_sample_latencies.extend([elapsed / max(1, batch_size)] * batch_size)

        probs_np = out["probs"].float().cpu().numpy()
        all_probs.append(probs_np)
        item_ids.extend(list(batch["item_id"]))
        all_binary_labels.extend(batch["binary_label"].cpu().numpy().tolist())
        all_error_labels.extend(batch["error_type_label"].cpu().numpy().tolist())

    p_dist = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, model.config.num_classes))
    p_valid, p_inv = marginalize_validity_probs(p_dist)
    u_binary = compute_binary_entropy(p_valid, p_inv)
    u_k_plus_1 = compute_k_plus_1_entropy(p_dist)

    pred_binary = (p_inv >= p_valid).astype(int)
    pred_class = np.argmax(p_dist, axis=1) if len(p_dist) else np.array([], dtype=int)

    return {
        "item_ids": item_ids,
        "p_dist": p_dist,
        "p_valid": p_valid,
        "p_inv": p_inv,
        "entropy_binary": u_binary,
        "entropy_k_plus_1": u_k_plus_1,
        "pred_binary": pred_binary,
        "pred_class": pred_class,
        "pred_binary_labels": [ID_TO_BINARY_LABEL[int(x)] for x in pred_binary],
        "pred_error_types": [
            ID_TO_LABEL.get(int(x), "Fail" if int(x) > 0 else "None")
            for x in pred_class
        ],
        "gold_binary": np.array(all_binary_labels, dtype=int),
        "gold_class": np.array(all_error_labels, dtype=int),
        "latencies_sec": np.array(per_sample_latencies, dtype=float),
        "mean_latency_sec": float(np.mean(per_sample_latencies)) if per_sample_latencies else 0.0,
    }


def evaluate_gatekeeper(
    model: ACEGatekeeper,
    data_loader: DataLoader,
    device: torch.device,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Evaluate Gatekeeper accuracy, Macro-F1, ROC-AUC, and latency."""
    preds = predict_gatekeeper(model, data_loader, device=device, use_bf16=use_bf16)
    y_true = preds["gold_binary"]
    y_pred = preds["pred_binary"]
    p_inv = preds["p_inv"]

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        if len(y_true)
        else 0.0,
        "mean_latency_sec": preds["mean_latency_sec"],
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, p_inv))
    else:
        metrics["roc_auc"] = None
    return {"metrics": metrics, "predictions": preds}


def train_gatekeeper(
    model: ACEGatekeeper,
    train_records: Sequence[ClaimRecord],
    valid_records: Sequence[ClaimRecord],
    tokenizer: Any,
    train_config: GatekeeperTrainConfig,
    device: torch.device,
    save_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train Stage 1 Gatekeeper with Unified Categorical Projection (Section 4.1)."""
    set_seed(train_config.seed)
    is_longformer = "longformer" in model.config.base_model.lower()

    train_ds = ACEGatekeeperDataset(
        train_records,
        tokenizer=tokenizer,
        max_length=model.config.max_length,
        mode=model.config.mode,
        is_longformer=is_longformer,
    )
    valid_ds = ACEGatekeeperDataset(
        valid_records,
        tokenizer=tokenizer,
        max_length=model.config.max_length,
        mode=model.config.mode,
        is_longformer=is_longformer,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    total_steps = max(1, len(train_loader) * train_config.epochs)
    warmup_steps = int(total_steps * train_config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    autocast_enabled = train_config.bf16 and device.type == "cuda"
    history: List[Dict[str, Any]] = []
    best_f1 = -1.0
    best_epoch = 0

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        running_loss = 0.0
        steps = 0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            global_attention_mask = batch.get("global_attention_mask")
            if global_attention_mask is not None:
                global_attention_mask = global_attention_mask.to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    global_attention_mask=global_attention_mask,
                    labels=labels,
                )
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.max_grad_norm)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1

        avg_train_loss = running_loss / max(1, steps)
        val_result = evaluate_gatekeeper(
            model, valid_loader, device=device, use_bf16=train_config.bf16
        )
        val_metrics = val_result["metrics"]

        epoch_summary = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "valid_accuracy": val_metrics["accuracy"],
            "valid_macro_f1": val_metrics["macro_f1"],
            "valid_roc_auc": val_metrics["roc_auc"],
        }
        history.append(epoch_summary)

        if val_metrics["macro_f1"] >= best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            if save_dir is not None:
                model.save_checkpoint(
                    save_dir=save_dir,
                    tokenizer=tokenizer,
                    extra_metadata={"best_epoch": best_epoch, "best_valid_macro_f1": best_f1},
                )

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_valid_macro_f1": best_f1,
    }


def run_stratified_kfold_gatekeeper(
    records: Sequence[ClaimRecord],
    model_factory: Callable[[], ACEGatekeeper],
    tokenizer: Any,
    train_config: GatekeeperTrainConfig,
    device: torch.device,
    n_folds: int = 5,
    tradeoff_lambda: float = 0.25,
    save_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Stratified K-fold CV for Gatekeeper uncertainty stability (Section 5, Appendix J).

    Independently retrains the Gatekeeper per fold while preserving the proportion
    of each error category, computes held-out predictive entropy, and calibrates
    Risk-Coverage AURC and optimal escalation rate gamma* per fold.
    """
    from ace.routing.calibration import calibrate_routing_threshold

    strat_labels = np.array([r.class_id for r in records], dtype=int)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=train_config.seed)

    fold_results: List[Dict[str, Any]] = []
    aurcs: List[float] = []
    gamma_stars: List[float] = []
    aucs: List[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(records)), strat_labels), start=1):
        train_sub = [records[i] for i in train_idx]
        val_sub = [records[i] for i in val_idx]

        fold_cfg = GatekeeperTrainConfig(**asdict(train_config))
        fold_cfg.seed = train_config.seed + fold_idx
        model = model_factory()
        fold_save_dir = Path(save_root) / f"fold_{fold_idx}" if save_root else None

        train_out = train_gatekeeper(
            model=model,
            train_records=train_sub,
            valid_records=val_sub,
            tokenizer=tokenizer,
            train_config=fold_cfg,
            device=device,
            save_dir=fold_save_dir,
        )

        is_longformer = "longformer" in model.config.base_model.lower()
        val_ds = ACEGatekeeperDataset(
            val_sub,
            tokenizer=tokenizer,
            max_length=model.config.max_length,
            mode=model.config.mode,
            is_longformer=is_longformer,
        )
        val_loader = DataLoader(val_ds, batch_size=train_config.batch_size, shuffle=False)
        eval_out = evaluate_gatekeeper(model, val_loader, device=device, use_bf16=train_config.bf16)
        preds = eval_out["predictions"]

        calib = calibrate_routing_threshold(
            y_true=preds["gold_binary"],
            y_pred=preds["pred_binary"],
            uncertainties=preds["entropy_binary"],
            tradeoff_lambda=tradeoff_lambda,
        )

        aurcs.append(calib.aurc_error)
        gamma_stars.append(calib.optimal_gamma)
        if eval_out["metrics"]["roc_auc"] is not None:
            aucs.append(eval_out["metrics"]["roc_auc"])

        fold_results.append(
            {
                "fold": fold_idx,
                "best_valid_macro_f1": train_out["best_valid_macro_f1"],
                "metrics": eval_out["metrics"],
                "optimal_gamma": calib.optimal_gamma,
                "threshold_tau": calib.threshold_tau,
                "aurc_error": calib.aurc_error,
                "aurc_f1_risk": calib.aurc_f1_risk,
            }
        )

    return {
        "n_folds": n_folds,
        "folds": fold_results,
        "aurc_mean": float(np.mean(aurcs)),
        "aurc_std": float(np.std(aurcs)),
        "gamma_star_mean": float(np.mean(gamma_stars)),
        "gamma_star_std": float(np.std(gamma_stars)),
        "roc_auc_mean": float(np.mean(aucs)) if aucs else None,
        "roc_auc_std": float(np.std(aucs)) if aucs else None,
    }
