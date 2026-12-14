"""ACE Hybrid Adaptive Inference Pipeline (Section 4.2, Equations 6-7).

Routes claims dynamically using the Stage 1 Gatekeeper's predictive entropy:
- Fast Path (U <= tau): immediate verdict from Gatekeeper p_bin = argmax(P_valid, P_inv)
- Rigorous Path (U > tau): selective escalation to Stage 2 Expert LLM executing CoPT
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ace.data.datasets import ACEGatekeeperDataset
from ace.data.schemas import ClaimRecord, InferenceLogRecord
from ace.evaluation.cost import estimate_cost_per_million
from ace.taxonomy import BINARY_LABEL_TO_ID

if TYPE_CHECKING:
    from ace.models.expert_llm import ExpertLLMEvaluator
    from ace.models.gatekeeper import ACEGatekeeper


class ACEHybridPipeline:
    """End-to-end Adaptive Cost-Efficient Evaluation (Stage 1 + Stage 2 CoPT)."""

    def __init__(
        self,
        gatekeeper: ACEGatekeeper,
        tokenizer: Any,
        expert_llm: Optional[ExpertLLMEvaluator],
        threshold_tau: float,
        entropy_mode: str = "binary",
        device: Optional[torch.device] = None,
        batch_size: int = 32,
        use_bf16: bool = False,
        hourly_rate_usd: float = 3.00,
    ) -> None:
        if entropy_mode not in {"binary", "k_plus_1"}:
            raise ValueError(f"entropy_mode must be 'binary' or 'k_plus_1', got {entropy_mode!r}.")
        self.gatekeeper = gatekeeper
        self.tokenizer = tokenizer
        self.expert_llm = expert_llm
        self.threshold_tau = float(threshold_tau)
        self.entropy_mode = entropy_mode
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.use_bf16 = use_bf16
        self.hourly_rate_usd = hourly_rate_usd

    def run(
        self,
        records: Sequence[ClaimRecord],
        stage1_only: bool = False,
        stage2_only: bool = False,
    ) -> Tuple[List[InferenceLogRecord], Dict[str, Any]]:
        """Execute ACE inference and return rich per-item logs plus aggregate metrics."""
        if stage1_only and stage2_only:
            raise ValueError("stage1_only and stage2_only cannot both be True.")
        if not stage1_only and self.expert_llm is None:
            raise ValueError("expert_llm must be provided unless stage1_only=True.")

        from ace.models.gatekeeper import predict_gatekeeper

        is_longformer = "longformer" in self.gatekeeper.config.base_model.lower()
        dataset = ACEGatekeeperDataset(
            records,
            tokenizer=self.tokenizer,
            max_length=self.gatekeeper.config.max_length,
            mode=self.gatekeeper.config.mode,
            is_longformer=is_longformer,
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        gk_out = predict_gatekeeper(
            self.gatekeeper, loader, device=self.device, use_bf16=self.use_bf16
        )

        routing_entropy = (
            gk_out["entropy_binary"]
            if self.entropy_mode == "binary"
            else gk_out["entropy_k_plus_1"]
        )

        logs: List[InferenceLogRecord] = []
        y_true: List[int] = []
        y_pred: List[int] = []
        total_latencies: List[float] = []
        escalated_count = 0

        for idx, rec in enumerate(records):
            u_bin = float(gk_out["entropy_binary"][idx])
            u_full = float(gk_out["entropy_k_plus_1"][idx])
            u_route = float(routing_entropy[idx])
            gk_verdict = gk_out["pred_binary_labels"][idx]
            gk_err_type = gk_out["pred_error_types"][idx]
            gk_lat = 0.0 if stage2_only else float(gk_out["latencies_sec"][idx])

            if stage2_only:
                escalate = True
            elif stage1_only:
                escalate = False
            else:
                # Eq. (6): Fast Path if U <= tau, Rigorous Path if U > tau
                escalate = u_route > self.threshold_tau

            llm_lat = 0.0
            llm_raw = None
            copt_reasoning = None
            copt_status = None
            gen_tokens = 0
            finish_reason = None

            if escalate:
                assert self.expert_llm is not None
                escalated_count += 1
                expert_pred = self.expert_llm.evaluate_claim(
                    rec.claim_text, gatekeeper_hint=gk_err_type
                )
                final_verdict = expert_pred.verdict
                llm_lat = expert_pred.latency_sec
                llm_raw = expert_pred.raw_output
                copt_reasoning = expert_pred.reasoning
                copt_status = expert_pred.parse_status
                gen_tokens = expert_pred.gen_token_count
                finish_reason = expert_pred.finish_reason
            else:
                final_verdict = gk_verdict

            total_lat = gk_lat + llm_lat
            total_latencies.append(total_lat)
            y_true.append(rec.binary_id)
            y_pred.append(BINARY_LABEL_TO_ID[final_verdict])

            logs.append(
                InferenceLogRecord(
                    item_id=rec.claim_id,
                    claim_text=rec.claim_text,
                    gold_label=rec.label,
                    gold_error_type=rec.error_type,
                    p_dist=[float(x) for x in gk_out["p_dist"][idx].tolist()],
                    p_valid=float(gk_out["p_valid"][idx]),
                    p_inv=float(gk_out["p_inv"][idx]),
                    entropy_binary=u_bin,
                    entropy_k_plus_1=u_full,
                    gatekeeper_pred=gk_verdict,
                    gatekeeper_error_type=gk_err_type,
                    routed_to_llm=escalate,
                    threshold_tau=self.threshold_tau,
                    final_verdict=final_verdict,
                    gatekeeper_latency_sec=gk_lat,
                    llm_latency_sec=llm_lat,
                    total_latency_sec=total_lat,
                    llm_raw_output=llm_raw,
                    copt_reasoning=copt_reasoning,
                    copt_parse_status=copt_status,
                    gen_token_count=gen_tokens,
                    finish_reason=finish_reason,
                )
            )

        from ace.evaluation.metrics import compute_binary_metrics

        binary_metrics = compute_binary_metrics(
            np.array(y_true, dtype=int),
            np.array(y_pred, dtype=int),
            probs_invalid=gk_out["p_inv"] if stage1_only else None,
        )
        mean_lat = float(np.mean(total_latencies)) if total_latencies else 0.0
        summary = {
            "num_samples": len(records),
            "mode": "stage1_only" if stage1_only else ("stage2_only" if stage2_only else "ace_hybrid"),
            "entropy_mode": self.entropy_mode,
            "threshold_tau": self.threshold_tau,
            "escalated_samples": escalated_count,
            "escalation_rate": float(escalated_count / max(1, len(records))),
            "mean_latency_sec": mean_lat,
            "total_time_sec": float(np.sum(total_latencies)),
            "estimated_cost_per_million_usd": estimate_cost_per_million(
                mean_lat, hourly_rate_usd=self.hourly_rate_usd
            ),
            **binary_metrics,
        }
        return logs, summary
