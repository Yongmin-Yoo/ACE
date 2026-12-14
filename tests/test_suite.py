"""Comprehensive offline unit and integration tests for the ACE codebase.

Runs completely offline on CPU without external datasets or pretrained weights,
using tiny randomly initialized BertModel instances and deterministic synthetic
patent claims.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ace.data.cleaning import (
    clean_claim_records,
    clean_generated_claim,
    has_claim_numbering_error,
)
from ace.data.dataset_builder import (
    assemble_balanced_ace40k,
    build_real112b_from_hupd_records,
    stratified_split_records,
    summarize_dataset_distribution,
)
from ace.data.datasets import ACEGatekeeperDataset, ACESFTDataset, ResponseOnlyDataCollator
from ace.data.error_injection import (
    load_processed_keys,
    prepare_injection_tasks,
    run_injection_with_backend,
)
from ace.data.schemas import ClaimRecord, load_claim_records, read_jsonl, write_jsonl
from ace.evaluation.cost import estimate_cost_per_million, estimate_hybrid_cost
from ace.evaluation.metrics import (
    bootstrap_confidence_interval,
    compute_binary_metrics,
    compute_fine_grained_error_metrics,
    evaluate_inference_logs,
    paired_bootstrap_difference,
)
from ace.evaluation.plotting import (
    plot_fine_grained_error_performance,
    plot_risk_coverage_tradeoff,
    plot_roc_curves,
)
from ace.models.baselines import (
    FrozenEncoderLogisticBaseline,
    OpenAIZeroShotBaseline,
    TfidfLogisticBaseline,
)
from ace.models.expert_llm import ExpertLLMEvaluator, parse_copt_response
from ace.models.gatekeeper import (
    ACEGatekeeper,
    GatekeeperConfig,
    GatekeeperTrainConfig,
    run_stratified_kfold_gatekeeper,
    train_gatekeeper,
)
from ace.prompts import (
    COPT_SYSTEM_PROMPT,
    ERROR_INJECTION_PROMPTS,
    STANDARD_SFT_SYSTEM_PROMPT,
    build_copt_messages,
    build_error_injection_messages,
    build_few_shot_messages,
    build_sft_messages,
    format_llama3_chat,
)
from ace.routing.calibration import (
    calibrate_routing_threshold,
    compute_aurc,
    simulate_ecological_imbalance,
    threshold_sensitivity_sweep,
)
from ace.routing.entropy import (
    compare_binary_vs_k_plus_1_entropy,
    compute_binary_entropy,
    compute_k_plus_1_entropy,
    marginalize_validity_probs,
)
from ace.routing.pipeline import ACEHybridPipeline
from ace.taxonomy import (
    ERROR_TYPES,
    LABEL_TO_ID,
    MPEP_DEFINITIONS,
    NUM_CLASSES,
    class_id_to_binary_id,
    normalize_binary_label,
    normalize_error_type,
)


# ---------------------------------------------------------------------------
# Minimal deterministic offline tokenizer & tiny encoder helpers
# ---------------------------------------------------------------------------
class DummyTokenizer:
    """Fast character/word hash tokenizer with HuggingFace-compatible interface."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.sep_token_id = 2
        self.chat_template = None

    def _encode_single(self, text: str, max_length: int | None, truncation: bool) -> List[int]:
        tokens = [self.cls_token_id]
        for word in text.split():
            tok = 3 + (abs(hash(word)) % (self.vocab_size - 4))
            tokens.append(tok)
        tokens.append(self.sep_token_id)
        if truncation and max_length is not None:
            tokens = tokens[:max_length]
        return tokens

    def __call__(
        self,
        text: str | List[str],
        max_length: int | None = None,
        padding: bool | str = False,
        truncation: bool = False,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> Dict[str, Any]:
        is_batch = isinstance(text, list)
        texts = text if is_batch else [text]
        encoded = [self._encode_single(t, max_length, truncation) for t in texts]

        if padding == "max_length" and max_length is not None:
            target_len = max_length
        elif padding:
            target_len = max(len(seq) for seq in encoded)
        else:
            target_len = None

        masks: List[List[int]] = []
        if target_len is not None:
            padded = []
            for seq in encoded:
                pad_n = max(0, target_len - len(seq))
                padded.append(seq[:target_len] + [self.pad_token_id] * pad_n)
                masks.append([1] * min(len(seq), target_len) + [0] * pad_n)
            encoded = padded
        else:
            masks = [[1] * len(seq) for seq in encoded]

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(encoded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            }
        if not is_batch:
            return {"input_ids": encoded[0], "attention_mask": masks[0]}
        return {"input_ids": encoded, "attention_mask": masks}

    def save_pretrained(self, save_dir: str | Path) -> None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dummy_tokenizer.json").write_text("{}", encoding="utf-8")


def make_tiny_bert(vocab_size: int = 256, hidden_size: int = 32) -> BertModel:
    cfg = BertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
    )
    return BertModel(cfg)


def make_synthetic_records(n_per_error: int = 4) -> List[ClaimRecord]:
    """Create balanced 1:1 synthetic ClaimRecords across all 5 error types."""
    records: List[ClaimRecord] = []
    n_pass = n_per_error * len(ERROR_TYPES)
    for i in range(n_pass):
        records.append(
            ClaimRecord(
                claim_id=f"pass_{i}",
                publication_number=f"US{10000 + i}",
                claim_text=(
                    f"1. A semiconductor apparatus {i} comprising a substrate, "
                    "a gate structure over the substrate, and a valid spacer."
                ),
                label="Pass",
                error_type="None",
            )
        )
    templates = {
        "Antecedent": "1. A device comprising a processor; wherein the missing sensor outputs signal.",
        "Dependency": "2. The system of claim 99 depending on future claim 105.",
        "Logical": "1. A transparent glass layer made entirely of opaque steel.",
        "Ambiguity": "1. Heating fluid to a substantially high undefined temperature.",
        "Syntax": "1. System missing transitional phrase comprising punctuation error",
    }
    for et in ERROR_TYPES:
        for i in range(n_per_error):
            gen = "Qwen/Qwen3-32B" if i % 2 == 0 else "google/gemma-3-27b-it"
            records.append(
                ClaimRecord(
                    claim_id=f"fail_{et}_{i}",
                    publication_number=f"US{20000 + i}",
                    claim_text=f"{templates[et]} variant {i}.",
                    label="Fail",
                    error_type=et,
                    generator_model=gen,
                )
            )
    return records


# ---------------------------------------------------------------------------
# 1. Taxonomy & Prompt Tests
# ---------------------------------------------------------------------------
def test_taxonomy_mapping_and_normalization() -> None:
    assert NUM_CLASSES == 6
    assert len(ERROR_TYPES) == 5
    assert set(MPEP_DEFINITIONS.keys()) == set(ERROR_TYPES)
    assert LABEL_TO_ID["None"] == 0
    assert normalize_error_type("Fail: Antecedent") == "Antecedent"
    assert normalize_error_type("Pass") == "None"
    assert normalize_binary_label("Invalid") == "Fail"
    assert normalize_binary_label(0) == "Pass"
    assert class_id_to_binary_id(0) == 0
    for cid in range(1, NUM_CLASSES):
        assert class_id_to_binary_id(cid) == 1


def test_verbatim_paper_prompts_and_llama3_formatting() -> None:
    assert set(ERROR_INJECTION_PROMPTS.keys()) == set(ERROR_TYPES)
    for et in ERROR_TYPES:
        msgs = build_error_injection_messages("1. A device comprising a sensor.", et)
        assert len(msgs) == 2
        assert "TARGET CLAIMS:" in msgs[1]["content"]

    sft_msgs = build_sft_messages("1. A device.", verdict="Pass")
    assert STANDARD_SFT_SYSTEM_PROMPT in sft_msgs[0]["content"]
    assert json.loads(sft_msgs[2]["content"]) == {"verdict": "Pass"}

    copt_msgs = build_copt_messages("1. A device.")
    assert COPT_SYSTEM_PROMPT == copt_msgs[0]["content"]
    assert len(copt_msgs) == 6  # system + 2 shots (4 turns) + target user
    assert "[Special Instruction]" in copt_msgs[0]["content"]
    formatted = format_llama3_chat(copt_msgs, add_generation_prompt=True)
    assert formatted.startswith("<|begin_of_text|><|start_header_id|>system<|end_header_id|>")
    assert formatted.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")

    few_msgs = build_few_shot_messages("1. A device.")
    assert len(few_msgs) == 6


# ---------------------------------------------------------------------------
# 2. Data Cleaning, Synthetic Injection & Dataset Builder Tests
# ---------------------------------------------------------------------------
def test_cleaning_strips_think_and_preamble() -> None:
    raw = (
        "<think>Let me introduce antecedent errors carefully.</think>\n"
        "Here are the revised claims:\n"
        "1. A device comprising a processor; wherein the sensor captures data."
    )
    assert has_claim_numbering_error(raw) is True
    cleaned = clean_generated_claim(raw)
    assert cleaned.startswith("1. A device comprising")
    assert has_claim_numbering_error(cleaned) is False

    cleaned_rows, report = clean_claim_records(
        [{"generated_claim": raw}, {"generated_claim": "No claim number here"}],
        drop_malformed=True,
    )
    assert len(cleaned_rows) == 1
    assert report.initial_format_errors == 2
    assert report.fixed_errors == 1
    assert report.remaining_format_errors == 1


def test_error_injection_resumable_pipeline(tmp_path: Path) -> None:
    anchors = [
        {"publication_number": "US111", "claims": "1. A widget comprising a spring."},
        {"publication_number": "US222", "claims": "1. A battery comprising an anode."},
    ]
    out_file = tmp_path / "synth.jsonl"
    tasks = prepare_injection_tasks(anchors, error_types=("Antecedent", "Logical"))
    assert len(tasks) == 4

    def fake_llm(prompts: List[str]) -> List[str]:
        return [
            "<think>plan</think>\n1. Revised claim with synthetic error."
            for _ in prompts
        ]

    written = run_injection_with_backend(tasks[:2], fake_llm, out_file, batch_size=2)
    assert written == 2

    done = load_processed_keys(out_file)
    assert len(done) == 2
    remaining = prepare_injection_tasks(
        anchors, error_types=("Antecedent", "Logical"), already_done=done
    )
    assert len(remaining) == 2


def test_balanced_ace40k_assembly_and_stratified_split() -> None:
    recs = make_synthetic_records(n_per_error=12)
    pass_recs = [r for r in recs if r.label == "Pass"]
    fail_recs = [r for r in recs if r.label == "Fail"]

    assembled = assemble_balanced_ace40k(
        pass_records=pass_recs,
        fail_records=fail_recs,
        pass_count=50,
        per_error_count=10,
        seed=42,
        balance_generators=True,
    )
    summary = summarize_dataset_distribution(assembled)
    assert summary["total"] == 100
    assert summary["binary_counts"] == {"Pass": 50, "Fail": 50}
    for et in ERROR_TYPES:
        assert summary["error_type_counts"][et] == 10

    splits = stratified_split_records(assembled, 0.8, 0.1, 0.1, seed=42)
    assert len(splits["train"]) == 80
    assert len(splits["valid"]) == 10
    assert len(splits["test"]) == 10
    for split_name, expected_per_err in (("train", 8), ("valid", 1), ("test", 1)):
        dist = summarize_dataset_distribution(splits[split_name])
        for et in ERROR_TYPES:
            assert dist["error_type_counts"][et] == expected_per_err


def test_real112b_builder_from_hupd() -> None:
    hupd_rows = [
        {
            "application_number": f"149000{i}",
            "filing_date": "2016-05-12",
            "claims": f"1. Rejected claim text {i}.",
            "rejections": ["35 U.S.C. 112(b) indefiniteness"],
        }
        for i in range(6)
    ] + [
        {
            "application_number": f"149100{i}",
            "filing_date": "2016-07-01",
            "claims": f"1. Granted valid claim text {i}.",
            "rejections": [],
            "decision": "ACCEPTED",
        }
        for i in range(8)
    ] + [
        {
            "application_number": "1599999",
            "filing_date": "2017-01-10",
            "claims": "1. Out-of-year claim.",
            "rejections": ["112(b)"],
        }
    ]
    pos_only, balanced = build_real112b_from_hupd_records(
        hupd_rows, filing_year=2016, target_rejected=5, include_balanced_valid=True
    )
    assert len(pos_only) == 5
    assert all(r.label == "Fail" for r in pos_only)
    assert len(balanced) == 10
    assert sum(1 for r in balanced if r.label == "Pass") == 5
    assert sum(1 for r in balanced if r.label == "Fail") == 5


# ---------------------------------------------------------------------------
# 3. Equations (3)-(5), (8): Entropy, Calibration, Cost, Ecological Validity
# ---------------------------------------------------------------------------
def test_entropy_equations_and_spearman_correlation() -> None:
    # Paper operating point check: P_valid=0.9854, P_inv=0.0146 -> U ≈ 0.0762
    p_dist = np.array(
        [
            [0.9854, 0.0046, 0.003, 0.003, 0.002, 0.002],
            [0.50, 0.10, 0.10, 0.10, 0.10, 0.10],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.85, 0.025, 0.025, 0.025, 0.025],
        ]
    )
    pv, pi = marginalize_validity_probs(p_dist)
    assert np.allclose(pv + pi, 1.0)
    u_bin = compute_binary_entropy(pv, pi)
    assert math.isclose(u_bin[0], 0.0762, abs_tol=1e-3)
    assert math.isclose(u_bin[1], math.log(2.0), abs_tol=1e-6)
    assert math.isclose(u_bin[2], 0.0, abs_tol=1e-12)

    u_full = compute_k_plus_1_entropy(p_dist)
    assert np.all(u_full >= u_bin - 1e-9)
    corr = compare_binary_vs_k_plus_1_entropy(p_dist)
    assert -1.0 <= corr["spearman_rho"] <= 1.0


def test_cost_protocol_matches_paper_tables_2_and_15() -> None:
    # Exact dollar verification against Table 2 & Table 15 ($3.00/hr H100)
    assert round(estimate_cost_per_million(0.12)) == 100
    assert round(estimate_cost_per_million(0.42)) == 350
    assert round(estimate_cost_per_million(0.08)) == 67
    assert round(estimate_cost_per_million(11.85)) == 9875
    assert round(estimate_cost_per_million(6.88)) == 5733

    # ACE Hybrid @ 10%, 20%, 30%, 40%, 50% (Table 15)
    assert round(estimate_hybrid_cost(0.12, 6.88, 0.10)) == 673
    assert round(estimate_hybrid_cost(0.12, 6.88, 0.20)) == 1247
    assert round(estimate_hybrid_cost(0.12, 6.88, 0.30)) == 1820
    assert round(estimate_hybrid_cost(0.12, 6.88, 0.40)) == 2393
    assert round(estimate_hybrid_cost(0.12, 6.88, 0.50)) == 2967


def test_risk_coverage_calibration_sweep_and_ecological_9to1() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y_true = np.array([0] * 200 + [1] * 200)
    # Confident predictions (low entropy) are accurate; high entropy predictions are error-prone
    uncertainties = np.concatenate([rng.uniform(0.001, 0.05, 320), rng.uniform(0.15, 0.69, 80)])
    rng.shuffle(uncertainties)
    y_gk = y_true.copy()
    high_u = uncertainties > 0.10
    # Inject errors primarily in high-uncertainty bracket
    y_gk[high_u] = 1 - y_gk[high_u]
    y_llm = y_true.copy()

    calib = calibrate_routing_threshold(
        y_true=y_true,
        y_pred=y_gk,
        uncertainties=uncertainties,
        tradeoff_lambda=0.25,
    )
    assert 0.15 <= calib.optimal_gamma <= 0.25
    assert calib.retained_f1_at_optimal > 0.98
    aurc_err, aurc_f1 = compute_aurc(y_true, y_gk, uncertainties)
    assert 0.0 <= aurc_err < 0.15
    assert 0.0 <= aurc_f1 < 0.15

    sweep = threshold_sensitivity_sweep(
        calib_uncertainties=uncertainties,
        eval_y_true=y_true,
        eval_gk_pred=y_gk,
        eval_llm_pred=y_llm,
        eval_uncertainties=uncertainties,
    )
    assert len(sweep) == 5
    # Recall should be monotonically non-decreasing as escalation ratio rises
    recalls = [row["recall_invalid"] for row in sweep]
    assert recalls == sorted(recalls)

    # Ecological validity: 9:1 Pass:Fail drops escalation rate when Fail claims carry higher entropy
    u_skew = np.where(y_true == 0, rng.uniform(0.001, 0.04, n), rng.uniform(0.05, 0.65, n))
    eco = simulate_ecological_imbalance(
        y_true=y_true,
        gk_pred=y_gk,
        llm_pred=y_llm,
        uncertainties=u_skew,
        threshold_tau=0.08,
        pass_to_fail_ratio=9.0,
        num_resamples=20,
    )
    balanced_rate = float(np.mean(u_skew > 0.08))
    assert eco["escalation_rate_mean"] < balanced_rate


# ---------------------------------------------------------------------------
# 4. Stage 1 Gatekeeper, SFT Masking, CoPT Parsing & Hybrid Pipeline Tests
# ---------------------------------------------------------------------------
def test_gatekeeper_unified_and_binary_train_save_load_and_kfold(tmp_path: Path) -> None:
    recs = make_synthetic_records(n_per_error=4)  # 40 balanced records
    splits = stratified_split_records(recs, 0.6, 0.2, 0.2, seed=42)
    tokenizer = DummyTokenizer()

    # Unified K+1 Gatekeeper
    cfg = GatekeeperConfig(base_model="tiny-bert", mode="unified", max_length=32)
    model = ACEGatekeeper(cfg, encoder=make_tiny_bert())
    tcfg = GatekeeperTrainConfig(batch_size=8, epochs=1, bf16=False, seed=42)
    save_dir = tmp_path / "gk_unified"
    res = train_gatekeeper(
        model=model,
        train_records=splits["train"],
        valid_records=splits["valid"],
        tokenizer=tokenizer,
        train_config=tcfg,
        device=torch.device("cpu"),
        save_dir=save_dir,
    )
    assert len(res["history"]) == 1
    assert (save_dir / "gatekeeper.pt").exists()

    reloaded = ACEGatekeeper.load_checkpoint(save_dir, encoder=make_tiny_bert())
    assert reloaded.config.mode == "unified"
    assert reloaded.config.num_classes == 6

    # Binary ablation Gatekeeper (Appendix H)
    bin_cfg = GatekeeperConfig(base_model="tiny-bert", mode="binary", max_length=32)
    bin_model = ACEGatekeeper(bin_cfg, encoder=make_tiny_bert())
    assert bin_model.config.num_classes == 2

    # Stratified 2-fold CV smoke test (Appendix J mechanism)
    cv_out = run_stratified_kfold_gatekeeper(
        records=recs,
        model_factory=lambda: ACEGatekeeper(cfg, encoder=make_tiny_bert()),
        tokenizer=tokenizer,
        train_config=tcfg,
        device=torch.device("cpu"),
        n_folds=2,
    )
    assert cv_out["n_folds"] == 2
    assert len(cv_out["folds"]) == 2
    assert cv_out["aurc_std"] >= 0.0


def test_response_only_loss_masking_and_truncation_safety() -> None:
    recs = make_synthetic_records(n_per_error=1)[:4]
    tokenizer = DummyTokenizer()
    # Even with very short max_length=24, completion tokens must remain unmasked
    ds = ACESFTDataset(recs, tokenizer=tokenizer, max_length=24)
    samples = [ds[i] for i in range(len(ds))]
    for s in samples:
        assert torch.any(s["labels"] == -100), "Prompt tokens must be masked to -100"
        assert torch.any(s["labels"] != -100), "Completion tokens must stay unmasked"

    collator = ResponseOnlyDataCollator(pad_token_id=0)
    batch = collator(samples)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape


def test_copt_parser_and_hybrid_pipeline_end_to_end(tmp_path: Path) -> None:
    valid_json = json.dumps(
        {
            "reasoning": "Step 1 [Element Parsing]: parsed. Step 2 [Statutory Compliance]: antecedent error. Step 3 [Verdict]: Fail.",
            "verdict": "Fail",
        }
    )
    parsed = parse_copt_response(f"```json\n{valid_json}\n```")
    assert parsed.verdict == "Fail"
    assert parsed.parse_status == "ok"
    assert "Step 1" in parsed.reasoning

    messy = 'Analysis complete. Verdict: "verdict": "Pass" with trailing text.'
    parsed_fb = parse_copt_response(messy)
    assert parsed_fb.verdict == "Pass"
    assert parsed_fb.parse_status == "regex_fallback"

    recs = make_synthetic_records(n_per_error=2)  # 20 samples
    tokenizer = DummyTokenizer()
    gk = ACEGatekeeper(
        GatekeeperConfig(base_model="tiny-bert", mode="unified", max_length=32),
        encoder=make_tiny_bert(),
    )

    def mock_expert_gen(prompt: str) -> Dict[str, Any]:
        verdict = "Fail" if ("missing sensor" in prompt or "opaque steel" in prompt or "claim 99" in prompt or "substantially high" in prompt or "missing transitional" in prompt) else "Pass"
        return {
            "text": json.dumps(
                {
                    "reasoning": "Step 1 [Element Parsing]: ok. Step 2 [Statutory Compliance]: checked. Step 3 [Verdict]: done.",
                    "verdict": verdict,
                }
            ),
            "gen_token_count": 36,
            "finish_reason": "stop",
        }

    expert = ExpertLLMEvaluator(protocol="copt", generate_fn=mock_expert_gen)
    # Set tau=0.0 so all claims escalate and exercise CoPT; then tau=10.0 for Fast Path
    hybrid = ACEHybridPipeline(
        gatekeeper=gk,
        tokenizer=tokenizer,
        expert_llm=expert,
        threshold_tau=0.0,
        device=torch.device("cpu"),
    )
    logs_all_esc, summary_esc = hybrid.run(recs)
    assert summary_esc["escalated_samples"] == len(recs)
    assert summary_esc["accuracy"] == 1.0
    assert all(r.copt_parse_status == "ok" for r in logs_all_esc)

    hybrid_fast = ACEHybridPipeline(
        gatekeeper=gk,
        tokenizer=tokenizer,
        expert_llm=expert,
        threshold_tau=10.0,
        device=torch.device("cpu"),
    )
    logs_fast, summary_fast = hybrid_fast.run(recs)
    assert summary_fast["escalated_samples"] == 0
    assert all(not r.routed_to_llm for r in logs_fast)

    # Pure-CPU evaluation from JSONL logs + figure generation
    log_file = tmp_path / "hybrid_logs.jsonl"
    write_jsonl(log_file, (r.to_dict() for r in logs_all_esc))
    report = evaluate_inference_logs(read_jsonl(log_file))
    assert report["hybrid_metrics"]["accuracy"] == 1.0
    assert report["fine_grained_gatekeeper_metrics"] is not None

    roc_png = plot_roc_curves(
        [0, 0, 1, 1],
        {"ACE Gatekeeper": [0.1, 0.2, 0.85, 0.95]},
        tmp_path / "roc.png",
    )
    fg_png = plot_fine_grained_error_performance(
        report["fine_grained_gatekeeper_metrics"], tmp_path / "fg.png"
    )
    rc_png = plot_risk_coverage_tradeoff(
        [
            {"escalation_rate": 0.0, "retained_f1": 0.91},
            {"escalation_rate": 0.2, "retained_f1": 0.98},
        ],
        tmp_path / "rc.png",
        optimal_gamma=0.2,
    )
    assert roc_png.exists() and fg_png.exists() and rc_png.exists()


# ---------------------------------------------------------------------------
# 5. Baselines, Bootstrap CIs & CLI Smoke Tests
# ---------------------------------------------------------------------------
def test_baselines_and_bootstrap_ci() -> None:
    recs = make_synthetic_records(n_per_error=3)
    splits = stratified_split_records(recs, 0.7, 0.15, 0.15, seed=42)

    tfidf = TfidfLogisticBaseline().fit(splits["train"])
    tfidf_res = tfidf.evaluate(splits["test"])
    assert 0.0 <= tfidf_res["macro_f1"] <= 1.0

    frozen = FrozenEncoderLogisticBaseline(
        encoder=make_tiny_bert(), tokenizer=DummyTokenizer(), max_length=32
    ).fit(splits["train"], device=torch.device("cpu"))
    frozen_res = frozen.evaluate(splits["test"], device=torch.device("cpu"))
    assert 0.0 <= frozen_res["macro_f1"] <= 1.0

    # Mock OpenAI GPT-4o client
    class _Msg:
        content = '{"verdict": "Fail"}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs: Any) -> _Resp:
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    gpt_res = OpenAIZeroShotBaseline(client=_Client()).evaluate(splits["test"])
    assert gpt_res["recall_invalid"] == 1.0

    # Bootstrap CI & paired test (§5.1)
    y_true = np.array([1] * 50)
    y_a = np.array([1] * 33 + [0] * 17)
    y_b = np.array([1] * 32 + [0] * 18)
    ci = bootstrap_confidence_interval(y_true, y_a, metric="recall_invalid", n_resamples=500)
    assert ci["ci_low"] <= ci["point_estimate"] <= ci["ci_high"]
    diff = paired_bootstrap_difference(y_true, y_a, y_b, metric="recall_invalid", n_resamples=500)
    assert diff["ci_low"] <= diff["diff_point"] <= diff["ci_high"]

    # Fine-grained error metrics check
    fg = compute_fine_grained_error_metrics([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5])
    assert all(fg[k]["f1"] == 1.0 for k in LABEL_TO_ID)


def test_examples_file_and_cli_smoke(tmp_path: Path) -> None:
    sample_path = REPO_ROOT / "examples" / "sample_claims.jsonl"
    samples = load_claim_records(sample_path)
    assert len(samples) == 6

    # Smoke-test CLI 08_run_baselines.py (tfidf_lr)
    out_dir = tmp_path / "cli_baseline"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "08_run_baselines.py"),
        "--baseline",
        "tfidf_lr",
        "--train_file",
        str(sample_path),
        "--test_file",
        str(sample_path),
        "--output_dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR: {proc.stderr}"
    assert (out_dir / "baseline_tfidf_lr.json").exists()
