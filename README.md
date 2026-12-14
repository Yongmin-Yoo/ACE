# ACE: Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation

Official codebase for the EMNLP 2026 Findings paper:

**Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation**  
Yongmin Yoo, Qiongkai Xu, Longbing Cao  
Frontier AI Research Centre, School of Computing, Macquarie University  
*Findings of the Association for Computational Linguistics: EMNLP 2026*, pages 29501–29518.

---

## Notice on Datasets and Pretrained Weights

This repository provides the complete implementation of the ACE framework, including synthetic error injection, HUPD real-world §112(b) extraction, Stage 1 Gatekeeper training and cross-validation, Stage 2 QLoRA instruction tuning, Chain-of-Patent-Thought (CoPT) inference, entropy-based Risk-Coverage calibration, baseline benchmarks, and pure-CPU statistical analysis.

The full `ACE-40k` / `ACE-Real112b` datasets and trained model weights (Stage 1 PatentBERT Gatekeeper checkpoint and Stage 2 Llama-3-70B QLoRA adapter) are not stored in this repository. Researchers can reconstruct the datasets from public sources (USPTO Bulk Data Storage System and the [Harvard USPTO Patent Dataset](https://huggingface.co/datasets/HUPD/hupd)) and retrain both stages using the scripts and configurations provided below. A small set of illustrative examples from Tables 6 and 11 of the paper is included in `examples/sample_claims.jsonl` for smoke testing.

---

## Framework Overview

ACE resolves the rigidity-resource dilemma in 35 U.S.C. §112(b) patent claim validation by decoupling verification depth from evaluation cost through uncertainty-aware routing:

```text
Patent Claim x
     |
     v
[Stage 1: Gatekeeper (PatentBERT, Unified K+1 Projection)]
     |-- p_dist = softmax(W_e h + b_e) in R^{K+1}          (Eq. 1)
     |-- P_valid = p_dist^(0),  P_inv = sum_{c=1}^K p^(c)  (Eq. 3)
     |-- U = -[P_valid log P_valid + P_inv log P_inv]      (Eq. 4)
     |
     +--> U <= tau (Fast Path) ------> argmax(P_valid, P_inv)
     |
     +--> U >  tau (Rigorous Path) --> [Stage 2: Llama-3-70B QLoRA + CoPT]
                                       1. Element Parsing
                                       2. Statutory Compliance (35 U.S.C. §112)
                                       3. Structured JSON Verdict {"reasoning", "verdict"}
```

### Canonical K+1 Legal Error Taxonomy (MPEP-Grounded)

| Class ID | Category | Statutory Basis | Verification Nature |
| :---: | :--- | :--- | :--- |
| `0` | `None` (`Pass`) | Granted USPTO Claim | Valid claim |
| `1` | `Antecedent` | MPEP §2173.05(e) | Structural (Long-Range Reference) |
| `2` | `Dependency` | MPEP §608.01(n) | Structural (Claim Hierarchy) |
| `3` | `Logical` | 35 U.S.C. §112(b) | Semantic (Inferential Reasoning) |
| `4` | `Ambiguity` | MPEP §2173.05(b) | Semantic (Indefinite Terminology) |
| `5` | `Syntax` | 35 U.S.C. §112 | Structural (Grammatical Format) |

---

## Repository Structure

```text
ACE/
├── configs/
│   ├── gatekeeper.yaml               # Stage 1 hyperparameters (Table 7)
│   ├── expert_qlora.yaml             # Stage 2 Llama-3-70B QLoRA hyperparameters (Table 8)
│   ├── expert_qlora_8b.yaml          # Stage 2 Llama-3-8B ablation (Appendix H)
│   └── routing.yaml                  # Risk-Coverage calibration, sensitivity, and cost config
├── src/ace/
│   ├── taxonomy.py                   # K+1 error taxonomy and MPEP specifications
│   ├── prompts.py                    # Verbatim prompts (Appendix C.1, Tables 10 & 11)
│   ├── data/
│   │   ├── schemas.py                # ClaimRecord, InferenceLogRecord, JSONL I/O
│   │   ├── cleaning.py               # Post-processing (<think> removal & claim numbering audit)
│   │   ├── error_injection.py        # Multi-LLM synthetic error synthesis (Qwen3-32B, Gemma-3-27B-IT)
│   │   ├── dataset_builder.py        # ACE-40k 1:1 balancing, 8:1:1 splitting, HUPD ACE-Real112b builder
│   │   └── datasets.py               # PyTorch Datasets & response-only SFT loss masking collator
│   ├── models/
│   │   ├── gatekeeper.py             # Stage 1 Unified K+1 / Binary Gatekeeper & Stratified 5-fold CV
│   │   ├── expert_llm.py             # Stage 2 4-bit NF4 QLoRA trainer, CoPT evaluator & JSON parser
│   │   └── baselines.py              # TF-IDF+LR, Frozen BERT+LR, GPT-4o zero-shot baseline
│   ├── routing/
│   │   ├── entropy.py                # Marginalization (Eq. 3), binary & K+1 entropy (Eq. 4, Table 14)
│   │   ├── calibration.py            # Risk-Coverage calibration (Eq. 5), AURC, sweep, 9:1 simulation
│   │   └── pipeline.py               # ACE Hybrid adaptive inference pipeline (Eq. 6-7)
│   └── evaluation/
│       ├── cost.py                   # Operational cost estimation per 1M claims (Eq. 8)
│       ├── metrics.py                # Accuracy, Macro-F1, ROC-AUC, fine-grained F1, bootstrap CIs
│       └── plotting.py               # Figures 3, 4, and 5 generators
├── scripts/
│   ├── 01_generate_synthetic_errors.py
│   ├── 02_build_ace40k.py
│   ├── 03_build_real112b.py
│   ├── 04_train_gatekeeper.py
│   ├── 05_train_expert_qlora.py
│   ├── 06_calibrate_router.py
│   ├── 07_run_ace_inference.py
│   ├── 08_run_baselines.py
│   └── 09_evaluate_and_analyze.py
├── examples/
│   └── sample_claims.jsonl           # Illustrative examples from Tables 6 & 11 for smoke testing
└── tests/
    └── test_suite.py                 # Offline unit and integration test suite
```

---

## Installation

```bash
git clone https://github.com/Yongmin-Yoo/ACE.git
cd ACE
pip install -e .
```

For GPU training and inference of the Stage 2 Llama-3 QLoRA Expert and vLLM synthetic generation:

```bash
pip install -e ".[llm]"
```

Run the offline verification suite (requires CPU only, no downloads):

```bash
pytest -v
```

---

## Reproducing the Pipeline

### 1. Construct ACE-40k and ACE-Real112b

Generate synthetically corrupted negative claims from valid granted USPTO claims using `Qwen/Qwen3-32B` and `google/gemma-3-27b-it`:

```bash
python scripts/01_generate_synthetic_errors.py \
  --input data/uspto_valid_claims.csv \
  --output data/synth_qwen3.jsonl \
  --model_id Qwen/Qwen3-32B

python scripts/01_generate_synthetic_errors.py \
  --input data/uspto_valid_claims.csv \
  --output data/synth_gemma3.jsonl \
  --model_id google/gemma-3-27b-it
```

Clean, balance 1:1 (20,000 Pass and 4,000 per error category), and split 8:1:1:

```bash
python scripts/02_build_ace40k.py \
  --pass_input data/uspto_valid_claims.csv \
  --fail_inputs data/synth_qwen3.jsonl data/synth_gemma3.jsonl \
  --output_dir data/ace40k \
  --pass_count 20000 \
  --per_error_count 4000
```

Extract `ACE-Real112b` (204 genuine 2016 USPTO §112(b) rejections and 204 matched valid claims) from HUPD:

```bash
python scripts/03_build_real112b.py \
  --hupd_jsonl data/hupd_2016_with_oa.jsonl \
  --output_dir data/ace_real112b
```

### 2. Train Stage 1 Gatekeeper (Unified K+1, Binary Ablation, and 5-Fold CV)

```bash
# Main K+1 Unified Categorical Projection Gatekeeper (Table 7)
python scripts/04_train_gatekeeper.py \
  --config configs/gatekeeper.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/gatekeeper_unified

# Binary-only Gatekeeper ablation (Appendix H, Table 14)
python scripts/04_train_gatekeeper.py \
  --config configs/gatekeeper.yaml \
  --mode binary \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/gatekeeper_binary

# Stratified 5-fold cross-validation for uncertainty stability (Appendix J)
python scripts/04_train_gatekeeper.py \
  --config configs/gatekeeper.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --kfold 5 \
  --output_dir checkpoints/gatekeeper_5fold
```

### 3. Train Stage 2 Expert LLM via 4-bit NF4 QLoRA (Single H100 80GB)

```bash
# Main 70B Expert Evaluator (Table 8)
python scripts/05_train_expert_qlora.py \
  --config configs/expert_qlora.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/expert_llama3_70b

# 8B Expert Ablation (Appendix H, Table 13)
python scripts/05_train_expert_qlora.py \
  --config configs/expert_qlora_8b.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/expert_llama3_8b
```

### 4. Calibrate Entropy Threshold via Risk-Coverage Trade-off (Eq. 5)

```bash
python scripts/06_calibrate_router.py \
  --config configs/routing.yaml \
  --gatekeeper_dir checkpoints/gatekeeper_unified \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir outputs/calibration
```

### 5. Run ACE Hybrid Inference (ACE-40k Test and Zero-Recalibration ACE-Real112b Transfer)

```bash
# Evaluate on ACE-40k test split
python scripts/07_run_ace_inference.py \
  --input_file data/ace40k/ace_test.jsonl \
  --gatekeeper_dir checkpoints/gatekeeper_unified \
  --calibration_file outputs/calibration/calibration.json \
  --expert_base_model meta-llama/Meta-Llama-3-70B-Instruct \
  --expert_adapter_dir checkpoints/expert_llama3_70b/qlora_adapter \
  --expert_protocol copt \
  --output_dir outputs/ace40k_test

# Direct zero-recalibration transfer to ACE-Real112b using the exact same calibration.json
python scripts/07_run_ace_inference.py \
  --input_file data/ace_real112b/ace_real112b_balanced.jsonl \
  --gatekeeper_dir checkpoints/gatekeeper_unified \
  --calibration_file outputs/calibration/calibration.json \
  --expert_base_model meta-llama/Meta-Llama-3-70B-Instruct \
  --expert_adapter_dir checkpoints/expert_llama3_70b/qlora_adapter \
  --expert_protocol copt \
  --output_dir outputs/real112b_transfer
```

### 6. Pure-CPU Evaluation, Bootstrap CIs, Sensitivity Sweeps, and Figures

```bash
python scripts/09_evaluate_and_analyze.py \
  --hybrid_logs outputs/ace40k_test/predictions_hybrid.jsonl \
  --stage2_logs outputs/ace40k_test/predictions_stage2_only.jsonl \
  --calib_entropies outputs/calibration/valid_entropies.jsonl \
  --run_ecological_9to1 \
  --output_dir outputs/analysis
```

---

## Reference Results Reported in the Paper

### Main Benchmark (`ACE-40k`, Table 2)

| Method | Acc. (%) | Macro-F1 (%) | AUC (%) | Latency (s) | Est. Cost ($/1M) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | 73.38 | 72.23 | 83.00 | < 0.01 | < $1 |
| PatentBERT (Vanilla) | 77.25 | 76.59 | 51.16 | 0.12 | $100 |
| ACE Gatekeeper (Stage 1 Only) | 91.65 | 91.58 | 97.16 | 0.12 | $100 |
| Llama-3-70B SFT Zero-shot | 94.60 | 94.63 | - | 11.85 | $9,875 |
| Llama-3-70B SFT + CoPT (Expert Only) | 94.80 | 94.76 | - | 6.88 | $5,733 |
| **ACE Hybrid (Stage 1 + 2)** | **95.05** | **94.95** | - | **1.50** | **$1,247** |

### Zero-Recalibration Real-World Transfer (`ACE-Real112b`, Tables 3 and 4)

- **Positive-only (204 real USPTO §112(b) rejections)**: ACE Hybrid achieves 66.2% recall (95% CI [59.8%, 72.5%]) in 2,674.8s, matching standalone Expert LLM recall (65.2%, [58.3%, 71.6%]) in 6,820.9s while reducing inference time by over 60%.
- **Class-balanced extension (408 claims: 204 invalid + 204 valid)**: ACE Hybrid achieves 93.75% precision and 4.41% false-positive rate without threshold re-calibration.

---

## Citation

```bibtex
@inproceedings{yoo-etal-2026-adaptive,
    title = "Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation",
    author = "Yoo, Yongmin and Xu, Qiongkai and Cao, Longbing",
    booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
    month = oct,
    year = "2026",
    pages = "29501--29518",
    publisher = "Association for Computational Linguistics"
}
```

## License

This codebase is released under the [MIT License](LICENSE).
