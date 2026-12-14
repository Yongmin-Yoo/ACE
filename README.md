<div align="center">

# ACE: Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation

[![Venue](https://img.shields.io/badge/EMNLP_2026-Findings-1F6FEB?style=for-the-badge)](https://aclanthology.org/2026.findings-emnlp.1386/)
[![PDF](https://img.shields.io/badge/ACL_Anthology-PDF-B31B1B?style=for-the-badge)](https://aclanthology.org/2026.findings-emnlp.1386.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2604.04295-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.04295)
[![Tests](https://img.shields.io/badge/Offline_Tests-14%20Passing-2EA44F?style=for-the-badge)](tests/test_suite.py)
[![License](https://img.shields.io/badge/License-MIT-555555?style=for-the-badge)](LICENSE)

<br>

**Accepted to *Findings of the Association for Computational Linguistics: EMNLP 2026***  
<sub>Budapest, Hungary · October 24–29, 2026 · Pages 29501–29518 · DOI: [`10.18653/2026.findings-emnlp.1386`](https://doi.org/10.18653/2026.findings-emnlp.1386)</sub>

[**Yongmin Yoo**](https://yongmin-yoo.github.io/), **Qiongkai Xu**, **Longbing Cao**  
<sub>Frontier AI Research Centre · School of Computing, FSE · Macquarie University</sub>

<br>

**ACE** (*Adaptive Cost-Efficient Evaluation*) is an uncertainty-driven hybrid
framework for structural patent claim validation under **35 U.S.C. §112(b)**.
It pairs a high-throughput **PatentBERT Gatekeeper** trained on a unified
*K*+1 MPEP error taxonomy with a QLoRA-tuned **Llama-3-70B Expert LLM**
executing the schema-constrained **Chain-of-Patent-Thought (CoPT)** protocol.

On the 40k-claim benchmark (`ACE-40k`), ACE surpasses a standalone fine-tuned
70B LLM while cutting operational costs by **78%**, and its calibrated routing
threshold transfers directly to genuine USPTO §112(b) rejections
(`ACE-Real112b`) without re-calibration, cutting inference time by **60%**.

<br>

[**ACL Anthology**](https://aclanthology.org/2026.findings-emnlp.1386/)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Paper PDF**](https://aclanthology.org/2026.findings-emnlp.1386.pdf)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**arXiv**](https://arxiv.org/abs/2604.04295)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Quick Start**](#quick-start)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Main Results**](#main-results)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Reproducing**](#reproducing-the-pipeline)
&nbsp;&nbsp;•&nbsp;&nbsp;
[**Citation**](#paper-and-citation)

</div>

---

## Why ACE?

Automated patent claim validation faces a **rigidity-resource dilemma**.
Lightweight encoders fail to track long-range structural dependencies such as
antecedent basis across claim sets, while exhaustive LLM verification is
prohibitively expensive at patent-office scale. ACE decouples verification
depth from evaluation cost by treating predictive entropy over legal error
categories as a runtime routing signal.

<table>
<tr>
<td width="25%" align="center">
<strong>Unified <em>K</em>+1 Gatekeeper</strong><br>
<sub>PatentBERT projected over Pass + 5 MPEP rejection categories</sub>
</td>
<td width="25%" align="center">
<strong>Entropy-driven routing</strong><br>
<sub>Risk-Coverage calibration transferring to USPTO data without re-tuning</sub>
</td>
<td width="25%" align="center">
<strong>CoPT statutory auditing</strong><br>
<sub>Schema-constrained 3-step 35 U.S.C. §112 JSON rationale</sub>
</td>
<td width="25%" align="center">
<strong>Reproducible pipeline</strong><br>
<sub>Raw JSONL logging, bootstrap CIs, and offline verification tests</sub>
</td>
</tr>
</table>

> [!IMPORTANT]
> **Notice on datasets and model weights.** This repository releases the
> complete, self-contained codebase (synthetic error injection, HUPD §112(b)
> extraction, Stage 1 Gatekeeper training and 5-fold CV, Stage 2 QLoRA SFT,
> CoPT inference, Risk-Coverage calibration, baselines, and pure-CPU analysis).
> Full `ACE-40k` / `ACE-Real112b` datasets and trained weights are not bundled
> in Git; both can be reconstructed from public USPTO Bulk Data and the
> [Harvard USPTO Patent Dataset (HUPD)](https://huggingface.co/datasets/HUPD/hupd)
> using [`scripts/01`–`05`](scripts/). Illustrative examples from Tables 6 and
> 11 of the paper are provided in
> [`examples/sample_claims.jsonl`](examples/sample_claims.jsonl) for smoke
> testing.

---

## Quick start

### Install the package

~~~bash
git clone --branch Yongmin-Yoo --single-branch \
  https://github.com/Yongmin-Yoo/ACE.git

cd ACE
python -m pip install --upgrade pip
python -m pip install -e .
~~~

For GPU training and inference of Stage 2 QLoRA and vLLM synthetic synthesis:

~~~bash
python -m pip install -e ".[llm]"
~~~

### Run the offline verification suite (CPU only, no downloads)

~~~bash
pytest -v
~~~

### Minimal API usage

~~~python
import numpy as np
from ace.routing.entropy import marginalize_validity_probs, compute_binary_entropy
from ace.routing.calibration import calibrate_routing_threshold
from ace.models.expert_llm import parse_copt_response

# Stage 1 Gatekeeper K+1 probabilities (Pass + 5 MPEP error types)
p_dist = np.array([
    [0.9854, 0.0046, 0.0030, 0.0030, 0.0020, 0.0020],  # Low entropy -> Fast Path
    [0.5200, 0.3600, 0.0300, 0.0300, 0.0300, 0.0300],  # High entropy -> Rigorous Path (CoPT)
])
p_valid, p_inv = marginalize_validity_probs(p_dist)
entropy = compute_binary_entropy(p_valid, p_inv)       # Eq. (3)-(4)

# Parse structured Stage 2 CoPT output
parsed = parse_copt_response(
    '{"reasoning": "Step 1 [Element Parsing]: ... Step 2 [Statutory Compliance]: ... '
    'Step 3 [Verdict]: Fail due to missing antecedent basis.", "verdict": "Fail"}'
)
print(entropy, parsed.verdict, parsed.parse_status)
~~~

### Canonical *K*+1 legal error taxonomy

| Category | Class ID | Statutory Basis | Verification Nature | ACE-40k Count |
|:--|--:|:--|:--|--:|
| **Pass (`None`)** | `0` | Granted USPTO Patent | Valid claim | 20,000 |
| **Fail: Antecedent** | `1` | MPEP §2173.05(e) | Structural (Long-Range Reference) | 4,000 |
| **Fail: Dependency** | `2` | MPEP §608.01(n) | Structural (Claim Hierarchy) | 4,000 |
| **Fail: Logical** | `3` | 35 U.S.C. §112(b) | Semantic (Inferential Reasoning) | 4,000 |
| **Fail: Ambiguity** | `4` | MPEP §2173.05(b) | Semantic (Indefinite Terminology) | 4,000 |
| **Fail: Syntax** | `5` | 35 U.S.C. §112 | Structural (Grammatical Format) | 4,000 |
| **Total** | **6 classes** | **1:1 Pass/Fail Balance** | **8:1:1 Split (32k / 4k / 4k)** | **40,000** |

> [!NOTE]
> The binary predictive entropy $U$ computed over $\{P_{\text{valid}}, P_{\text{inv}}\}$
> correlates strongly with the full *K*+1 categorical entropy (Spearman
> $\rho = 0.977$, Table 14). ACE retains the *K*+1 training objective because it
> induces error-aware representations, supplies per-instance error diagnostics,
> and provides auxiliary supervision for the Stage 2 expert.

---

## Architecture at a glance

~~~text
Patent Claim x
     |
     v
[Stage 1: Gatekeeper (PatentBERT, Unified K+1 Projection)]
     |-- p_dist = softmax(W_e h + b_e) in R^{K+1}             (Eq. 1)
     |-- P_valid = p_dist^(0),  P_inv = sum_{c=1}^K p^(c)     (Eq. 3)
     |-- U = -[P_valid log P_valid + P_inv log P_inv]         (Eq. 4)
     |
     +--> U <= tau (Fast Path, ~80%) ------> p_bin = argmax(P_valid, P_inv)
     |
     +--> U >  tau (Rigorous Path, ~20%) --> [Stage 2: Llama-3-70B QLoRA + CoPT]
                                             1. [Element Parsing]
                                             2. [Statutory Compliance: 35 U.S.C. §112]
                                             3. [Verdict] -> {"reasoning", "verdict"}
~~~

### Evaluation benchmarks

1. **ACE-40k (Primary Benchmark, Section 3)**  
   40,000 balanced patent claims (20,000 granted USPTO claims and 20,000
   multi-LLM synthetic negatives from `Qwen3-32B` and `Gemma-3-27B-IT`, 4,000
   per error type). A 500-claim audit by two PhD-level patent experts recorded
   **99.2%** raw agreement and Cohen's $\kappa = 0.98$.
2. **ACE-Real112b (Out-of-Domain Transfer, Section 5.1)**  
   204 genuine USPTO §112(b) Office Action rejections extracted from 2016 HUPD
   filings (positive-only recall evaluation), plus a class-balanced **408-claim**
   extension adding 204 genuine human-authored non-rejected 2016 USPTO claims
   for precision and false-positive rate evaluation without threshold
   re-calibration.

---

## Main results

All headline figures below are reproduced directly from the published EMNLP
2026 Findings paper (NVIDIA H100 80GB, on-demand compute rate **\$3.00/hr**).

<table>
<tr>
<td width="25%" align="center">
<strong>ACE-40k Macro-F1</strong><br>
<code>94.95%</code><br>
<sub>ACE Hybrid (vs. 94.76% 70B LLM)</sub>
</td>
<td width="25%" align="center">
<strong>Operational Cost Cut</strong><br>
<code>-78%</code><br>
<sub>&#36;5,733 → &#36;1,247 per 1M claims</sub>
</td>
<td width="25%" align="center">
<strong>CoPT Latency Reduction</strong><br>
<code>-42%</code><br>
<sub>11.85s → 6.88s per escalated claim</sub>
</td>
<td width="25%" align="center">
<strong>USPTO §112(b) Transfer</strong><br>
<code>66.2% Recall</code><br>
<sub>93.75% Prec. · 4.41% FPR · -60% time</sub>
</td>
</tr>
</table>

### Primary benchmark (`ACE-40k`, Table 2)

| Model / Method | Acc. (%) | Macro-F1 (%) | AUC (%) | Latency (s) | Est. Cost (\$/1M) |
|:--|--:|--:|--:|--:|--:|
| Vanilla BERT | 49.60 | 66.25 | 50.93 | 0.12 | \$100 |
| Vanilla Longformer | 75.52 | 73.11 | 47.26 | 0.42 | \$350 |
| Frozen BERT + Logistic Regression | 69.27 | 68.12 | 66.20 | 0.08 | \$67 |
| TF-IDF + Logistic Regression | 73.38 | 72.23 | 83.00 | < 0.01 | < \$1 |
| Legal-BERT (Vanilla) | 69.70 | 68.86 | 46.30 | 0.12 | \$100 |
| PatentBERT (Vanilla) | 77.25 | 76.59 | 51.16 | 0.12 | \$100 |
| Llama-3-70B Base w/ Zero-shot | 70.10 | 67.75 | - | 7.31 | \$6,092 |
| Llama-3-70B Base w/ Few-shot | 60.00 | 34.85 | - | 3.32 | \$2,767 |
| Llama-3-70B SFT w/ Zero-shot | 94.60 | 94.63 | - | 11.85 | \$9,875 |
| Llama-3-70B SFT w/ CoPT (Expert Only) | 94.80 | 94.76 | - | 6.88 | \$5,733 |
| **ACE Gatekeeper (Stage 1 Only)** | 91.65 | 91.58 | **97.16** | 0.12 | \$100 |
| **ACE Hybrid (Stage 1 + 2)** | **95.05** | **94.95** | - | **1.50** | **\$1,247** |

### Zero-recalibration transfer (`ACE-Real112b`, Tables 3 and 4)

| Model | Recall (%) on 204 Rejections | 95% Bootstrap CI | Inference Time (s) |
|:--|--:|:--:|--:|
| Llama-3-8B (zero-shot) | 13.2 | - | 103.1 |
| Llama-3-70B (zero-shot) | 8.3 | - | 355.3 |
| GPT-4o (zero-shot, Appendix H) | 18.0 | - | - |
| PatentBERT Standalone | 56.4 | - | 7.2 |
| Llama-3-70B + SFT + CoPT | 65.2 | [58.3%, 71.6%] | 6,820.9 |
| **ACE Hybrid (Ours)** | **66.2** | **[59.8%, 72.5%]** | **2,674.8** |

On the class-balanced **408-claim** extension (204 real §112(b) rejections + 204
genuine valid 2016 USPTO claims, zero re-calibration):

| Model | Precision (%) | False Positive Rate (%) | Valid Claims Correct |
|:--|--:|--:|--:|
| Always-invalid baseline | 50.00 | 100.00 | 0 / 204 |
| **ACE Hybrid (Ours)** | **93.75** | **4.41** | **195 / 204** |

---

## Controlled analyses

### Fine-grained Gatekeeper bottleneck (Table 9)

The Stage 1 encoder excels at explicit structural patterns (`Dependency`) and
semantic defects (`Ambiguity`, `Logical`), while recording its lowest recall on
long-range `Antecedent` tracking and `Syntax`, motivating selective escalation
to Stage 2 CoPT.

| Error Type | Recall (%) | F1-Score | Nature |
|:--|--:|--:|:--|
| Dependency | 92.37 | 0.9130 | Structural (Claim Hierarchy) |
| Ambiguity | 90.75 | 0.8985 | Semantic (Interpretation) |
| Logical | 86.45 | 0.8645 | Semantic (Inferential Reasoning) |
| Antecedent | **82.77** | **0.8141** | Structural (Long-Range Reference) |
| Syntax | **78.35** | **0.8340** | Structural (Grammatical Structure) |

### Expert scale & routing formulation ablations (Tables 13 and 14)

| Ablation | Configuration | Metric | Value |
|:--|:--|:--|--:|
| **Expert Scale** | Llama-3-8B SFT (Standalone) | Macro-F1 / Cost | 83.5% / \$667 |
| **Expert Scale** | ACE Hybrid w/ 8B Expert | Macro-F1 / Cost | 89.3% / \$233 |
| **Expert Scale** | ACE Hybrid w/ 70B Expert | Macro-F1 / Cost | **94.95% / \$1,247** |
| **Head Design** | Binary-only Gatekeeper vs. *K*+1 Gatekeeper | ROC-AUC | 96.87% vs. **97.16%** |
| **Routing Signal** | Binary-entropy vs. *K*+1-entropy @ 20% | Retained Macro-F1 | 97.85% vs. **97.90%** ($\rho = 0.977$) |

### Threshold sensitivity on `ACE-Real112b` (Table 15)

| Escalation Ratio | Stage-2 Samples | Recall (%) | Est. Cost (\$/1M) |
|--:|--:|--:|--:|
| 10% | 20 | 60.8 | \$673 |
| **20% (Default, $\tau \approx 0.0762$)** | **40** | **66.2** | **\$1,247** |
| 30% | 61 | 72.1 | \$1,820 |
| 40% | 81 | 78.9 | \$2,393 |
| 50% | 101 | 86.3 | \$2,967 |

### Stability, ecological validity, and residual failure modes (Table 5, Appendix J)

- **Stratified 5-fold cross-validation**: Area Under the Risk-Coverage Curve
  exhibited negligible variance ($\sigma_{\text{AURC}} < 0.002$), and optimal
  escalation rate $\gamma^*$ converged consistently at **20% (±1.5%)**.
- **Ecological validity (9:1 Pass:Fail industrial skew)**: Holding $\tau$
  fixed reduces the LLM escalation rate from **20.3%** to **8.2%**, lowering
  estimated cost to **~\$600 per 1M claims** (~90% cost savings vs. standalone
  70B LLM).
- **Residual failure analysis (69 missed `ACE-Real112b` cases)**: Cross-claim
  dependency / nested antecedent chains account for **38 cases (55.1%)**,
  claim-set semantic scope ambiguity requiring full specification text accounts
  for **17 cases (24.6%)**, and examiner-specific subjective judgment accounts
  for **14 cases (20.3%)**.

---

## Statistical and cost protocol

- **Cost estimation (Eq. 8)**:
  $\text{Cost} = \frac{\text{Total Inference Time (hrs)}}{1\text{M Claims}} \times \$3.00/\text{hr}$,
  measuring end-to-end tokenization, forward pass, and detokenization latency on
  a single NVIDIA H100 80GB GPU.
- **Bootstrap confidence intervals**: **10,000-resample** non-parametric
  percentile 95% intervals (`seed = 42`), plus paired two-sided bootstrap
  comparisons (`src/ace/evaluation/metrics.py`).
- **Threshold calibration (Eq. 5)**:
  $\gamma^* = \arg\max_{\gamma \in [0, 1]} (\mathcal{F}(\gamma) - \lambda \cdot \gamma)$
  computed strictly on the `ACE-40k` validation split and transferred verbatim
  to `ACE-Real112b` without re-tuning.

---

## Reproducing the pipeline

### 1. Synthetic data generation and dataset construction

~~~bash
# Synthesize negative claims with Qwen3-32B and Gemma-3-27B-IT (vLLM)
python scripts/01_generate_synthetic_errors.py \
  --input data/uspto_valid_claims.csv \
  --output data/synth_qwen3.jsonl \
  --model_id Qwen/Qwen3-32B

python scripts/01_generate_synthetic_errors.py \
  --input data/uspto_valid_claims.csv \
  --output data/synth_gemma3.jsonl \
  --model_id google/gemma-3-27b-it

# Clean, balance 1:1 (20k Pass + 5x4k Fail), and stratify 8:1:1
python scripts/02_build_ace40k.py \
  --pass_input data/uspto_valid_claims.csv \
  --fail_inputs data/synth_qwen3.jsonl data/synth_gemma3.jsonl \
  --output_dir data/ace40k

# Construct ACE-Real112b (204 rejections + 204 valid = 408 balanced) from HUPD
python scripts/03_build_real112b.py \
  --hupd_jsonl data/hupd_2016_with_oa.jsonl \
  --output_dir data/ace_real112b
~~~

### 2. Stage 1 Gatekeeper training and 5-fold cross-validation

~~~bash
# Main K+1 Unified Categorical Projection Gatekeeper (Table 7)
python scripts/04_train_gatekeeper.py \
  --config configs/gatekeeper.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/gatekeeper_unified

# Binary-only Gatekeeper ablation (Appendix H)
python scripts/04_train_gatekeeper.py \
  --config configs/gatekeeper.yaml \
  --mode binary \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/gatekeeper_binary

# Stratified 5-fold CV for AURC stability (Appendix J)
python scripts/04_train_gatekeeper.py \
  --config configs/gatekeeper.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --kfold 5 \
  --output_dir checkpoints/gatekeeper_5fold
~~~

### 3. Stage 2 Expert LLM QLoRA fine-tuning (Table 8)

~~~bash
# Llama-3-70B-Instruct 4-bit NF4 QLoRA (single NVIDIA H100 80GB)
python scripts/05_train_expert_qlora.py \
  --config configs/expert_qlora.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/expert_llama3_70b

# Llama-3-8B-Instruct ablation (Appendix H)
python scripts/05_train_expert_qlora.py \
  --config configs/expert_qlora_8b.yaml \
  --train_file data/ace40k/ace_train.jsonl \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir checkpoints/expert_llama3_8b
~~~

### 4. Calibration, hybrid inference, baselines, and pure-CPU analysis

~~~bash
# Calibrate tau on ACE-40k validation split (Eq. 5)
python scripts/06_calibrate_router.py \
  --config configs/routing.yaml \
  --gatekeeper_dir checkpoints/gatekeeper_unified \
  --valid_file data/ace40k/ace_valid.jsonl \
  --output_dir outputs/calibration

# Run ACE Hybrid (Stage 1 + CoPT Stage 2) on ACE-40k or ACE-Real112b
python scripts/07_run_ace_inference.py \
  --input_file data/ace40k/ace_test.jsonl \
  --gatekeeper_dir checkpoints/gatekeeper_unified \
  --calibration_file outputs/calibration/calibration.json \
  --expert_base_model meta-llama/Meta-Llama-3-70B-Instruct \
  --expert_adapter_dir checkpoints/expert_llama3_70b/qlora_adapter \
  --expert_protocol copt \
  --output_dir outputs/ace40k_test

# Run lexical, frozen-encoder, vanilla-encoder, or GPT-4o baselines
python scripts/08_run_baselines.py \
  --baseline tfidf_lr \
  --train_file data/ace40k/ace_train.jsonl \
  --test_file data/ace40k/ace_test.jsonl \
  --output_dir outputs/baselines

# Pure-CPU evaluation, 10k bootstrap CIs, sensitivity sweep, 9:1 simulation, and figures
python scripts/09_evaluate_and_analyze.py \
  --hybrid_logs outputs/ace40k_test/predictions_hybrid.jsonl \
  --stage2_logs outputs/ace40k_test/predictions_stage2_only.jsonl \
  --calib_entropies outputs/calibration/valid_entropies.jsonl \
  --run_ecological_9to1 \
  --output_dir outputs/analysis
~~~

> [!CAUTION]
> Stage 2 4-bit NF4 QLoRA training (`bitsandbytes`, `peft`) and `vLLM`
> synthetic generation require a Linux/CUDA GPU environment (a single NVIDIA
> H100 80GB for `Meta-Llama-3-70B-Instruct`). All routing calibration,
> statistical analyses, plotting, and offline verification tests run on CPU.

---

## Repository structure

~~~text
.
├── configs/                 Hyperparameter YAML files (Tables 7, 8, routing, 8B ablation)
├── examples/                Illustrative examples from Tables 6 & 11 for smoke testing
├── scripts/                 End-to-end CLI entry points (01 through 09)
├── src/ace/
│   ├── taxonomy.py          Canonical K+1 MPEP taxonomy and label normalization
│   ├── prompts.py           Verbatim paper prompts (Appendix C.1, Tables 10 & 11)
│   ├── data/                Schemas, V3 cleaning, multi-LLM injection, HUPD builder, SFT masking
│   ├── models/              Stage 1 Gatekeeper, Stage 2 QLoRA Expert + CoPT, baselines
│   ├── routing/             Predictive entropy, Risk-Coverage calibration, ACE Hybrid pipeline
│   └── evaluation/          Cost protocol (Eq. 8), metrics, bootstrap CIs, figure generators
├── tests/                   Offline CPU unit and integration verification suite
├── LICENSE                  MIT License
├── pyproject.toml           Package metadata and pytest configuration
├── requirements.txt         Core and optional GPU dependencies
└── README.md                Project documentation
~~~

Notable files:

- [`src/ace/prompts.py`](src/ace/prompts.py): verbatim error injection, Standard SFT, and CoPT 2-shot templates
- [`src/ace/models/gatekeeper.py`](src/ace/models/gatekeeper.py): Unified *K*+1 Gatekeeper, binary ablation, and stratified 5-fold CV
- [`src/ace/models/expert_llm.py`](src/ace/models/expert_llm.py): QLoRA trainer, response-only masking, and CoPT JSON parser
- [`src/ace/routing/calibration.py`](src/ace/routing/calibration.py): Risk-Coverage optimization, AURC, sensitivity sweep, and 9:1 simulation
- [`tests/test_suite.py`](tests/test_suite.py): 14 offline tests covering all equations, cost tables, and pipelines

---

## Scope and limitations

- ACE targets claim-internal structural validity under **35 U.S.C. §112(b)**
  definiteness; novelty (§102), non-obviousness (§103), written
  description/enablement (§112(a)), and subject-matter eligibility (§101) fall
  outside its scope.
- ACE operates exclusively over claim text rather than full patent
  specifications, drawings, or prosecution history amendments.
- `ACE-Real112b` covers a single statutory provision (§112(b)) and filing year
  (2016); multi-hop cross-claim dependencies remain the dominant residual
  failure mode (55.1% of missed rejections).
- Routing relies on an empirically calibrated percentile threshold $\tau$
  rather than a jointly learned cost-aware routing policy.
- Full datasets and pretrained weights are not stored in Git.

---

## Paper and citation

This repository hosts the official implementation for:

> **Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation**  
> Yongmin Yoo, Qiongkai Xu, and Longbing Cao  
> *Findings of the Association for Computational Linguistics: EMNLP 2026*, pages 29501–29518, Budapest, Hungary, October 2026.

- **ACL Anthology**: [https://aclanthology.org/2026.findings-emnlp.1386/](https://aclanthology.org/2026.findings-emnlp.1386/)
- **Direct PDF**: [https://aclanthology.org/2026.findings-emnlp.1386.pdf](https://aclanthology.org/2026.findings-emnlp.1386.pdf)
- **arXiv Preprint**: [https://arxiv.org/abs/2604.04295](https://arxiv.org/abs/2604.04295)
- **DOI**: [`10.18653/2026.findings-emnlp.1386`](https://doi.org/10.18653/2026.findings-emnlp.1386)
- **ISBN**: `979-8-89176-462-0`

~~~bibtex
@inproceedings{yoo-etal-2026-adaptive,
    title = "Adaptive Cost-Efficient Evaluation for Reliable Patent Claim Generation",
    author = "Yoo, Yongmin  and
      Xu, Qiongkai  and
      Cao, Longbing",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Jessy  and
      Elliott, Desmond",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2026",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-emnlp.1386/",
    doi = "10.18653/2026.findings-emnlp.1386",
    pages = "29501--29518",
    ISBN = "979-8-89176-462-0"
}
~~~

## License

This codebase is released under the [MIT License](LICENSE).

---

<div align="center">

**ACE · EMNLP 2026 Findings · Adaptive Cost-Efficient Evaluation for Patent Claim Validation**

[ACL Anthology](https://aclanthology.org/2026.findings-emnlp.1386/)
&nbsp;•&nbsp;
[PDF](https://aclanthology.org/2026.findings-emnlp.1386.pdf)
&nbsp;•&nbsp;
[arXiv](https://arxiv.org/abs/2604.04295)
&nbsp;•&nbsp;
[Tests](tests/test_suite.py)
&nbsp;•&nbsp;
[MIT License](LICENSE)

</div>
