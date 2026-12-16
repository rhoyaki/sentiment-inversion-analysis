# Employee Pulse Survey Analyzer — Multimodal Sarcasm & Score-Incongruity Benchmark (v1.3)

[![Read the Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](docs/Resolving%20Pragmatic%20Sentiment%20Inversion%20in%20Employee%20Voice%20Surveys.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](requirements.txt)
[![Leakage Tests](https://img.shields.io/badge/Leakage%20Tests-5%2F5%20Passing-2ea44f.svg)](test_benchmark_pipeline.py)

Automated sentiment analysis of open-ended employee survey responses routinely fails on sarcastic and ironic comments—inverting negative workplace grievances into false-positive sentiment counts and distorting department-level HR dashboards.

This repository provides a **psychometrically grounded, leak-free multimodal benchmark** that pairs open-ended employee survey comments with contemporaneous **14-construct Likert health profiles** (35 items grounded in Job Demands–Resources theory) to detect verbal irony, eliminate false positives on sincere hard negatives (*silver-lining praise*, *constructive optimism*, and *congruent hyperbolic enthusiasm*), and de-bias downstream organizational sentiment metrics.

---

## Key Results (v1.3 Holdout Test Set, $n = 466$)

All models are evaluated on a strictly disjoint holdout split (zero respondent overlap and zero template-family overlap) with 95% respondent-clustered bootstrap confidence intervals ($n_{\text{boot}} = 500$).

| Model | Val Thr | Test F1 (95% CI) | Test PR-AUC (95% CI) | ROC-AUC | Prec / Rec | Hard-Neg FPR | Sentiment Acc (vs. 63.1% Raw) | Dept Pos-Rate MAE (vs. 11.26 pp Raw) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_naive_rule_q2_pos_strain` | 0.50 | 0.2723 (0.191–0.353) | 0.2890 (0.246–0.343) | 0.5445 | 0.382 / 0.211 | 14.9% | 69.5% (+6.4 pp) | 5.80 pp |
| `02_text_only_tfidf_lr` | 0.38 | 0.5520 (0.476–0.618) | 0.6917 (0.618–0.759) | 0.8038 | 0.494 / 0.626 | 3.4% | 73.4% (+10.3 pp) | 2.65 pp |
| `03_prompt_plus_text_tfidf_lr` | 0.38 | 0.5914 (0.525–0.652) | 0.6891 (0.617–0.756) | 0.7740 | 0.500 / 0.724 | 2.7% | 78.1% (+15.0 pp) | 4.35 pp |
| `04_tabular_only_profile_lr` | 0.35 | 0.4327 (0.379–0.488) | 0.3217 (0.271–0.403) | 0.5952 | 0.289 / 0.862 | 81.8% | 62.2% (-0.9 pp) | 26.85 pp |
| **`05_multimodal_early_fusion_lr`** | 0.76 | **0.7523** (0.678–0.807) | 0.8349 (0.774–0.885) | 0.8739 | 0.863 / 0.667 | 8.8% | 75.5% (+12.4 pp) | 7.04 pp |
| `06_multimodal_interaction_gbdt` | 0.51 | 0.6667 (0.582–0.735) | 0.7313 (0.656–0.800) | 0.8398 | 0.760 / 0.594 | 7.4% | **78.5%** (+15.4 pp) | 5.14 pp |
| **`07_multimodal_late_fusion_stack`** | 0.43 | 0.7393 (0.663–0.802) | **0.8572** (0.802–0.900) | **0.9138** | **0.886** / 0.634 | **0.0%** | 78.1% (+15.0 pp) | **4.05 pp** |
| `99_oracle_target_construct_ceiling`* | 0.50 | 0.8340 (0.770–0.880) | 0.8909 (0.839–0.934) | 0.9054 | 0.875 / 0.797 | 5.4% | 82.4% (+19.3 pp) | 6.84 pp |

*\*Non-deployable upper bound with access to ground-truth `target_construct_health`.*

![Leaderboard with 95% CIs](figures/fig1_leaderboard_ci.png)
![Downstream Sentiment Correction Impact](figures/fig4_sentiment_impact.png)

### Which Model Should You Use?
* **For Executive Scorecards & Automated Dashboards (`07_multimodal_late_fusion_stack`):** Delivers **88.6% precision**, **0.8572 PR-AUC**, **0.9138 ROC-AUC**, **0.0% false positives** across all 148 hard-negative comments, and reduces department positivity-rate error by **64%** (from 11.26 pp down to **4.05 pp**).
* **For Human-Reviewed HR Triage (`05_multimodal_early_fusion_lr`):** Delivers the highest deployable **F1 (0.7523)** and stronger recall on backhanded praise under positive prompts (**65.6%**) and isolated-stressor sarcasm (**94.7%**).

**Full Technical Paper:** Read [docs/survey_sarcasm_paper.pdf](docs/Resolving%20Pragmatic%20Sentiment%20Inversion%20in%20Employee%20Voice%20Surveys.pdf) for the psychometric schema, unsupervised construct aligner formulation, longitudinal v1.1 $\rightarrow$ v1.3 ablations, error analysis, and references.

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── CITATION.cff
├── schema.py                      # 14 I/O constructs, 35 Likert items, 3 prompts, 11 subtypes
├── generate_data.py               # Leak-free synthetic benchmark generator
├── verify_data.py                 # Psychometric & split-integrity verification
├── benchmark_pipeline.py          # v1.3 construct aligner, feature engineering, 8-model suite
├── test_benchmark_pipeline.py     # Anti-leakage & reproducibility test suite (5/5 passing)
├── data/                          # Disjoint train (1,434), val (460), and test (466) splits
├── results/                       # Precomputed leaderboards, predictions, and JSON metrics
├── figures/                       # Diagnostic charts (fig1–fig4)
└── docs/
    └── full_paper.pdf   # Technical research report
```

---

## Quickstart

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify dataset integrity & anti-leakage guarantees:**
   ```bash
   python verify_data.py
   python -m unittest test_benchmark_pipeline.py
   ```

3. **Run the full v1.3 benchmark (including the Oracle ceiling):**
   ```bash
   python benchmark_pipeline.py --data-dir data --out-dir results --include-oracle
   ```

---

## Ethical & Governance Notice

This benchmark uses synthetic employee survey records modeled on validated organizational psychology scales. In production people-analytics workflows, multimodal sarcasm correction should be applied strictly within anonymized, aggregated reporting pipelines (subject to minimum team-size anonymity thresholds) and must never be used to profile, surveil, or evaluate individual employees.
