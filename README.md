# `amp-hemolytic-audit`

**Deep Learning Audit of Antimicrobial Peptide Hemolytic Toxicity and Therapeutic Selectivity under Sequence-Homology Splits**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.io/badge/package%20manager-uv-blueviolet.svg)](https://docs.astral.sh/uv/)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c.svg)](https://pytorch.org/)
[![Module](https://img.shields.io/badge/BCU-CMP6232%20DNN%20%26%20Ethics-darkgreen.svg)](#)

---

## 1. Overview & Motivation

Antimicrobial peptides (AMPs) are promising candidates against multidrug-resistant pathogens, yet clinical translation is severely bottlenecked by **hemolytic toxicity**—the non-selective lysis of mammalian red blood cells ($\text{HC}_{50}$). While recent deep learning predictors report high accuracy on public AMP benchmarks, standard random train–test splits suffer from severe **sequence-homology data leakage** (median 90% and 90th-percentile 100% test-to-train identity in DBAASP v3 due to terminal-modification duplicates; Lavertu, Corbeil and Germain, 2026).

In preclinical drug-discovery triage, leakage-inflated confidence is an **epistemic and clinical safety hazard**: false-negative toxicity predictions risk advancing membrane-lytic peptides toward wet-lab and *in vivo* testing.

`amp-hemolytic-audit` implements a reproducible, zero-leakage deep learning audit that:
1. **Quantifies sequence-homology leakage inflation (RQ1)** by comparing paired **Random 80/20** splits against strict **60% (PeptideAtlas-calibrated)** and **40% (out-of-family)** sequence-homology splits verified via MMseqs2, Leiden community partitioning, and exact global Needleman–Wunsch alignment (`max_id <= t`).
2. **Benchmarks five distinct inductive biases (RQ2)** across binary hemolysis ($\text{HC}_{50} \le 100\ \mu\text{M}$ and $\le 25\ \mu\text{M}$) and quantitative $\text{pHC}_{50}$ regression:
   - `PhysChem-ET / RF` — Classical biophysical descriptor ensembles (48-d fold-scaled invariants).
   - `TextCNN` — Multi-filter 1D-CNN ($h \in \{3, 4, 5, 7\}$) capturing local $\alpha$-helical motifs (Kim, 2014).
   - `BiLSTM-Attn` — 2-layer bidirectional LSTM with masked additive attention (Hochreiter and Schmidhuber, 1997).
   - `ESM-2` (`35M` & `650M`) — Frozen linear probe (QMAP replication), attention-MLP head, and parameter-efficient LoRA adaptation (Lin et al., 2023).
   - `DualStream-HemoNet` — Proposed dual-stream architecture fusing `ESM-2 35M` + gated 1D-CNN with explicit biophysical invariants via gated cross-modal fusion.
3. **Audits Therapeutic Selectivity (RQ3)** on paired DBAASP v3 *E. coli* MIC + mammalian/human RBC $\text{HC}_{50}$ peptides ($\log_{10}\text{SI} = \log_{10}\text{HC}_{50} - \log_{10}\text{MIC}$).
4. **Enforces Axiomatic Explainability & Clinical Ethics Auditing (RQ4)** via Captum **Integrated Gradients** with mandatory Completeness verification ($<5\%$ residual; Sundararajan, Taly and Yan, 2017) and post-hoc **Temperature Scaling** risk-stratified clinical abstention.

---

## 2. Repository Structure

```text
amp-hemolytic-audit/
├── pyproject.toml                   # Project metadata, dependencies, and build config (uv_build)
├── uv.lock                          # Deterministic dependency lockfile
├── .python-version                  # Pinned Python 3.12
├── configs/                         # Experiment YAML manifests (data, models, eval) [planned]
├── data/
│   ├── raw/                         # Unmodified source datasets (DBAASP v3 / HemoPI2 / QMAP) [gitignored]
│   ├── processed/                   # Deduplicated Tier A & Tier B cohorts [gitignored]
│   └── splits/                      # Deterministic Random / 60% / 40% split manifests [gitignored]
├── src/
│   └── amp_hemolytic_audit/
│       ├── __init__.py
│       ├── data/                    # Curation, MMseqs2+NW homology splitting, 48-d features, EDA
│       ├── models/                  # Baselines, TextCNN, BiLSTM-Attn, ESM-2/LoRA, DualStream-HemoNet
│       ├── evaluation/              # Unit-tested MCC/PR-AUC/R² metrics, bootstrap CIs, plots
│       └── xai/                     # Captum Integrated Gradients, Completeness checks, ethics audit
├── tests/                           # Automated zero-leakage, metric-invariant, and XAI unit tests
├── results/                         # Checkpoints, JSON metric manifests, 300-DPI vector figures [gitignored]

```

---

## 3. Environment Setup & Quickstart

This repository uses **[`uv`](https://docs.astral.sh/uv/)** for fast, reproducible Python 3.12 dependency management.

```bash
# 1. Clone and enter the repository
git clone <your-repo-url>
cd amp-hemolytic-audit

# 2. Create the virtual environment and install pinned dependencies
uv sync

# 3. Verify package installation and CLI entry point
uv run amp-hemolytic-audit

# 4. Run automated verification tests and linting
uv run pytest
uv run ruff check src tests
```

> **Note on Homology Tooling:** Strict sequence-homology splitting uses `MMseqs2` (optional CLI acceleration) paired with exact global Needleman–Wunsch verification (`parasail` / `Biopython`) and `leidenalg` community partitioning.

---

## 4. Evaluation & Verification Standards

To prevent the metric illusions and leakage artifacts documented across prior AMP hemolysis benchmarks:
- **Primary Classification Metrics:** **Matthews Correlation Coefficient (MCC)** (thresholded on homology-respecting inner validation) and **PR-AUC** (threshold-free), alongside ROC-AUC, **False Negative Rate (FNR)**, Specificity, and Expected Calibration Error (ECE) (Chicco and Jurman, 2020).
- **Primary Regression Metrics:** $R^2$, Pearson's $r$, Spearman's $\rho$, RMSE, and MAE in $\log_{10}(\mu\text{M})$ space, stratified by toxicity/potency regimes and test-to-train `max_id`.
- **Statistical Rigor:** 5 independent seeds (`1, 3, 7, 12, 404`), 1,000× stratified bootstrap 95% confidence intervals, and paired Wilcoxon / McNemar tests with Benjamini–Hochberg FDR correction.

---

## 5. Ethics & Responsible Use

This project is designed strictly as an **analytical safety audit and toxicity-screening benchmark** using publicly available, peer-reviewed peptide datasets (DBAASP v3, HemoPI2, QMAP) containing no human personally identifiable information. It does not implement generative toxin optimisation and explicitly documents domain boundaries (canonical L-amino acid monomers, length 6–100) and clinical false-negative abstention policies.

---

## 6. Key References (BCU Harvard)

- Chicco, D. and Jurman, G. (2020) 'The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation', *BMC Genomics*, 21(6), pp. 1–13.
- Hochreiter, S. and Schmidhuber, J. (1997) 'Long Short-Term Memory', *Neural Computation*, 9(8), pp. 1735–1780.
- Kim, Y. (2014) 'Convolutional Neural Networks for Sentence Classification', *EMNLP*, pp. 1746–1751.
- Lavertu, A., Corbeil, J. and Germain, P. (2026) 'QMAP: a benchmark for standardized evaluation of antimicrobial peptide MIC and hemolytic activity regression', *Scientific Reports*, 16, 25387.
- Lin, C. et al. (2025) 'Deep Learning in Antimicrobial Peptide Prediction', *J. Chem. Inf. Model.*, 65, pp. 7373–7392.
- Lin, Z. et al. (2023) 'Evolutionary-scale prediction of atomic-level protein structure with a language model', *Science*, 379, p. 1123.
- Liu, H. et al. (2026) 'MAPLE: interpretable deep learning identifies selective antimicrobial peptides using joint evolutionary–physicochemical analysis', *Briefings in Bioinformatics*, 27(3), bbag318.
- Pirtskhalava, M. et al. (2021) 'DBAASP v3: database of antimicrobial/cytotoxic activity and structure of peptides as a resource for development of new therapeutics', *Nucleic Acids Research*, 49(D1), pp. D288–D297.
- Rathore, A.S. et al. (2025) 'Prediction of hemolytic peptides and their hemolytic concentration', *Communications Biology*, 8, 176.
- Steinegger, M. and Söding, J. (2017) 'MMseqs2 enables sensitive protein sequence searching for the analysis of massive data sets', *Nature Biotechnology*, 35(11), pp. 1026–1028.
- Sundararajan, M., Taly, A. and Yan, Q. (2017) 'Axiomatic Attribution for Deep Networks', *ICML*, PMLR 70.
