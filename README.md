# Chunk Granularity in RAG: A QASPER Study of Fixed, Recursive, and Semantic Partitioning

Code, experiment notebooks, and evaluation outputs for the paper:

> **Chunk Granularity in RAG: A QASPER Study of Fixed, Recursive, and Semantic Partitioning**  
> Raghvendra Kumar Jha, Mamta Arora, and Dipali Bansal  
> Manav Rachna University, Faridabad, Haryana, India

---

## Overview

This repository provides the reproducible pipeline and result artifacts for evaluating how **chunk granularity** and **partitioning policy** affect evidence retrieval in Retrieval-Augmented Generation (RAG) on long academic papers (**QASPER v0.3 train**).

The experiment crosses **3 partitioning policies** with **4 maximum token caps** (**12 conditions**, zero overlap) and evaluates both **dense** (`BAAI/bge-small-en-v1.5`) and **lexical** (`BM25Okapi`) retrieval over a global multi-paper index:

- **Partitioning Policies:** `fixed`, `recursive` (non-merging paragraph-preserving), `semantic` (adjacent-sentence cosine similarity with `0.50` minimum fill ratio)
- **Configured Token Caps ($L$):** `64`, `128`, `256`, `384` tokenizer units (`BAAI/bge-small-en-v1.5` tokenizer)
- **Dataset Sample:** `300` papers sampled from `845` eligible papers in QASPER v0.3 train (`seed = 42`), yielding `738` evidence-mapped questions across `294` papers (`93.9%` mapping rate)
- **Primary Outcomes (Document-Macro):** `nDCG@10` and `EvidenceRecall@768tokens`
- **Secondary Outcomes:** `Recall@10`, `MRR@10`, `EvidenceRecall@384tokens`, `EvidenceRecall@1536tokens`, and relevance-threshold sensitivity (`0.25`, `0.50`, `1.00`)
- **Statistical Inference:** Friedman omnibus tests, two-sided Wilcoxon signed-rank tests, 2,000-resample paper-cluster percentile bootstrap 95% CIs, and Benjamini–Hochberg FDR correction across the `294` paper clusters

---

## Key Findings

![Primary Outcomes: Document-macro nDCG@10 and EvidenceRecall@768](results_objective2_current_study/objective2_primary_outcomes.png)

| Retriever | Goal / Constraint | Best Observed Setting | Score |
| :--- | :--- | :--- | :---: |
| **Dense (BGE)** | Top-10 rank quality (`nDCG@10`) | `semantic-384` (close second: `fixed-384`) | `0.138` (`0.136`) |
| **Dense (BGE)** | Evidence coverage at 768-token budget (`EvidenceRecall@768`) | `recursive-256` | `0.172` |
| **Dense (BGE)** | Full-span paragraph evidence (`g = 1.00`, `Recall@10`) | `recursive-384` | `0.158` |
| **BM25 (Lexical)** | Top-10 rank quality (`nDCG@10`) | `fixed-384` | `0.167` |
| **BM25 (Lexical)** | Evidence coverage at 768-token budget (`EvidenceRecall@768`) | `recursive-384` / `fixed-256` | `0.124` |

- **Configured vs. realized lengths:** Equal token caps do not produce equal chunk lengths across policies (e.g., `recursive-256` and `recursive-384` average `101.5` and `106.3` tokens because short paragraphs are not merged).
- **64-token budget ceiling:** With `top_k = 10`, ten $\le 64$-token chunks total at most `640` tokens, so `768`- and `1,536`-token budgets never bind (`ER@768 == ER@1536` for all 64-token conditions).

---

## Repository Structure

```text
.
├── Granularity_Experiment.ipynb              # Reproducible experiment notebook (source)
├── Granularity_Experiment_Executed.ipynb     # Executed notebook with saved cell outputs
├── LICENSE                                   # GNU General Public License v3.0
├── README.md
└── results_objective2_current_study/
    ├── experiment_config.json                # Full run configuration and phase timings
    ├── completeness_audit.json               # Dataset & mapping completeness audit
    ├── runtime_summary.json                  # End-to-end runtime summary
    ├── runtime_by_phase.csv                  # Per-phase execution timings
    ├── sampled_documents.csv                 # 300 sampled QASPER paper IDs
    ├── evidence_mapping_audit.csv            # Question-level evidence span mapping audit
    ├── chunk_length_summary.csv              # Realized chunk count and token-length stats
    ├── chunk_metadata.csv                    # Chunk offsets and token counts (226,595 rows)
    ├── retrieval_summary_document_macro.csv  # Document-macro metrics across all 12 conditions
    ├── query_level_metrics.csv               # Per-query retrieval and budget metrics
    ├── retrieval_rankings_top10.csv          # Top-10 ranked chunk IDs and scores (177,120 rows)
    ├── retrieval_checkpoints/                # Per-condition retrieval checkpoints
    ├── omnibus_friedman_tests.csv            # Friedman test results (12 families)
    ├── paired_condition_contrasts.csv        # Pairwise Wilcoxon + bootstrap CIs + BH p-values
    ├── objective2_primary_outcomes.png       # Combined primary outcomes plot (Fig. 1)
    ├── nDCG_at_10.png                        # nDCG@10 comparison plot
    └── EvidenceRecall_at_768tokens.png       # EvidenceRecall@768 comparison plot
```

---

## Reproduction

### 1. Environment Setup

Install the required Python packages (Python 3.10+ recommended):

```bash
pip install torch transformers sentence-transformers rank-bm25 numpy pandas scipy matplotlib jupyter
```

### 2. Dataset

Download `qasper-train-v0.3.json` from the [QASPER dataset](https://allenai.org/data/qasper) and update the dataset path in `Granularity_Experiment.ipynb` if needed.

### 3. Run the Experiment

Open and execute `Granularity_Experiment.ipynb` in Jupyter, or inspect the pre-computed outputs directly in `Granularity_Experiment_Executed.ipynb` and `results_objective2_current_study/`.

---

## License

This project is licensed under the **GNU General Public License v3.0** — see the [LICENSE](LICENSE) file for details.
