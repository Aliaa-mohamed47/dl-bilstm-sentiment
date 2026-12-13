# SentimAI — Bilingual Neural Sentiment Analysis

**BiLSTM · Masked Attention · Negation-Awareness · English + Arabic**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Studio-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Datasets](https://img.shields.io/badge/Benchmarks-Yelp_%7C_HARD_Arabic_%7C_MR_%7C_SST2_%7C_IMDb-34d399)](#-quantitative-test-results)

A reproduction and architectural extension of **Hameed & Garcia-Zapirain (IEEE Access, 2020)**, *"Sentiment Classification Using a Single-Layered BiLSTM Model"*.

The paper was evaluated on MR, SST-2 and IMDb. Here the model is reproduced on a dataset the paper did **not** use: a balanced **60,000-review Yelp Polarity** subset, over three random seeds (`42, 123, 2024`). The project then adds:

1. **Architectural enhancement:** a **2-layer BiLSTM (32 units/direction) + masked additive attention** pooling mechanism.
2. **Negation-aware preprocessing:** contraction expansion and selective stopword filtering that keeps polarity-inverting cues (`not`, `no`, `never`, `neither`, `nor`, `against`, `but`, `however`).
3. **Cross-lingual Arabic bonus:** **38,000 Arabic hotel reviews (HARD)** with **FastText `cc.ar.300`** embeddings and Arabic orthographic/negation normalization.
4. **Additional paper-benchmark & ablation extensions:** multi-seed experiments on **SST-2, MR, and IMDb** (with GloVe 6B), an **embedding L2-penalty ablation**, validation ablations of extra ideas on SST-2, and a **frozen DistilBERT + BiLSTM** extension.
5. **Interactive bilingual studio:** a Streamlit app with automatic English/Arabic detection, side-by-side model comparison, leave-one-out token attribution heatmaps, and tabs for benchmarks and extensions.

---

## Table of Contents

- [SentimAI — Bilingual Neural Sentiment Analysis](#sentimai--bilingual-neural-sentiment-analysis)
  - [Table of Contents](#table-of-contents)
  - [🎬 Live Studio Preview](#-live-studio-preview)
    - [Benchmarks \& Model Comparison Tab](#benchmarks--model-comparison-tab)
  - [✨ Highlights](#-highlights)
  - [📦 Datasets \& Pretrained Embeddings](#-datasets--pretrained-embeddings)
  - [🧪 Validation Ablation Study](#-validation-ablation-study)
  - [📊 Quantitative Test Results](#-quantitative-test-results)
    - [1. New benchmark (Yelp Polarity) and cross-lingual Arabic bonus](#1-new-benchmark-yelp-polarity-and-cross-lingual-arabic-bonus)
    - [2. Paper datasets (SST-2, MR, IMDb), embedding L2 ablation \& DistilBERT extension](#2-paper-datasets-sst-2-mr-imdb-embedding-l2-ablation--distilbert-extension)
  - [📈 Visual Comparisons \& Diagnostics](#-visual-comparisons--diagnostics)
  - [🚀 Setup \& Reproduction Guide](#-setup--reproduction-guide)
    - [1. Install dependencies](#1-install-dependencies)
    - [2. Prepare data and embeddings](#2-prepare-data-and-embeddings)
    - [3. Train and evaluate](#3-train-and-evaluate)
    - [4. Launch the interactive demo](#4-launch-the-interactive-demo)
  - [👥 Team Contributions](#-team-contributions)
  - [📚 Reference](#-reference)

---

## 🎬 Live Studio Preview

| English Negation Comparison & Attribution | Arabic Sentiment & Negation Detection |
| :---: | :---: |
| ![English Demo](results/screenshots/demo_english_negation.png?v=2) | ![Arabic Demo](results/screenshots/demo_arabic.png?v=2) |

### Benchmarks & Model Comparison Tab

![Benchmarks Demo](results/screenshots/demo_benchmarks.png?v=2)

---

## ✨ Highlights

| Result | Value |
| :--- | :---: |
| Paper BiLSTM-16 reproduced on Yelp (3 seeds) | **91.04 ± 0.13 %** |
| + 2-layer BiLSTM-32 + masked attention | **91.49 ± 0.06 %** |
| + negation-aware preprocessing | **91.99 ± 0.07 %** |
| Arabic bonus on HARD (1 seed) | **92.55 %** |
| TF-IDF + Logistic Regression baseline | 92.90 % |

---

## 📦 Datasets & Pretrained Embeddings

| Resource | Source / Download Link | Split / Details |
| :--- | :--- | :--- |
| **Yelp Polarity (new dataset)** | [Hugging Face `yelp_polarity`](https://huggingface.co/datasets/fancyzhx/yelp_polarity) | Balanced 60,000 subset (`48K` train / `6K` val / `6K` test) |
| **HARD Arabic Reviews (bonus)** | [GitHub `elnagara/HARD-Arabic-Dataset`](https://github.com/elnagara/HARD-Arabic-Dataset) | Balanced 38,000 subset (`30K` train / `4K` val / `4K` test) |
| **SST-2, MR & IMDb (paper datasets)** | Paper benchmarks (`SST-2`, `MR`, `IMDb`) | Used in extended GloVe 6B, L2 ablation & DistilBERT runs |
| **GloVe 840B 300d (English)** | [Stanford NLP `glove.840B.300d.zip`](https://nlp.stanford.edu/data/glove.840B.300d.zip) | Extract the `.txt` into `data/embeddings/` |
| **FastText `cc.ar.300` (Arabic)** | [Meta FastText `cc.ar.300.vec.gz`](https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz) | Extract the `.vec` into `data/embeddings/` |

---

## 🧪 Validation Ablation Study

All architectural and preprocessing decisions were validated on the **Yelp validation split (6,000 reviews)** across 3 seeds before the held-out test set was opened.

| Model Variant (Yelp validation split) | Best Val Accuracy (%) | Final-Epoch Val Accuracy (%) |
| :--- | :---: | :---: |
| **1. Paper 1-Layer BiLSTM-16** (`paper` cleaning) | `90.18 ± 0.08` | `90.18 ± 0.08` |
| **2. Enhanced 2-Layer BiLSTM-32 + Masked Attention** | `91.12 ± 0.08` | `91.07 ± 0.14` |
| **3. Enhanced 2-Layer BiLSTM-32 + Attn + Negation-Aware** | `91.22 ± 0.26` | `90.99 ± 0.07` |

---

## 📊 Quantitative Test Results

### 1. New benchmark (Yelp Polarity) and cross-lingual Arabic bonus

*`TF-IDF + Logistic Regression` shows `± 0.00` because liblinear is deterministic across seeds. The Arabic run uses a single seed, so no standard deviation is reported.*

| Model | Dataset | Seeds | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression (baseline)** | Yelp | 3 | `92.90 ± 0.00` | `92.90 ± 0.00` | `92.90 ± 0.00` | `92.90 ± 0.00` |
| **Paper 1-Layer BiLSTM-16 (reproduction)** | Yelp | 3 | `91.04 ± 0.13` | `91.04 ± 0.13` | `91.04 ± 0.13` | `91.04 ± 0.13` |
| **Enhanced 2-Layer BiLSTM + Attention** | Yelp | 3 | `91.49 ± 0.06` | `91.49 ± 0.06` | `91.49 ± 0.06` | `91.49 ± 0.06` |
| **Enhanced 2-Layer BiLSTM + Attn + Negation-Aware** | Yelp | 3 | **`91.99 ± 0.07`** | **`92.00 ± 0.06`** | **`91.99 ± 0.07`** | **`91.99 ± 0.07`** |
| **Enhanced 2-Layer BiLSTM + Attn (Arabic bonus)** | Arabic | 1 | **`92.55`** | **`92.79`** | **`92.60`** | **`92.54`** |

**Arabic per-class results (seed 42):**

| Class | Precision (%) | Recall (%) | F1 (%) |
| :--- | :---: | :---: | :---: |
| Negative | 96.30 | 88.70 | 92.34 |
| Positive | 89.27 | 96.50 | 92.75 |

### 2. Paper datasets (SST-2, MR, IMDb), embedding L2 ablation & DistilBERT extension

Additional experiments on the paper datasets using **GloVe 6B 300d** (seeds `42, 123, 2024` unless noted):

| Dataset | Paper Reported | Paper Model (ours, L2 on emb) | No L2 on Embedding | Improved 2L + Attn (GloVe 6B) | Frozen DistilBERT + BiLSTM (extension) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SST-2** | `85.78%` | `79.17 ± 0.25%` (3 seeds) | `82.52 ± 0.40%` (3 seeds) | `82.48 ± 0.45%` (3 seeds) | `87.86 ± 0.31%` (3 seeds) |
| **MR** | `80.50%` | `75.98 ± 0.29%` (3 seeds) | `78.01 ± 0.31%` (3 seeds) | `78.07 ± 0.61%` (3 seeds) | `83.26 ± 0.12%` (3 seeds) |
| **IMDb** | `90.59%` | `89.16%` (1 seed) | — | `91.10%` (1 seed; `91.09 ± 0.16%` earlier 3-seed) | `91.54%` (1 seed; `91.61 ± 0.15%` earlier 3-seed) |

* **Embedding L2 finding:** Removing the L2 penalty from the embedding table accounts for most of the test gain over the reproduced paper baseline, while adding 2-layer BiLSTM + attention on top of no-L2 gives minimal extra test change.
* **Rejected validation ideas on SST-2 (3 seeds unless noted):** Freezing embeddings (`83.07 ± 0.24%`), residual connection between LSTM layers (`82.99 ± 0.42%`), freeze + residual (`82.91 ± 0.66%`), label smoothing 0.1 (`83.03%`, seed 42), 4-head attention (`82.68%`, seed 42), `--prep sst` (`82.38 ± 0.60%`), and model ensembling were all rejected against the pre-set `83.15%` validation acceptance bar.
* **DistilBERT extension:** Uses pretrained `distilbert-base-uncased` features with a 2-layer BiLSTM (128 units/dir) + attention; reported separately because it uses external pretrained representations.

---

## 📈 Visual Comparisons & Diagnostics

| Benchmark Accuracy Comparison (Yelp) | Cross-Lingual Generalization (EN vs. AR) |
| :---: | :---: |
| ![Yelp Comparison](results/figures/improved_comparison.png?v=2) | ![Arabic Comparison](results/figures/improved_arabic_comparison.png?v=2) |

| Normalized Confusion Matrix (Yelp Neg-Aware) | Normalized Confusion Matrix (Arabic Bonus) |
| :---: | :---: |
| ![CM Yelp NegAware](results/figures/cm_improved_negaware_yelp.png?v=2) | ![CM Arabic](results/figures/cm_improved_arabic.png?v=2) |

| Training Curves (Yelp Enhanced, Seed 42) | Training Curves (Arabic Bonus, Seed 42) |
| :---: | :---: |
| ![Curves Yelp](results/figures/curves_improved_yelp_seed42.png?v=2) | ![Curves Arabic](results/figures/curves_improved_arabic_seed42.png?v=2) |

---

## 🚀 Setup & Reproduction Guide

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data and embeddings

1. Download `glove.840B.300d.zip` and extract `glove.840B.300d.txt` into `data/embeddings/`. For the Arabic bonus, also place the extracted `cc.ar.300.vec` there (links in [Datasets](#-datasets--pretrained-embeddings)).
2. Generate the balanced `48k / 6k / 6k` Yelp Polarity splits (`data/processed/train.csv`, `val.csv`, `test.csv`):

```bash
python -m src.prepare_data
```

### 3. Train and evaluate

Optimization protocol (`src/train.py`): `RMSprop(lr=1e-4, alpha=0.9, eps=1e-7)`, batch size 64, with an explicit L2 penalty of `0.001` on the embedding and recurrent weights. Training is resumable (`--resume`).

```bash
# 1. TF-IDF + Logistic Regression baseline
python -m src.baseline_model

# 2. Paper 1-layer BiLSTM-16 reproduction (3 seeds)
python -m src.train --model bilstm --all-seeds --epochs 15 --resume
python -m src.evaluate --models bilstm --dataset yelp --seeds 42 123 2024

# 3. Enhanced 2-layer BiLSTM + Attention + Negation-Aware (3 seeds)
python -m src.train --model improved --all-seeds --epochs 15 --out-suffix _negaware --resume

# 4. Arabic bonus model (HARD + FastText cc.ar.300)
python -m src.train --config configs/arabic.yaml --model improved --seed 42 --epochs 12 --resume
python -m src.evaluate --models improved --dataset arabic --seeds 42
```

### 4. Launch the interactive demo

```bash
streamlit run app/app.py
```

> **Note:** pretrained `.pt` checkpoints are excluded from Git (`.gitignore`) because of their size. Place them in `models/` to run neural inference; otherwise the app falls back to the TF-IDF baseline preview.

---

## 👥 Team Contributions

| Member | Responsibilities |
| :--- | :--- |
| **Aliaa** | Data preprocessing (`src/data_preprocessing.py`, including Arabic bonus preprocessing), dataset files, `configs`, interactive Streamlit app (`app/app.py`), and Arabic bonus / negation-aware additions across training, evaluation, and UI |
| **Waad** | Data loading pipeline (`src/dataset_loader.py`: vocabulary, pretrained embeddings, and DataLoaders) |
| **Amr** | Core training loop (`src/train.py`), utilities (`src/utils.py`), repository setup/README/requirements, and report compilation |
| **Sama** | Baseline model (`src/baseline_model.py`), evaluation pipeline (`src/evaluate.py`), and result figures |
| **Jehad** | Enhanced model (`src/improved_model.py`: 2-layer BiLSTM + attention), multi-seed (`42`, `123`, `2024`) experiments on paper datasets (SST-2, MR, IMDb), embedding L2 ablation, SST-2 validation ablations, and frozen DistilBERT + BiLSTM extension |
| **Alaa** | Paper model (`src/bilstm_model.py`: single-layer BiLSTM) and architecture block diagrams |

---

## 📚 Reference

Hameed, Z., & Garcia-Zapirain, B. (2020). *Sentiment Classification Using a Single-Layered BiLSTM Model.* IEEE Access, 8, 73992–74001.