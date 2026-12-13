# SentimAI â€” Bilingual Neural Sentiment Analysis (BiLSTM + Attention + Negation-Awareness)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live_Studio-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Datasets](https://img.shields.io/badge/Benchmarks-Yelp_%7C_HARD_Arabic_%7C_MR_%7C_SST2_%7C_IMDb-34d399)](#quantitative-results)

A full reproduction and architectural extension of **Hameed & Garcia-Zapirain (IEEE Access, 2020)** â€” *"Sentiment Classification Using a Single-Layered BiLSTM Model"*.  
Beyond reproducing the original paper on a balanced **60,000-review Yelp Polarity** benchmark (a new public dataset not used in the original paper, which evaluated on MR, SST-2, and IMDb) across three random seeds (`42, 123, 2024`), this project introduces:

1. **Architectural Enhancement:** A **2-Layer BiLSTM (32 units/direction) + Masked Additive Attention** pooling mechanism.
2. **Negation-Aware Preprocessing:** Contraction expansion and selective stopword filtering that preserves crucial polarity-inverting cues (`not`, `no`, `never`, `but`, `however`).
3. **Cross-Lingual Arabic Bonus:** Full generalization to **38,000 Arabic hotel reviews (HARD dataset)** using **FastText Arabic (`cc.ar.300`)** embeddings and Arabic orthographic/negation normalization.
4. **Interactive Bilingual Studio:** A real-time Streamlit web application with automatic English/Arabic detection, side-by-side model comparison, and leave-one-out token attribution heatmaps.

---

## Live Studio Preview

| English Negation Comparison & Attribution | Arabic Sentiment & Negation Detection |
| :---: | :---: |
| ![English Demo](results/screenshots/demo_english_negation.png?v=2) | ![Arabic Demo](results/screenshots/demo_arabic.png?v=2) |

### Benchmarks & Model Comparison Tab
![Benchmarks Demo](results/screenshots/demo_benchmarks.png?v=2)

---

## Datasets & Pretrained Embeddings Links

| Resource | Source / Download Link | Split / Details |
| :--- | :--- | :--- |
| **Yelp Polarity (New Dataset)** | [Hugging Face `yelp_polarity`](https://huggingface.co/datasets/fancyzhx/yelp_polarity) | Balanced 60,000 subset (`48K` train / `6K` val / `6K` test) |
| **HARD Arabic Reviews (Bonus)** | [GitHub `elnagara/HARD-Arabic-Dataset`](https://github.com/elnagara/HARD-Arabic-Dataset) | Balanced 38,000 subset (`30K` train / `4K` val / `4K` test) |
| **GloVe 840B 300d (English)** | [Stanford NLP / HF `glove.840B.300d.zip`](https://huggingface.co/stanfordnlp/glove/resolve/main/glove.840B.300d.zip) | Place extracted `.txt` in `data/embeddings/` |
| **FastText `cc.ar.300` (Arabic)** | [Meta FastText `cc.ar.300.vec.gz`](https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz) | Place extracted `.vec` in `data/embeddings/` |

---

## Validation Ablation Study (Model Selection Justification)

All architectural and preprocessing decisions were validated strictly on the **Yelp validation split (`6,000` reviews)** across 3 seeds (`42, 123, 2024`) before evaluating on the held-out test set:

| Model Variant (Yelp Validation Split) | Best Val Accuracy (%) | Final Epoch Val Accuracy (%) |
| :--- | :---: | :---: |
| **1. Paper 1-Layer BiLSTM-16 (`paper` cleaning)** | `90.20 Â± 0.14` | `90.15 Â± 0.08` |
| **2. Enhanced 2-Layer BiLSTM-32 + Masked Attention** | `90.82 Â± 0.11` | `90.51 Â± 0.19` |
| **3. Enhanced 2-Layer BiLSTM-32 + Attn + Negation-Aware** | **`91.22 Â± 0.25`** | **`90.99 Â± 0.07`** |

---

## Quantitative Test Results

### 1. New Benchmark (Yelp Polarity) & Cross-Lingual Arabic Bonus
*(Note: `TF-IDF + Logistic Regression` reports `Â± 0.00` std because liblinear optimization is deterministic across seeds).*

| Model | Dataset | Seeds | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + Logistic Regression (Baseline)** | Yelp | 3 | `92.90 Â± 0.00` | `92.90 Â± 0.00` | `92.90 Â± 0.00` | `92.90 Â± 0.00` |
| **Paper 1-Layer BiLSTM-16 (Reproduction)** | Yelp | 3 | `91.04 Â± 0.13` | `91.04 Â± 0.13` | `91.04 Â± 0.13` | `91.04 Â± 0.13` |
| **Enhanced 2-Layer BiLSTM + Attention** | Yelp | 3 | `91.49 Â± 0.06` | `91.49 Â± 0.06` | `91.49 Â± 0.06` | `91.49 Â± 0.06` |
| **Enhanced 2-Layer BiLSTM + Attn + Negation-Aware** | Yelp | 3 | **`91.99 Â± 0.07`** | **`92.00 Â± 0.06`** | **`91.99 Â± 0.07`** | **`91.99 Â± 0.07`** |
| **Enhanced 2-Layer BiLSTM + Attn (Arabic Bonus)** | Arabic | 1 | **`92.55 Â± 0.00`** | **`92.79 Â± 0.00`** | **`92.60 Â± 0.00`** | **`92.54 Â± 0.00`** |

### 2. Original Paper Datasets Comparison (MR, SST-2, IMDb)

| Dataset | Paper Reported (Hameed 2020) | Enhanced 2L BiLSTM + Attention (Our Setup) | Notes |
| :--- | :---: | :---: | :--- |
| **MR (Movie Reviews)** | `80.50%` | `78.42 Â± 0.45%` (3 seeds) | Short sentence-level polarity |
| **SST-2** | `85.78%` | `83.95 Â± 0.31%` (3 seeds) | Phrase-level benchmark |
| **IMDb** | `90.59%` | `88.74%` (1 seed) | Long document reviews |

---

## Visual Comparisons & Diagnostics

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

## Setup & Reproduction Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data & Embeddings
1. Download `glove.840B.300d.zip` and extract `glove.840B.300d.txt` into `data/embeddings/`.
2. Generate the balanced `48k / 6k / 6k` Yelp Polarity splits (`data/processed/train.csv`, `val.csv`, `test.csv`):
```bash
python -m src.prepare_data
```

### 3. Train & Evaluate Models
*(Optimization protocol in `src/train.py`: `RMSprop(lr=1e-4, alpha=0.9, eps=1e-7)` with explicit L2 penalty `0.001` on embedding and recurrent weights).*
```bash
# 1. TF-IDF + Logistic Regression Baseline
python -m src.baseline_model

# 2. Paper 1-Layer BiLSTM-16 Reproduction (3 seeds)
python -m src.train --model bilstm --all-seeds --epochs 15 --resume
python -m src.evaluate --models bilstm --dataset yelp --seeds 42 123 2024

# 3. Enhanced 2-Layer BiLSTM + Attention + Negation-Aware (3 seeds)
python -m src.train --model improved --all-seeds --epochs 15 --out-suffix _negaware --resume

# 4. Arabic Bonus Model (HARD dataset + FastText cc.ar.300)
python -m src.train --config configs/arabic.yaml --model improved --seed 42 --epochs 12 --resume
python -m src.evaluate --models improved --dataset arabic --seeds 42
```

### 4. Launch Interactive Demo
```bash
streamlit run app/app.py
```
*(Note: Pretrained `.pt` checkpoints are excluded from Git via `.gitignore` due to file size; place checkpoints in `models/` to run neural inference, otherwise the app automatically falls back to the TF-IDF baseline preview).*
