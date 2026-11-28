# Sentiment Classification Using a Single-Layered BiLSTM Model

PyTorch reproduction and enhancement of *"Sentiment Classification Using a Single-Layered BiLSTM Model"* (Hameed & Garcia-Zapirain, IEEE Access 2020), applied to a balanced 60,000-review subset of **Yelp Polarity**, with the paper's own benchmarks (MR, SST-2, IMDb) used for the enhancement (bonus) experiments.

* **Paper DOI:** https://doi.org/10.1109/ACCESS.2020.2988550
* **New dataset:** [Yelp Polarity (Hugging Face)](https://huggingface.co/datasets/fancyzhx/yelp_polarity), Zhang et al., 2015. Subset: 30k per class, split 48k train / 6k val / 6k test (seed 42).
* **Pre-trained embeddings:** [GloVe 840B 300d](https://nlp.stanford.edu/projects/glove/) (place the extracted file in `data/embeddings/`).

## Team Roles
* **Aliaa:** data sampling and auditing, text preprocessing (`src/data_preprocessing.py`), configs, `INTERFACE.md`, interactive demo (`app/app.py`).
* **Waad:** vocabulary, GloVe matrix, PyTorch DataLoaders (`src/dataset_loader.py`).
* **Alaa:** paper BiLSTM model (`src/bilstm_model.py`) and architecture block diagram.
* **Sama:** baseline models (`src/baseline_model.py`), evaluation and figures (`src/evaluate.py`).
* **Jehad:** model enhancement (`src/improved_model.py`) and 3-seed bonus experiments.
* **Amr:** training pipeline (`src/train.py`, `src/utils.py`), environment, final report and presentation.

## Repository Structure
```
configs/        experiment settings (paper.yaml, new_dataset.yaml)
data/           raw/ (not committed), processed/ (Yelp splits), paper/ (MR, SST-2, IMDb), sample/, embeddings/ (not committed)
src/            all source code
experiments/    notebooks that run the experiments
notebooks/      personal exploration, one folder per member
results/        metrics/ and figures/
models/         checkpoints and caches (not committed)
app/            demo app
report/         report, slides, figures
```

## Setup
1. Python 3.10 or 3.11 (TBD: confirm with the team).
2. Create a virtual environment and run `pip install -r requirements.txt`.
3. Download the NLTK stopwords list (TBD: exact step added by Amr).
4. Download GloVe 840B 300d and place it in `data/embeddings/`.
5. Read `INTERFACE.md` before modifying any module.

## Data
The Yelp subset is in `data/processed/` (`train.csv`, `val.csv`, `test.csv`; columns `text`, `label`; 0 = negative, 1 = positive). Text is stored raw; cleaning happens in `src/data_preprocessing.py`.

## How to Run
TBD (filled in when the code is complete). Experiments are launched from `experiments/`: `run_main.ipynb`, `run_baselines.ipynb`, `run_seeds_bonus.ipynb`.

## Results
| Model | Dataset | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Paper (reported) | MR / SST-2 / IMDb | 80.50 / 85.78 / 90.585 | | | |
| BiLSTM (ours) | Yelp | TBD | TBD | TBD | TBD |
| Baseline | Yelp | TBD | TBD | TBD | TBD |
| Improved | Yelp | TBD | TBD | TBD | TBD |

## Deviations from Original Paper
* **PyTorch instead of Keras:** `nn.LSTM` has no recurrent dropout, so Keras's variational recurrent dropout is replicated with a custom LSTM cell (TBD: fallback documented if epoch time is too high). L2 is applied as `weight_decay=0.002` (equivalent to Keras `l2(0.001)`); RMSprop uses Keras defaults (`alpha=0.9`, `eps=1e-7`); Keras-style weight initialization.
* **Underspecified in the paper (our choices):** GloVe variant (840B 300d), trainable embeddings, random init for OOV words, pre-padding/pre-truncation, no padding mask, standard dropout on embeddings.
* **Evaluation protocol:** MR and IMDb use a fixed stratified 80/10/10 split instead of 10-fold CV (course rule: tune on validation, open the test set once). SST-2 uses the official split.
* **New dataset (Yelp Polarity):** unescaping of literal `\n` and `\"`; epochs chosen from the validation curve and fixed before test evaluation.

## References
* Z. Hameed and B. Garcia-Zapirain, "Sentiment Classification Using a Single-Layered BiLSTM Model," *IEEE Access*, vol. 8, 2020.
* X. Zhang, J. Zhao, and Y. LeCun, "Character-level Convolutional Networks for Text Classification," NIPS 2015 (Yelp Polarity).
* J. Pennington, R. Socher, and C. Manning, "GloVe: Global Vectors for Word Representation," EMNLP 2014.