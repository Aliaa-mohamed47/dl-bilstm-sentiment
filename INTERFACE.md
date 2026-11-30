# Project Interface Contract (`dl-bilstm-sentiment`)

All team members MUST adhere strictly to the shapes, names, and file paths defined in this contract. Any change requires updating this file first and notifying the team.

---

## 1. Team Ownership
* **Aliaa:** `src/data_preprocessing.py`, `data/`, `configs/`, `INTERFACE.md`, `app/app.py`, `.gitignore`
* **Waad:** `src/dataset_loader.py` (vocabulary, GloVe matrix, DataLoaders, cache generation)
* **Alaa:** `src/bilstm_model.py` (paper model, including the custom LSTM cell if needed), `report/figures/` (architecture block diagram)
* **Sama:** `src/baseline_model.py`, `src/evaluate.py`, `results/figures/`
* **Jehad:** `src/improved_model.py` (enhancement + bonus experiments on MR, SST-2, IMDb)
* **Amr:** `src/train.py`, `src/utils.py`, `README.md`, `requirements.txt`, final report compilation
* **Notebooks in `experiments/`:** `run_main.ipynb` (Amr), `run_baselines.ipynb` (Sama), `run_seeds_bonus.ipynb` (Jehad)

---

## 2. Dataset Format (`data/processed/`, `data/sample/`, `data/paper/`)
* **Yelp Polarity subset:** `train.csv` (48,000 rows), `val.csv` (6,000), `test.csv` (6,000), and `data/sample/sample.csv` (200 rows).
* **Columns:** `text` (RAW string, no cleaning applied), `label` (`0` = Negative, `1` = Positive).
* **Split:** stratified 80/10/10, seed `42`, balanced 30k per class.
* **Paper datasets (bonus only):** `data/paper/{mr,imdb,sst2}/{train,val,test}.csv`, same columns.
  * SST-2: official split (6920 / 872 / 1821).
  * MR and IMDb: stratified 80/10/10, seed `42`.

---

## 3. Preprocessing (`src/data_preprocessing.py`)
* **Required Functions:**
  * `clean_text_paper(text: str) -> str` (Exact paper pipeline: unescape `\n`/`\"`, lowercase, remove punctuation, remove all NLTK stopwords, no lemmatization).
  * `clean_text_improved(text: str) -> str` (Bonus pipeline: unescape HTML/literals, expand negation contractions, normalize 3+ repeated chars, remove punctuation/digits, preserve negation words).
  * `preprocess_text(text: str, mode: str = "paper") -> str` (Unified wrapper used by `dataset_loader.py` and `app.py`).
* **Empty String Safety:** Verified `0` empty rows on Train (48k); if `preprocess_text` ever returns `""` on custom input, `dataset_loader.py` maps it to `<UNK>` (`index = 1`).


---

## 4. Vocabulary & DataLoader (`src/dataset_loader.py`)
* **Vocabulary:** built strictly on `train` only (no leakage from `val`/`test`), `min_freq = 1`.
* **Special tokens:** `<PAD>` = `0`, `<UNK>` = `1`.
* **Padding:** **pre-padding / pre-truncation** to `max_len` (Keras default; the paper does not specify). `max_len`: `250` for Yelp (provisional, finalized from a validation sweep); `40 / 400 / 45` for MR / IMDb / SST-2.
* **GloVe matrix:** `(V, 300)`; OOV words use random-normal init; row `0` (`<PAD>`) is zeros.
* **Function:** `get_dataloaders(cfg, seed) -> (train_loader, val_loader, test_loader, emb_matrix, vocab)`
* **Batch output:** each iteration returns `(x, mask, y)`:
  * `x`: `torch.LongTensor` `(B, L)`
  * `mask`: `torch.FloatTensor` `(B, L)` (`1.0` valid token, `0.0` for `<PAD>`)
  * `y`: `torch.FloatTensor` `(B,)`
* **Cache (generated, never committed):** `models/cache/vocab.json`, `models/cache/emb_matrix.npy`.

---

## 5. Model Contract (`src/bilstm_model.py`, `src/improved_model.py`, `src/baseline_model.py`)
* **Function:** `build_model(cfg, emb_matrix) -> torch.nn.Module`
* **Forward:** `forward(x, mask=None)` with `x` of shape `(B, L)`.
* **Required attributes:** `self.embedding` and `self.lstm`, so `train.py` can build L2 parameter groups.
* **Architecture flow (paper model):**
  * `Embedding(V, 300)` + `Dropout(0.3)` -> `(B, L, 300)`
  * `BiLSTM(input_size=300, hidden_size=16, bidirectional=True)` with input dropout 0.3 and recurrent dropout 0.3 -> `(B, L, 32)`
  * `GlobalMaxPooling` `(B, 32)` + `GlobalAvgPooling` `(B, 32)` -> `Concat` `(B, 64)`
  * `Linear(64, 1)` -> squeezed to `(B,)`
  * No Dense layers before the output. No padding mask is used (`use_mask: false`).
* **Output:** raw **logits** of shape `(B,)` (before Sigmoid). Loss: `nn.BCEWithLogitsLoss()`.

---

## 6. Training, Evaluation & Results Contract
* `train.py` runs the training and writes:
  * **Predictions:** `results/metrics/{model_name}_{dataset}_seed{seed}.npz` with `y_true` `(N,)` and `y_prob` `(N,)` (probabilities after Sigmoid).
  * **History:** `results/metrics/{model_name}_{dataset}_seed{seed}_history.csv` with columns `epoch, train_loss, train_acc, val_loss, val_acc`.
  * **Checkpoint:** `models/{model_name}_{dataset}_seed{seed}.pt` (last epoch).
* `evaluate.py` reads these files and produces:
  * `results/metrics/summary_results.csv` with `Accuracy`, `Precision`, `Recall`, `F1` (Macro, plus per-class) as `Mean ± Std` across seeds `[42, 123, 2024]`.
  * Confusion matrices and training/validation curves in `results/figures/`.
* **Seeds:** `42`, `123`, `2024`.
* **Prediction threshold:** `0.5`.

---

## 7. Training Rules
* L2 is applied by `train.py` via parameter groups on the embedding and the LSTM weights (kernel and recurrent) only, with `weight_decay = 0.002` (equivalent to Keras `l2(0.001)`). No decay on biases or the output Linear.
* RMSprop: `lr = 1e-4`, `alpha = 0.9`, `eps = 1e-7`. Batch size `64`.
* The **test set is opened once**, after every decision (max_len, epochs, enhancements) is fixed using the validation set.

---

## 8. Git Workflow Rules
1. Work strictly in your assigned files (and your own `notebooks/<name>/`).
2. Always run `git pull origin main` before pushing; commit small and often.
3. Never commit anything in `data/raw/`, `data/embeddings/`, `models/`.
4. Clear notebook outputs before committing.
5. Any change to this contract is edited here first, then announced to the team.
6. Course rule: no AI tool may write project code. Every member must be able to explain any line of their own code.