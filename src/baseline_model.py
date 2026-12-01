"""
Baseline model: TF-IDF + Logistic Regression.

Trained on exactly the same data and with exactly the same text cleaning as the
paper's BiLSTM (``clean_text_paper``), so the comparison with the BiLSTM is fair.

Protocol (INTERFACE.md, sections 4, 6, 7):
  * the TF-IDF vocabulary is fitted on ``train`` only (no leakage from val/test);
  * hyperparameters are chosen on ``val`` only;
  * the ``test`` set is opened ONCE, after the best configuration is fixed;
  * predictions are saved as probabilities (not labels) to
    ``results/metrics/{model_name}_{dataset}_seed{seed}.npz`` with keys
    ``y_true`` and ``y_prob``; ``evaluate.py`` applies the 0.5 threshold.

Run from the project root:
    python -m src.baseline_model
"""

import itertools
import os
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_preprocessing import clean_text_paper

MODEL_NAME = "baseline"
DATASET_NAME = "yelp"
SEEDS = [42, 123, 2024]

# Search grid (tuned on the validation set only).
# ngram_range (1, 2) follows the n-gram approach discussed in the paper's
# related work (Section II-A); C is the inverse L2 regularisation strength.
DEFAULT_GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "C": [0.1, 1.0, 10.0],
    "max_features": [None],
}

DEFAULT_PATHS = {
    "train_path": "data/processed/train.csv",
    "val_path": "data/processed/val.csv",
    "test_path": "data/processed/test.csv",
}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(path: str, clean: bool = True):
    """Read a split CSV (columns: text, label) and return (texts, labels).

    If ``clean`` is True the paper preprocessing (``clean_text_paper``) is applied.
    """
    df = pd.read_csv(path)
    texts = df["text"].astype(str)
    if clean:
        texts = texts.apply(clean_text_paper)
    return texts.tolist(), df["label"].to_numpy(dtype=int)


def load_all_splits(paths: dict = None):
    """Load and clean train / val / test once. Returns a dict of (X_text, y)."""
    paths = paths or DEFAULT_PATHS
    return {
        "train": load_split(paths["train_path"]),
        "val": load_split(paths["val_path"]),
        "test": load_split(paths["test_path"]),
    }


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def build_pipeline(ngram_range=(1, 1), C=1.0, max_features=None, seed=42) -> Pipeline:
    """TF-IDF -> Logistic Regression (L2 penalty).

    The text is already cleaned by ``clean_text_paper`` (lowercase, no punctuation,
    no stopwords), so the vectorizer does no extra preprocessing.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            lowercase=False,       # already lowercased by clean_text_paper
            sublinear_tf=True,
            min_df=1,              # paper keeps every unique word (min_freq = 1)
        )),
        ("clf", LogisticRegression(
            C=C,
            solver="liblinear",    # L2 penalty is the default
            max_iter=1000,
            random_state=seed,
        )),
    ])


def build_model(cfg=None, emb_matrix=None) -> Pipeline:
    """Interface-compatible entry point (INTERFACE.md section 5).

    NOTE: unlike the BiLSTM models this returns a scikit-learn Pipeline, not a
    torch.nn.Module, and it does not use ``emb_matrix`` (TF-IDF has no embeddings).
    """
    params = cfg.get("baseline", {}) if isinstance(cfg, dict) else {}
    return build_pipeline(
        ngram_range=tuple(params.get("ngram_range", (1, 1))),
        C=params.get("C", 1.0),
        max_features=params.get("max_features", None),
    )


def predict_proba(model: Pipeline, texts) -> np.ndarray:
    """Probability of the positive class (label 1), shape (N,)."""
    return model.predict_proba(texts)[:, 1]


# --------------------------------------------------------------------------- #
# Hyperparameter search on VALIDATION only
# --------------------------------------------------------------------------- #
def tune_on_validation(X_train, y_train, X_val, y_val, grid: dict = None, seed: int = 42):
    """Grid search on the validation set. The test set is never touched here.

    Returns (best_params, results_dataframe).
    """
    grid = grid or DEFAULT_GRID
    keys = list(grid.keys())
    rows = []
    for values in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, values))
        t0 = time.time()
        model = build_pipeline(seed=seed, **params).fit(X_train, y_train)
        val_acc = float((model.predict(X_val) == y_val).mean())
        rows.append({"params": params, "val_acc": val_acc,
                     "fit_seconds": round(time.time() - t0, 1)})
        print(f"[tune] {params} -> val_acc = {val_acc:.4f}")

    best_row = max(rows, key=lambda r: r["val_acc"])
    best_params = dict(best_row["params"])

    # flat table for saving (ngram_range as text so it fits in a CSV cell)
    table = pd.DataFrame([
        {**{k: str(v) for k, v in r["params"].items()},
         "val_acc": r["val_acc"], "fit_seconds": r["fit_seconds"]}
        for r in rows
    ]).sort_values("val_acc", ascending=False).reset_index(drop=True)
    return best_params, table


# --------------------------------------------------------------------------- #
# Full run
# --------------------------------------------------------------------------- #
def save_predictions(y_true, y_prob, seed, out_dir="results/metrics",
                     model_name=MODEL_NAME, dataset=DATASET_NAME) -> str:
    """Save in the format required by INTERFACE.md section 6."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}_{dataset}_seed{seed}.npz")
    np.savez(path, y_true=np.asarray(y_true), y_prob=np.asarray(y_prob))
    return path


def run_baseline(paths: dict = None, grid: dict = None, seeds=SEEDS,
                 out_dir="results/metrics", dataset=DATASET_NAME, verbose=True):
    """Tune on val, refit with the best params, evaluate on test ONCE per seed.

    Returns a dict with the best params, the tuning table and the saved file paths.
    """
    splits = load_all_splits(paths)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    # 1) choose hyperparameters on validation only
    best_params, tuning = tune_on_validation(X_train, y_train, X_val, y_val, grid, seed=seeds[0])
    if verbose:
        print(f"\n[best] {best_params}")

    os.makedirs(out_dir, exist_ok=True)
    tuning.to_csv(os.path.join(out_dir, f"{MODEL_NAME}_{dataset}_tuning.csv"), index=False)

    # 2) best configuration is now fixed -> open the test set
    saved = []
    for seed in seeds:
        model = build_pipeline(seed=seed, **best_params).fit(X_train, y_train)
        y_prob = predict_proba(model, X_test)
        path = save_predictions(y_test, y_prob, seed, out_dir=out_dir, dataset=dataset)
        saved.append(path)
        if verbose:
            acc = float(((y_prob >= 0.5).astype(int) == y_test).mean())
            print(f"[test] seed {seed}: accuracy = {acc:.4f} -> {path}")

    return {"best_params": best_params, "tuning": tuning, "saved": saved}


if __name__ == "__main__":
    run_baseline()
