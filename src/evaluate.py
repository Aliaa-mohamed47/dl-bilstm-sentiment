"""
Evaluation utilities, following Section V of the paper (Hameed & Garcia-Zapirain, 2020).

The paper evaluates with a confusion matrix and four metrics, computed PER CLASS
(for a class c, the "opposite" class is c-bar) and then averaged:

    Precision = TP / (TP + FP)                       (eq. 8)
    Recall    = TP / (TP + FN)                       (eq. 9)
    Accuracy  = (TP + TN) / (TP + TN + FP + FN)      (eq. 10)
    F1        = 2 * P * R / (P + R)                  (eq. 11)

Table 3 of the paper reports the row-normalised confusion matrix, per-class
precision / recall / F1, and the average accuracy and F1 (e.g. MR: the average F1
of 80.495 is (80.67 + 80.32) / 2, i.e. a macro average).

Input files (INTERFACE.md section 6), written by train.py / baseline_model.py:
    results/metrics/{model}_{dataset}_seed{seed}.npz   -> y_true, y_prob
    results/metrics/{model}_{dataset}_seed{seed}_history.csv
        -> epoch, train_loss, train_acc, val_loss, val_acc

Outputs:
    results/metrics/summary_results.csv   (Mean ± Std over seeds, in %)
    results/figures/*.png                 (confusion matrices, training curves)

Usage:
    python -m src.evaluate --models baseline bilstm improved --dataset yelp
"""

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # no display needed (Colab / servers)
import matplotlib.pyplot as plt

SEEDS = [42, 123, 2024]
THRESHOLD = 0.5
CLASS_NAMES = ["Negative", "Positive"]  # label 0 / label 1
METRICS_DIR = "results/metrics"
FIGURES_DIR = "results/figures"


# --------------------------------------------------------------------------- #
# Loading and thresholding
# --------------------------------------------------------------------------- #
def load_predictions(path: str):
    """Load ``y_true`` and ``y_prob`` from a .npz prediction file with range checks."""
    data = np.load(path)
    y_true = data["y_true"].astype(int)
    y_prob = data["y_prob"].astype(float)
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch in {path}: y_true {y_true.shape} vs y_prob {y_prob.shape}")
    if np.any(y_prob < 0.0) or np.any(y_prob > 1.0):
        raise ValueError(
            f"y_prob in {path} contains values outside [0, 1] "
            f"(min={y_prob.min():.4f}, max={y_prob.max():.4f}). Apply sigmoid before saving!"
        )
    return y_true, y_prob


def probs_to_labels(y_prob, threshold: float = THRESHOLD) -> np.ndarray:
    """Probability of the positive class -> hard label (1 if p >= threshold)."""
    return (np.asarray(y_prob) >= threshold).astype(int)


# --------------------------------------------------------------------------- #
# Confusion matrix
# --------------------------------------------------------------------------- #
def confusion_matrix_counts(y_true, y_pred) -> np.ndarray:
    """2x2 count matrix. Rows = actual class, columns = predicted class.

        [[TN, FP],
         [FN, TP]]     (class 1 = positive)
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def normalize_confusion_matrix(cm) -> np.ndarray:
    """Row-normalise (each row sums to 1), as in the paper's Table 3."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0  # avoid division by zero
    return cm / row_sums


# --------------------------------------------------------------------------- #
# Metrics (paper equations 8-11)
# --------------------------------------------------------------------------- #
def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0


def per_class_metrics(cm, cls: int) -> dict:
    """Precision, recall, F1 for class ``cls`` using the paper's TP/FP/TN/FN definitions.

    TP: reviews of class c classified as c
    FP: reviews of c-bar classified as c
    TN: reviews of c-bar classified as c-bar
    FN: reviews of c classified as c-bar
    """
    cm = np.asarray(cm)
    other = 1 - cls
    tp = cm[cls, cls]
    fp = cm[other, cls]
    fn = cm[cls, other]
    precision = _safe_div(tp, tp + fp)   # eq. 8
    recall = _safe_div(tp, tp + fn)      # eq. 9
    f1 = _safe_div(2 * precision * recall, precision + recall)  # eq. 11
    return {"precision": precision, "recall": recall, "f1": f1}


def compute_metrics(y_true, y_pred) -> dict:
    """All metrics for one run, as fractions in [0, 1].

    Returns accuracy, macro precision/recall/F1 (average of the two per-class
    values, as in the paper) and per-class values prefixed with ``neg_`` / ``pos_``.
    """
    cm = confusion_matrix_counts(y_true, y_pred)
    total = cm.sum()
    accuracy = _safe_div(cm[0, 0] + cm[1, 1], total)  # eq. 10

    neg = per_class_metrics(cm, 0)
    pos = per_class_metrics(cm, 1)

    out = {"accuracy": accuracy}
    for key in ("precision", "recall", "f1"):
        out[f"macro_{key}"] = (neg[key] + pos[key]) / 2.0
    for key, value in neg.items():
        out[f"neg_{key}"] = value
    for key, value in pos.items():
        out[f"pos_{key}"] = value
    return out


def evaluate_predictions(y_true, y_prob, threshold: float = THRESHOLD) -> dict:
    """Threshold the probabilities and return metrics + confusion matrices."""
    y_pred = probs_to_labels(y_prob, threshold)
    cm = confusion_matrix_counts(y_true, y_pred)
    return {
        "metrics": compute_metrics(y_true, y_pred),
        "cm": cm,
        "cm_norm": normalize_confusion_matrix(cm),
    }


def evaluate_file(path: str, threshold: float = THRESHOLD) -> dict:
    """Convenience wrapper: evaluate one saved .npz prediction file."""
    y_true, y_prob = load_predictions(path)
    return evaluate_predictions(y_true, y_prob, threshold)


# --------------------------------------------------------------------------- #
# Aggregation across seeds
# --------------------------------------------------------------------------- #
def prediction_path(model: str, dataset: str, seed: int, metrics_dir: str = METRICS_DIR) -> str:
    return os.path.join(metrics_dir, f"{model}_{dataset}_seed{seed}.npz")


def history_path(model: str, dataset: str, seed: int, metrics_dir: str = METRICS_DIR) -> str:
    return os.path.join(metrics_dir, f"{model}_{dataset}_seed{seed}_history.csv")


def evaluate_seeds(model: str, dataset: str, seeds=SEEDS, metrics_dir: str = METRICS_DIR,
                   threshold: float = THRESHOLD):
    """Evaluate every available seed. Returns (list_of_metric_dicts, mean_normalised_cm).

    Missing seed files are skipped with a warning.
    """
    all_metrics, cms = [], []
    for seed in seeds:
        path = prediction_path(model, dataset, seed, metrics_dir)
        if not os.path.exists(path):
            print(f"[warn] missing file, skipped: {path}")
            continue
        res = evaluate_file(path, threshold)
        all_metrics.append(res["metrics"])
        cms.append(res["cm_norm"])
    if not all_metrics:
        raise FileNotFoundError(f"No prediction files found for {model}/{dataset} in {metrics_dir}")
    return all_metrics, np.mean(cms, axis=0)


def mean_std(values) -> tuple:
    """Mean and sample standard deviation (ddof=1). Std is 0 for a single value."""
    values = np.asarray(values, dtype=float)
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return float(values.mean()), std


def format_mean_std(values, decimals: int = 2) -> str:
    """'Mean ± Std' in percent."""
    m, s = mean_std(values)
    return f"{m * 100:.{decimals}f} ± {s * 100:.{decimals}f}"


# Column order in the summary table: (column title, key in compute_metrics output)
SUMMARY_COLUMNS = [
    ("Accuracy", "accuracy"),
    ("Precision", "macro_precision"),
    ("Recall", "macro_recall"),
    ("F1", "macro_f1"),
    ("Precision (Neg)", "neg_precision"),
    ("Recall (Neg)", "neg_recall"),
    ("F1 (Neg)", "neg_f1"),
    ("Precision (Pos)", "pos_precision"),
    ("Recall (Pos)", "pos_recall"),
    ("F1 (Pos)", "pos_f1"),
]


def build_summary(models, dataset: str, seeds=SEEDS, metrics_dir: str = METRICS_DIR,
                  save_path: str = None) -> pd.DataFrame:
    """Merge/update one row per (Model, Dataset), 'Mean ± Std' (in %) over seeds."""
    rows = []
    for model in models:
        try:
            all_metrics, _ = evaluate_seeds(model, dataset, seeds, metrics_dir)
        except FileNotFoundError as e:
            print(f"[warn] {e}")
            continue
        row = {"Model": model, "Dataset": dataset, "Seeds": len(all_metrics)}
        for title, key in SUMMARY_COLUMNS:
            row[title] = format_mean_std([m[key] for m in all_metrics])
        rows.append(row)

    new_df = pd.DataFrame(rows)
    save_path = save_path or os.path.join(metrics_dir, "summary_results.csv")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
        old_df = pd.read_csv(save_path)
        if not new_df.empty and not old_df.empty:
            keys = set(zip(new_df["Model"], new_df["Dataset"]))
            keep = ~old_df.apply(lambda r: (r["Model"], r["Dataset"]) in keys, axis=1)
            summary = pd.concat([old_df[keep], new_df], ignore_index=True)
        else:
            summary = old_df if new_df.empty else new_df
    else:
        summary = new_df

    summary.to_csv(save_path, index=False)
    print(f"[saved] {save_path}")
    return summary


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm_norm, title: str, save_path: str = None, cmap: str = "Blues"):
    """Row-normalised confusion matrix heatmap (same view as the paper's Table 3)."""
    cm_norm = np.asarray(cm_norm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm_norm, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm_norm[i, j]:.4f}", ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"[saved] {save_path}")
    plt.close(fig)


def plot_history(history_csv: str, title: str, save_path: str = None):
    """Training vs validation loss and accuracy per epoch (like the paper's Fig. 4)."""
    h = pd.read_csv(history_csv)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(h["epoch"], h["train_loss"], label="Train")
    ax1.plot(h["epoch"], h["val_loss"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(h["epoch"], h["train_acc"], label="Train")
    ax2.plot(h["epoch"], h["val_acc"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"[saved] {save_path}")
    plt.close(fig)


def plot_all(models, dataset: str, seeds=SEEDS, metrics_dir: str = METRICS_DIR,
             figures_dir: str = FIGURES_DIR):
    """Confusion matrix (mean over seeds) per model + training curves for first available seed."""
    for model in models:
        try:
            _, cm_mean = evaluate_seeds(model, dataset, seeds, metrics_dir)
        except FileNotFoundError:
            continue
        plot_confusion_matrix(
            cm_mean,
            title=f"{model} - {dataset} (mean of seeds)",
            save_path=os.path.join(figures_dir, f"cm_{model}_{dataset}.png"),
        )
        # training curves: first available seed (baseline has no history -> skipped)
        for seed in seeds:
            hp = history_path(model, dataset, seed, metrics_dir)
            if os.path.exists(hp):
                plot_history(
                    hp,
                    title=f"{model} - {dataset} (seed {seed})",
                    save_path=os.path.join(figures_dir, f"curves_{model}_{dataset}_seed{seed}.png"),
                )
                break


def print_paper_style_table(model: str, dataset: str, seed: int = SEEDS[0],
                            metrics_dir: str = METRICS_DIR):
    """Print one run in the layout of the paper's Table 3 (handy for the report)."""
    res = evaluate_file(prediction_path(model, dataset, seed, metrics_dir))
    m, cmn = res["metrics"], res["cm_norm"]
    print(f"\n{model} / {dataset} / seed {seed}")
    print("Normalized confusion matrix (rows = actual, cols = predicted)")
    print(f"  0: {cmn[0, 0]:.4f}  {cmn[0, 1]:.4f}")
    print(f"  1: {cmn[1, 0]:.4f}  {cmn[1, 1]:.4f}")
    print("Class  Precision  Recall   F1")
    print(f"  0    {m['neg_precision']*100:7.2f}  {m['neg_recall']*100:7.2f}  {m['neg_f1']*100:7.2f}")
    print(f"  1    {m['pos_precision']*100:7.2f}  {m['pos_recall']*100:7.2f}  {m['pos_f1']*100:7.2f}")
    print(f"Average accuracy: {m['accuracy']*100:.3f}   Average F1: {m['macro_f1']*100:.3f}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Evaluate saved predictions.")
    parser.add_argument("--models", nargs="+", default=["baseline", "bilstm", "improved"])
    parser.add_argument("--dataset", default="yelp")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--metrics_dir", default=METRICS_DIR)
    parser.add_argument("--figures_dir", default=FIGURES_DIR)
    args = parser.parse_args()

    summary = build_summary(args.models, args.dataset, args.seeds, args.metrics_dir)
    if not summary.empty:
        print(summary.to_string(index=False))
    plot_all(args.models, args.dataset, args.seeds, args.metrics_dir, args.figures_dir)


if __name__ == "__main__":
    main()