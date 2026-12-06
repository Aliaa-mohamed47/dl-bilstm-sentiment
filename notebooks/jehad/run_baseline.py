"""Paper baseline runner (uses the team's model, preprocessing and loader unchanged).

Smoke test:  .venv\\Scripts\\python.exe notebooks\\jehad\\run_baseline.py --dataset sst2 --seed 42 --epochs 2
Full run:    .venv\\Scripts\\python.exe notebooks\\jehad\\run_baseline.py --dataset sst2 --seed 42 --eval-test
Running the same command again resumes from the last saved epoch.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import src.dataset_loader as loader_module          # noqa: E402
from src.bilstm_model import build_model            # noqa: E402

MODEL_NAME = "paper_bilstm"
SETTINGS = {"mr": (40, 70), "imdb": (400, 45), "sst2": (45, 70)}   # max_len, epochs
GLOVE = "PAPER_DATA/glove.6B.300d.txt"
OUT = Path("notebooks/jehad/results")


def make_cfg(dataset):
    data = f"notebooks/jehad/data/{dataset}"
    return {
        "data": {"train_path": f"{data}/train.csv", "val_path": f"{data}/val.csv",
                 "test_path": f"{data}/test.csv", "max_len": SETTINGS[dataset][0],
                 "padding": "pre", "truncating": "pre"},
        "preprocessing": {"mode": "paper"},
        "embedding": {"variant": "glove.6B.300d", "path": GLOVE, "embedding_dim": 300,
                      "min_freq": 1, "freeze": False},
        "model": {"hidden_size": 16, "emb_dropout": 0.3, "dropout": 0.3,
                  "recurrent_dropout": 0.3},
        "training": {"batch_size": 64},
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def private_cache(dataset):
    """Own GloVe cache, rebuilt on every run so a stale matrix is never reused."""
    folder = OUT / "cache" / dataset
    loader_module.CACHE_DIR = str(folder)
    loader_module.VOCAB_CACHE = str(folder / "vocab.json")
    loader_module.EMB_CACHE = str(folder / "emb_matrix.npy")
    Path(loader_module.EMB_CACHE).unlink(missing_ok=True)


def make_optimizer(model):
    """RMSprop; L2 only on the embedding and the LSTM kernel/recurrent weights."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("embedding.", "lstm.")) and not name.endswith("bias"):
            decay.append(p)
        else:
            no_decay.append(p)
    return torch.optim.RMSprop(
        [{"params": decay, "weight_decay": 0.002}, {"params": no_decay, "weight_decay": 0.0}],
        lr=1e-4, alpha=0.9, eps=1e-7)


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    total, probs, labels = 0.0, [], []
    with torch.set_grad_enabled(training):
        for i, (x, mask, y) in enumerate(loader, 1):
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            logits = model(x, mask)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if i % 10 == 0 or i == len(loader):
                    print(f"\r  batch {i}/{len(loader)}", end="", flush=True)
            total += loss.item() * len(y)
            probs.append(torch.sigmoid(logits).detach().cpu())
            labels.append(y.cpu())
    if training:
        print("\r" + " " * 30 + "\r", end="")
    probs, labels = torch.cat(probs).numpy(), torch.cat(labels).numpy()
    acc = accuracy_score(labels, probs >= 0.5)
    return total / len(labels), acc, labels, probs


def report(split, labels, probs):
    pred = probs >= 0.5
    p, r, f, _ = precision_recall_fscore_support(labels, pred, average="macro", zero_division=0)
    print(f"{split}: accuracy {100 * accuracy_score(labels, pred):.3f}  precision {100 * p:.3f}  "
          f"recall {100 * r:.3f}  F1 {100 * f:.3f}  (macro, %)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(SETTINGS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, help="override, e.g. 2 for a smoke test")
    ap.add_argument("--eval-test", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)

    epochs = args.epochs or SETTINGS[args.dataset][1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | dataset: {args.dataset} | seed: {args.seed} | epochs: {epochs}")

    set_seed(args.seed)
    cfg = make_cfg(args.dataset)
    private_cache(args.dataset)
    print("loading data and GloVe (takes a few minutes)...")
    train_dl, val_dl, test_dl, emb, vocab = loader_module.get_dataloaders(cfg, args.seed)
    print(f"sizes: train {len(train_dl.dataset)}  val {len(val_dl.dataset)}  "
          f"test {len(test_dl.dataset)}  vocab {len(vocab)}")

    model = build_model(cfg, emb).to(device)
    optimizer = make_optimizer(model)

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{MODEL_NAME}_{args.dataset}_seed{args.seed}"
    ckpt_path = OUT / f"{tag}.pt"
    history, start = [], 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, start = ck["history"], ck["epoch"]
        torch.set_rng_state(ck["rng"])
        train_dl.generator.set_state(ck["loader_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        print(f"resumed from epoch {start}")
        if start > epochs:
            sys.exit(f"checkpoint already has {start} epochs, more than --epochs {epochs}")

    for epoch in range(start + 1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc, _, _ = run_epoch(model, train_dl, device, optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_dl, device)
        secs = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        tmp = ckpt_path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "history": history, "rng": torch.get_rng_state(),
                    "loader_rng": train_dl.generator.get_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None},
                   tmp)
        os.replace(tmp, ckpt_path)
        pd.DataFrame(history).to_csv(OUT / f"{tag}_history.csv", index=False)
        print(f"epoch {epoch}/{epochs}  train_loss {train_loss:.4f}  train_acc {train_acc:.4f}  "
              f"val_loss {val_loss:.4f}  val_acc {val_acc:.4f}  time {secs:.0f}s "
              f"(remaining ~{secs * (epochs - epoch) / 60:.0f} min)", flush=True)

    _, _, y, prob = run_epoch(model, val_dl, device)
    report("VAL ", y, prob)
    np.savez(OUT / f"{tag}_val.npz", y_true=y, y_prob=prob)
    if args.eval_test:
        _, _, y, prob = run_epoch(model, test_dl, device)
        report("TEST", y, prob)
        np.savez(OUT / f"{tag}.npz", y_true=y, y_prob=prob)
    else:
        print("test not evaluated (add --eval-test after the full run)")


if __name__ == "__main__":
    main()