"""Ablation experiments on top of run_baseline.py. Validation only (test is never evaluated).

Example:  .venv\\Scripts\\python.exe notebooks\\jehad\\run_experiments.py --exp keep_stop --dataset sst2
Experiments: keep_stop (no stopword removal), no_emb_drop, masked_pool. Several can be combined.
"""
import argparse
import sys

import torch

import run_baseline as base
import src.data_preprocessing as dp

NAMES = ["keep_stop", "no_emb_drop", "masked_pool"]


def masked_forward(model):
    """Same paper model, but max/average pooling ignore <PAD> positions."""
    def forward(x, mask):
        out = model.lstm(model.emb_drop(model.embedding(x)))        # (B, L, 32)
        m = mask.unsqueeze(-1)                                      # (B, L, 1)
        avg = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        mx = out.masked_fill(m == 0, float("-inf")).max(dim=1).values
        return model.fc(torch.cat([mx, avg], dim=-1)).squeeze(-1)
    return forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True, choices=NAMES)
    ap.add_argument("--dataset", required=True, choices=list(base.SETTINGS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    exps = sorted(set(args.exp))

    if "keep_stop" in exps:
        dp.STOPWORDS = set()            # lowercase + punctuation removal still applied

    original_cfg, original_build = base.make_cfg, base.build_model

    def make_cfg(dataset):
        cfg = original_cfg(dataset)
        if "no_emb_drop" in exps:
            cfg["model"]["emb_dropout"] = 0.0
        return cfg

    def build_model(cfg, emb):
        model = original_build(cfg, emb)
        if "masked_pool" in exps:
            model.forward = masked_forward(model)
        return model

    base.make_cfg, base.build_model = make_cfg, build_model
    base.MODEL_NAME = "exp_" + "+".join(exps)      # separate checkpoints and results

    argv = ["run_baseline.py", "--dataset", args.dataset, "--seed", str(args.seed)]
    if args.epochs:
        argv += ["--epochs", str(args.epochs)]
    sys.argv = argv
    print("experiment:", exps)
    base.main()

    history = base.pd.read_csv(base.OUT / f"{base.MODEL_NAME}_{args.dataset}_seed{args.seed}_history.csv")
    best = history.loc[history.val_acc.idxmax()]
    print(f"final val_acc {100 * history.val_acc.iloc[-1]:.2f} | "
          f"best val_acc {100 * best.val_acc:.2f} at epoch {int(best.epoch)}")


if __name__ == "__main__":
    main()