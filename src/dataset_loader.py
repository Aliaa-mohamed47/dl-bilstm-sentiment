import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.data_preprocessing import preprocess_text
except ImportError:  # running from inside src/
    from data_preprocessing import preprocess_text

PAD, UNK = "<PAD>", "<UNK>"
PAD_IDX, UNK_IDX = 0, 1

CACHE_DIR = os.path.join("models", "cache")

# The cache files are shared across seeds, so OOV rows must not depend on the run seed.
OOV_SEED = 42
OOV_STD = 0.1


# --------------------------------------------------------------------------- #
# Text -> tokens
# --------------------------------------------------------------------------- #
def _read_split(path, mode="paper"):
    """Read one CSV and return (list of token lists, labels as np.float32).

    Cleaning is done by preprocess_text (src/data_preprocessing.py); this file
    only splits the cleaned string on whitespace.
    """
    df = pd.read_csv(path)
    texts = df["text"].fillna("").astype(str).tolist()
    labels = df["label"].to_numpy(dtype=np.float32)
    tokens = [preprocess_text(t, mode=mode).split() for t in texts]
    return tokens, labels


# --------------------------------------------------------------------------- #
# Vocabulary (train only)
# --------------------------------------------------------------------------- #
def build_vocab(train_tokens, min_freq=1):
    """word -> index. <PAD>=0, <UNK>=1, then words by frequency (ties: alphabetical)."""
    counts = Counter(tok for toks in train_tokens for tok in toks)
    words = [w for w, c in counts.items() if c >= min_freq]
    words.sort(key=lambda w: (-counts[w], w))
    vocab = {PAD: PAD_IDX, UNK: UNK_IDX}
    for w in words:
        vocab[w] = len(vocab)
    return vocab


# --------------------------------------------------------------------------- #
# Tokens -> padded index matrix
# --------------------------------------------------------------------------- #
def encode(token_lists, vocab, max_len, padding="pre", truncating="pre"):
    """Return an int64 array (N, max_len). Unknown words map to <UNK>."""
    out = np.full((len(token_lists), max_len), PAD_IDX, dtype=np.int64)
    for i, toks in enumerate(token_lists):
        ids = [vocab.get(t, UNK_IDX) for t in toks]
        if not ids:                 # INTERFACE.md sec. 3: empty text -> <UNK>
            ids = [UNK_IDX]
        if len(ids) > max_len:
            ids = ids[-max_len:] if truncating == "pre" else ids[:max_len]
        if padding == "pre":
            out[i, max_len - len(ids):] = ids
        else:
            out[i, :len(ids)] = ids
    return out


# --------------------------------------------------------------------------- #
# GloVe matrix
# --------------------------------------------------------------------------- #
def build_emb_matrix(vocab, glove_path, dim=300):
    """(V, dim) matrix: GloVe vectors, random normal for OOV, zeros for <PAD>."""
    rng = np.random.RandomState(OOV_SEED)
    emb = rng.normal(0.0, OOV_STD, size=(len(vocab), dim)).astype(np.float32)
    emb[PAD_IDX] = 0.0

    found = 0
    with open(glove_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # Some words in glove.840B contain spaces, so split from the right.
            parts = line.rstrip().rsplit(" ", dim)
            if len(parts) != dim + 1:
                continue
            idx = vocab.get(parts[0])
            if idx is None or idx == PAD_IDX or idx == UNK_IDX:
                continue
            emb[idx] = np.asarray(parts[1:], dtype=np.float32)
            found += 1
    print(f"[dataset_loader] GloVe coverage: {found}/{len(vocab) - 2} "
          f"({100.0 * found / max(len(vocab) - 2, 1):.1f}%)")
    return emb


def _load_or_build_emb(vocab, glove_path, dim, cache_subdir=CACHE_DIR):
    """Reuse the cache only if it belongs to this (dataset, mode) and vocabulary."""
    vocab_cache = os.path.join(cache_subdir, "vocab.json")
    emb_cache = os.path.join(cache_subdir, "emb_matrix.npy")

    if os.path.exists(vocab_cache) and os.path.exists(emb_cache):
        with open(vocab_cache, "r", encoding="utf-8") as f:
            cached_vocab = json.load(f)
        emb = np.load(emb_cache)
        if cached_vocab == vocab and emb.shape == (len(vocab), dim):
            return emb
    emb = build_emb_matrix(vocab, glove_path, dim)
    os.makedirs(cache_subdir, exist_ok=True)
    with open(vocab_cache, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    np.save(emb_cache, emb)
    return emb


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def _make_loader(x, y, batch_size, shuffle, generator=None):
    x = torch.from_numpy(x).long()               # LongTensor (N, L)
    mask = (x != PAD_IDX).float()                # FloatTensor (N, L)
    y = torch.from_numpy(y).float()              # FloatTensor (N,)
    return DataLoader(
        TensorDataset(x, mask, y),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )


def get_dataloaders(cfg, seed):
    data_cfg = cfg["data"]
    dataset_name = cfg.get("dataset", "yelp")
    mode = cfg.get("preprocessing", {}).get("mode", "paper")   # "paper" | "improved"
    emb_cfg = cfg["embedding"]
    batch_size = cfg["training"].get("batch_size", 64)
    max_len = data_cfg["max_len"]
    dim = emb_cfg.get("embedding_dim", 300)
    glove_path = (
        emb_cfg.get("glove_path")
        or emb_cfg.get("path")
        or os.path.join("data", "embeddings", emb_cfg["variant"] + ".txt")
    )

    base_cache = cfg.get("paths", {}).get("cache_dir", CACHE_DIR)
    cache_subdir = os.path.join(base_cache, f"{dataset_name}_{mode}")

    train_tok, y_train = _read_split(data_cfg["train_path"], mode)
    val_tok, y_val = _read_split(data_cfg["val_path"], mode)
    test_tok, y_test = _read_split(data_cfg["test_path"], mode)

    vocab = build_vocab(train_tok, emb_cfg.get("min_freq", 1))   # train only
    emb_matrix = _load_or_build_emb(vocab, glove_path, dim, cache_subdir)

    pad = data_cfg.get("padding", "pre")
    trunc = data_cfg.get("truncating", "pre")
    x_train = encode(train_tok, vocab, max_len, pad, trunc)
    x_val = encode(val_tok, vocab, max_len, pad, trunc)
    x_test = encode(test_tok, vocab, max_len, pad, trunc)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = _make_loader(x_train, y_train, batch_size, True, g)
    val_loader = _make_loader(x_val, y_val, batch_size, False)
    test_loader = _make_loader(x_test, y_test, batch_size, False)

    return train_loader, val_loader, test_loader, emb_matrix, vocab