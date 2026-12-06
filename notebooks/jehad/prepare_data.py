"""Convert PAPER_DATA into train/val/test CSVs (columns: text,label; 0=neg, 1=pos).
Run from the repo root:  .venv\\Scripts\\python.exe notebooks\\jehad\\prepare_data.py
MR and IMDb: merge all labeled data, stratified 80/10/10, seed 42. SST-2: official split."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

SRC = Path("PAPER_DATA")
OUT = Path("notebooks/jehad/data")


def save(name, split, df):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{split}.csv", index=False, encoding="utf-8")
    print(f"{name:5} {split:5} {len(df):6}  labels: {df.label.value_counts().sort_index().to_dict()}")


def split_80_10_10(name, df):
    train, rest = train_test_split(df, test_size=0.2, stratify=df.label, random_state=42)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=42)
    for split, part in (("train", train), ("val", val), ("test", test)):
        save(name, split, part)


def read_lines(path, encoding):
    # split on "\n" only: latin-1 files contain bytes that splitlines() treats as line breaks
    return [l.strip() for l in path.read_text(encoding=encoding).split("\n") if l.strip()]


# MR: merge pos + neg
rows = []
for fname, label in (("rt-polarity.pos", 1), ("rt-polarity.neg", 0)):
    rows += [(t, label) for t in read_lines(SRC / "rt-polaritydata" / fname, "latin-1")]
assert len(rows) == 10662, f"MR rows: {len(rows)}"
split_80_10_10("mr", pd.DataFrame(rows, columns=["text", "label"]))

# SST-2: official split, no merging
for split, fname, n in (("train", "train", 6920), ("val", "dev", 872), ("test", "test", 1821)):
    lines = read_lines(SRC / f"stsa.binary.{fname}", "utf-8")
    assert len(lines) == n, f"SST-2 {split} rows: {len(lines)}"
    save("sst2", split, pd.DataFrame([(l[2:], int(l[0])) for l in lines], columns=["text", "label"]))

# IMDb: merge original train + test (unsup is ignored)
rows = []
for part in ("train", "test"):
    for cls, label in (("pos", 1), ("neg", 0)):
        print(f"reading IMDb {part}/{cls} ...")
        for f in sorted((SRC / "aclImdb" / part / cls).glob("*.txt")):
            rows.append((f.read_text(encoding="utf-8"), label))
assert len(rows) == 50000, f"IMDb rows: {len(rows)}"
split_80_10_10("imdb", pd.DataFrame(rows, columns=["text", "label"]))

print("Done. Files are in", OUT)
