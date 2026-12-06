import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path.cwd()))          # run from the repo root
from src.data_preprocessing import preprocess_text

SRC = Path("notebooks/jehad/data")
OUT = SRC / "clean"

for name in ["sst2", "mr", "imdb"]:
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        df = pd.read_csv(SRC / name / f"{split}.csv")
        df["text"] = df["text"].apply(lambda t: preprocess_text(t, mode="paper"))
        df.to_csv(OUT / name / f"{split}.csv", index=False)
        lens = df["text"].str.split().str.len()
        print(f"{name:5} {split:5} rows {len(df):6}  empty {(lens == 0).sum():3}  "
              f"mean len {lens.mean():6.1f}  max {lens.max()}")
    print("example:", pd.read_csv(OUT / name / "train.csv")["text"].iloc[0][:150])