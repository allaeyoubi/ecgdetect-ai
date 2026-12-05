"""PTB-XL 1.0.3 loading and label building for ECGDetect-AI (ARC'26).

Usage:
    uv run python src/data.py            # extract (if needed), build cache, print label counts

What it produces (in data/processed/):
    X100.npy      float32 array, shape (21799, 1000, 12): 10 s x 100 Hz x 12 leads
    meta.csv      ecg_id, strat_fold, and the 10 label columns (0/1)

Track A labels (diagnostic superclasses): NORM, MI, STTC, CD, HYP
    A record gets a superclass if any of its SCP codes is a diagnostic statement
    of that class (same rule as PhysioNet's example_physionet.py).
Track B labels (rhythm): SR, AFIB, STACH, SBRAD, SARRH
    A record gets a rhythm label if that SCP code appears in its scp_codes.

The organizers say they will publish their own label-mapping script; if it differs,
change build_labels() only.

Rule reminder: fold 10 labels are never used for training or tuning.
"""

from __future__ import annotations

import ast
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ZIP_PATH = RAW / "ptbxl-1.0.3.zip"

TRACK_A = ["NORM", "MI", "STTC", "CD", "HYP"]
TRACK_B = ["SR", "AFIB", "STACH", "SBRAD", "SARRH"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

TRAIN_FOLDS = list(range(1, 9))  # folds 1-8
VAL_FOLD = 9
TEST_FOLD = 10


def find_dataset_dir() -> Path:
    """Return the folder that holds ptbxl_database.csv, extracting the ZIP if needed."""
    hits = list(RAW.glob("**/ptbxl_database.csv"))
    if hits:
        return hits[0].parent
    if not ZIP_PATH.exists():
        sys.exit(f"Missing {ZIP_PATH}. Download PTB-XL 1.0.3 first.")
    # The ZIP's top folder name is ~70 characters long; drop it and extract into
    # data/raw/ptbxl/ so paths stay under Windows' 260-character limit.
    out = RAW / "ptbxl"
    print("Extracting CSVs and the 100 Hz records from the ZIP (skipping 500 Hz)...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or not (name.endswith(".csv") or "/records100/" in name):
                continue
            rel = name.split("/", 1)[1] if "/" in name else name
            target = (out / rel).resolve()
            # Refuse paths that would escape the target folder.
            if not str(target).startswith(str(out.resolve())):
                raise ValueError(f"Unsafe path in ZIP: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                dst.write(src.read())
    return out


def load_metadata(ds: Path) -> pd.DataFrame:
    df = pd.read_csv(ds / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    return df


def build_labels(df: pd.DataFrame, ds: Path) -> pd.DataFrame:
    scp = pd.read_csv(ds / "scp_statements.csv", index_col=0)
    diag = scp[scp["diagnostic"] == 1]["diagnostic_class"]

    labels = pd.DataFrame(0, index=df.index, columns=TRACK_A + TRACK_B, dtype=np.int8)
    for ecg_id, codes in df["scp_codes"].items():
        for code in codes:
            if code in diag.index and diag[code] in TRACK_A:
                labels.at[ecg_id, diag[code]] = 1
            if code in TRACK_B:
                labels.at[ecg_id, code] = 1
    labels.insert(0, "strat_fold", df["strat_fold"])
    return labels


def load_signals(df: pd.DataFrame, ds: Path) -> np.ndarray:
    def read(fname: str) -> np.ndarray:
        signal, _ = wfdb.rdsamp(str(ds / fname))
        return signal.astype(np.float32)

    files = df["filename_lr"].tolist()
    with ThreadPoolExecutor(max_workers=8) as pool:
        signals = list(pool.map(read, files))
    return np.stack(signals)  # (N, 1000, 12)


def load_cached() -> tuple[np.ndarray, pd.DataFrame]:
    """Fast path for training scripts: returns X (N, 1000, 12) and meta."""
    X = np.load(PROCESSED / "X100.npy", mmap_mode="r")
    meta = pd.read_csv(PROCESSED / "meta.csv", index_col="ecg_id")
    return X, meta


def main() -> None:
    ds = find_dataset_dir()
    print(f"Dataset folder: {ds}")
    df = load_metadata(ds)
    meta = build_labels(df, ds)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    x_path = PROCESSED / "X100.npy"
    if not x_path.exists():
        print(f"Reading {len(df):,} records at 100 Hz (a few minutes)...")
        X = load_signals(df, ds)
        np.save(x_path, X)
    else:
        X = np.load(x_path, mmap_mode="r")
    meta.to_csv(PROCESSED / "meta.csv")

    print(f"\nSignals: {X.shape} ({X.dtype}), {X.nbytes / 1e9:.2f} GB")
    split = meta["strat_fold"].map(
        lambda f: "train (1-8)" if f in TRAIN_FOLDS else ("val (9)" if f == VAL_FOLD else "test (10)")
    )
    counts = meta[TRACK_A + TRACK_B].groupby(split).sum().T
    counts["total"] = counts.sum(axis=1)
    counts = counts[["train (1-8)", "val (9)", "test (10)", "total"]]
    print("\nPositive records per label and split:")
    print(counts.to_string())
    print("\nRecords per split:", split.value_counts().to_dict())
    no_a = (meta[TRACK_A].sum(axis=1) == 0).sum()
    no_b = (meta[TRACK_B].sum(axis=1) == 0).sum()
    print(f"Records with no Track A label: {no_a:,}; with no Track B label: {no_b:,}")


if __name__ == "__main__":
    main()
