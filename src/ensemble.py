"""B2: average the fold-9 probabilities of several trained CNNs (an ensemble) and score them.

Each run folder holds val_probs.npy (fold 9, 10 columns: Track A then Track B) from train_baseline.py.
The average is saved as <out>/val_probs.npy, so src/rr_model.py --cnn <out> can blend it with the RR model.

Usage: python src/ensemble.py --runs outputs/b2/w48_s0 outputs/b2/w48_s1 outputs/b2/w48_s2 --out outputs/b2/ensemble
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, TRACK_A, TRACK_B, VAL_FOLD, load_cached  # noqa: E402
from train_baseline import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/b2/ensemble")
    args = ap.parse_args()

    _, meta = load_cached()
    y = meta.loc[meta.strat_fold == VAL_FOLD, TRACK_A + TRACK_B].values.astype(np.float32)
    probs = [np.load(ROOT / r / "val_probs.npy") for r in args.runs]

    print(f"{'model':28s} {'A AUROC':>7s} {'B F1':>6s}  " + " ".join(f"{c:>6s}" for c in TRACK_A + TRACK_B))
    for name, p in [*zip(args.runs, probs), ("ENSEMBLE (average)", np.mean(probs, 0))]:
        r = evaluate(y, p)
        print(f"{name:28s} {r['trackA_macro_auroc']:7.3f} {r['trackB_macro_f1']:6.3f}  "
              + " ".join(f"{r['trackA_auroc'][c]:6.3f}" for c in TRACK_A) + " "
              + " ".join(f"{r['trackB_f1'][c]:6.3f}" for c in TRACK_B))

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_probs.npy", np.mean(probs, 0))
    json.dump({**r, "runs": args.runs}, open(out / "metrics.json", "w"), indent=2)
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
