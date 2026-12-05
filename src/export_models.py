"""Package the final laptop models into one folder that src/predict.py loads (and that goes in a GitHub Release).

    models/
      config.json          which files, blend weights, Track B thresholds (all chosen on fold 9)
      cnn_s*.pt            CNN weights, stored as float16 to stay under the 10 MB limit
      norm.npz             per-lead mean / std from folds 1-8
      rr_<class>.joblib    beat-gap (RR) gradient-boosting models, one per rhythm

Usage:
    python src/export_models.py --cnn-runs outputs/b2/w48_s0 outputs/b2/w48_s1 outputs/b2/w48_s2 \
                                --rr outputs/final --out models
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, TRACK_A, TRACK_B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn-runs", nargs="+", required=True)
    ap.add_argument("--rr", default="outputs/final", help="folder from rr_model.py --save")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cnns, norm = [], None
    for i, run in enumerate(args.cnn_runs):
        run = ROOT / run
        m = json.load(open(run / "metrics.json"))
        n = np.load(run / "norm.npz")
        if norm is None:
            norm = n
            np.savez(out / "norm.npz", mean=n["mean"], std=n["std"])
        elif not (np.allclose(n["mean"], norm["mean"]) and np.allclose(n["std"], norm["std"])):
            sys.exit(f"{run} was normalised differently from the first run")
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in torch.load(run / "model.pt").items()}
        name = f"cnn_{i}.pt"
        torch.save(sd, out / name)
        cnns.append({"file": name, "width": m["args"]["width"], "win": m["args"].get("win", 250),
                     "source": str(run.relative_to(ROOT)).replace("\\", "/")})

    rr = ROOT / args.rr
    rrm = json.load(open(rr / "metrics.json"))
    for c in TRACK_B:
        shutil.copy(rr / f"rr_{c}.joblib", out / f"rr_{c}.joblib")
    cfg = {"track_a": TRACK_A, "track_b": TRACK_B, "cnn": cnns, "norm": "norm.npz",
           "rr_models": {c: f"rr_{c}.joblib" for c in TRACK_B}, "rr_features": rrm["features"],
           "rr_weight": rrm["rr_weight"], "thresholds": rrm["thresholds"],
           "fold9": {"trackB_blend_f1": rrm["f1"]["blend"]["macro F1"]}}
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f"saved {len(cnns)} CNNs + {len(TRACK_B)} RR models to {out.relative_to(ROOT)} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
