"""Score Edge Impulse fold-9 predictions with the competition metric and show device fit.

Track B: per-class probabilities for SR/AFIB/STACH/SBRAD/SARRH (NONE is dropped), thresholds
tuned on fold 9 exactly like the laptop baseline -> macro F1.
Track A: the model outputs 17 combination classes (e.g. MI_CD). p(MI) = sum of every class whose
name contains MI -> 5 probabilities -> macro AUROC.

Usage: python src/ei_eval.py --track A|B
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, TRACK_A, TRACK_B, load_cached  # noqa: E402
from metrics import macro_auroc, macro_f1, tune_thresholds  # noqa: E402


def load_probs(path):
    d = json.load(open(path))
    ids, probs = [], []
    for r in d["result"]:
        ids.append(int(r["sample"]["metadata"]["ecg_id"]))
        probs.append(r["classifications"][0]["result"][0])
    return np.array(ids), probs


def combos_to_superclasses(pr):
    """{'NORM': .1, 'MI_CD': .25, ...} -> [p_NORM, p_MI, p_STTC, p_CD, p_HYP]"""
    return [sum(v for k, v in pr.items() if c in k.split("_")) for c in TRACK_A]


def score_a(out, meta, base):
    print(f"{'model':28s} {'macro AUROC':>11s} " + " ".join(f"{c:>6s}" for c in TRACK_A))
    print(f"{'laptop CNN baseline (2.5 s)':28s} {base['trackA_macro_auroc']:11.3f} "
          + " ".join(f"{base['trackA_auroc'][c]:6.3f}" for c in TRACK_A))
    for variant in ["float32", "int8"]:
        ids, probs = load_probs(out / f"classify_{variant}.json")
        p = np.array([combos_to_superclasses(pr) for pr in probs])
        auc, per = macro_auroc(meta.loc[ids, TRACK_A].values, p)
        print(f"{'Edge Impulse CNN ' + variant:28s} {auc:11.3f} " + " ".join(f"{v:6.3f}" for v in per))


def score_b(out, meta, base):
    print(f"{'model':28s} {'macro F1':>8s} " + " ".join(f"{c:>6s}" for c in TRACK_B))
    print(f"{'laptop CNN baseline (2.5 s)':28s} {base['trackB_macro_f1']:8.3f} "
          + " ".join(f"{base['trackB_f1'][c]:6.3f}" for c in TRACK_B))
    for variant in ["float32", "int8"]:
        ids, probs = load_probs(out / f"classify_{variant}.json")
        p = np.array([[pr[c] for c in TRACK_B] for pr in probs])
        y = meta.loc[ids, TRACK_B].values
        f1, per = macro_f1(y, p, tune_thresholds(y, p))
        print(f"{'Edge Impulse CNN ' + variant:28s} {f1:8.3f} " + " ".join(f"{v:6.3f}" for v in per))


def device_table(out):
    m = json.load(open(out / "keras_metadata.json"))
    print("\nOn-device estimates (EON compiler):")
    for v in m["modelValidationMetrics"]:
        for d in v.get("onDevicePerformance", []):
            if any(k in d["mcu"].lower() for k in ("esp", "cortex-m4f-80", "cortex-m7")):
                e = d["eon"]
                print(f"  {v['type']:7s} {d['name']:32s} latency {d['latency']:5d} ms | "
                      f"RAM {e['ramRequired'] / 1024:6.1f} KB | flash {e['romRequired'] / 1024:6.1f} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["A", "B"], default="B")
    a = ap.parse_args()
    out = ROOT / "outputs" / f"ei_track{a.track}"
    _, meta = load_cached()
    base = json.load(open(ROOT / "outputs" / "baseline" / "metrics.json"))
    (score_a if a.track == "A" else score_b)(out, meta, base)
    device_table(out)


if __name__ == "__main__":
    main()
