"""Use the final models: ECGs in -> Track A + Track B probabilities out (screen and/or competition CSVs).

Models come from the models/ folder (src/export_models.py, or the GitHub Release zip).
Only ECG waveforms are read to predict; labels are read only to print a fold-9 score with --fold 9.

Examples
    python src/predict.py --ids 1234 5678                       # PTB-XL ECGs by ecg_id, printed
    python src/predict.py --wfdb path/to/00001_lr               # any 12-lead WFDB record (100 or 500 Hz)
    python src/predict.py --ids-file test_list.csv --out-a trackA.csv --out-b trackB.csv   # submission
    python src/predict.py --fold 9                              # whole fold 9 + its score (reproducibility)

Track B probabilities are shifted so that 0.5 equals each rhythm's threshold chosen on fold 9
(the order of ECGs, and so AUROC, does not change). Use --raw to get the unshifted values.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
import train_baseline as tb  # noqa: E402
from data import LEADS, ROOT, TEST_FOLD, load_cached  # noqa: E402
from metrics import macro_auroc, macro_f1  # noqa: E402
from rr_model import features  # noqa: E402

NAMES = {"NORM": "normal ECG", "MI": "myocardial infarction", "STTC": "ST/T change", "CD": "conduction disturbance",
         "HYP": "hypertrophy", "SR": "sinus rhythm", "AFIB": "atrial fibrillation", "STACH": "sinus tachycardia",
         "SBRAD": "sinus bradycardia", "SARRH": "sinus arrhythmia"}


class Predictor:
    def __init__(self, folder):
        folder = Path(folder)
        self.cfg = cfg = json.load(open(folder / "config.json"))
        n = np.load(folder / cfg["norm"])
        self.mean, self.std = n["mean"], n["std"]
        self.cnns = []
        for c in cfg["cnn"]:
            m = tb.SmallCNN(width=c["width"])
            m.load_state_dict({k: v.float() if v.is_floating_point() else v
                               for k, v in torch.load(folder / c["file"]).items()})
            self.cnns.append(m.eval())
        tb.WIN, tb.STEP = cfg["cnn"][0]["win"], max(cfg["cnn"][0]["win"] // 2, 1)
        self.rr = [joblib.load(folder / cfg["rr_models"][c]) for c in cfg["track_b"]]
        self.w = np.array([cfg["rr_weight"][c] for c in cfg["track_b"]])
        self.thr = np.array([cfg["thresholds"][c] for c in cfg["track_b"]])

    def __call__(self, X, raw=False):
        """X: (N, 1000, 12) float mV, leads in PTB-XL order. Returns pA (N, 5), pB (N, 5)."""
        X = np.asarray(X, dtype=np.float32)
        p = np.mean([tb.predict(m, X, self.mean, self.std) for m in self.cnns], 0)
        F = pd.DataFrame([features(x.astype(np.float64)) for x in X]).reindex(columns=self.cfg["rr_features"])
        p_rr = np.stack([m.predict_proba(F.values)[:, 1] for m in self.rr], 1)
        pB = (1 - self.w) * p[:, 5:] + self.w * p_rr
        if not raw:  # piecewise-linear map: threshold -> 0.5, 0 -> 0, 1 -> 1 (keeps the order)
            pB = np.where(pB < self.thr, 0.5 * pB / self.thr, 0.5 + 0.5 * (pB - self.thr) / (1 - self.thr))
        return p[:, :5], pB


def read_wfdb(path):
    import wfdb
    from scipy.signal import resample_poly
    sig, info = wfdb.rdsamp(str(path))
    names = [s.upper() for s in info["sig_name"]]
    missing = [lead for lead in LEADS if lead not in names]
    if missing:
        sys.exit(f"{path}: missing leads {missing}")
    x = sig[:, [names.index(lead) for lead in LEADS]]
    if info["fs"] != 100:
        x = resample_poly(x, 100, int(info["fs"]), axis=0)
    x = np.nan_to_num(x[:1000])
    if len(x) < 1000:
        x = np.pad(x, ((0, 1000 - len(x)), (0, 0)))
    return x.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ids", nargs="+", type=int, help="PTB-XL ecg_id values")
    src.add_argument("--ids-file", help="CSV with an ecg_id column (or ids in the first column)")
    src.add_argument("--fold", type=int, help="every ECG of one fold; prints its score")
    src.add_argument("--wfdb", nargs="+", help="WFDB record paths (without extension)")
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--out-a", help="write the Track A CSV here")
    ap.add_argument("--out-b", help="write the Track B CSV here")
    ap.add_argument("--raw", action="store_true", help="Track B probabilities without the threshold shift")
    ap.add_argument("--final", action="store_true", help="allow --fold 10 (final reporting only)")
    args = ap.parse_args()
    if args.fold == TEST_FOLD and not args.final:
        sys.exit("Fold 10 is for final reporting only. Add --final if that is what you are doing.")

    if args.wfdb:
        ids = [Path(p).name for p in args.wfdb]
        X = np.stack([read_wfdb(p) for p in args.wfdb])
    else:
        Xall, meta = load_cached()
        if args.fold:
            ids = list(meta.index[meta.strat_fold == args.fold])
        elif args.ids_file:
            f = pd.read_csv(args.ids_file)
            ids = list((f["ecg_id"] if "ecg_id" in f else f.iloc[:, 0]).astype(int))
        else:
            ids = args.ids
        unknown = [i for i in ids if i not in meta.index]
        if unknown:
            sys.exit(f"{len(unknown)} ecg_id not in PTB-XL, e.g. {unknown[:5]}")
        pos = pd.Series(np.arange(len(meta)), index=meta.index)
        X = np.asarray(Xall[pos.loc[ids].values])

    model = Predictor(args.models)
    A, B = model.cfg["track_a"], model.cfg["track_b"]
    pA, pB = model(X, raw=args.raw)

    if args.out_a:
        pd.DataFrame(pA, columns=[f"p_{c}" for c in A]).assign(ecg_id=ids)[["ecg_id"] + [f"p_{c}" for c in A]] \
            .to_csv(args.out_a, index=False, float_format="%.6f")
        print(f"wrote {args.out_a} ({len(ids)} rows)")
    if args.out_b:
        pd.DataFrame(pB, columns=[f"p_{c}" for c in B]).assign(ecg_id=ids)[["ecg_id"] + [f"p_{c}" for c in B]] \
            .to_csv(args.out_b, index=False, float_format="%.6f")
        print(f"wrote {args.out_b} ({len(ids)} rows)")

    if args.fold:  # score (labels of this fold are read only here)
        yA, yB = meta.loc[ids, A].values, meta.loc[ids, B].values
        auc, per_a = macro_auroc(yA, pA)
        f1, per_b = macro_f1(yB, pB, model.thr if args.raw else np.full(5, 0.5))
        print(f"fold {args.fold}, {len(ids)} ECGs")
        print(f"Track A macro AUROC {auc:.3f}  (" + ", ".join(f"{c} {v:.3f}" for c, v in zip(A, per_a)) + ")")
        print(f"Track B macro F1    {f1:.3f}  (" + ", ".join(f"{c} {v:.3f}" for c, v in zip(B, per_b)) + ")")
    elif not (args.out_a or args.out_b) or len(ids) <= 20:
        cut = 0.5 if not args.raw else None
        for i, e in enumerate(ids):
            print(f"\nECG {e}")
            print("  Diagnosis (Track A): " + " · ".join(f"{c} {pA[i, k]:.2f}" for k, c in
                                                          sorted(enumerate(A), key=lambda t: -pA[i, t[0]])))
            print("  Rhythm    (Track B): " + " · ".join(f"{c} {pB[i, k]:.2f}" for k, c in
                                                          sorted(enumerate(B), key=lambda t: -pB[i, t[0]])))
            if cut is not None:
                rh = [NAMES[c] for k, c in enumerate(B) if pB[i, k] >= cut]
                print("  Rhythm found: " + (", ".join(rh) if rh else "none of the five above 0.5"))
            top = [NAMES[c] for k, c in enumerate(A) if pA[i, k] >= 0.5]
            print("  Diagnoses above 0.5: " + (", ".join(top) if top else "none"))


if __name__ == "__main__":
    main()
