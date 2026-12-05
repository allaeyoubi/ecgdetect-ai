"""B1: beat-gap (RR) features + gradient boosting for the rhythm classes, blended with the CNN.

Why: the CNN sees 2.5 s crops (~3 beats), too short to judge how regular the rhythm is.
SARRH (sinus arrhythmia) = normal beats whose gaps speed up and slow down smoothly (breathing);
AFIB = random gaps and no P waves; SBRAD/STACH = slow/fast rate. Beat gaps over the full 10 s
describe exactly that.

Steps
  1. Detect heartbeats (R peaks) on all 12 leads combined (more robust than one lead), at 100 Hz.
  2. ~25 features per ECG: rate, RR spread (SDNN, RMSSD, pNN50), smooth vs random variation
     (autocorrelation, turning points), P-wave consistency before each beat (lead II), beat shape.
     Features use the waveform only; cached in outputs/b1/rr_features.csv.
  3. One gradient-boosting model per rhythm, trained on folds 1-8.
  4. On fold 9: p = (1 - w) * p_CNN + w * p_RR, with w and the threshold chosen per class
     (same kind of tuning as the thresholds). Fold 10 labels are never read.

Usage: python src/rr_model.py [--cnn outputs/baseline] [--out outputs/b1]
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, TRACK_B, TRAIN_FOLDS, VAL_FOLD, load_cached  # noqa: E402
from metrics import macro_f1, tune_thresholds  # noqa: E402

FS = 100
OUT = ROOT / "outputs" / "b1"
B_QRS = butter(2, [5, 20], btype="band", fs=FS)
B_P = butter(2, [1, 15], btype="band", fs=FS)


def r_peaks(x):
    """x (1000, 12) mV -> R-peak sample indices, using energy summed over all leads."""
    f = filtfilt(*B_QRS, x, axis=0)
    f = f / (np.median(np.abs(f), axis=0) + 1e-6)  # equalise leads
    e = np.convolve((f ** 2).sum(1), np.ones(8) / 8, mode="same")
    peaks, _ = find_peaks(e, distance=25, height=0.25 * np.percentile(e, 99))  # >= 250 ms apart
    return peaks


def template_corr(sig, peaks, a, b):
    """Mean correlation of each beat's segment [p+a, p+b) with the average segment."""
    segs = np.array([sig[p + a:p + b] for p in peaks if p + a >= 0 and p + b <= len(sig)])
    if len(segs) < 3:
        return np.nan
    t = segs.mean(0)
    segs = segs - segs.mean(1, keepdims=True)
    t = t - t.mean()
    c = (segs @ t) / (np.linalg.norm(segs, axis=1) * np.linalg.norm(t) + 1e-9)
    return float(np.mean(c))


def features(x):
    pk = r_peaks(x)
    f = {"n_beats": len(pk)}
    rr = np.diff(pk) / FS
    if len(rr) < 3:
        return f  # everything else NaN (the model handles missing values)
    d = np.diff(rr)
    m = rr.mean()
    f.update({
        "hr_mean": 60 / m, "hr_median": 60 / np.median(rr), "rr_min": rr.min(), "rr_max": rr.max(),
        "sdnn": rr.std(), "cv": rr.std() / m, "rmssd": np.sqrt((d ** 2).mean()),
        "rmssd_rel": np.sqrt((d ** 2).mean()) / m, "pnn50": (np.abs(d) > 0.05).mean(),
        "range_rel": (rr.max() - rr.min()) / m, "big_change": (np.abs(d) / rr[:-1] > 0.1).mean(),
        "rr_slope": np.polyfit(np.arange(len(rr)), rr, 1)[0] / m,
    })
    if len(rr) >= 4:
        np.seterr(invalid="ignore", divide="ignore")  # constant series -> NaN correlation, handled as missing
        f["ac1_rr"] = np.corrcoef(rr[:-1], rr[1:])[0, 1] if rr.std() > 1e-6 else 1.0
        f["ac1_drr"] = np.corrcoef(d[:-1], d[1:])[0, 1] if d.std() > 1e-6 else 0.0
        f["turning"] = np.mean((d[:-1] * d[1:]) < 0)  # random gaps ~0.67, smooth waves lower
        # smooth (breathing-like) variation: share of RR variance kept by a 3-beat moving average
        sm = np.convolve(rr, np.ones(3) / 3, mode="valid")
        f["smooth_share"] = sm.var() / (rr.var() + 1e-9)
    ii = filtfilt(*B_P, x[:, 1])
    f["p_corr"] = template_corr(ii, pk, -30, -8)    # 300-80 ms before R: P wave, consistent in sinus rhythms
    f["qrs_corr"] = template_corr(ii, pk, -8, 10)   # beat shape consistency (extra beats lower it)
    f["t_corr"] = template_corr(ii, pk, 10, 40)
    seg = [ii[p - 30:p - 8] for p in pk if p >= 30]
    f["p_amp"] = float(np.median([s.max() - s.min() for s in seg])) if seg else np.nan
    f["qrs_amp"] = float(np.median([np.ptp(ii[max(p - 8, 0):p + 10]) for p in pk]))
    f["p_rel"] = f["p_amp"] / (f["qrs_amp"] + 1e-6)
    return f


def build_features(X, ids):
    path = OUT / "rr_features.csv"
    if path.exists():
        return pd.read_csv(path, index_col="ecg_id")
    t0 = time.time()
    rows = [features(np.asarray(X[i], dtype=np.float64)) for i in range(len(X))]
    df = pd.DataFrame(rows, index=pd.Index(ids, name="ecg_id"))
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    print(f"features for {len(df):,} ECGs in {time.time() - t0:.0f} s -> {path.relative_to(ROOT)}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn", default="outputs/baseline", help="folder with the CNN's fold-9 val_probs.npy")
    ap.add_argument("--out", default="outputs/b1", help="where to save the blend results")
    ap.add_argument("--save", action="store_true", help="also save the 5 fitted models (rr_<class>.joblib) in --out")
    args = ap.parse_args()
    res = ROOT / args.out
    res.mkdir(parents=True, exist_ok=True)

    X, meta = load_cached()
    F = build_features(X, meta.index)
    tr = meta.strat_fold.isin(TRAIN_FOLDS).values
    va = (meta.strat_fold == VAL_FOLD).values  # fold 10 rows are never used below
    ytr, yva = meta.loc[tr, TRACK_B].values, meta.loc[va, TRACK_B].values

    p_rr = np.zeros(yva.shape)
    for k, c in enumerate(TRACK_B):
        clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=15,
                                             l2_regularization=1.0, early_stopping=True,
                                             validation_fraction=0.15, random_state=0)
        clf.fit(F.values[tr], ytr[:, k])  # validation split comes from folds 1-8 only
        p_rr[:, k] = clf.predict_proba(F.values[va])[:, 1]
        if args.save:
            joblib.dump(clf, res / f"rr_{c}.joblib")
    np.save(res / "val_probs_rr.npy", p_rr)

    p_cnn = np.load(ROOT / args.cnn / "val_probs.npy")[:, 5:]  # columns 5-9 = Track B
    grid = np.round(np.arange(0, 1.01, 0.1), 1)
    best_w, p_mix = [], np.zeros_like(p_rr)
    for k in range(5):
        def f1_for(w):
            p = (1 - w) * p_cnn[:, [k]] + w * p_rr[:, [k]]
            return macro_f1(yva[:, [k]], p, tune_thresholds(yva[:, [k]], p))[0]
        w = max(grid, key=f1_for)
        best_w.append(float(w))
        p_mix[:, k] = (1 - w) * p_cnn[:, k] + w * p_rr[:, k]

    rows = {}
    for name, p in [("CNN baseline", p_cnn), ("RR features only", p_rr), ("blend", p_mix)]:
        thr = tune_thresholds(yva, p)
        m, per = macro_f1(yva, p, thr)
        rows[name] = [m, *per]
    table = pd.DataFrame(rows, index=["macro F1", *TRACK_B]).T
    print("\nFold 9, Track B F1 (thresholds tuned on fold 9):")
    print(table.round(3).to_string())
    print("\nblend weight of the RR model per class:", dict(zip(TRACK_B, best_w)))
    json.dump({"cnn": args.cnn, "features": list(F.columns),
               "f1": table.round(4).to_dict(orient="index"), "rr_weight": dict(zip(TRACK_B, best_w)),
               "thresholds": dict(zip(TRACK_B, tune_thresholds(yva, p_mix).tolist()))},
              open(res / "metrics.json", "w"), indent=2)
    print(f"saved {(res / 'metrics.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
