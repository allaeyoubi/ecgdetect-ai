"""Upload PTB-XL records to an Edge Impulse project (one project per track).

Edge Impulse trains single-label classifiers, so:
  Track B: each record gets its one rhythm (SR, AFIB, STACH, SBRAD, SARRH) or NONE.
           The 4 training records with two rhythms are skipped.
  Track A: "label powerset" - each combination of superclasses is its own class
           (e.g. MI_CD). Combinations with < MIN_COMBO training records are skipped
           (about 0.7% of records). On the device, p(MI) = sum of every class containing MI.

Split (competition rules):
  folds 1-8 -> Edge Impulse "training", fold 9 -> "testing", fold 10 -> never uploaded.

API key: never put it in code or chat. Set it yourself as a user environment variable:
  EI_API_KEY_TRACKA / EI_API_KEY_TRACKB  (Edge Impulse project -> Dashboard -> Keys).

Usage:
  python src/ei_upload.py --track B --dry-run          # counts + one sample, no upload
  python src/ei_upload.py --track B --limit 50         # small real upload to test
  python src/ei_upload.py --track B                    # full upload
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data import TRACK_A, TRACK_B, TRAIN_FOLDS, VAL_FOLD, load_cached  # noqa: E402

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
INTERVAL_MS = 10  # 100 Hz
MIN_COMBO = 100


def make_labels(meta, track):
    """Return a Series ecg_id -> class name (None = skip)."""
    cols = TRACK_A if track == "A" else TRACK_B

    def name(row):
        on = [c for c in cols if row[c] == 1]
        if not on:
            return "NONE"
        if track == "B" and len(on) > 1:
            return None  # 4 train records: ambiguous for a single-label model
        return "_".join(on)

    labels = meta[cols].apply(name, axis=1)
    if track == "A":
        train_counts = labels[meta.strat_fold.isin(TRAIN_FOLDS)].value_counts()
        keep = set(train_counts[train_counts >= MIN_COMBO].index)
        labels = labels.where(labels.isin(keep), None)
    return labels


def get_api_key(track):
    var = f"EI_API_KEY_TRACK{track}"
    key = os.environ.get(var)
    if not key and sys.platform == "win32":  # set with SetEnvironmentVariable(..., 'User') after this shell started
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = winreg.QueryValueEx(k, var)[0]
        except OSError:
            key = None
    if not key:
        sys.exit(f"Missing {var}. Set it as a user environment variable (see the top of this file).")
    return key


def to_sample(x, ecg_id, label, category, fold):
    from edgeimpulse.data.sample_type import Sensor
    from edgeimpulse.experimental.data import numpy_timeseries_to_sample

    sensors = [Sensor(name=lead, units="V") for lead in LEADS]  # values are integer microvolts
    s = numpy_timeseries_to_sample(np.rint(np.asarray(x) * 1000).astype(int).tolist(), sensors, INTERVAL_MS)
    s.filename = f"ecg{ecg_id:05d}.json"
    s.label, s.category = label, category
    s.metadata = {"ecg_id": str(ecg_id), "fold": str(fold)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["A", "B"], required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="upload only N records per category (test)")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--only", choices=["training", "testing"], help="upload one category only (e.g. to resume)")
    args = ap.parse_args()

    X, meta = load_cached()
    labels = make_labels(meta, args.track)
    pos = {eid: i for i, eid in enumerate(meta.index)}

    plan = {}
    for category, folds in [("training", TRAIN_FOLDS), ("testing", [VAL_FOLD])]:
        ids = [e for e in meta.index[meta.strat_fold.isin(folds)] if labels[e] is not None]
        if args.limit:
            ids = ids[: args.limit]
        if args.only and category != args.only:
            continue
        plan[category] = ids

    print(f"Track {args.track}: classes per category (fold 10 is never uploaded)")
    table = {c: labels[ids].value_counts() for c, ids in plan.items()}
    import pandas as pd
    print(pd.DataFrame(table).fillna(0).astype(int).sort_values(next(iter(table)), ascending=False).to_string())
    skipped = labels[meta.strat_fold <= VAL_FOLD].isna().sum()
    print(f"skipped (no single class): {skipped}")

    cat0 = next(iter(plan))
    e0 = plan[cat0][0]
    s = to_sample(X[pos[e0]], e0, labels[e0], cat0, meta.strat_fold[e0])
    size_kb = len(s.data) / 1024
    n = sum(len(v) for v in plan.values())
    print(f"one sample: {s.filename}, label {s.label}, {size_kb:.0f} KB JSON -> ~{size_kb * n / 1024**2:.2f} GB for {n} records")
    if args.dry_run:
        print("dry run: nothing uploaded")
        return

    import edgeimpulse as ei
    from edgeimpulse.experimental.data import upload_samples

    ei.API_KEY = get_api_key(args.track)
    done = dup = failed = 0
    for category, ids in plan.items():
        for b in range(0, len(ids), args.batch):
            chunk = ids[b : b + args.batch]
            samples = [to_sample(X[pos[e]], e, labels[e], category, meta.strat_fold[e]) for e in chunk]
            r = upload_samples(samples, max_workers=8, timeout_sec=300)
            done += len(r.successes)
            real = [f for f in r.fails if "already exist" not in str(f.error).lower()]
            dup += len(r.fails) - len(real)
            failed += len(real)
            for f in real[:3]:
                print("  fail:", f.sample.filename, str(f.error)[:200])
            print(f"{category}: {min(b + args.batch, len(ids))}/{len(ids)} sent | "
                  f"ok {done} duplicate {dup} fail {failed}", flush=True)
    print(f"finished: {done} uploaded, {dup} already in the project, {failed} failed")


if __name__ == "__main__":
    main()
