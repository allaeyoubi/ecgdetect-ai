"""Send PTB-XL ECGs to the ESP32 replay firmware over USB and compare its answers with the true labels.

Usage (close the Arduino Serial Monitor first: one program per COM port):
    uv run --no-sync python src/esp32_test.py                     # 20 fold-9 ECGs, mixed classes
    uv run --no-sync python src/esp32_test.py --n 200             # step A3: bigger check
    uv run --no-sync python src/esp32_test.py --n 200 --random    # natural class mix instead of balanced

Protocol (see firmware/ecg_replay_*/): laptop sends 'E' + 1000 x 12 int16 little-endian microvolts
(100 Hz, interleaved per time step); the board answers "RES,<dsp_ms>,<nn_ms>,<label>=<p>,...".
The track (A or B) is read from the board's READY line.

Rule: fold 9 by default. Fold 10 is refused unless --final is given (final reporting only).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import serial

sys.path.insert(0, os.path.dirname(__file__))
from data import TRACK_A, TRACK_B, VAL_FOLD, load_cached  # noqa: E402
from ei_upload import make_labels  # noqa: E402
from metrics import macro_auroc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BAUD = 921600


def open_board(port: str) -> tuple[serial.Serial, str | None]:
    """Open the port, reset the board through RTS and wait for its READY line."""
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, BAUD, 0.2
    ser.dtr = False  # keep GPIO0 high (normal boot, not download mode)
    ser.rts = False
    ser.open()
    ser.rts = True  # pull EN low = reset
    time.sleep(0.15)
    ser.rts = False
    ready, end = None, time.time() + 4
    while time.time() < end:
        line = ser.readline().decode("ascii", "ignore").strip()
        i = line.find("READY,")
        if i >= 0:
            ready = line[i:]
            break
    ser.timeout = 15
    return ser, ready


def classify(ser: serial.Serial, x_mv: np.ndarray) -> tuple[int, int, float, dict[str, float]]:
    """Send one ECG (1000, 12) in mV, return dsp_ms, nn_ms, round-trip ms, {label: prob}."""
    uv = np.clip(np.rint(x_mv * 1000), -32768, 32767).astype("<i2")
    ser.reset_input_buffer()
    t0 = time.perf_counter()
    ser.write(b"E" + uv.tobytes())  # C order = interleaved per time step
    while True:
        line = ser.readline().decode("ascii", "ignore").strip()
        if not line:
            raise TimeoutError("no answer from the board (15 s)")
        if line.startswith("ERR"):
            raise RuntimeError(f"board error: {line}")
        if line.startswith("RES,"):
            break
    rt_ms = (time.perf_counter() - t0) * 1000
    parts = line.split(",")
    probs = {k: float(v) for k, v in (p.split("=") for p in parts[3:])}
    return int(parts[1]), int(parts[2]), rt_ms, probs


def pick(labels: pd.Series, n: int, balanced: bool, seed: int) -> list[int]:
    """Choose n ecg_ids; balanced = round-robin over classes so rare ones appear too."""
    rng = np.random.default_rng(seed)
    if not balanced:
        return list(rng.choice(labels.index, size=min(n, len(labels)), replace=False))
    groups = {c: list(rng.permutation(ids)) for c, ids in labels.groupby(labels).groups.items()}
    order = sorted(groups, key=lambda c: -len(groups[c]))
    out: list[int] = []
    while len(out) < n and any(groups.values()):
        for c in order:
            if groups[c] and len(out) < n:
                out.append(groups[c].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM6")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--fold", type=int, default=VAL_FOLD)
    ap.add_argument("--final", action="store_true", help="allow fold 10 (final reporting only)")
    ap.add_argument("--random", action="store_true", help="natural class mix instead of balanced")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decimate", action="store_true",
                    help="send each even sample twice, so the board's pair-average = keep every 2nd sample")
    args = ap.parse_args()
    if args.fold == 10 and not args.final:
        sys.exit("Fold 10 is for final reporting only. Add --final if that is what you are doing.")

    ser, ready = open_board(args.port)
    if not ready:
        sys.exit("No READY line from the board. Is the Serial Monitor closed and the firmware flashed?")
    print(ready)
    track = "A" if "track-a" in ready else "B"
    cols = TRACK_A if track == "A" else TRACK_B

    X, meta = load_cached()
    labels = make_labels(meta, track)  # full meta: Track A keeps combos common in folds 1-8
    labels = labels[meta.strat_fold == args.fold].dropna()
    ids = pick(labels, args.n, not args.random, args.seed)
    if not ids:
        sys.exit(f"No labelled ECGs found in fold {args.fold}.")
    print(f"Track {track}, fold {args.fold}, {len(ids)} ECGs ({'random' if args.random else 'balanced'} mix)\n")

    index_of = {e: i for i, e in enumerate(pd.read_csv(ROOT / "data/processed/meta.csv").ecg_id)}
    rows = []
    print(f"{'#':>3} {'ecg_id':>6}  {'true':<12} {'board':<12} {'p':>5}  ok  {'dsp':>4} {'nn':>4} {'total':>6} ms")
    for k, ecg_id in enumerate(ids, 1):
        x = np.asarray(X[index_of[ecg_id]])
        if args.decimate:
            x = np.repeat(x[::2], 2, axis=0)  # [a, b, c, d] -> [a, a, c, c]
        dsp, nn, rt, probs = classify(ser, x)
        pred = max(probs, key=probs.get)
        true = labels[ecg_id]
        ok = pred == true
        row = {"ecg_id": ecg_id, "true": true, "pred": pred, "p_pred": probs[pred], "ok": ok,
               "dsp_ms": dsp, "nn_ms": nn, "roundtrip_ms": round(rt, 1)}
        if track == "A":  # label powerset -> per-superclass probability = sum of combos containing it
            for c in cols:
                row[f"p_{c}"] = sum(p for lab, p in probs.items() if c in lab.split("_"))
        else:
            row.update({f"p_{lab}": p for lab, p in probs.items()})
        rows.append(row)
        print(f"{k:>3} {ecg_id:>6}  {true:<12} {pred:<12} {probs[pred]:>5.2f}  {'✅' if ok else '❌'}  "
              f"{dsp:>4} {nn:>4} {rt:>6.0f}")
    ser.close()

    df = pd.DataFrame(rows)
    print(f"\nCorrect: {df.ok.sum()}/{len(df)} = {df.ok.mean():.0%}")
    print(f"Board time per ECG: dsp {df.dsp_ms.mean():.0f} ms + nn {df.nn_ms.mean():.0f} ms; "
          f"round trip incl. USB {df.roundtrip_ms.mean():.0f} ms")
    print("\nPer true class:")
    print(df.groupby("true").ok.agg(correct="sum", total="count").to_string())
    if track == "A":  # competition metric, on the tested ECGs only
        y = meta.loc[df.ecg_id, cols].values
        p = df[[f"p_{c}" for c in cols]].values
        if all(0 < y[:, k].sum() < len(y) for k in range(len(cols))):
            auc, per = macro_auroc(y, p)
            print(f"\nMacro AUROC: {auc:.3f}  (" + ", ".join(f"{c} {v:.3f}" for c, v in zip(cols, per)) + ")")

    out = ROOT / "outputs" / "esp32"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"track{track}_fold{args.fold}_n{len(df)}{'_random' if args.random else ''}{'_decimate' if args.decimate else ''}.csv"
    df.to_csv(path, index=False)
    print(f"\nSaved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
