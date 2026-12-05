"""Baseline: small 1D CNN, one shared body, two heads (Track A + Track B).

Train on folds 1-8, evaluate on fold 9. Fold 10 is never loaded.
  - input: 12 leads x --win samples (default 250 = 2.5 s @ 100 Hz), random crop while training
           --win 1000 = the whole 10 s record (better for rhythm: rate and beat-gap changes need many beats)
  - test time: windows across the 10 s record (step = win/2), probabilities averaged
  - --oversample: draw rare Track B rhythms more often (weight = sqrt(n_SR / n_class))
  - loss: binary cross-entropy on all 10 outputs (Track B "none" = all zeros)

Usage: python src/train_baseline.py [--epochs 20] [--limit 2000] [--out outputs/baseline]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from data import ROOT, TRACK_A, TRACK_B, TRAIN_FOLDS, VAL_FOLD, load_cached  # noqa: E402
from metrics import macro_auroc, macro_f1, tune_thresholds  # noqa: E402

WIN, STEP = 250, 125  # defaults; set from --win in main()


def block(cin, cout, stride):
    return nn.Sequential(nn.Conv1d(cin, cout, 7, stride, 3, bias=False), nn.BatchNorm1d(cout), nn.ReLU(),
                         nn.Conv1d(cout, cout, 7, 1, 3, bias=False), nn.BatchNorm1d(cout), nn.ReLU())


class SmallCNN(nn.Module):
    def __init__(self, leads=12, width=32):
        super().__init__()
        w = width
        self.body = nn.Sequential(block(leads, w, 2), block(w, 2 * w, 2), block(2 * w, 4 * w, 2),
                                  block(4 * w, 4 * w, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3))
        self.head_a = nn.Linear(4 * w, len(TRACK_A))
        self.head_b = nn.Linear(4 * w, len(TRACK_B))

    def forward(self, x):  # x: (batch, leads, time)
        h = self.body(x)
        return torch.cat([self.head_a(h), self.head_b(h)], 1)  # logits, 10 outputs


def windows(x):
    """(N, 1000, 12) -> (N, n_win, 12, WIN)"""
    starts = range(0, x.shape[1] - WIN + 1, STEP)
    return np.stack([x[:, s:s + WIN] for s in starts], 1).transpose(0, 1, 3, 2)


@torch.no_grad()
def predict(model, x, mean, std, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        w = (windows(x[i:i + bs]) - mean) / std  # (b, 7, 12, 250)
        b, n = w.shape[:2]
        p = torch.sigmoid(model(torch.from_numpy(w.reshape(b * n, 12, WIN)).float()))
        out.append(p.reshape(b, n, -1).mean(1).numpy())
    return np.concatenate(out)


def evaluate(y, p):
    auc, auc_per = macro_auroc(y[:, :5], p[:, :5])
    thr = tune_thresholds(y[:, 5:], p[:, 5:])
    f1, f1_per = macro_f1(y[:, 5:], p[:, 5:], thr)
    return {"trackA_macro_auroc": auc, "trackA_auroc": dict(zip(TRACK_A, auc_per)),
            "trackB_macro_f1": f1, "trackB_f1": dict(zip(TRACK_B, f1_per)),
            "trackB_thresholds": dict(zip(TRACK_B, thr.tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="use only N train records (smoke test)")
    ap.add_argument("--out", default="outputs/baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--win", type=int, default=250, help="input length in samples (1000 = full 10 s)")
    ap.add_argument("--oversample", action="store_true", help="draw rare Track B rhythms more often")
    args = ap.parse_args()
    global WIN, STEP
    WIN, STEP = args.win, max(args.win // 2, 1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    X, meta = load_cached()
    cols = TRACK_A + TRACK_B
    tr = np.where(meta.strat_fold.isin(TRAIN_FOLDS))[0]
    va = np.where(meta.strat_fold == VAL_FOLD)[0]  # fold 10 indices are never used
    if args.limit:
        tr = rng.choice(tr, args.limit, replace=False)
    Xtr, Xva = np.asarray(X[np.sort(tr)]), np.asarray(X[va])
    ytr = meta[cols].values[np.sort(tr)].astype(np.float32)
    yva = meta[cols].values[va].astype(np.float32)
    mean = Xtr.mean((0, 1)).reshape(1, 1, 12, 1).astype(np.float32)
    std = (Xtr.std((0, 1)) + 1e-6).reshape(1, 1, 12, 1).astype(np.float32)
    print(f"train {len(Xtr)} | val (fold 9) {len(Xva)} | threads {torch.get_num_threads()} | win {WIN}", flush=True)
    # sampling probabilities for each training record
    w = np.ones(len(Xtr))
    if args.oversample:
        yb = ytr[:, 5:]
        n_sr = yb[:, 0].sum()
        for k in range(1, 5):  # AFIB, STACH, SBRAD, SARRH
            w = np.maximum(w, np.where(yb[:, k] == 1, np.sqrt(n_sr / yb[:, k].sum()), 1.0))
        eff = {c: float((w * yb[:, k]).sum() / w.sum()) for k, c in enumerate(TRACK_B)}
        print("oversampling: share per epoch", {c: f"{v:.1%}" for c, v in eff.items()}, flush=True)
    prob = w / w.sum()

    model = SmallCNN(width=args.width)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params:,} (~{n_params / 1024:.0f} KB at int8)", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * int(np.ceil(len(Xtr) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)
    loss_fn = nn.BCEWithLogitsLoss()
    m2, s2 = mean[0, 0, :, 0], std[0, 0, :, 0]

    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        order = rng.choice(len(Xtr), len(Xtr), replace=True, p=prob) if args.oversample else rng.permutation(len(Xtr))
        for i in range(0, len(order), args.bs):
            idx = order[i:i + args.bs]
            s = rng.integers(0, 1000 - WIN + 1, len(idx))
            xb = np.stack([Xtr[j, k:k + WIN] for j, k in zip(idx, s)])  # (b, 250, 12)
            xb = ((xb - m2) / s2).transpose(0, 2, 1)
            xb = xb + rng.normal(0, 0.05, xb.shape)  # light noise augmentation
            logits = model(torch.from_numpy(xb).float())
            loss = loss_fn(logits, torch.from_numpy(ytr[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        p = predict(model, Xva, mean, std)
        r = evaluate(yva, p)
        score = (r["trackA_macro_auroc"] + r["trackB_macro_f1"]) / 2
        history.append({"epoch": ep, "loss": total / len(Xtr), **{k: r[k] for k in ("trackA_macro_auroc", "trackB_macro_f1")}})
        flag = ""
        if score > best:
            best, flag = score, " *"
            torch.save(model.state_dict(), out / "model.pt")
            np.save(out / "val_probs.npy", p)
            json.dump({**r, "epoch": ep, "params": n_params, "args": vars(args)}, open(out / "metrics.json", "w"), indent=2)
        print(f"ep {ep:2d} loss {total / len(Xtr):.4f} | A AUROC {r['trackA_macro_auroc']:.4f} | "
              f"B F1 {r['trackB_macro_f1']:.4f} | {time.time() - t0:.0f}s{flag}", flush=True)
    json.dump(history, open(out / "history.json", "w"), indent=2)
    np.savez(out / "norm.npz", mean=mean, std=std)
    print("best epoch saved to", out)


if __name__ == "__main__":
    main()
