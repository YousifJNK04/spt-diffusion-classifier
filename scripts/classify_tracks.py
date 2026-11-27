"""Classify real tracks with a trained sequence model and compare datasets.

    python scripts/classify_tracks.py OUT_DIR name=tracks.pkl [name=tracks.pkl ...]
                                      [--model models/seq_v3.pt] [--pixel-um 0.167] [--cpu]

tracks.pkl: a pickled list of (n, >=2) arrays, x and y first, in PIXELS (converted with --pixel-um).
Tracks < 20 frames are dropped (the model was trained on 20-200 frames); longer tracks are cut into
200-frame chunks. States come from the sticky-HMM Viterbi path over the per-frame probabilities.

Reports, per dataset: frame fractions per state with 95% bootstrap CIs (track = resampling unit),
transitions per 100 frames, and pairwise differences between datasets with bootstrap CIs.
"""
import argparse, json, pickle, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from sptclass import simulate as S
from sptclass.model import DEFAULT_MODEL, K, LMIN, classify, load

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("sets", nargs="+", help="name=tracks.pkl")
ap.add_argument("--model", default=str(DEFAULT_MODEL)); ap.add_argument("--pixel-um", type=float, default=0.167)
ap.add_argument("--cpu", action="store_true"); ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
SETS = dict(s.split("=", 1) for s in args.sets)
net = load(args.model, "cpu" if args.cpu else None)
rng = np.random.default_rng(0)


def run(pkl):
    tracks = [np.asarray(t, float)[:, :2] * args.pixel_um for t in pickle.load(open(pkl, "rb"))]
    res = classify(net, tracks, smooth=True)
    seqs = [r["states"][r["states"] >= 0] for r in res]
    used = [s for s in seqs if len(s) >= LMIN]
    C = np.array([np.bincount(s, minlength=K) for s in used])
    T = np.array([np.count_nonzero(np.diff(s)) for s in used])
    return len(tracks), C, T


def boot(C, T):
    idx = rng.integers(0, len(C), (args.n_boot, len(C)))
    fr = C[idx].sum(1) / C[idx].sum((1, 2))[:, None]
    tr = 100 * T[idx].sum(1) / (C[idx].sum((1, 2)) - len(C))
    return fr, tr


summary, boots = {}, {}
for name, pkl in SETS.items():
    t0 = time.time(); n_in, C, T = run(pkl); fr, tr = boot(C, T); boots[name] = fr
    f = C.sum(0) / C.sum()
    summary[name] = dict(n_tracks_in=n_in, n_tracks_used=len(C),
                         frame_frac={s: float(f[j]) for j, s in enumerate(S.STATES)},
                         frame_frac_ci95={s: np.percentile(fr[:, j], [2.5, 97.5]).round(4).tolist() for j, s in enumerate(S.STATES)},
                         trans_per100=float(100 * T.sum() / (C.sum() - len(C))),
                         trans_per100_ci95=np.percentile(tr, [2.5, 97.5]).round(3).tolist())
    print(f"{name}: {len(C)}/{n_in} tracks ({time.time()-t0:.0f}s)  "
          + "  ".join(f"{s} {f[j]:.3f}" for j, s in enumerate(S.STATES))
          + f"  transitions/100 fr {summary[name]['trans_per100']:.2f}", flush=True)

names = list(SETS); summary["_differences"] = {}
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        d = boots[names[i]] - boots[names[j]]
        summary["_differences"][f"{names[i]} - {names[j]}"] = {
            s: dict(diff=float(np.median(d[:, k])), ci95=np.percentile(d[:, k], [2.5, 97.5]).round(4).tolist(),
                    p_boot=float(2 * min(np.mean(d[:, k] <= 0), np.mean(d[:, k] >= 0)))) for k, s in enumerate(S.STATES)}
summary["_meta"] = dict(model=Path(args.model).name, pixel_um=args.pixel_um, n_boot=args.n_boot)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print("saved", OUT / "summary.json")
