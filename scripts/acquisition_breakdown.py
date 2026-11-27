"""Where does the classifier fail? Per-frame macro-F1 of the pretrained model on the seed-1 test sims,
broken down by localisation error, track length, diffusion coefficient and segment length, plus
confined recall vs how strongly the corral wall is felt and anomalous recall vs alpha.

    python scripts/acquisition_breakdown.py [N_TRACKS] [--model models/seq_v3.pt]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from sptclass import simulate as S
from sptclass.model import DEFAULT_MODEL, K, classify, load

_a = [x for x in sys.argv[1:] if not x.startswith("--")]
N = int(_a[0]) if _a else 3000
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else DEFAULT_MODEL
d = S.simulate(N, 1); off = d["offsets"]
res = classify(load(MODEL), [d["xy"][a:b] for a, b in zip(off[:-1], off[1:])], smooth=False)
pred = np.concatenate([r["states"] for r in res])
y = d["y"].astype(int); L = np.diff(off)
meta = d["seg_meta"]                     # t,state,n,D,alpha,R,sigma (segments in order)
sig = np.repeat(meta[:, 6], meta[:, 2].astype(int)) * 1000
D = np.repeat(meta[:, 3], meta[:, 2].astype(int)); R = np.repeat(meta[:, 5], meta[:, 2].astype(int))
nseg = np.repeat(meta[:, 2], meta[:, 2].astype(int)); al = np.repeat(meta[:, 4], meta[:, 2].astype(int))
Lf = np.repeat(L, L)
def f1(m):
    M = np.zeros((K, K)); np.add.at(M, (y[m], pred[m]), 1); tp = np.diag(M)
    pr = tp / np.maximum(M.sum(0), 1); rc = tp / np.maximum(M.sum(1), 1)
    return float(np.mean(2*pr*rc/np.maximum(pr+rc, 1e-9))), int(m.sum())
out = {}
def tab(name, x, bins):
    rows = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (x >= a) & (x < b); s, n = f1(m); rows.append((a, b, round(s, 3), n))
    out[name] = rows; print(name); [print(f"  [{a:g},{b:g}) F1 {s:.3f}  n={n}") for a, b, s, n in rows]
tab("sigma_nm", sig, [15, 22, 30, 38, 45.01])
tab("track_len", Lf, [20, 30, 50, 80, 120, 201])
tab("segment_D", D, [0.02, 0.05, 0.1, 0.2, 0.5001])
tab("segment_len", nseg, [15, 30, 60, 120, 201])
print("2D grid F1: rows sigma, cols track length")
sb, lb = [15, 30, 45.01], [20, 50, 120, 201]; grid = []
for a, b in zip(sb[:-1], sb[1:]):
    row = [f1((sig >= a) & (sig < b) & (Lf >= c) & (Lf < e))[0] for c, e in zip(lb[:-1], lb[1:])]
    grid.append(row); print(f"  sigma {a}-{b}: " + "  ".join(f"{v:.3f}" for v in row))
out["grid"] = dict(sigma=sb, length=lb, f1=grid)
# confined recall vs how strongly the wall is felt: R / sqrt(4 D n dt)
c = y == 2; reach = np.sqrt(4 * D * nseg * S.DT); q = R / reach
print("Confined recall vs R/reach (smaller = wall felt more)")
for a, b in [(0, .25), (.25, .4), (.4, .6), (.6, .81)]:
    m = c & (q >= a) & (q < b); print(f"  [{a},{b}) recall {np.mean(pred[m]==2):.3f} n={m.sum()}")
a_ = y == 1
print("Anomalous recall vs alpha")
for a, b in [(.2, .35), (.35, .5), (.5, .6), (.6, .71)]:
    m = a_ & (al >= a) & (al < b); print(f"  [{a},{b}) recall {np.mean(pred[m]==1):.3f} n={m.sum()}")
Path("results").mkdir(exist_ok=True)
json.dump(out, open("results/acquisition_breakdown.json", "w"), indent=1)
print("saved results/acquisition_breakdown.json")
