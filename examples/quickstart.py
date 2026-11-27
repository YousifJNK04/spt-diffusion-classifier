"""Quickstart: simulate tracks with known ground truth, classify them with the pretrained model,
and score the result. Runs on CPU in about a minute.

    python examples/quickstart.py [N_TRACKS]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sptclass import simulate as S
from sptclass.model import classify, load, metrics

n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
d = S.simulate(n, seed=12345)                       # unseen seed (train used 1000+, val 2, test 1)
off = d["offsets"]
tracks = [d["xy"][a:b] for a, b in zip(off[:-1], off[1:])]   # list of (n_frames, 2) arrays in um

net = load()                                         # models/seq_v3.pt
res = classify(net, tracks, smooth=True)
pred = np.concatenate([r["states"] for r in res])
m = metrics(d["y"].astype(int), pred, off)
print(f"{n} simulated tracks, {len(pred)} frames")
print(f"per-frame macro-F1 {m['macro_f1']:.3f}, accuracy {m['acc']:.3f}")
print("recall: " + ", ".join(f"{s} {r:.2f}" for s, r in zip(S.STATES, m["recall"])))
print(f"transitions found within +-3 frames: {m['trans_hit_pm3']:.2f}")

# plot one switching track: ground truth vs prediction
COL = ["#2f7ed8", "#f26b38", "#1aaf6c", "#8e44ad"]
i = next(k for k in range(n) if len(np.unique(d["y"][off[k]:off[k + 1]])) > 1)
xy, y, p = tracks[i], d["y"][off[i]:off[i + 1]], res[i]["states"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for s in range(len(S.STATES)):
    ax[0].scatter(*xy[y == s].T, s=8, c=COL[s], label=S.STATES[s])
ax[0].plot(*xy.T, c="k", lw=.3); ax[0].set_aspect("equal"); ax[0].set_title("track (colour = true state)")
ax[0].set_xlabel("x (um)"); ax[0].set_ylabel("y (um)"); ax[0].legend(fontsize=7, markerscale=2)
ax[1].step(range(len(y)), y, c="k", lw=2, label="true"); ax[1].step(range(len(p)), p + .07, c="r", lw=1.2, label="predicted")
ax[1].set_yticks(range(len(S.STATES))); ax[1].set_yticklabels(S.STATES); ax[1].set_xlabel("frame"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig("quickstart_example.png", dpi=140)
print("saved quickstart_example.png")
