"""All-methods per-frame confusion matrices on the SAME test sims (seed 1, 3000 tracks).
Rows = our ground truth (Brownian / Anomalous=fBm / Confined); columns = each method's NATIVE states.
v2 = old sims (R 100-600 nm, up to 3 segments); v3 = new sims (R 30-250 nm, <=2 segments, min 30 fr).
Inputs in benchmark/results/: sims_v{2,3}_seed1.npz (make_shared_sims.py); ours_v{v}_test_probs.npy
(test_probs.npy written by scripts/train_seq.py, same seed-1 test set); deepspt_v{v}.npz (run_deepspt.py);
exatrack_v{v}_frame_probs.npz + _summary.json (ExaTrack, Simon et al., fitted separately).
Mapped macro-F1 uses: DeepSPT ND,DM->B  SD->A  CD->C ; ExaTrack Free->B, Confined,Immobile->C (no anomalous state).
Output: figures/benchmark_confusion.png + benchmark/results/summary.json"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = "benchmark/results"; GT = ["Brownian", "Anomalous", "Confined"]


def native_cm(y, p, ncol):
    M = np.zeros((3, ncol)); np.add.at(M, (y, p), 1); return M


def f1_mapped(y, p, mp):
    q = np.array(mp)[p]; M = native_cm(y, q, 3); tp = np.diag(M)
    pr = tp / np.maximum(M.sum(0), 1); rc = tp / np.maximum(M.sum(1), 1)
    return float(np.mean(2 * pr * rc / np.maximum(pr + rc, 1e-9))), float(tp.sum() / M.sum())


def load(method, v):
    s = np.load(f"{A}/sims_v{v}_seed1.npz"); y = s["y"].astype(int); off = s["offsets"]
    if method == "Ours (seq)":
        f = f"{A}/ours_v{v}_test_probs.npy"
        if not os.path.exists(f): return None
        return y, np.load(f).argmax(1), GT, [0, 1, 2]
    if method == "DeepSPT (pretrained)":
        f = f"{A}/deepspt_v{v}.npz"
        if not os.path.exists(f): return None
        return y, np.load(f)["pred"].astype(int), ["ND", "DM", "CD", "SD"], [0, 0, 2, 1]
    if method == "ExaTrack":
        f = f"{A}/exatrack_v{v}_frame_probs.npz"
        if not os.path.exists(f): return None
        d = np.load(f); summ = json.load(open(f"{A}/exatrack_v{v}_summary.json"))
        name = {st["state"]: st["name"] for st in summ["states"]}; cols = ["Immobile", "Confined", "Free"]
        lab = np.array([cols.index(name[k]) for k in range(3)])
        p = lab[d["probs"].argmax(1)]
        yt = np.concatenate([y[off[i]:off[i] + L] for i, L in zip(d["keep"], d["lengths"])])
        return yt, p, cols, [2, 2, 0]


methods = ["Ours (seq)", "DeepSPT (pretrained)", "ExaTrack"]
fig, axs = plt.subplots(len(methods), 2, figsize=(7.0, 2.3 * len(methods)))
plt.rcParams.update({"font.size": 7}); out = {}
for i, m in enumerate(methods):
    for j, v in enumerate([2, 3]):
        ax = axs[i, j]; r = load(m, v)
        if r is None:
            ax.text(.5, .5, f"{m}\nv{v}: pending", ha="center", va="center", transform=ax.transAxes); ax.axis("off"); continue
        y, p, cols, mp = r; M = native_cm(y, p, len(cols)); Mn = M / M.sum(1, keepdims=True)
        f1, acc = f1_mapped(y, p, mp); out[f"{m}|v{v}"] = dict(macro_f1_mapped=f1, acc_mapped=acc, cm_rownorm=Mn.round(3).tolist(), cols=cols, n_frames=int(M.sum()))
        ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for a in range(3):
            for b in range(len(cols)):
                ax.text(b, a, f"{Mn[a, b]:.2f}", ha="center", va="center", fontsize=7, color="w" if Mn[a, b] > .5 else "#222")
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=6.5); ax.set_yticks(range(3)); ax.set_yticklabels(GT, fontsize=6.5)
        ax.set_title(f"{m} — {'old' if v == 2 else 'new'} sims (v{v})\nmapped macro-F1 {f1:.2f}, acc {acc:.2f}", fontsize=7)
fig.supylabel("true state (per frame)", fontsize=7); fig.supxlabel("predicted (each method's own states)", fontsize=7)
fig.tight_layout(); os.makedirs("figures", exist_ok=True)
fig.savefig("figures/benchmark_confusion.png", dpi=250)
json.dump(out, open(f"{A}/summary.json", "w"), indent=1)
for k, v in out.items(): print(f"{k:32s} F1 {v['macro_f1_mapped']:.3f} acc {v['acc_mapped']:.3f}")
