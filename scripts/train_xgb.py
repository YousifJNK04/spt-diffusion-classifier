"""Feature-based baseline: XGBoost per-frame classifier (Brownian / Anomalous / Confined) + sticky-HMM.

    python scripts/train_xgb.py N_TRAIN N_TEST [OUT_DIR]

Train and test sets are simulated independently (different seeds) by sptclass.simulate.
XGBoost (GPU, CPU fallback) on sptclass.features; then a sticky-HMM Viterbi pass over the per-frame
probabilities (P_STAY) removes single-frame flicker. Metrics are numpy-only.

Outputs in OUT_DIR: model.json, report.md, metrics.json, confusion.png,
acc_by_length.png, example_tracks.png
"""
import json, sys, time
from pathlib import Path
import numpy as np
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sptclass import simulate as S
from sptclass.features import featurize_concat, FEATURE_NAMES

N_TR, N_TE = int(sys.argv[1]), int(sys.argv[2])
OUT = Path(sys.argv[3] if len(sys.argv) > 3 else "results/xgb"); OUT.mkdir(parents=True, exist_ok=True)
K = 3; NAMES = S.STATES; P_STAY = 0.97
COL = ["#4C78A8", "#F58518", "#54A24B"]


def build(n, seed):
    t = time.time(); d = S.simulate(n, seed)
    X = featurize_concat(d["xy"], d["offsets"])
    print(f"  seed {seed}: {n} tracks, {len(X)} frames ({time.time()-t:.0f}s)", flush=True)
    return d, X


def viterbi(P, p_stay=P_STAY):
    n = len(P); lp = np.log(P + 1e-9)
    lt = np.log(np.full((K, K), (1 - p_stay) / (K - 1)) + np.eye(K) * (p_stay - (1 - p_stay) / (K - 1)))
    dp = lp[0].copy(); bp = np.zeros((n, K), int)
    for i in range(1, n):
        m = dp[:, None] + lt; bp[i] = m.argmax(0); dp = m.max(0) + lp[i]
    path = np.empty(n, int); path[-1] = dp.argmax()
    for i in range(n - 1, 0, -1): path[i - 1] = bp[i, path[i]]
    return path


def cm(y, p):
    M = np.zeros((K, K), int); np.add.at(M, (y, p), 1); return M


def macro_f1(M):
    tp = np.diag(M); prec = tp / np.maximum(M.sum(0), 1); rec = tp / np.maximum(M.sum(1), 1)
    return float(np.mean(2 * prec * rec / np.maximum(prec + rec, 1e-9))), rec, prec


def transitions(y_true, y_pred, offsets, tol=3):
    hit = n_true = false = frames_pure = 0
    for a, b in zip(offsets[:-1], offsets[1:]):
        t, p = y_true[a:b], y_pred[a:b]
        tc = np.flatnonzero(np.diff(t)) ; pc = np.flatnonzero(np.diff(p))
        n_true += len(tc)
        hit += sum(np.any(np.abs(pc - c) <= tol) for c in tc)
        if len(tc) == 0: false += len(pc); frames_pure += b - a
    return hit / max(n_true, 1), 100 * false / max(frames_pure, 1)


print("simulating + featurizing"); dtr, Xtr = build(N_TR, 0); dte, Xte = build(N_TE, 1)
ytr, yte = dtr["y"].astype(int), dte["y"].astype(int)

params = dict(n_estimators=800, max_depth=8, learning_rate=0.08, subsample=0.8,
              colsample_bytree=0.8, min_child_weight=5, objective="multi:softprob",
              num_class=K, tree_method="gpu_hist", predictor="gpu_predictor", eval_metric="mlogloss")
t = time.time()
try:
    clf = xgb.XGBClassifier(**params); clf.fit(Xtr, ytr)
except Exception as e:
    print("GPU failed, CPU fallback:", e)
    params.update(tree_method="hist", predictor="auto"); clf = xgb.XGBClassifier(**params); clf.fit(Xtr, ytr)
print(f"trained in {time.time()-t:.0f}s"); clf.get_booster().save_model(str(OUT / "model.json"))

P = clf.predict_proba(Xte); raw = P.argmax(1)
off = dte["offsets"]
smooth = np.concatenate([viterbi(P[a:b]) for a, b in zip(off[:-1], off[1:])])

res = {}
for tag, pred in [("raw", raw), ("hmm", smooth)]:
    M = cm(yte, pred); f1, rec, prec = macro_f1(M)
    th, fpr = transitions(yte, pred, off)
    res[tag] = dict(macro_f1=f1, acc=float(np.trace(M) / M.sum()), recall=rec.tolist(),
                    precision=prec.tolist(), cm=M.tolist(), trans_hit_pm3=th, false_trans_per100=fpr)
    print(f"{tag}: macroF1={f1:.3f} acc={res[tag]['acc']:.3f} recall={np.round(rec,3)} "
          f"trans-hit(±3)={th:.2f} false/100fr(pure)={fpr:.2f}")

# accuracy by track length (hmm)
L = np.diff(off); Lf = np.repeat(L, L)
bins = [20, 30, 50, 80, 120, 201]
acc_len = [float(np.mean(smooth[(Lf >= lo) & (Lf < hi)] == yte[(Lf >= lo) & (Lf < hi)])) for lo, hi in zip(bins[:-1], bins[1:])]
res["acc_by_length"] = dict(bins=bins, acc=acc_len)
# accuracy by sigma (hmm)
sig_tr = dte["seg_meta"][np.unique(dte["seg_meta"][:, 0], return_index=True)[1], 6] * 1000
Sf = np.repeat(sig_tr, L); sb = [15, 25, 35, 45.01]
res["acc_by_sigma"] = dict(bins=sb, acc=[float(np.mean(smooth[(Sf >= a) & (Sf < b)] == yte[(Sf >= a) & (Sf < b)])) for a, b in zip(sb[:-1], sb[1:])])
res.update(n_train=N_TR, n_test=N_TE, frames_train=int(len(ytr)), frames_test=int(len(yte)),
           dt=S.DT, sigma_nm=S.SIGMA_NM, D=S.D_RANGE, alpha=S.ALPHA, R_um=S.R_UM)
json.dump(res, open(OUT / "metrics.json", "w"), indent=1)

# ---- figures
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, tag in zip(axs, ["raw", "hmm"]):
    M = np.array(res[tag]["cm"], float); Mn = M / M.sum(1, keepdims=True)
    ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{Mn[i,j]:.2f}", ha="center", va="center", color="w" if Mn[i, j] > .5 else "k")
    ax.set_xticks(range(K)); ax.set_xticklabels(NAMES); ax.set_yticks(range(K)); ax.set_yticklabels(NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{'per-frame' if tag=='raw' else 'per-frame + HMM smoothing'}\nmacro-F1 {res[tag]['macro_f1']:.2f}")
fig.suptitle(f"Sim test set (dt=30 ms, σ=15–45 nm, with transitions), {N_TE} tracks")
fig.tight_layout(); fig.savefig(OUT / "confusion.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot([(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])], acc_len, "o-")
ax.set_xlabel("track length (frames)"); ax.set_ylabel("per-frame accuracy"); ax.set_ylim(0, 1); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "acc_by_length.png", dpi=150); plt.close(fig)

# example tracks with transitions
rng = np.random.default_rng(3); multi = [i for i in range(N_TE) if len(np.unique(yte[off[i]:off[i+1]])) > 1 and L[i] > 80]
fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
for k, i in enumerate(rng.choice(multi, 3, replace=False)):
    a, b = off[i], off[i + 1]; xy = dte["xy"][a:b]
    for s in range(K):
        m = yte[a:b] == s; axs[0, k].scatter(xy[m, 0], xy[m, 1], s=6, c=COL[s], label=NAMES[s])
    axs[0, k].plot(xy[:, 0], xy[:, 1], c="k", lw=.3); axs[0, k].set_aspect("equal"); axs[0, k].set_title(f"track {i} (ground truth)")
    axs[1, k].step(range(b - a), yte[a:b], c="k", lw=2, label="true"); axs[1, k].step(range(b - a), smooth[a:b] + .06, c="r", lw=1.2, label="pred (HMM)")
    axs[1, k].set_yticks(range(K)); axs[1, k].set_yticklabels(NAMES); axs[1, k].set_xlabel("frame")
axs[0, 0].legend(fontsize=7, markerscale=2); axs[1, 0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "example_tracks.png", dpi=130); plt.close(fig)

imp = clf.feature_importances_; top = np.argsort(imp)[::-1][:15]
with open(OUT / "report.md", "w", encoding="utf-8") as f:
    f.write(f"# XGBoost per-frame classifier\n\ntrain {N_TR} tracks ({len(ytr)} frames), test {N_TE} tracks ({len(yte)} frames), "
            f"independent seeds. dt={S.DT}s, σ={S.SIGMA_NM} nm, D={S.D_RANGE}, α={S.ALPHA}, R={S.R_UM} µm.\n\n")
    for tag in ["raw", "hmm"]:
        r = res[tag]; f.write(f"**{tag}**: macro-F1 {r['macro_f1']:.3f}, acc {r['acc']:.3f}, recall "
                             + ", ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, r["recall"]))
                             + f"; transitions detected ±3 fr {r['trans_hit_pm3']:.2f}; false transitions/100 fr on pure tracks {r['false_trans_per100']:.2f}\n\n")
    f.write("acc by length: " + ", ".join(f"{a}-{b}: {v:.2f}" for a, b, v in zip(bins[:-1], bins[1:], acc_len)) + "\n\n")
    f.write("acc by σ: " + ", ".join(f"{a}-{b:.0f} nm: {v:.2f}" for a, b, v in zip(sb[:-1], sb[1:], res['acc_by_sigma']['acc'])) + "\n\n")
    f.write("top features: " + ", ".join(f"{FEATURE_NAMES[i]} ({imp[i]:.3f})" for i in top) + "\n")
print("wrote", OUT)
