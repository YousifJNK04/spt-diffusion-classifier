"""Train the 1D-CNN + BiGRU sequence model on simulated tracks.

    python scripts/train_seq.py N_TRAIN N_TEST EPOCHS [OUT_DIR] [--fresh]

--fresh: a NEW set of N_TRAIN simulated tracks every epoch (parallel CPU workers,
seeds 1000+), so the network never sees a track twice. The best epoch is picked on a
separate validation set (seed 2); the test set (seed 1) is only used at the end.
The released model was trained with: 100000 3000 20 --fresh (SPT_SIM_VERSION=3).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sptclass import simulate as S
from sptclass.model import Net, to_tensors, viterbi, metrics, predict_padded, default_device, K

N_TR, N_TE, EPOCHS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
FRESH = "--fresh" in sys.argv; _pos = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = Path(_pos[3] if len(_pos) > 3 else "results/seq"); OUT.mkdir(parents=True, exist_ok=True)
dev = default_device()
torch.manual_seed(0)


def _make(args):
    n, seed = args
    X, Y, _ = to_tensors(S.simulate(n, seed)); return X.numpy(), Y.numpy()


def fresh_async(pool, ep, nw=6):
    return pool.map_async(_make, [(N_TR // nw, 1000 + ep * nw + k) for k in range(nw)])


def collect(res):
    parts = res.get(); return torch.from_numpy(np.concatenate([a for a, _ in parts])), torch.from_numpy(np.concatenate([b for _, b in parts]))


def main():
    import multiprocessing as mp
    t0 = time.time()
    pool = mp.Pool(6) if FRESH else None
    if FRESH:
        Xtr, Ytr = collect(fresh_async(pool, 0)); nxt = fresh_async(pool, 1)
    else:
        Xtr, Ytr, _ = to_tensors(S.simulate(N_TR, 0))
    dte = S.simulate(N_TE, 1); Xte, Yte, Lte = to_tensors(dte)
    dva = S.simulate(N_TE, 2); Xva, Yva, Lva = to_tensors(dva)
    print(f"sims+encode {time.time()-t0:.0f}s; train {N_TR} tracks, test {N_TE}, device {dev}", flush=True)

    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    BS = min(256, N_TR); steps = EPOCHS * max(N_TR // BS, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)

    def predict(X):
        net.eval(); P = predict_padded(net, X, dev); net.train(); return P

    log = []; best = -1
    for ep in range(EPOCHS):
        if FRESH and ep > 0:
            Xtr, Ytr = collect(nxt)
            if ep + 1 < EPOCHS: nxt = fresh_async(pool, ep + 1)
        ntr = len(Xtr); perm = torch.randperm(ntr); tl = 0
        for i in range(0, ntr - BS + 1, BS):
            idx = perm[i:i + BS]; xb, yb = Xtr[idx].to(dev), Ytr[idx].to(dev)
            mb = (yb >= 0).float()
            loss = F.cross_entropy(net(xb, mb).reshape(-1, K), yb.reshape(-1), ignore_index=-1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item()
        P = predict(Xva); raw = np.concatenate([P[i, :l].argmax(1) for i, l in enumerate(Lva)])
        m = metrics(dva["y"].astype(int), raw, dva["offsets"])
        log.append((ep, tl / max(ntr // BS, 1), m["macro_f1"]))
        if m["macro_f1"] > best:
            best = m["macro_f1"]; torch.save(net.state_dict(), OUT / "seq_model.pt")
        print(f"ep {ep+1}/{EPOCHS} loss {log[-1][1]:.4f} val macroF1 {m['macro_f1']:.3f} (best {best:.3f}) ({time.time()-t0:.0f}s)", flush=True)

    net.load_state_dict(torch.load(OUT / "seq_model.pt"))
    P = predict(Xte); y = dte["y"].astype(int); off = dte["offsets"]
    raw = np.concatenate([P[i, :l].argmax(1) for i, l in enumerate(Lte)])
    hmm = np.concatenate([viterbi(P[i, :l]) for i, l in enumerate(Lte)])
    res = {"raw": metrics(y, raw, off), "hmm": metrics(y, hmm, off), "train_log": log,
           "n_train": N_TR, "n_test": N_TE, "epochs": EPOCHS, "sim_version": S.SIMV}
    Lf = np.repeat(Lte, Lte); bins = [20, 30, 50, 80, 120, 201]
    res["acc_by_length"] = dict(bins=bins, acc=[float(np.mean(raw[(Lf >= a) & (Lf < b)] == y[(Lf >= a) & (Lf < b)])) for a, b in zip(bins[:-1], bins[1:])])
    json.dump(res, open(OUT / "metrics.json", "w"), indent=1)
    np.save(OUT / "test_probs.npy", np.concatenate([P[i, :l] for i, l in enumerate(Lte)]))
    for t in ["raw", "hmm"]:
        r = res[t]; print(f"{t}: macroF1={r['macro_f1']:.3f} acc={r['acc']:.3f} recall={np.round(r['recall'],3)} "
                          f"trans-hit={r['trans_hit_pm3']:.2f} false/100={r['false_trans_per100']:.2f}")

    fig, ax = plt.subplots(figsize=(5, 4.3)); M = np.array(res["raw"]["cm"], float); Mn = M / np.maximum(M.sum(1, keepdims=True), 1)
    ax.imshow(Mn, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K): ax.text(j, i, f"{Mn[i,j]:.2f}", ha="center", va="center", color="w" if Mn[i, j] > .5 else "k")
    ax.set_xticks(range(K)); ax.set_xticklabels(S.STATES); ax.set_yticks(range(K)); ax.set_yticklabels(S.STATES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Sequence model, per-frame\nmacro-F1 {res['raw']['macro_f1']:.2f}")
    fig.tight_layout(); fig.savefig(OUT / "confusion.png", dpi=150)


if __name__ == "__main__":
    main()
