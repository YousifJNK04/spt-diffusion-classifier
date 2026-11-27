"""Per-frame sequence model: dilated 1D-CNN (temporal conv net) followed by a BiGRU.

Input: one track as an (n, 2) array of x, y positions in micrometres.
Output: per-frame probabilities over the simulator's states
(Brownian / Anomalous / Confined, plus Immobile for simulator v4).

Per-frame input channels (scale-free except one):
    dx, dy, |d|      steps / track RMS step (frame 0 gets a zero step)
    x, y             position - track centroid, / track Rg   (wall / boundedness)
    log10 msd1       track-level absolute mobility (noise floor), broadcast
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import simulate as S

K = len(S.STATES)
LMAX = S.LEN_RANGE[1]          # longest track the network sees (longer tracks are chunked)
LMIN = 20                      # shortest track the network was trained on
CH = 6
DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "seq_v3.pt"


def encode(xy):
    d = np.diff(xy, axis=0, prepend=xy[:1])
    rms = np.sqrt(np.mean(np.sum(d[1:] ** 2, 1))) + 1e-9
    c = xy - xy.mean(0); rg = np.sqrt(np.mean(np.sum(c ** 2, 1))) + 1e-9
    return np.column_stack([d / rms, np.linalg.norm(d, axis=1) / rms, c / rg,
                            np.full(len(xy), np.log10(rms ** 2))]).astype(np.float32)


def to_tensors(d):
    """Simulator output dict -> padded (X, Y, lengths); padding labels are -1."""
    off = d["offsets"]; n = len(off) - 1
    X = np.zeros((n, LMAX, CH), np.float32); Y = np.full((n, LMAX), -1, np.int64)
    for i in range(n):
        a, b = off[i], off[i + 1]; X[i, :b - a] = encode(d["xy"][a:b]); Y[i, :b - a] = d["y"][a:b]
    return torch.from_numpy(X), torch.from_numpy(Y), np.diff(off)


class Block(nn.Module):
    """Residual block of two dilated convolutions."""
    def __init__(self, c, dil):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=dil, dilation=dil); self.c2 = nn.Conv1d(c, c, 3, padding=dil, dilation=dil)
        self.n1 = nn.BatchNorm1d(c); self.n2 = nn.BatchNorm1d(c)

    def forward(self, x):
        h = F.gelu(self.n1(self.c1(x))); h = self.n2(self.c2(h)); return F.gelu(x + h)


class Net(nn.Module):
    """1x1 input conv -> 12 dilated residual blocks (receptive field ~250 frames) -> 2-layer BiGRU -> linear head."""
    def __init__(self, c=96):
        super().__init__()
        self.inp = nn.Conv1d(CH, c, 1)
        self.tcn = nn.Sequential(*[Block(c, d) for d in (1, 2, 4, 8, 16, 32, 1, 2, 4, 8, 16, 32)])
        self.gru = nn.GRU(c, c // 2, batch_first=True, bidirectional=True, num_layers=2, dropout=0.1)
        self.out = nn.Linear(c, K)

    def forward(self, x, mask):
        h = self.tcn(self.inp(x.transpose(1, 2)) * mask[:, None]).transpose(1, 2)
        h, _ = self.gru(h); return self.out(h)


def viterbi(P, p_stay=0.97):
    """Sticky-HMM smoothing of per-frame probabilities P (n, K) -> most likely state path."""
    n = len(P); lp = np.log(P + 1e-9); o = (1 - p_stay) / (K - 1)
    lt = np.log(np.full((K, K), o) + np.eye(K) * (p_stay - o))
    dp = lp[0].copy(); bp = np.zeros((n, K), int)
    for i in range(1, n):
        m = dp[:, None] + lt; bp[i] = m.argmax(0); dp = m.max(0) + lp[i]
    path = np.empty(n, int); path[-1] = dp.argmax()
    for i in range(n - 1, 0, -1): path[i - 1] = bp[i, path[i]]
    return path


def metrics(y, p, off, tol=3):
    """Per-frame macro-F1 / accuracy / recall, plus transition detection within +-tol frames
    and false transitions per 100 frames on single-state tracks."""
    M = np.zeros((K, K), int); np.add.at(M, (y, p), 1)
    tp = np.diag(M); pr = tp / np.maximum(M.sum(0), 1); rc = tp / np.maximum(M.sum(1), 1)
    f1 = float(np.mean(2 * pr * rc / np.maximum(pr + rc, 1e-9)))
    hit = nt = fl = fp_ = 0
    for a, b in zip(off[:-1], off[1:]):
        tc = np.flatnonzero(np.diff(y[a:b])); pc = np.flatnonzero(np.diff(p[a:b])); nt += len(tc)
        hit += sum(np.any(np.abs(pc - c) <= tol) for c in tc)
        if len(tc) == 0: fl += len(pc); fp_ += b - a
    return dict(macro_f1=f1, acc=float(tp.sum() / M.sum()), recall=rc.tolist(), cm=M.tolist(),
                trans_hit_pm3=hit / max(nt, 1), false_trans_per100=100 * fl / max(fp_, 1))


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(path=DEFAULT_MODEL, device=None):
    device = device or default_device()
    net = Net().to(device); net.load_state_dict(torch.load(path, map_location=device)); net.eval()
    return net


@torch.no_grad()
def predict_padded(net, X, device=None, batch=512):
    """X: (n_tracks, LMAX, CH) tensor -> (n_tracks, LMAX, K) probabilities."""
    device = device or next(net.parameters()).device
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch].to(device); mb = (xb.abs().sum(-1) > 0).float(); mb[:, 0] = 1
        out.append(F.softmax(net(xb, mb), -1).cpu())
    return torch.cat(out).numpy()


def classify(net, tracks, smooth=True):
    """Classify a list of (n, 2) tracks in micrometres.

    Tracks longer than LMAX are cut into LMAX-frame chunks; chunks shorter than LMIN are skipped.
    Returns a list (one entry per input track) of dicts with per-frame `states` (-1 where not
    classified) and `probs`.
    """
    segs, owner, start = [], [], []
    for k, t in enumerate(tracks):
        t = np.asarray(t, float)[:, :2]
        for i in range(0, len(t), LMAX):
            c = t[i:i + LMAX]
            if len(c) >= LMIN: segs.append(c); owner.append(k); start.append(i)
    results = [dict(states=np.full(len(t), -1), probs=np.full((len(t), K), np.nan)) for t in tracks]
    if not segs:
        return results
    X = np.zeros((len(segs), LMAX, CH), np.float32)
    for i, s in enumerate(segs): X[i, :len(s)] = encode(s)
    P = predict_padded(net, torch.from_numpy(X))
    for i, s in enumerate(segs):
        p = P[i, :len(s)]; st = viterbi(p) if smooth else p.argmax(1)
        r = results[owner[i]]; a = start[i]
        r["states"][a:a + len(s)] = st; r["probs"][a:a + len(s)] = p
    return results
