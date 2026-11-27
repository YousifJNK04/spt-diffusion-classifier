"""v2 per-frame features: multi-scale sliding windows (numpy only, no scipy/sklearn).

For every frame i and window size w in SCALES, take the w-frame window around i
(shifted inward at track ends; whole track if L < w) and compute:
    log_msd1      log10 mean squared step                     (absolute mobility)
    log_rg        log10 radius of gyration                    (absolute extent)
    r_msd2, r_msd4, r_msdh   MSD(lag)/MSD(1)                  (curvature: confined plateau)
    slope         log-log MSD slope lag1 -> lag w//3          (alpha-like)
    vacf1, vacf2  step autocorrelation lag 1, 2               (fBm anti-correlation)
    rg_norm       Rg^2 / (w * MSD1)                           (extent vs free expectation)
    maxd_norm     max dist from centroid / sqrt(MSD1)
    aspher        gyration-tensor asphericity
    straight      net / path
    kurt          <d^4>/<d^2>^2 of step lengths
    edge_frac     fraction of points beyond 0.8 * max radius  (wall pile-up)
Plus per-track context: log10 track length, whole-track log_msd1.

Short windows see local step statistics (anomalous anti-correlation); long ones
see the wall (confined plateau, edge pile-up). Scale-free ratios make the model
robust to D; absolute log_msd1/log_rg let it use the noise floor (sigma ~30 nm).
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

SCALES = (7, 15, 31, 61)
PER_SCALE = ["log_msd1", "log_rg", "r_msd2", "r_msd4", "r_msdh", "slope",
             "vacf1", "vacf2", "rg_norm", "maxd_norm", "aspher", "straight",
             "kurt", "edge_frac", "slope_long", "cdrift", "rmax_rg"]
FEATURE_NAMES = [f"{n}_w{w}" for w in SCALES for n in PER_SCALE] + ["log_len", "trk_log_msd1"]
EPS = 1e-12


def _window_feats(W):
    """W: (n_win, w, 2) windows -> (n_win, len(PER_SCALE))."""
    n, w, _ = W.shape
    d = np.diff(W, axis=1)                               # (n, w-1, 2)
    d2 = np.sum(d * d, -1)
    msd1 = d2.mean(1) + EPS

    def msd(l):
        l = min(l, w - 1)
        dd = W[:, l:] - W[:, :-l]
        return np.sum(dd * dd, -1).mean(1) + EPS

    lh = max(2, w // 3)
    m2, m4, mh = msd(2), msd(4), msd(lh)
    slope = np.log(mh / msd1) / np.log(min(lh, w - 1))

    def vacf(l):
        if d.shape[1] <= l:
            return np.zeros(n)
        return np.sum(d[:, l:] * d[:, :-l], -1).mean(1) / msd1

    c = W - W.mean(1, keepdims=True)
    r2 = np.sum(c * c, -1)
    rg2 = r2.mean(1) + EPS
    Txx = (c[..., 0] ** 2).mean(1); Tyy = (c[..., 1] ** 2).mean(1)
    Txy = (c[..., 0] * c[..., 1]).mean(1)
    tr = Txx + Tyy; det = Txx * Tyy - Txy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    aspher = (l1 - l2) ** 2 / (l1 + l2 + EPS) ** 2
    rmax = np.sqrt(r2.max(1)) + EPS
    net = np.linalg.norm(W[:, -1] - W[:, 0], axis=-1)
    path = np.sqrt(d2).sum(1) + EPS
    kurt = (d2 ** 2).mean(1) / msd1 ** 2
    edge = (np.sqrt(r2) > 0.8 * rmax[:, None]).mean(1)
    # confined vs fBm: long-lag MSD growth, centroid drift between halves, bounded-disk shape
    ls, ll = max(1, w // 6), max(2, w // 2)
    slope_long = np.log(msd(ll) / msd(ls)) / np.log(max(ll / ls, 1.5))
    h = w // 2
    cdrift = np.linalg.norm(W[:, :h].mean(1) - W[:, h:].mean(1), axis=-1) / np.sqrt(rg2)
    rmax_rg = rmax / np.sqrt(rg2)

    return np.stack([
        np.log10(msd1), 0.5 * np.log10(rg2), m2 / msd1, m4 / msd1, mh / msd1, slope,
        vacf(1), vacf(2), rg2 / (w * msd1), rmax / np.sqrt(msd1), aspher, net / path,
        kurt, edge, slope_long, cdrift, rmax_rg], 1)


def track_features(xy):
    """xy: (L, 2) in um -> (L, n_features) float32, one row per frame."""
    xy = np.asarray(xy, float)
    L = len(xy)
    cols = []
    for w in SCALES:
        we = min(w, L)
        F = _window_feats(swv(xy, (we, 2))[:, 0])        # (L-we+1, F)
        start = np.clip(np.arange(L) - we // 2, 0, L - we)
        cols.append(F[start])
    d = np.diff(xy, axis=0)
    ctx = np.column_stack([np.full(L, np.log10(L)),
                           np.full(L, np.log10(np.sum(d * d, 1).mean() + EPS))])
    return np.hstack(cols + [ctx]).astype(np.float32)


def featurize_concat(xy, offsets):
    """Concatenated tracks (as returned by sptclass.simulate.simulate) -> (N_frames, F)."""
    return np.vstack([track_features(xy[a:b]) for a, b in zip(offsets[:-1], offsets[1:])])
