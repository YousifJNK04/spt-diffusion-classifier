"""Simulator: multi-state 2D single-particle tracks with transitions and per-frame ground truth.

States (per frame):
    0 Brownian   free diffusion, D
    1 Anomalous  fBm sub-diffusion, alpha in [0.2, 0.7], NO wall
    2 Confined   Brownian inside a reflecting circular corral (R 30-250 nm in v3)
                 (corral centred where the particle is when it enters the state)

Calibration matches our TIRF setup: dt = 30 ms, localisation error sigma ~ 30 nm.
sigma is drawn per track from SIGMA_NM so the model is robust to dim/bright spots.

Each track: 1-3 segments (PURE_FRAC are single-state), segment lengths geometric
with mean DWELL_MEAN frames, consecutive segments always change state.
Positions are continuous across transitions.

Usage:  python -m sptclass.simulate N_TRACKS OUT.npz [seed]
Output npz: xy (concatenated, um), y (per-frame state), track_id, offsets,
            plus per-segment meta (D, alpha, R, sigma).
"""
import sys
import numpy as np
from fbm import fgn

DT = 0.03
SIGMA_NM = (15.0, 45.0)
D_RANGE = (0.02, 0.5)          # um^2/s, log-uniform (real D_free ~0.16 at 30 ms);
                               # below ~0.02 the 30 ms step (<50 nm) drowns in sigma=30 nm
ALPHA = (0.2, 0.7)
R_UM = (0.10, 0.60)
LEN_RANGE = (20, 200)          # frames, log-uniform
PURE_FRAC = 0.35
DWELL_MEAN = 40                # frames
MIN_SEG = 15
SUBSTEPS = 10                  # confined: substeps per frame for wall reflection
STATES = ["Brownian", "Anomalous", "Confined"]
MAX_SEGS = 3
R_LOG = False

# Simulator versions. v2: corrals 0.1-0.6 um, up to 3 segments.
# v3 (default, used for the released model): smaller corrals and more stable states.
# Select with env SPT_SIM_VERSION (default 3): R 30-250 nm log-uniform (ExaTrack paper: 150-200 nm),
# min segment 30 fr, mean dwell 80 fr, at most 2 segments per track.
import os as _os
SIMV = int(_os.environ.get("SPT_SIM_VERSION", "3"))
if SIMV >= 3:
    R_UM = (0.03, 0.25); R_LOG = True
    MIN_SEG = 30; DWELL_MEAN = 80; MAX_SEGS = 2
# v4 = v3 + explicit Immobile state (D 0.0005-0.003 um^2/s: steps << sigma, i.e. what ExaTrack calls Immobile).
D_IMMOBILE = (0.0005, 0.003)
if SIMV >= 4:
    STATES = STATES + ["Immobile"]


def _logu(rng, lo, hi, n=None):
    return np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def seg_brownian(rng, n, D):
    return rng.normal(0, np.sqrt(2 * D * DT), size=(n, 2)).cumsum(0)


def seg_anomalous(rng, n, D, alpha):
    """fBm scaled so MSD(dt) = 4 D dt (same 1-step mobility as Brownian);
    only the curvature MSD ~ t^alpha differs (no magnitude shortcut)."""
    H = alpha / 2.0
    inc = np.stack([fgn(n=n, hurst=H, length=n) for _ in range(2)], 1)   # unit var per step
    return (np.sqrt(2 * D * DT) * inc).cumsum(0)


def seg_confined(rng, n, D, R, start_r=None):
    """Reflecting disk of radius R centred at origin; start position inside."""
    s = np.sqrt(2 * D * DT / SUBSTEPS)
    p = np.zeros(2) if start_r is None else start_r
    out = np.empty((n, 2))
    steps = rng.normal(0, s, size=(n, SUBSTEPS, 2))
    for i in range(n):
        for k in range(SUBSTEPS):
            q = p + steps[i, k]
            r = np.hypot(*q)
            if r > R:                      # specular radial reflection
                q = q * ((2 * R - r) / r) if r < 2 * R else p
            p = q
        out[i] = p
    return out


def make_track(rng):
    L = int(np.clip(_logu(rng, *LEN_RANGE), *LEN_RANGE))
    sigma = rng.uniform(*SIGMA_NM) / 1000.0
    # segment lengths
    if rng.random() < PURE_FRAC or L < 2 * MIN_SEG:
        segs = [L]
    else:
        segs, left = [], L
        while left > 0 and len(segs) < MAX_SEGS:
            d = max(MIN_SEG, int(rng.geometric(1.0 / DWELL_MEAN)))
            d = min(d, left)
            if left - d < MIN_SEG:
                d = left
            segs.append(d); left -= d
        if left > 0:
            segs[-1] += left
    states, prev = [], -1
    for _ in segs:
        s = rng.integers(len(STATES))
        while s == prev:
            s = rng.integers(len(STATES))
        states.append(int(s)); prev = s

    pos = np.zeros(2); xs, ys, meta = [], [], []
    for n, s in zip(segs, states):
        D = _logu(rng, *D_RANGE)
        a = R = np.nan
        if s == 3:
            D = _logu(rng, *D_IMMOBILE); seg = seg_brownian(rng, n, D)
        elif s == 0:
            seg = seg_brownian(rng, n, D)
        elif s == 1:
            a = rng.uniform(*ALPHA); seg = seg_anomalous(rng, n, D, a)
        else:
            # identifiability: corral must be reachable within the segment
            r_hi = min(R_UM[1], 0.8 * np.sqrt(4 * D * n * DT))
            hi = max(r_hi, R_UM[0] * 1.01)
            R = _logu(rng, R_UM[0], hi) if R_LOG else rng.uniform(R_UM[0], hi)
            # enter corral at a random interior point so the wall is not always equidistant
            r0 = R * np.sqrt(rng.random()) * np.array([np.cos(t := rng.uniform(0, 2*np.pi)), np.sin(t)])
            seg = seg_confined(rng, n, D, R, start_r=r0) - r0
        seg = seg + pos
        pos = seg[-1].copy()
        xs.append(seg); ys += [s] * n
        meta.append((s, n, D, a, R, sigma))
    xy = np.vstack(xs) + rng.normal(0, sigma, size=(L, 2))
    return xy, np.array(ys, np.int8), meta


def simulate(n_tracks, seed=0):
    rng = np.random.default_rng(seed); np.random.seed(seed)
    XY, Y, TID, META = [], [], [], []
    for t in range(n_tracks):
        xy, y, meta = make_track(rng)
        XY.append(xy); Y.append(y); TID.append(np.full(len(y), t, np.int32))
        META += [(t,) + m for m in meta]
    offsets = np.cumsum([0] + [len(y) for y in Y])
    return dict(xy=np.vstack(XY).astype(np.float32), y=np.concatenate(Y),
                track_id=np.concatenate(TID), offsets=offsets,
                seg_meta=np.array(META, dtype=float),   # t,state,n,D,alpha,R,sigma
                dt=DT)


if __name__ == "__main__":
    n = int(sys.argv[1]); out = sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    d = simulate(n, seed)
    np.savez_compressed(out, **d)
    y = d["y"]
    print(f"{n} tracks, {len(y)} frames; frame share "
          + ", ".join(f"{STATES[k]} {np.mean(y == k):.1%}" for k in range(len(STATES))))
