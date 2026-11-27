"""Run the pretrained DeepSPT 2D ensemble on the shared test sims.

    python benchmark/run_deepspt.py benchmark/results/sims_v3_seed1.npz benchmark/results/deepspt_v3.npz

Requires the DeepSPT source (deepspt_src, Kaestel-Hansen et al.) on the path and its pretrained
2D weights in mlruns/3; neither is redistributed here. Optional deps of DeepSPT that are not
needed for inference (probfit, iminuit, pomegranate) are stubbed out.
DeepSPT classes: 0 ND (normal), 1 DM (directed), 2 CD (confined), 3 SD (subdiffusive)."""
import sys, types

def _ga(n):
    if n.startswith('__'): raise AttributeError(n)
    return object

for m in ("probfit", "iminuit", "pomegranate"):
    mod = types.ModuleType(m); mod.__getattr__ = _ga; sys.modules[m] = mod
import pickle, time, numpy as np, torch
from deepspt_src import add_features, find_models_for_from_path, run_temporalsegmentation
src, out = sys.argv[1], sys.argv[2]
d = np.load(src); off = d["offsets"]
X = [d["xy"][a:b].astype(float) for a, b in zip(off[:-1], off[1:])]
X = [x - x[0] for x in X]
Xf = add_features(X, ["XYZ", "SL", "DP"]); yd = [np.ones(len(x)) * 0.5 for x in Xf]
models = find_models_for_from_path("mlruns/3"); print("members", len(models), flush=True)
t0 = time.time(); tmp = out.replace(".npz", "")
run_temporalsegmentation(models, Xf, yd, use_mlflow=False, dir_name="", device="cuda", dim=2, min_max_len=601,
                         X_padtoken=0, y_padtoken=10, batch_size=32, rerun_segmentaion=True,
                         savename_score=tmp + "_score.pkl", savename_pred=tmp + "_pred.pkl", use_temperature=True)
pred = pickle.load(open(tmp + "_pred.pkl", "rb"))
np.savez_compressed(out, pred=np.concatenate([np.asarray(p).ravel() for p in pred]).astype(np.int8), y=d["y"], offsets=off)
print(f"done {time.time()-t0:.0f}s")
