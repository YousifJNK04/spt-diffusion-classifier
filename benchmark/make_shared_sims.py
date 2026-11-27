"""Shared test sims for the cross-method benchmark (seed 1, 3000 tracks), v2 (old) or v3 (new).

    python benchmark/make_shared_sims.py 3
"""
import os, sys
from pathlib import Path
import numpy as np
v = sys.argv[1]; os.environ["SPT_SIM_VERSION"] = v
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sptclass import simulate as S
Path("benchmark/results").mkdir(parents=True, exist_ok=True)
d = S.simulate(3000, 1); np.savez_compressed(f"benchmark/results/sims_v{v}_seed1.npz", **d)
print(v, len(d["y"]))
