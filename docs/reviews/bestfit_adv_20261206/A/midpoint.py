"""Round 3 (reviewer A): is the straight-line barrier between Fardal final1 (angle 9.5) and pop1 (29.2) lower off the line? At the
line midpoint (chi2 108.7, angle 19.3) vary u_pmra and u_dist by +-0.05 / +-0.1 (6 models, bank 7, CPU).
Usage: OCEN_BACKEND=cpu OMP_NUM_THREADS=4 OCEN_SPRAY_RECIPE=fardal PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/A/midpoint.py"""
import json, sys, tempfile, shutil
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT/"src"))
import jax; jax.config.update("jax_enable_x64", True)
from ocen_stream import pilots as PL
mid = np.array(json.loads((Path(__file__).parent/"lines_fardal.json").read_text())["final1->pop1 t=0.5"]["u"])
pts = {}
for i, nm in ((5, "pmra"), (4, "dist")):
    for d in (-0.1, -0.05, 0.05):
        u = mid.copy(); u[i] = np.clip(u[i]+d, 0, 1); pts[f"mid {nm} {d:+.2f}"] = u
tmp = tempfile.mkdtemp(); ev = PL.Evaluator(str(ROOT/"results/gpu"), tmp); c2 = ev._models(np.array(list(pts.values())), 7)[0]
out = {k: dict(u=u.tolist(), params=PL.to_params(u, ev.ht), chi2_bank7=float(c)) for (k, u), c in zip(pts.items(), c2)}
for k, r in out.items():
    print(f"{k:18s} chi2 {r['chi2_bank7']:8.2f}  pmra {r['params']['pmra']:.3f} dist {r['params']['dist']:.3f}", flush=True)
(Path(__file__).parent/"midpoint_fardal.json").write_text(json.dumps(out, indent=0)); shutil.rmtree(tmp)
