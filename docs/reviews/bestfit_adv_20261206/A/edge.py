"""pmra box-edge check (reviewer A, 2026-12-06): chi2 (bank 7, CPU backend) at the CMA best fit with u_pmra moved inside and beyond
the +4 sigma edge (the Evaluator clips to the box, so _models is called directly; diagnostic only, no prior change), and at the
October SMC population best pop1 (new vector 94.56 on report banks) with u_pmra moved to the edge.
Usage: OCEN_BACKEND=cpu OMP_NUM_THREADS=4 OCEN_SPRAY_RECIPE=fardal PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/A/edge.py"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT/"src"))
import jax; jax.config.update("jax_enable_x64", True)
from ocen_stream import pilots as PL
law = os.environ.get("OCEN_SPRAY_RECIPE", "fardal")
S = json.loads((ROOT/f"results/streams/cma_real_20261205/summary_{law}.json").read_text())
best = np.array(S["report"][0]["u"])
pts = {f"best_u5={v}": np.r_[best[:5], v, best[6:]] for v in (0.85, 0.925, best[5], 1.075, 1.15)}
if law == "fardal":
    pop1 = np.array(json.loads((ROOT/"results/streams/smc_vs_cma_20261204/fardal_pop_rescore_summary.json").read_text())["report"][0]["u"])
    pts.update({f"pop1_u5={v}": np.r_[pop1[:5], v, pop1[6:]] for v in (pop1[5], 1.0, 1.15)})
ev = PL.Evaluator(str(ROOT/"results/gpu"), tempfile.mkdtemp())
U = np.array(list(pts.values())); c2, c2l, M, E = ev._models(U, 7)
out = {k: dict(u=u.tolist(), pmra=float(PL.MU[0]+PL.MU_ERR*(8*u[5]-4)), chi2_bank7=float(c), chi2ld=float(l), m=m.tolist(), e=e.tolist())
       for (k, u), c, l, m, e in zip(pts.items(), c2, c2l, M, E)}
for k, r in out.items():
    print(f"{law} {k:28s} pmra {r['pmra']:.4f}  chi2 bank7 {r['chi2_bank7']:.2f}", flush=True)
(Path(__file__).parent/f"edge_{law}.json").write_text(json.dumps(out, indent=0))
