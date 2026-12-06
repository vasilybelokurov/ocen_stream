"""Correlated moves (reviewer A, round 2): chi2 (bank 7, CPU) along straight lines in u between CMA final1 and other good points,
to test B's 'narrow ridge' reading of 1-D slices. Fardal: final1 -> final2 (pre2), final1 -> pop1 (October basin, new-vector 94.6).
Chen: final1 -> final3 (pre9), final1 -> pop1. t = 0.25, 0.5, 0.75 (endpoints known).
Usage: OCEN_BACKEND=cpu OMP_NUM_THREADS=4 OCEN_SPRAY_RECIPE=fardal|chen PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/A/lines.py"""
import json, os, sys, tempfile, shutil
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT/"src"))
import jax; jax.config.update("jax_enable_x64", True)
from ocen_stream import pilots as PL
law = os.environ.get("OCEN_SPRAY_RECIPE", "fardal")
S = json.loads((ROOT/f"results/streams/cma_real_20261205/summary_{law}.json").read_text()); rep = S["report"]
f1 = np.array(rep[0]["u"]); other = np.array(rep[1]["u"] if law == "fardal" else rep[2]["u"])
pop1 = np.array(json.loads((ROOT/"results/streams/smc_vs_cma_20261204/fardal_pop_rescore_summary.json").read_text())["report"][0]["u"])
pts = {}
for nm, b in (("final1->" + ("final2" if law == "fardal" else "final3"), other), ("final1->pop1", pop1)):
    for t in (0.25, 0.5, 0.75):
        pts[f"{nm} t={t}"] = f1+t*(b-f1)
tmp = tempfile.mkdtemp(); ev = PL.Evaluator(str(ROOT/"results/gpu"), tmp)
U = np.array(list(pts.values())); c2, c2l, M, E = ev._models(U, 7)
out = {}
for (k, u), c in zip(pts.items(), c2):
    p = PL.to_params(u, ev.ht); out[k] = dict(u=u.tolist(), params=p, chi2_bank7=float(c))
    print(f"{law} {k:24s} chi2 {c:8.2f}  " + " ".join(f"{q} {p[q]:.3f}" for q in PL.NAMES), flush=True)
(Path(__file__).parent/f"lines_{law}.json").write_text(json.dumps(out, indent=0)); shutil.rmtree(tmp)
