"""Reviewer B: 1-D slices through the CMA-ES best fits (bank 7, new and old data vectors). Not a profile: other parameters fixed.
Usage: OMP_NUM_THREADS=4 PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/B/slices.py  -> B/slices.json"""
import json, sys, shutil
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
import chen_vs_fardal_point as CF
import jax.numpy as jnp
from ocen_stream import jaxspray as J, jaxmodel as JM, jaxscore as JS
from ocen_stream.pilots import to_params
B = ROOT/"docs/reviews/bestfit_adv_20261206/B"; TMP = B/"tmp_particles"; TMP.mkdir(exist_ok=True); CF.OUT = TMP
G = CF.G; ht, inp = J.load_host(G/"host_tables.npz"), JM.load_inputs(G/"spray_inputs.npz")
off = json.loads((G/"points.json").read_text())["_epoch_offset"]; trel, keep = JM.schedule(inp, off)
bank = {k: jnp.asarray(v) for k, v in JS.make_bank(len(keep), 8, 7).items()}
si, si_old = JS.load(G/"score_inputs.npz"), JS.load(CF.OLD_SI)
U = {law: np.array(next(r for r in json.loads((ROOT/f"results/streams/cma_real_20261205/summary_{law}.json").read_text())["report"]
                        if r["label"].startswith("final1"))["u"]) for law in ("fardal", "chen")}
IDX = dict(angle=0, dist=4, pmra=5, halo_q=8)
TO_U = dict(angle=lambda a: a/50, dist=lambda d: (d-5.28)/0.5, pmra=lambda x: (x+3.25)/(8*0.022)+0.5, halo_q=lambda q: (q-0.65)/0.6)
jobs = [("fardal", None, None), ("chen", None, None),
        ("fardal", "pmra", -3.25), ("chen", "pmra", -3.25), ("chen", "dist", 5.43), ("fardal", "dist", 5.78)]
jobs += [("fardal", "angle", a) for a in (0., 20., 30., 40.)] + [("chen", "angle", a) for a in (10., 20., 30., 40., 50.)]
jobs += [("chen", "halo_q", q) for q in (0.9, 1.0, 1.1)] + [("fardal", "halo_q", q) for q in (1.05, 1.2)]
out = []; outf = B/"slices.json"
for law, par, val in jobs:
    u = U[law].copy()
    if par:
        u[IDX[par]] = TO_U[par](val)
    p = to_params(u, ht); r = CF.run(law, p, ht, inp, trel, keep, si, si_old, bank, 4)
    out.append(dict(law=law, par=par, val=val, params=p, chi2_new=r["chi2_new"], chi2_old=r["chi2_old"], m_new=r["m_new"], e_new=r["e_new"]))
    print(f"{law:6s} {str(par):6s} {str(val):6s} chi2 new {r['chi2_new']:7.2f} old {r['chi2_old']:7.2f}", flush=True)
    outf.write_text(json.dumps(out, indent=1))
shutil.rmtree(TMP)
