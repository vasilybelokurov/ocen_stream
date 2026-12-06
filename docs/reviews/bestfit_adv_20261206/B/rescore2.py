"""Reviewer B round 2: PM-end sensitivity. Saved particle sets (CMA finals, main_best) + pop1 (one Fardal spray, particles kept
outside the repo and deleted) measured on: new24 (PM fits end 25), hi26 (the stored phi1-26 PM spline fits, same construction as
stream_model_compare.data_vector), v23 (fits end 28, knot 28 dropped). Plus a jackknife on each: drop the last PM knot of both
components (row/col deleted = marginalised). Bank 7. Output: B/rescore2.json, printed table.
Usage: OMP_NUM_THREADS=4 PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/B/rescore2.py SCRATCH_DIR"""
import sys, json, os
from pathlib import Path
import numpy as np
ROOT = Path.cwd(); sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
import chen_vs_fardal_point as CF
import jax, jax.numpy as jnp
from ocen_stream import jaxspray as J, jaxmodel as JM, jaxscore as JS
from ocen_stream.pilots import to_params
B = ROOT/"docs/reviews/bestfit_adv_20261206/B"; SCR = Path(sys.argv[1]); SCR.mkdir(parents=True, exist_ok=True)
G = ROOT/"results/gpu"
# hi26 vector: score_inputs.npz with D_pm* replaced by the stored phi1-26 fits
z = dict(np.load(G/"score_inputs.npz")); F = json.loads((ROOT/"results/plot_data/stream_spline_fit.json").read_text())
for q in ("pmra", "pmdec"):
    f = F[q+"_hi26"]; kn = np.array(f["fit"]["m"]["knots"]); n = kn.size
    z["D_"+q+"_k"] = kn; z["D_"+q] = np.array(f["fit"]["m"]["values"]); z["D_"+q+"_C"] = np.array(f["cov"])[:n, :n]; z["D_"+q+"_W"] = np.array(f["window"])
np.savez(SCR/"score_inputs_hi26.npz", **z)
SI = dict(new24=JS.load(G/"score_inputs.npz"), hi26=JS.load(SCR/"score_inputs_hi26.npz"), v23=JS.load(G/"score_inputs_23knots_hi28fit_20261204.npz"))
for k, s in SI.items():
    print(k, "pmra knots", np.round(np.asarray(s["D"]["pmra_k"]), 2), np.round(np.asarray(s["D"]["pmra"]), 3),
          "pmdec knots", np.round(np.asarray(s["D"]["pmdec_k"]), 2), np.round(np.asarray(s["D"]["pmdec"]), 3), flush=True)

def chi2_drop_last(m, e, si):
    """chi2 with the last pmra and last pmdec knot removed (marginalised)."""
    D = {k: np.asarray(v) for k, v in si["D"].items()}; m, e = np.asarray(m), np.asarray(e); k = D["pk"].size; na = D["pmra_k"].size
    tot = 0.
    for sl, q in ((slice(0, k), "sky_c"), (slice(k, 2*k), "sky_s")):
        tot += np.sum((D[q]-m[sl])**2/(D[q+"e"]**2+e[sl]**2))
    for sl, q in ((slice(2*k, 2*k+na), "pmra"), (slice(2*k+na, None), "pmdec")):
        r = (D[q]-m[sl])[:-1]; C = (D[q+"_C"]+np.diag(e[sl]**2))[:-1, :-1]; tot += r@np.linalg.solve(C, r)
    return float(tot)

def blocks(m, e, si):
    D = {k: np.asarray(v) for k, v in si["D"].items()}; m, e = np.asarray(m), np.asarray(e); k = D["pk"].size; na = D["pmra_k"].size; o = {}
    for sl, q in ((slice(2*k, 2*k+na), "pmra"), (slice(2*k+na, None), "pmdec")):
        r = D[q]-m[sl]; C = D[q+"_C"]+np.diag(e[sl]**2); o[q] = np.round(r*np.linalg.solve(C, r), 1).tolist()
    return o

# pop1 particles (Fardal)
S = json.loads((ROOT/"results/streams/smc_vs_cma_20261204/fardal_pop_rescore_summary.json").read_text())
u1 = np.array(next(r for r in S["report"] if r["label"] == "pop1")["u"])
ht, inp = J.load_host(G/"host_tables.npz"), JM.load_inputs(G/"spray_inputs.npz")
off = json.loads((G/"points.json").read_text())["_epoch_offset"]; trel, keep = JM.schedule(inp, off)
bank = {k: jnp.asarray(v) for k, v in JS.make_bank(len(keep), 8, 7).items()}
CF.OUT = SCR; r = CF.run("fardal", to_params(u1, ht), ht, inp, trel, keep, SI["new24"], SI["v23"], bank, 4)
os.replace(SCR/"fardal.npz", SCR/"pop1.npz"); print("pop1 spray chi2 new24", round(r["chi2_new"], 2), flush=True)
P = ROOT/"results/streams/cma_bestfit_20261205"
sets = dict(fardal_cma=P/"fardal_cma.npz", chen_cma=P/"chen_cma.npz", fardal_main_best=P/"fardal_main_best.npz", pop1=SCR/"pop1.npz")
out = {}
for name, f in sets.items():
    zz = np.load(f); obs = {k: jnp.asarray(zz[k]) for k in ("l", "b", "pmra", "pmdec")}
    for vn, si in SI.items():
        m, e = JS.measure_capped(obs, jnp.asarray(zz["chi"]), jnp.asarray(zz["age"]), si, bank)
        c2 = float(JS.chi2(m, e, si)); jk = chi2_drop_last(m, e, si); bl = blocks(m, e, si)
        out[f"{name}|{vn}"] = dict(chi2=c2, chi2_droplast=jk, pm_blocks=bl, m=np.asarray(m).tolist(), e=np.asarray(e).tolist())
        print(f"{name:17s} {vn:6s} chi2 {c2:7.2f}  drop-last-PM-knot {jk:7.2f}  pmra {bl['pmra']} pmdec {bl['pmdec']}", flush=True)
        (B/"rescore2.json").write_text(json.dumps(out, indent=0))
os.remove(SCR/"pop1.npz"); os.remove(SCR/"score_inputs_hi26.npz")
