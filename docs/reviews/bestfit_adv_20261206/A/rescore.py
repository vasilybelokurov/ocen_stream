"""Rescore saved particle sets (CMA best fits and main_best, both laws) on the old (25), intermediate (23) and new (24) data vectors,
over many score banks; per-block chi2, model-error share, logdet term. No spray: measurement only."""
import sys, json, numpy as np
from pathlib import Path; ROOT = str(Path(__file__).resolve().parents[4]); sys.path.insert(0, ROOT+"/src")
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from ocen_stream import jaxscore as JS
G = ROOT+"/results/gpu/"; P = ROOT+"/results/streams/cma_bestfit_20261205/"
SI = {"old25": JS.load(G+"score_inputs_25knots_20261204.npz"), "v23": JS.load(G+"score_inputs_23knots_hi28fit_20261204.npz"),
      "new24": JS.load(G+"score_inputs.npz")}
BANKS = {"old25": [7, 100, 101, 102], "v23": [7], "new24": [7, 100, 101, 102]}   # ~37 s per measurement on 4 threads
def blocks(m, e, si):
    D = {k: np.asarray(v) for k, v in si["D"].items()}; k = D["pk"].size; na = D["pmra_k"].size; m, e = np.asarray(m), np.asarray(e); out = {}
    for nm, sl, d, de in (("c", slice(0, k), D["sky_c"], D["sky_ce"]), ("s", slice(k, 2*k), D["sky_s"], D["sky_se"])):
        out[nm] = float(np.nansum((d-m[sl])**2/(de**2+e[sl]**2))); out[nm+"_modfrac"] = float(np.nanmean(e[sl]**2/(de**2+e[sl]**2)))
        out[nm+"_nodelerr"] = float(np.nansum((d-m[sl])**2/de**2))
    for nm, sl in (("pmra", slice(2*k, 2*k+na)), ("pmdec", slice(2*k+na, None))):
        r = D[nm]-m[sl]; C = D[nm+"_C"]+np.diag(e[sl]**2); out[nm] = float(r@np.linalg.solve(C, r)); out[nm+"_nodelerr"] = float(r@np.linalg.solve(D[nm+"_C"], r))
        out[nm+"_modfrac"] = float(np.mean(e[sl]**2/np.diag(C)))
    return out
R = {}
for f in ["fardal_cma", "fardal_main_best", "chen_cma", "chen_main_best"]:
    z = np.load(P+f+".npz"); obs = {k: jnp.asarray(z[k]) for k in ("l", "b", "pmra", "pmdec")}; chi, age = jnp.asarray(z["chi"]), jnp.asarray(z["age"])
    n = len(z["chi"])
    for sn, si in SI.items():
        fn = jax.jit(lambda o, c, g, bk, si=si: JS.measure(o, c, g, si, bk, cap=16384))
        rows = []
        for b in BANKS[sn]:
            bk = {k: jnp.asarray(v) for k, v in JS.make_bank(n, 8, b).items()}
            m, e, nmax = fn(obs, chi, age, bk); assert int(nmax) <= 16384, nmax
            c2 = float(JS.chi2(m, e, si)); c2l = float(JS.chi2(m, e, si, logdet=True)); rows.append(dict(bank=b, chi2=c2, chi2ld=c2l, **blocks(m, e, si)))
        R[(f, sn)] = rows; a = np.array([r["chi2"] for r in rows]); l = np.array([r["chi2ld"] for r in rows])
        nm = np.array([sum(r[k+"_nodelerr"] for k in ("c", "s", "pmra", "pmdec")) for r in rows])
        bl = {k: round(float(np.mean([r[k] for r in rows])), 1) for k in ("c", "s", "pmra", "pmdec")}
        mf = {k: round(float(np.mean([r[k+"_modfrac"] for r in rows])), 2) for k in ("c", "s", "pmra", "pmdec")}
        print(f"{f:17s} {sn:6s} bank7 {a[0]:7.2f}  banks mean {a.mean():7.2f} sd {a.std(ddof=1) if len(a)>1 else 0:5.2f} | "
              f"+logdet {l.mean():7.2f} | data-err-only {nm.mean():7.1f} | blocks {bl} modfrac {mf}", flush=True)
json.dump({f"{k[0]}|{k[1]}": v for k, v in R.items()}, open(str(Path(__file__).parent/"rescore.json"), "w"), indent=0)
