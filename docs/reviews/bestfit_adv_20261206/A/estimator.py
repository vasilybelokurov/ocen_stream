"""Estimator consistency (reviewer A, round 2): the data PM values are natural-cubic-spline knot values (stream_spline_fit.py), the
model values local +-1.5 deg linear fits (jaxscore.pm). On each saved model, fit the model's own intrinsic PM offsets (same masks,
bank 7, |v| < W) with a natural cubic spline on the data knots (least squares, particles inside the knot range only, as the data fit domain) and compare its knot values with the local-fit values
(summary.json m); then rescore the PM blocks with the spline values (model errors as before). Also local fits with knots shifted +-1 deg
(model side only) to show how steep the model is at each knot. No spray; particle files only."""
import sys, json, numpy as np
from pathlib import Path
from scipy.interpolate import CubicSpline
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT/"src"))
import jax; jax.config.update("jax_enable_x64", True); import jax.numpy as jnp
from ocen_stream import jaxscore as JS
si = JS.load(str(ROOT/"results/gpu/score_inputs.npz")); z0 = np.load(ROOT/"results/gpu/score_inputs.npz")
Dd = {k[2:]: z0[k] for k in z0.files if k.startswith("D_")}; k = Dd["pk"].size; na = Dd["pmra_k"].size
S = {r["law"]+"_"+r["point"]: r for r in json.loads((ROOT/"results/streams/cma_bestfit_20261205/summary.json").read_text())}
def basis(x, kn):
    xc = np.clip(x, kn[0], kn[-1]); I = np.eye(len(kn)); return np.column_stack([CubicSpline(kn, I[j], bc_type="natural")(xc) for j in range(len(kn))])
def local(x, v, c0, W):
    s = np.abs(x-c0) < 1.5; A = np.column_stack([np.ones(s.sum()), x[s]-c0]); return np.linalg.lstsq(A, v[s], rcond=None)[0][0]
for name in ("fardal_cma", "fardal_main_best", "chen_cma", "chen_main_best"):
    z = np.load(ROOT/f"results/streams/cma_bestfit_20261205/{name}.npz"); bank = {kk: jnp.asarray(v) for kk, v in JS.make_bank(len(z["chi"]), 8, 7).items()}
    obs = {kk: jnp.asarray(z[kk]) for kk in ("l", "b", "pmra", "pmdec")}; P = JS.particles(obs, jnp.asarray(z["chi"]), jnp.asarray(z["age"]), si, bank)
    T = JS._pm_terms(P, si); u = np.asarray(P["u"]); sel = np.asarray(P["sel"]); r = S[name]; m = np.array(r["m"]); e = np.array(r["e"]); tot = r["chi2"]
    print(f"== {name}  chi2 {tot:.2f}")
    for q, sl in (("pmra", slice(2*k, 2*k+na)), ("pmdec", slice(2*k+na, None))):
        vq, mask = (np.asarray(a) for a in T[q]); W = float(Dd[q+"_W"]); kn = Dd[q+"_k"]; g = sel & mask & (u > kn[0]-1.5) & (u < kn[-1]+1.5); gs = sel & mask & (u >= kn[0]) & (u <= kn[-1])
        x, v = u[g], vq[g]; sp = np.linalg.lstsq(basis(u[gs], kn), vq[gs], rcond=None)[0]
        loc = np.array([local(x, v, c, W) for c in kn]); lm1 = np.array([local(x, v, c-1, W) for c in kn]); lp1 = np.array([local(x, v, c+1, W) for c in kn])
        C = Dd[q+"_C"]+np.diag(e[sl]**2); c2 = lambda mm: float((Dd[q]-mm)@np.linalg.solve(C, Dd[q]-mm)); c2x = lambda mm: float((Dd[q]-mm)[:-1]@np.linalg.solve(C[:-1, :-1], (Dd[q]-mm)[:-1]))
        print(f"  {q}: knots {np.round(kn,2)}\n    data        {np.round(Dd[q],3)} sd {np.round(np.sqrt(np.diag(Dd[q+'_C'])),3)}\n    pipeline m  {np.round(m[sl],3)}  block {c2(m[sl]):.1f}"
              f"\n    local LSQ   {np.round(loc,3)}  block {c2(loc):.1f}\n    spline LSQ  {np.round(sp,3)}  block {c2(sp):.1f} (end knot deleted: local {c2x(loc):.1f}, spline {c2x(sp):.1f})  (spline - local {np.round(sp-loc,3)})"
              f"\n    local @k-1  {np.round(lm1,3)}   local @k+1 {np.round(lp1,3)}")
