"""B's along-stream share (reviewer B round 1, density.py), repeated for several model age cuts (the score uses age < 700 Myr).
Share of in-window, PM-masked particles at phi1 0-12 among kept windows, and the ratio of windows 15-18 to 3-6. Particle files only."""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT/"src"))
import jax; jax.config.update("jax_enable_x64", True); import jax.numpy as jnp
from ocen_stream import jaxscore as JS
si = JS.load(str(ROOT/"results/gpu/score_inputs.npz")); S = si["sky"]; keep = si["keep"]
a0, a1, r = (np.asarray(S[k]) for k in ("a0", "a1", "r")); near = np.array([a < 12 for a in a0])
rd = r[keep]; print(f"data: share 0-12 {rd[near[keep]].sum()/rd.sum():.2f}  ratio 15-18/3-6 {r[5]/r[1]:.2f}")
bank = {k: jnp.asarray(v) for k, v in JS.make_bank(179200, 8, 7).items()}
for name in ("fardal_cma", "chen_cma", "fardal_main_best", "chen_main_best"):
    z = np.load(ROOT/f"results/streams/cma_bestfit_20261205/{name}.npz"); obs = {k: jnp.asarray(z[k]) for k in ("l", "b", "pmra", "pmdec")}
    line = []
    for cut in (300., 500., 700., 1000., 2000., 1e5):
        P = JS.particles(obs, jnp.asarray(z["chi"]), jnp.asarray(z["age"]), si, bank, age_cut=cut)
        u = np.asarray(P["u"]); m = np.asarray(P["sel"] & P["m_pmra"] & P["m_pmdec"] & P["inwin"])
        n = np.array([np.sum(m & (u >= a) & (u < b)) for a, b in zip(a0, a1)]).astype(float); nk = n[keep]
        line.append(f"age<{cut:g}: {nk[near[keep]].sum()/nk.sum():.2f} / {n[5]/max(n[1], 1):.2f}")
    print(f"{name:17s} share0-12 / ratio: " + " | ".join(line), flush=True)
print("max particle age [Myr]:", float(np.max(z["age"])))
