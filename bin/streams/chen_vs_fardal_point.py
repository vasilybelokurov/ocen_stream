#!/usr/bin/env python3
"""T5 of docs/CHEN_RELEASE_PLAN.md: the GPU-pipeline model at one parameter point under the three release laws.

Per recipe (fardal | chen | chen_sat): JAX release (jaxmodel.release_prepare / release_finish) -> C DOP853 integration on the CPU
(cspray.integrate, same integrator as the CUDA path, SPRAY_ACC) -> jaxscore summaries (score bank 7) -> chi2 against the current
data vector (results/gpu/score_inputs.npz) and, for reference, the 25-knot one used by the main SMC run.
Checks: fardal particles vs the CUDA dump of the same point (--xdump), when given; chi2 reproduces the recorded value on the old
data vector. Outputs: results/streams/chen_test_20261204/{recipe}.npz (l, b, pmra, pmdec, chi, age), summary.json,
plots/chen_vs_fardal_point.png (data-vector summaries) and plots/chen_vs_fardal_point_maps.png (particle maps).
Not a verdict on Chen: the point was fitted with Fardal.
Usage: OMP_NUM_THREADS=8 PYTHONPATH=src python bin/streams/chen_vs_fardal_point.py --points POINTS.json [--name main_best]
       [--xdump XDUMP.npz] [--nthreads 8] [--recipes fardal,chen,chen_sat] [--plot-only]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"src")]
from ocen_stream import jaxspray as J, jaxmodel as JM, jaxscore as JS, cspray  # noqa: E402
from ocen_stream.pilots import to_params  # noqa: E402

G = ROOT/"results/gpu"; OUT = ROOT/"results/streams/chen_test_20261204"
OLD_SI = G/"score_inputs_25knots_20261204.npz"


def run(recipe, p, ht, inp, trel, keep, si, si_old, bank, nthreads):
    t1 = time.time(); tb, orbit_r = JM.release_prepare(p, ht, inp, trel)
    tb, ic, t0, rj = JM.release_finish(tb, orbit_r, trel, inp, keep, recipe=recipe); t2 = time.time()
    y, chi, natt = cspray.integrate(np.asarray(ic), np.asarray(t0), tb, JM.SPRAY_ACC, nthreads=nthreads); t3 = time.time()
    if np.any(natt < 0):
        raise RuntimeError(f"{recipe}: {int(np.sum(natt < 0))} particles failed")
    age = (float(inp["T"])-np.asarray(t0))*JM.T_MYR; chi = chi*JM.T_MYR
    obs = JM.observables(jnp.asarray(y), inp)
    res = dict(recipe=recipe, n=int(len(y)), t_release=t2-t1, t_integrate=t3-t2, max_att=int(natt.max()))
    for tag, s in (("new", si), ("old", si_old)):
        m, e = JS.measure_capped(obs, jnp.asarray(chi), jnp.asarray(age), s, bank)
        res["chi2_"+tag] = float(JS.chi2(m, e, s)); res["m_"+tag] = np.asarray(m).tolist(); res["e_"+tag] = np.asarray(e).tolist()
    P = JS.particles(obs, jnp.asarray(chi), jnp.asarray(age), si, bank)
    res["n_sel"] = int(np.sum(np.asarray(P["sel"]))); res["n_in_window"] = int(np.sum(np.asarray(P["sel"] & P["inwin"])))
    o = {k: np.asarray(obs[k]) for k in ("l", "b", "pmra", "pmdec")}
    np.savez(OUT/f"{recipe}.npz", **o, chi=chi, age=age, y=y, ic=np.asarray(ic), t0=np.asarray(t0), rj=np.asarray(rj))
    return res


def plot(S, si):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = {k: np.asarray(v) for k, v in si["D"].items()}; k = D["pk"].size; na = D["pmra_k"].size
    sty = dict(fardal=dict(color="k", marker="s"), chen=dict(color="C3", marker="o"), chen_sat=dict(color="C0", marker="^"))
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5), constrained_layout=True); ax = ax.ravel()
    panels = ((0, slice(0, k), D["pk"], D["sky_c"], D["sky_ce"], r"sky track $c$ [deg]"),
              (1, slice(k, 2*k), D["pk"], D["sky_s"], D["sky_se"], r"sky width $s$ [deg]"),
              (2, slice(2*k, 2*k+na), D["pmra_k"], D["pmra"], np.sqrt(np.diag(D["pmra_C"])), r"$\mu_{\alpha*}$ offset at knots [mas/yr]"),
              (3, slice(2*k+na, None), D["pmdec_k"], D["pmdec"], np.sqrt(np.diag(D["pmdec_C"])), r"$\mu_\delta$ offset at knots [mas/yr]"))
    for i, sl, x, d, de, lab in panels:
        a = ax[i]; a.errorbar(x, d, de, fmt="D", color="0.5", ms=7, mfc="w", capsize=3, lw=1.5, label="data", zorder=5)
        for j, r in enumerate(S):
            m, e = np.array(r["m_new"])[sl], np.array(r["e_new"])[sl]
            a.errorbar(x+0.25*(j-1), m, e, ls="none", capsize=2, ms=5, label=f"{r['recipe']} ($\\chi^2$ {r['chi2_new']:.1f})", **sty[r["recipe"]])
        a.set(xlabel=r"$\phi_1$ [deg]", ylabel=lab); a.grid(alpha=0.25)
    ax[0].legend(fontsize=9)
    fig.suptitle("Same parameters (main-run best fit, fitted with Fardal), three release laws: model summaries vs the data vector")
    fig.savefig(ROOT/"plots/chen_vs_fardal_point.png", dpi=110)
    # particle maps (selected: chi > 0, age < 700 Myr), rows = recipes
    fig, ax = plt.subplots(len(S), 3, figsize=(16, 3.4*len(S)), sharex=True, constrained_layout=True, squeeze=False)
    for i, r in enumerate(S):
        z = np.load(OUT/f"{r['recipe']}.npz"); u, x = (np.asarray(a) for a in JS.project(jnp.asarray(z["l"]), jnp.asarray(z["b"]), si))
        sel = (z["chi"] > 0) & (z["age"] < 700.)
        for j, (yv, yl, rng) in enumerate(((x, r"$\Delta\phi_2$ [deg]", (-8, 8)), (z["pmra"], r"$\mu_{\alpha*}$", (-21, 1)), (z["pmdec"], r"$\mu_\delta$", (-14, -3)))):
            ax[i, j].hist2d(u[sel], yv[sel], bins=(np.arange(-3, 29.01, 0.25), np.linspace(*rng, 120)), cmap="Greys", cmin=1, vmax=None)
            ax[i, j].set(ylim=rng, xlim=(-3, 29), ylabel=yl)
        if True:
            for kk in range(D["pk"].size):
                ax[i, 0].errorbar(D["pk"][kk], np.interp(D["pk"][kk], np.asarray(si["G"]), np.asarray(si["win_c"]))+D["sky_c"][kk], D["sky_s"][kk],
                                  fmt="o", color="C3", ms=4, capsize=3, lw=1.2)
        ax[i, 0].set_title(f"{r['recipe']}: selected particles (data window track $\\pm$ width in red)", fontsize=10)
    for a in ax[-1]:
        a.set_xlabel(r"$\phi_1$ [deg]")
    fig.savefig(ROOT/"plots/chen_vs_fardal_point_maps.png", dpi=100)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--points", required=True); ap.add_argument("--name", default="main_best")
    ap.add_argument("--xdump"); ap.add_argument("--nthreads", type=int, default=8); ap.add_argument("--recipes", default="fardal,chen,chen_sat")
    ap.add_argument("--epoch-offset", type=float, default=None); ap.add_argument("--plot-only", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); si, si_old = JS.load(G/"score_inputs.npz"), JS.load(OLD_SI)
    if a.plot_only:
        return plot(json.loads((OUT/"summary.json").read_text())["runs"], si)
    pts = json.loads(Path(a.points).read_text()); u = np.array(pts["u"][pts["names"].index(a.name)])
    ht, inp = J.load_host(G/"host_tables.npz"), JM.load_inputs(G/"spray_inputs.npz")
    off = a.epoch_offset if a.epoch_offset is not None else json.loads((G/"points.json").read_text())["_epoch_offset"]
    trel, keep = JM.schedule(inp, off); p = to_params(u, ht)
    bank = {k: jnp.asarray(v) for k, v in JS.make_bank(len(keep), 8, 7).items()}
    S = []
    for rc in a.recipes.split(","):
        r = run(rc, p, ht, inp, trel, keep, si, si_old, bank, a.nthreads); S.append(r)
        print(f"{rc:9s} N {r['n']} sel {r['n_sel']} in-window {r['n_in_window']}  chi2 new {r['chi2_new']:.2f} old {r['chi2_old']:.2f}  "
              f"release {r['t_release']:.1f} s integrate {r['t_integrate']:.0f} s max_att {r['max_att']}", flush=True)
        if rc == "fardal" and a.xdump:
            X = np.load(a.xdump); z = np.load(OUT/"fardal.npz")
            dx = np.linalg.norm(z["y"][:, :3]-X["y"][:, :3], axis=1); dic = np.abs(z["ic"]-X["ic"]).max()
            r["vs_cuda"] = dict(ic_maxabs=float(dic), dx_p99=float(np.percentile(dx, 99)), dx_max=float(dx.max()), chi2_cuda=float(X["chi2"]))
            print(f"  vs CUDA dump: ic max |d| {dic:.2e}; final |dx| p99 {r['vs_cuda']['dx_p99']:.2e} max {dx.max():.2e} kpc; CUDA chi2 {float(X['chi2']):.4f}", flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(point=a.name, u=u.tolist(), params=p, runs=S), indent=1))
    plot(S, si)


if __name__ == "__main__":
    main()
