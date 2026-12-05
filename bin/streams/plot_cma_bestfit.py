#!/usr/bin/env python3
"""Data / model / residual plot of the CMA-ES best fits (2026-12-05 real-data refits, one per release law).

Per law: final1 of the CMA run summary (summary.json of ocen_stream.cmaes), rerun on the CPU with the same release, integrator and
scoring as the GPU pipeline (chen_vs_fardal_point.run: score bank 7), checked against the CMA bank-7 value; the October best fit
(main_best) under the same law for reference.
Panels (rows = data-vector blocks: sky track, sky width, pmra and pmdec offsets at knots): data with errors, the two models;
residual (data - model)/error below each. Last row: particle maps of each law's best fit with the data track +- width.
Outputs: results/streams/cma_bestfit_20261205/{law}_{point}.npz, summary.json; plots/cma_bestfit_real.png
Usage: OMP_NUM_THREADS=8 PYTHONPATH=src python bin/streams/plot_cma_bestfit.py --summaries fardal=PATH.json chen=PATH.json [--plot-only]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
import chen_vs_fardal_point as CF  # noqa: E402  (sets jax x64)
import jax.numpy as jnp  # noqa: E402
from ocen_stream import jaxspray as J, jaxmodel as JM, jaxscore as JS  # noqa: E402
from ocen_stream.pilots import to_params  # noqa: E402

OUT = ROOT/"results/streams/cma_bestfit_20261205"


def evaluate(law, name, u, si, nthreads):
    G = CF.G; ht, inp = J.load_host(G/"host_tables.npz"), JM.load_inputs(G/"spray_inputs.npz")
    off = json.loads((G/"points.json").read_text())["_epoch_offset"]; trel, keep = JM.schedule(inp, off); p = to_params(np.asarray(u), ht)
    bank = {k: jnp.asarray(v) for k, v in JS.make_bank(len(keep), 8, 7).items()}
    CF.OUT = OUT; r = CF.run(law, p, ht, inp, trel, keep, si, si, bank, nthreads)
    (OUT/f"{law}.npz").rename(OUT/f"{law}_{name}.npz")
    return dict(law=law, point=name, params=p, chi2=r["chi2_new"], m=r["m_new"], e=r["e_new"], max_att=r["max_att"])


def plot(R, si):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    D = {k: np.asarray(v) for k, v in si["D"].items()}; k = D["pk"].size; na = D["pmra_k"].size
    blocks = ((slice(0, k), D["pk"], D["sky_c"], D["sky_ce"], r"track $c$ [deg]"), (slice(k, 2*k), D["pk"], D["sky_s"], D["sky_se"], r"width $s$ [deg]"),
              (slice(2*k, 2*k+na), D["pmra_k"], D["pmra"], np.sqrt(np.diag(D["pmra_C"])), r"$\mu_{\alpha*}$ offset [mas/yr]"),
              (slice(2*k+na, None), D["pmdec_k"], D["pmdec"], np.sqrt(np.diag(D["pmdec_C"])), r"$\mu_\delta$ offset [mas/yr]"))
    best = [r for r in R if r["point"] == "cma"]; sty = dict(fardal=dict(color="k", marker="s"), chen=dict(color="C3", marker="o"))
    fig = plt.figure(figsize=(15, 17), constrained_layout=True); gs = fig.add_gridspec(4, 4, height_ratios=(3, 1.2, 3, 1.2))
    for i, (sl, x, d, de, lab) in enumerate(blocks):
        a = fig.add_subplot(gs[2*(i//2), 2*(i % 2):2*(i % 2)+2]); b = fig.add_subplot(gs[2*(i//2)+1, 2*(i % 2):2*(i % 2)+2], sharex=a)
        a.errorbar(x, d, de, fmt="D", color="0.5", ms=7, mfc="w", capsize=3, lw=1.5, label="data", zorder=5)
        for j, r in enumerate(best):
            m, e = np.array(r["m"])[sl], np.array(r["e"])[sl]; s = sty[r["law"]]; dxj = 0.25*(2*j-1)
            a.errorbar(x+dxj, m, e, ls="none", capsize=2, ms=5, label=f"{r['law']} CMA best ($\\chi^2_7$ {r['chi2']:.1f})", **s)
            b.plot(x+dxj, (d-m)/np.sqrt(de**2+e**2), ls="none", **s)
        b.axhline(0, color="0.5", lw=1); b.set(xlabel=r"$\phi_1$ [deg]", ylabel="(data-model)/err", ylim=(-4, 4)); b.grid(alpha=0.25)
        a.set(ylabel=lab); a.grid(alpha=0.25)
        if i == 0:
            a.legend(fontsize=9)
    fig.suptitle("Real data vs the CMA-ES best fits (2026-12-05), Fardal and Chen release laws; residuals in units of the combined error")
    fig.savefig(ROOT/"plots/cma_bestfit_real.png", dpi=100)
    fig, ax = plt.subplots(len(best), 3, figsize=(16, 3.6*len(best)), sharex=True, constrained_layout=True, squeeze=False)
    for i, r in enumerate(best):
        z = np.load(OUT/f"{r['law']}_cma.npz"); u, x = (np.asarray(a) for a in JS.project(jnp.asarray(z["l"]), jnp.asarray(z["b"]), si))
        sel = (z["chi"] > 0) & (z["age"] < 700.)
        for j, (yv, yl, rng) in enumerate(((x, r"$\Delta\phi_2$ [deg]", (-8, 8)), (z["pmra"], r"$\mu_{\alpha*}$", (-21, 1)), (z["pmdec"], r"$\mu_\delta$", (-14, -3)))):
            ax[i, j].hist2d(u[sel], yv[sel], bins=(np.arange(-3, 29.01, 0.25), np.linspace(*rng, 120)), cmap="Greys", cmin=1)
            ax[i, j].set(ylim=rng, xlim=(-3, 29), ylabel=yl)
        ax[i, 0].errorbar(D["pk"], np.interp(D["pk"], np.asarray(si["G"]), np.asarray(si["win_c"]))+D["sky_c"], D["sky_s"], fmt="o", color="C3", ms=4, capsize=3)
        ax[i, 0].set_title(f"{r['law']} CMA best fit: selected particles (data track $\\pm$ width in red)", fontsize=10)
    for a in ax[-1]:
        a.set_xlabel(r"$\phi_1$ [deg]")
    fig.savefig(ROOT/"plots/cma_bestfit_real_maps.png", dpi=100)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--summaries", nargs="+", default=[]); ap.add_argument("--nthreads", type=int, default=8)
    ap.add_argument("--plot-only", action="store_true"); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); si = JS.load(CF.G/"score_inputs.npz")
    if a.plot_only:
        return plot(json.loads((OUT/"summary.json").read_text()), si)
    R = []
    for s in a.summaries:
        law, path = s.split("="); S = json.loads(Path(path).read_text())
        f1 = next(r for r in S["report"] if r["label"].startswith("final1")); ref = next(r for r in S["report"] if r["label"].startswith("ref:"))
        for name, u in (("cma", f1["u"]), ("main_best", ref["u"])):
            r = evaluate(law, name, u, si, a.nthreads); r["chi2_report_banks"] = f1["mean"] if name == "cma" else ref["mean"]; R.append(r)
            print(f"{law:7s} {name:9s} chi2 bank 7 {r['chi2']:.2f} (report banks {r['chi2_report_banks']:.2f}) max_att {r['max_att']}", flush=True)
    (OUT/"summary.json").write_text(json.dumps(R, indent=1)); plot(R, si)


if __name__ == "__main__":
    main()
