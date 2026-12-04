#!/usr/bin/env python3
"""SMC vs CMA-ES on the same analytic target (cmaes.FakeEdge; docs/reviews/cma_review_20261204.md, step 0b).
SMC: smc.smc with the main-run settings (N 1200, sweep cap 40, to beta = 1), seeds 1, 2. Its 'best fit' is picked as for the main run
(lowest bank-7 chi2 in the final population) and also rescored with the CMA-ES report procedure (3 input sets x 4 offsets x 4 banks).
CMA-ES: the 8 seeds of bin/streams/cma_fake_validation.py (adopted defaults), read from CMADIR.
Checks: (i) noiseless chi2 of each method's best point vs the true constrained minimum; (ii) the true minimum inside the SMC population's
68% / 95% region (Mahalanobis^2 vs chi2_9 quantiles 10.4 / 16.9); (iii) the CMA-ES finalists inside the SMC 95% region; (iv) cost.
Usage: PYTHONPATH=src python bin/streams/smc_vs_cma_fake.py OUTDIR CMADIR  -> OUTDIR/compare.json, plots/smc_vs_cma_fake.png
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"src")]
from ocen_stream.cmaes import FakeEdge, multi_score, summarise  # noqa: E402
from ocen_stream import smc as SM  # noqa: E402

O, CD = Path(sys.argv[1]), Path(sys.argv[2]); O.mkdir(parents=True, exist_ok=True); T = FakeEdge.truth
r0 = [minimize(lambda u: T(u)[0], x, bounds=[(0, 1)]*9, method="L-BFGS-B") for x in np.random.default_rng(0).uniform(0, 1, (40, 9))]
tmin = min(r.fun for r in r0); umin = min(r0, key=lambda r: r.fun).x
evs = [FakeEdge(k) for k in range(3)]
V = json.loads((CD/"validation.json").read_text())
cma = [np.array(json.loads((CD/f"seed{r['seed']}/summary.json").read_text())["report"][0]["u"]) for r in V["rows"]]
cma_models = [json.loads((CD/f"seed{r['seed']}/summary.json").read_text())["models"] for r in V["rows"]]
out = dict(tmin=tmin, umin=umin.tolist(), smc=[])
for seed in (1, 2):
    d = O/f"smc_seed{seed}"; d.mkdir(exist_ok=True); ev = FakeEdge(0); ev.t = 0.; t0 = time.time()
    x, c, logz = SM.smc(ev, d, n=1200, beta_end=1., seed=seed, max_sweeps=40, log=lambda *a, **k: None)
    np.savez(d/"pop.npz", x=x, c=c); m, C = x.mean(0), np.cov(x.T); Ci = np.linalg.inv(C); mah = lambda u: float((u-m)@Ci@(u-m))
    ib = int(np.nanargmin(np.where(np.isfinite(c), c, np.nan))); ub = x[ib]
    rep = summarise(multi_score(evs, ub[None], 4, 1e-4, [109, 110, 111, 112], "rep", 11))[0]
    r = dict(seed=seed, models=ev.nev, wall_s=time.time()-t0, logz=float(logz), best_bank7=float(c[ib]), best_truth=float(T(ub)[0]),
             best_reported=rep["mean"], best_sd=rep["sd_of_mean"], truth_min_mahal2=mah(umin), mean_u=m.tolist(), sd_u=np.sqrt(np.diag(C)).tolist(),
             pop_truth_median=float(np.median(T(x))), cma_mahal2=[mah(u) for u in cma])
    out["smc"].append(r)
    print(f"SMC seed {seed}: {ev.nev} models; best bank-7 {c[ib]:.2f} -> noiseless {r['best_truth']:.2f} (min {tmin:.2f}), reported "
          f"{rep['mean']:.2f} +- {rep['sd_of_mean']:.2f}; true minimum Mahalanobis^2 {r['truth_min_mahal2']:.1f} (68%: 10.4, 95%: 16.9); "
          f"CMA finalists Mahalanobis^2 {np.round(r['cma_mahal2'], 1).tolist()}", flush=True)
ct = [T(u)[0] for u in cma]
print(f"CMA-ES (8 seeds): noiseless {np.round(ct, 2).tolist()} (median {np.median(ct):.2f}); models per run {int(np.median(cma_models))}")
out["cma_truth"] = [float(t) for t in ct]; out["cma_models"] = cma_models
(O/"compare.json").write_text(json.dumps(out, indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
for j, (i, k, lab) in enumerate(((0, 1, ("$u_0$ (along the valley)", "$u_1$")), (0, 4, ("$u_0$", "$u_4$ (edge at 1)")))):
    for s, col in zip((1, 2), ("C0", "C2")):
        z = np.load(O/f"smc_seed{s}/pop.npz")
        if z is not None:
            ax[j].plot(z["x"][:, i], z["x"][:, k], ".", ms=1.5, color=col, alpha=0.4, label=f"SMC seed {s} population")
    ax[j].plot([u[i] for u in cma], [u[k] for u in cma], "s", color="C3", ms=6, mec="w", label="CMA-ES finalists (8 seeds)")
    ax[j].plot(umin[i], umin[k], "*", color="k", ms=14, label="true minimum"); ax[j].set(xlabel=lab[0], ylabel=lab[1])
leg = ax[0].legend(fontsize=8)
for h in leg.legend_handles:
    h.set_markersize(7)
a = ax[2]; a.axhline(tmin, color="k", lw=1, label="true minimum")
a.plot(np.arange(8), ct, "s", color="C3", label="CMA-ES finalist (noiseless)")
for j, r in enumerate(out["smc"]):
    a.plot(9+j, r["best_truth"], "o", color="C0", label="SMC best bank-7 point (noiseless)" if j == 0 else None)
    a.errorbar(9.2+j, r["best_reported"], 3*r["best_sd"], fmt="o", mfc="w", color="C0", capsize=3, label=r"SMC best, rescored $\pm3\sigma$" if j == 0 else None)
    a.plot(9+j, r["best_bank7"], "v", color="0.5", label="SMC best bank-7 value" if j == 0 else None)
a.set(xticks=[3.5, 9.5], xticklabels=["CMA-ES seeds 1-8", "SMC seeds 1-2"], ylabel=r"$\chi^2$"); a.legend(fontsize=7); a.grid(alpha=0.3)
fig.suptitle("Same fake target: SMC (main-run settings) vs CMA-ES (adopted defaults)")
fig.savefig(ROOT/"plots/smc_vs_cma_fake.png", dpi=110)
