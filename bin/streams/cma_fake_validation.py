#!/usr/bin/env python3
"""Step 0 of docs/reviews/cma_review_20261204.md: the CMA-ES driver on the analytic target cmaes.FakeEdge (curved valley, optimum on
the u4 = 1 edge, second basin, bank noise sd 4, chaos 1.5 sin(1e4 u.k), smooth release-seed term, ~3% failed models), 8 seeds, the
production protocol (500-point prescan -> 10 starts x 1000, popsize 40, select on 4 banks x 4 offsets, report on 3 input sets x 4 offsets x 4 banks).
Pass: P1 noiseless chi2 of the finalist within 2 of the constrained minimum in >= 7/8 seeds; P2 the reported mean minus its expectation
(truth + mean release term over the 3 input sets) within 3 sd_of_mean in >= 7/8 seeds; also shown: bank-7 best (biased low).
Usage: PYTHONPATH=src python bin/streams/cma_fake_validation.py OUTDIR ["extra cmaes args"]  -> OUTDIR/validation.json, plots/cma_fake_validation.png
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"src")]
from ocen_stream.cmaes import FakeEdge  # noqa: E402

O = Path(sys.argv[1]); EXTRA = sys.argv[2].split() if len(sys.argv) > 2 else []; O.mkdir(parents=True, exist_ok=True); T = FakeEdge.truth
r0 = [minimize(lambda u: T(u)[0], x, bounds=[(0, 1)]*9, method="L-BFGS-B") for x in np.random.default_rng(0).uniform(0, 1, (40, 9))]
tmin = min(r.fun for r in r0); umin = min(r0, key=lambda r: r.fun).x; print(f"constrained min {tmin:.3f} at u4 {umin[4]:.3f}, u0 {umin[0]:.3f}")
evs = [FakeEdge(k) for k in range(3)]
rel = lambda u: np.mean([3*np.sin(2*np.pi*u@e.a+e.ph) for e in evs])
rows = []
for s in range(1, 9):
    d = O/f"seed{s}"
    subprocess.run([sys.executable, "-m", "ocen_stream.cmaes", "--fake", "edge", "--out", str(d), "--alt-inputs", "s1,s2",
                    "--prescan", "500", "--seed", str(s)]+EXTRA, check=True, capture_output=True, env={"PYTHONPATH": str(ROOT/"src"), "PATH": "/usr/bin"})
    S = json.loads((d/"summary.json").read_text()); f = S["report"][0]; u = np.array(f["u"])
    fb = min(json.loads((d/f"cma_{n}.json").read_text())["fbest"] for n in S["starts"])
    r = dict(seed=s, truth=float(T(u)[0]), reported=f["mean"], expect=float(T(u)[0]+rel(u)), sd=f["sd_of_mean"], bank7_best=fb,
             sd_bank=f["sd_bank"], sd_offset=f["sd_offset"], sd_seed=f["sd_seed"], u0=float(u[0]), u4=float(u[4]), start=f["label"])
    r["P1"] = bool(r["truth"]-tmin <= 2); r["P2"] = bool(abs(r["reported"]-r["expect"]) <= 3*r["sd"]); rows.append(r)
    print(f"seed {s}: truth {r['truth']:.2f} (min {tmin:.2f})  reported {r['reported']:.2f} +- {r['sd']:.2f} (expected {r['expect']:.2f})  "
          f"bank-7 best {fb:.2f}  sd bank/offset/seed {r['sd_bank']:.2f}/{r['sd_offset']:.2f}/{r['sd_seed']:.2f}  u0 {u[0]:.2f} u4 {u[4]:.3f}  "
          f"P1 {r['P1']} P2 {r['P2']}", flush=True)
n1, n2 = sum(r["P1"] for r in rows), sum(r["P2"] for r in rows)
print(f"P1 {n1}/8 {'PASS' if n1 >= 7 else 'FAIL'};  P2 {n2}/8 {'PASS' if n2 >= 7 else 'FAIL'}")
(O/"validation.json").write_text(json.dumps(dict(tmin=tmin, umin=umin.tolist(), rows=rows, P1=n1, P2=n2), indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True); x = np.arange(1, 9)
ax.axhline(tmin, color="k", lw=1, label="true constrained minimum")
ax.plot(x, [r["truth"] for r in rows], "o", color="C0", label="finalist: noiseless chi2")
ax.errorbar(x+0.12, [r["reported"] for r in rows], [3*r["sd"] for r in rows], fmt="s", color="C3", capsize=3, label=r"finalist: reported mean $\pm 3\sigma$")
ax.plot(x+0.12, [r["expect"] for r in rows], "x", color="C3", ms=8, label="expected reported value")
ax.plot(x-0.12, [r["bank7_best"] for r in rows], "v", color="0.5", label="best bank-7 value seen (biased)")
ax.set(xlabel="seed", ylabel=r"$\chi^2$", title=f"CMA-ES on the fake target: P1 {n1}/8, P2 {n2}/8"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
fig.savefig(ROOT/f"plots/cma_fake_validation{O.name.removeprefix('cma_v0')}.png", dpi=120)
