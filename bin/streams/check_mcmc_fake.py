#!/usr/bin/env python3
"""Check of ocen_stream.mcmc (CMA-ES start -> emcee) on the analytic targets of pilots.fake_chi2 (2026-12-05).
Runs a short CMA-ES on each target, then MCMC from its finalist, and compares the chain (after BURN steps) with exact samples of the
target (jitter ignored): sd ratio and mean offset in units of the true sd per coordinate; and how fast the walkers spread from the
narrow CMA start. Pass: |sd ratio - 1| < 0.1 and |mean offset| < 0.15 in every coordinate.
Result 2026-12-05 (40 walkers, 3000 steps): gauss passes from burn 500 (walkers at full width by ~100 steps, tau ~45); curved valley
passes only from burn 1500 (walker spread along the valley 0.8 of the truth at step 500; tau ~100-190); wider starts (init-scale
10, 30) do not speed up the valley.
Usage: PYTHONPATH=src OMP_NUM_THREADS=1 python bin/streams/check_mcmc_fake.py WORKDIR [STEPS] [BURN]     (~2 min CPU)
"""
import subprocess, sys
from pathlib import Path
import numpy as np
import emcee
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src"))
from ocen_stream import pilots as PL  # noqa: E402

T = Path(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; burn = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
g = np.random.default_rng(0); n = 400000
rg = g.multivariate_normal(np.full(9, .5), PL.FAKE_COV, n); rg = rg[np.all((rg > 0) & (rg < 1), 1)]
u0 = g.normal(.5, .2, n); u0 = u0[(u0 > 0) & (u0 < 1)]; m = len(u0)
rv = np.column_stack([u0, 0.4+1.5*(u0-.5)**2+g.normal(0, .01, m), g.normal(.5, .03, (m, 7))])
ok = True
for f, ref in (("gauss", rg), ("valley", rv)):
    run = lambda *a: subprocess.run([sys.executable, "-m", "ocen_stream.mcmc", "--fake", f, "--cma", str(T/f"cma_{f}"), *a], check=True)
    if not (T/f"cma_{f}"/"summary.json").exists():
        run("--out", str(T/"x"), "--make-fake-cma")
    run("--out", str(T/f"mc_{f}"), "--steps", str(steps))
    ch = emcee.backends.HDFBackend(str(T/f"mc_{f}"/"polish.h5"), read_only=True).get_chain(); mu, s = ref.mean(0), ref.std(0)
    x = ch[burn:].reshape(-1, 9); r, o = x.std(0)/s, (x.mean(0)-mu)/s; p = bool(np.all(abs(r-1) < 0.1) & np.all(abs(o) < 0.15)); ok &= p
    print(f"{f}: burn {burn}: sd ratio {np.round(r, 2).tolist()}; mean offset / sd {np.round(o, 2).tolist()} -> {'PASS' if p else 'FAIL'}")
    print(f"{f}: walker spread / true sd (coordinate 0) at steps 10, 50, 100, 200, 500: {[round(float(ch[k, :, 0].std()/s[0]), 2) for k in (10, 50, 100, 200, 500)]}")
print("ALL PASS" if ok else "FAILURES")
