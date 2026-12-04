#!/usr/bin/env python3
"""Ladder step 4 (2026-12-04): a tiny SMC run (smc.py, N 20, one stage: beta-end 1e-4, 2 sweeps) on a mock, CPU backend, under the
release law of OCEN_SPRAY_RECIPE; killed as soon as the first sweep's state (smc_state.npz) is saved, then resumed. Checks: (a) the resumed run completes; (b) no
(u, bank) evaluated twice in the log; (c) manifest records the recipe and backend; (d) 3 logged models re-evaluated by a fresh evaluator
give the logged chi2 exactly; (e) the final state reached beta-end. ~60 models, ~12 min on 8 threads.
Usage: OCEN_BACKEND=cpu OCEN_SPRAY_RECIPE=chen OMP_NUM_THREADS=8 PYTHONPATH=src python bin/streams/check_smc_cpu.py MOCKDIR OUTDIR
"""
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

MOCK, O = Path(sys.argv[1]), Path(sys.argv[2]); KILL_ON = O/"smc_state.npz"                         # kill as soon as the first sweep's state is saved (mid-stage)
rc = os.environ.get("OCEN_SPRAY_RECIPE", "fardal"); shutil.rmtree(O, ignore_errors=True)
cmd = [sys.executable, "-u", "-m", "ocen_stream.smc", "--inputs", str(MOCK), "--out", str(O), "--n", "20", "--max-sweeps", "2", "--beta-end", "1e-4", "--seed", "1"]
O.mkdir(parents=True); lf = open(O.parent/f"{O.name}.log", "w")
p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT); t0 = time.time()
while p.poll() is None and not KILL_ON.exists():
    time.sleep(2)
if p.poll() is None:
    p.kill(); p.wait(); st0 = np.load(KILL_ON)
    print(f"killed at {time.time()-t0:.0f} s: {len(glob.glob(str(O/'log/*.npz')))} log batches, saved sweep {int(st0['sweep'])}", flush=True)
else:
    print("run finished before the kill", flush=True)
r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT); print(f"resumed run exit {r.returncode}, total {time.time()-t0:.0f} s", flush=True)
import jax; jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src")); from ocen_stream import pilots as PL  # noqa: E402
U, C, B = [], [], []
for f in sorted(glob.glob(str(O/"log/*.npz"))):
    z = np.load(f); U.append(z["u"]); C.append(z["chi2"]); B.append(z["bank"])
U, C, B = np.concatenate(U), np.concatenate(C), np.concatenate(B)
keys = [(u.tobytes(), b) for u, b in zip(U, B)]; m = json.loads((O/"manifest.json").read_text()); st = np.load(O/"smc_state.npz")
ev = PL.Evaluator(MOCK, O.parent/f"{O.name}_recheck"); idx = np.linspace(0, len(U)-1, 3).astype(int); c2 = ev(U[idx], "recheck")
res = dict(a=r.returncode == 0, b=len(set(keys)) == len(keys), c=(m["spray_recipe"] == rc and m["backend"] == PL.BACKEND),
           d=bool(np.array_equal(c2, C[idx])), e=bool(np.isclose(float(st["beta"]), 1e-4)))
print(f"{rc}: {len(U)} models logged; best chi2 {np.nanmin(C):.2f} median {np.nanmedian(C):.1f}; beta {float(st['beta']):.2g}; recheck {np.round(c2, 6).tolist()} vs {np.round(C[idx], 6).tolist()}")
print(f"{rc}: " + "  ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in res.items()))
