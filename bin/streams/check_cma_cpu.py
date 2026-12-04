#!/usr/bin/env python3
"""Ladder step 5 (2026-12-04): a tiny CMA-ES run (cmaes.py: 1 start offset from the truth by 0.05 in every unit coordinate, popsize 20,
budget 40 = 2 generations; selection / report on 1 bank x 2 offsets) on a mock, CPU backend, release law OCEN_SPRAY_RECIPE; killed as
soon as the first generation's state (cma_off.pkl) is saved, then resumed. Checks: (a) completes; (b) no (u, bank) evaluated twice;
(c) manifest recipe / backend; (d) 3 logged models re-evaluated by a fresh evaluator give the logged chi2 exactly; (e) best chi2 below
the start's; (f) the resumed run did not redo generation 1 (3 generations, 60 models, as an uninterrupted pycma run with maxfevals 40). ~50 models, ~12 min on 8 threads.
Usage: OCEN_BACKEND=cpu OCEN_SPRAY_RECIPE=chen OMP_NUM_THREADS=8 PYTHONPATH=src python bin/streams/check_cma_cpu.py MOCKDIR TRUTH_U.json OUTDIR
"""
import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

MOCK, TU, O = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); rc = os.environ.get("OCEN_SPRAY_RECIPE", "fardal")
shutil.rmtree(O, ignore_errors=True); O.mkdir(parents=True)
u0 = np.clip(np.array(list(json.loads(TU.read_text()).values())[0])+0.05, 0, 1); (O.parent/f"{O.name}_starts.json").write_text(json.dumps({"off": u0.tolist()}))
cmd = [sys.executable, "-u", "-m", "ocen_stream.cmaes", "--inputs", str(MOCK), "--out", str(O), "--starts-json", str(O.parent/f"{O.name}_starts.json"),
       "--starts", "off", "--popsize", "20", "--budget", "40", "--top", "1", "--n-off", "2", "--select-banks", "101", "--report-banks", "109", "--n-final", "1"]
lf = open(O.parent/f"{O.name}.log", "w"); p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT); t0 = time.time()
while p.poll() is None and not (O/"cma_off.pkl").exists():
    time.sleep(2)
killed = p.poll() is None
if killed:
    p.kill(); p.wait(); print(f"killed at {time.time()-t0:.0f} s after generation 1 was saved", flush=True)
n1 = sum(len(np.load(f)["chi2"]) for f in glob.glob(str(O/"log/*.npz")))
r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT); print(f"resumed run exit {r.returncode}, total {time.time()-t0:.0f} s", flush=True)
import jax; jax.config.update("jax_enable_x64", True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"src")); from ocen_stream import pilots as PL  # noqa: E402
U, C, B, T = [], [], [], []
for f in sorted(glob.glob(str(O/"log/*.npz"))):
    z = np.load(f); U.append(z["u"]); C.append(z["chi2"]); B.append(z["bank"]); T.append(z["tag"])
U, C, B, T = np.concatenate(U), np.concatenate(C), np.concatenate(B), np.concatenate(T)
keys = [(u.tobytes(), b) for u, b in zip(U, B)]; m = json.loads((O/"manifest.json").read_text()); tr = json.loads((O/"cma_off.json").read_text())
gen = T == "cma_off"; ev = PL.Evaluator(MOCK, O.parent/f"{O.name}_recheck"); idx = np.flatnonzero(gen)[[0, 19, 39]]; c2 = ev(U[idx], "recheck")
res = dict(a=r.returncode == 0, b=len(set(keys)) == len(keys), c=(m["spray_recipe"] == rc and m["backend"] == PL.BACKEND),
           d=bool(np.array_equal(c2, C[idx])), e=tr["fbest"] < tr["chi2_x0"], f=tr["nev"] == [20, 40, 60] and int(gen.sum()) == 60)   # pycma stops after the generation that passes maxfevals: 3 x 20, as uninterrupted
S = json.loads((O/"summary.json").read_text())
print(f"{rc}: start chi2 {tr['chi2_x0']:.2f}; generation best {[round(x, 2) for x in tr['best']]}; run best {tr['fbest']:.2f}; "
      f"reported finalist {S['report'][0]['mean']:.2f}; models logged {len(U)} (gen {int(gen.sum())}), before kill {n1}")
print(f"{rc}: " + "  ".join(f"({k}) {'PASS' if v else 'FAIL'}" for k, v in res.items()))
