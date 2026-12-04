#!/usr/bin/env python3
"""Ladder step 2 (2026-12-04): pilots.Evaluator with the CPU backend (OCEN_BACKEND=cpu) under one release law (OCEN_SPRAY_RECIPE).
Checks at the main-run best point: chi2 (bank 7) = the T5 value of chen_vs_fardal_point.py (same release, integrator and scoring:
results/streams/chen_test_20261204/summary.json) to 1e-9; a second evaluator in a fresh directory gives the identical chi2; the manifest
records the recipe and the backend. Two models, ~25 s on 8 threads.
With OCEN_BACKEND=cuda (GPU smoke test) the T5 value is a CPU reference: pass if |GPU - CPU| < 3 (chaos-level differences of the
release ICs on another device), plus the identical repeat and the manifest.
Usage: OCEN_BACKEND=cpu OCEN_SPRAY_RECIPE=chen OMP_NUM_THREADS=8 PYTHONPATH=src python bin/streams/check_evaluator_cpu.py OUTDIR STARTS.json [INPUTS] [T5_SUMMARY.json]
"""
import json, os, sys, shutil
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"src")]
from ocen_stream import pilots as PL  # noqa: E402

O, SJ = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()); rc = os.environ.get("OCEN_SPRAY_RECIPE", "fardal")
INP = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT/"results/gpu"
REF = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT/"results/streams/chen_test_20261204/summary.json"
u = np.array(SJ["main_best"]); ref = {r["recipe"]: r["chi2_new"] for r in json.loads(REF.read_text())["runs"]}; tol = 1e-9 if PL.BACKEND == "cpu" else 3.
c = []
for k in (1, 2):
    d = O/f"{rc}_{k}"; shutil.rmtree(d, ignore_errors=True); ev = PL.Evaluator(INP, d); c.append(float(ev(u[None], "check")[0]))
    m = json.loads((d/"manifest.json").read_text())
    print(f"{rc} run {k}: chi2 {c[-1]:.10f}  manifest recipe {m['spray_recipe']} backend {m['backend']}  {ev.t:.1f} s", flush=True)
ok = [abs(c[0]-ref[rc]) < tol, c[0] == c[1], m["spray_recipe"] == rc and m["backend"] == PL.BACKEND]
print(f"{rc} [{PL.BACKEND}]: T5 (CPU) value {ref[rc]:.10f}, diff {c[0]-ref[rc]:+.4f}, tol {tol:g} -> {'PASS' if ok[0] else 'FAIL'}; repeat identical {'PASS' if ok[1] else 'FAIL'}; manifest {'PASS' if ok[2] else 'FAIL'}")
