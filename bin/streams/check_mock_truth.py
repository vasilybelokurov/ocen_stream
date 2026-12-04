#!/usr/bin/env python3
"""Ladder step 3 (2026-12-04): chi2 (bank 7) at the mock truth, for each mock, under the release law of OCEN_SPRAY_RECIPE.
Pass: a mock made with this law gives chi2 < 5 at its truth (0 up to device / chaos differences); a mock made with the other law gives
chi2 > 50. The mock's law is read from its truth.json (spray_recipe). Backend from OCEN_BACKEND.
Usage: OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=chen PYTHONPATH=src python bin/streams/check_mock_truth.py TRUTH_U.json OUTDIR MOCKDIR [MOCKDIR ...]
"""
import json, os, sys, shutil
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/"src")]
from ocen_stream import pilots as PL  # noqa: E402

u = np.array(list(json.loads(Path(sys.argv[1]).read_text()).values())[0]); O = Path(sys.argv[2]); rc = os.environ.get("OCEN_SPRAY_RECIPE", "fardal")
for M in map(Path, sys.argv[3:]):
    law = json.loads((M/"truth.json").read_text())["spray_recipe"]; d = O/f"{M.name}_{rc}"; shutil.rmtree(d, ignore_errors=True)
    c = float(PL.Evaluator(M, d)(u[None], "truth")[0]); ok = c < 5 if law == rc else c > 50
    print(f"mock made with {law}, scored with {rc} [{PL.BACKEND}]: chi2 at truth {c:.3f} -> {'PASS' if ok else 'FAIL'}", flush=True)
