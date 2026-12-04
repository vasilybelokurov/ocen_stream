#!/usr/bin/env python3
"""Rescore the final population of an SMC run on other score inputs (step 2 of the SMC-vs-CMA check, 2026-12-04).

The main SMC run (smc_main_n1200, Fardal, old 25-number vector) ended with 1200 members (1076 distinct). On the current inputs
(24-number vector) under the release law of OCEN_SPRAY_RECIPE:
  1. every distinct member on score bank 7 -> the SMC population's chi2 on today's data;
  2. the --top best distinct members (L_inf > 0.01) plus the named --reference points: the CMA-ES report procedure
     (cmaes.multi_score: --inputs + --alt-inputs (other release SEEDs) x --n-off offsets of 1e-4 x banks 109-112) -> the reference
     value a CMA-ES refit must reach, with its noise split (bank / offset / release seed).
Usage: OCEN_SPRAY_RECIPE=fardal python bin/streams/smc_population_rescore.py --run RUNDIR --inputs DIR --alt-inputs D2,D3 --out OUT
       [--starts-json F --reference main_best] [--top 10]     -> OUT/summary.json, OUT/population.npz
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"src")]
import jax
jax.config.update("jax_enable_x64", True)
from ocen_stream import pilots as PL  # noqa: E402
from ocen_stream.cmaes import multi_score, summarise, distinct, params  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--inputs", required=True)
ap.add_argument("--alt-inputs", default=""); ap.add_argument("--out", required=True); ap.add_argument("--starts-json", default=None)
ap.add_argument("--reference", default=""); ap.add_argument("--top", type=int, default=10); ap.add_argument("--n-off", type=int, default=4)
ap.add_argument("--report-banks", default="109,110,111,112"); a = ap.parse_args()
O = Path(a.out); O.mkdir(parents=True, exist_ok=True); t0 = time.time()
ev = PL.Evaluator(a.inputs, O, fake=False); evs = [ev]+[PL.Evaluator(d, O/f"alt_{Path(d).name}", fake=False) for d in a.alt_inputs.split(",") if d]
z = np.load(Path(a.run)/"smc_final.npz"); X, iu = np.unique(z["x"], axis=0, return_index=True); c_old = z["c"][iu]
C = ev(X, "pop_bank7"); np.savez(O/"population.npz", u=X, chi2_new=C, chi2_old=c_old)
print(f"population: {len(X)} distinct; new-vector bank-7 chi2 min {np.nanmin(C):.2f} median {np.median(C[np.isfinite(C)]):.2f}; "
      f"old min {c_old.min():.2f}; failed {int(np.sum(~np.isfinite(C)))}", flush=True)
idx = distinct(X, C, a.top, 0.01); SJ = json.loads(Path(a.starts_json).read_text()) if a.starts_json else {}
refs = [r for r in a.reference.split(",") if r]; P = np.vstack([X[idx]]+[np.array(SJ[r], float)[None] for r in refs])
labels = [f"pop{k+1}" for k in range(len(idx))]+[f"ref:{r}" for r in refs]
S = summarise(multi_score(evs, P, a.n_off, 1e-4, [int(b) for b in a.report_banks.split(",")], "pop_report", 11))
rep = [dict(label=l, u=u.tolist(), params=params(ev, u), chi2_bank7=float(c) if l.startswith("pop") else None, **s)
       for l, u, s, c in zip(labels, P, S, list(C[idx])+[np.nan]*len(refs))]
for r in rep:
    print(f"{r['label']:14s} bank7 {r['chi2_bank7'] if r['chi2_bank7'] is not None else float('nan'):7.2f}  reported {r['mean']:7.2f} +- "
          f"{r['sd_of_mean']:.2f}  sd bank {r['sd_bank']:.2f} offset {r['sd_offset']} seed {r['sd_seed']}  failed {r['n_failed']}/{r['n']}", flush=True)
(O/"summary.json").write_text(json.dumps(dict(recipe=os.environ.get("OCEN_SPRAY_RECIPE", "fardal"), run=a.run, inputs=a.inputs,
                                              alt_inputs=a.alt_inputs, report=rep, models=int(sum(e.nev for e in evs)), wall_s=time.time()-t0), indent=1, default=float))
print(f"done: {sum(e.nev for e in evs)} models, {time.time()-t0:.0f} s", flush=True)
