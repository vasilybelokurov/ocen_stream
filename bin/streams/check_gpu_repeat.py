#!/usr/bin/env python3
"""Why does a re-evaluated model sometimes give another chi2 on the GPU (Fardal; GPU ladder 2026-12-04, job 42520659)?

Takes the first logged batch (20 models) of an earlier run and evaluates its models again with Evaluator._models, in several ways,
each twice: the same batch of 20; the 20 in another model order; the first 10 one at a time; the first 10 in groups of 3 in reverse
order; the batch of 20 with the release computed in 1 thread (not a thread pool); the batch of 20 with a random particle launch order.
Records per model the release ICs (ic, t0), the integrated particles (y, attempts) and chi2, and compares every evaluation with the
first "batch20" one bit for bit, so the first stage that differs is named. Release law from OCEN_SPRAY_RECIPE, backend OCEN_BACKEND.
Usage: OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=fardal PYTHONPATH=src python bin/streams/check_gpu_repeat.py MOCKDIR RUNDIR OUT.json [N]
(N < 20: a quick code test on the first N models, e.g. N = 3 on the Mac.)
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/"src")]
from ocen_stream import pilots as PL, jaxmodel as JM  # noqa: E402

MOCK, RUN, OUTF = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
NQ = int(sys.argv[4]) if len(sys.argv) > 4 else 20
z = np.load(sorted(glob.glob(str(RUN/"log/*.npz")))[0]); U20, C20, bank = z["u"][:NQ], z["chi2"][:NQ], int(z["bank"][0])
ev = PL.Evaluator(MOCK, OUTF.parent/f"{OUTF.stem}_ev"); NP = [0]


def run(U, order_seed=None, serial=False):
    """evaluate rows U as one batch; returns per row dict(chi2, ic, t0, y, natt)."""
    rel, out = [], []
    rf0, ig0 = JM.release_finish, None
    from ocen_stream import cuspray, cspray
    integ = cuspray if PL.BACKEND == "cuda" else cspray; ig0 = integ.integrate
    JM.release_finish = lambda *a, **k: rel.append(rf0(*a, **k)) or rel[-1]
    integ.integrate = lambda *a, **k: out.append(ig0(*a, **k)) or out[-1]
    cpu0 = os.cpu_count
    try:
        if serial:
            os.cpu_count = lambda: 1
        ev.n_cost = 0; ev.slot_cost = None                                                   # default launch order (no history)
        if order_seed is not None:                                                           # random launch order of the particle slots
            ev.n_cost = 1; ev.slot_cost = np.random.default_rng(order_seed).random(NP[0])
        c2 = ev._models(U, bank)[0]
    finally:
        JM.release_finish, integ.integrate, os.cpu_count = rf0, ig0, cpu0
    assert len(rel) == len(U), "a model failed in the release"
    NP[:] = [len(np.asarray(rel[0][2]))]
    ys = out[0] if PL.BACKEND == "cuda" else out
    return [dict(chi2=float(c2[k]), ic=np.asarray(rel[k][1]), t0=np.asarray(rel[k][2]), y=ys[k][0], natt=ys[k][2]) for k in range(len(U))]


NS = min(10, NQ); perm = np.random.default_rng(3).permutation(NQ); grp = [g for g in ([9, 8, 7], [6, 5, 4], [3, 2, 1], [0]) if max(g) < NS]
grp = grp if NQ >= 10 else [list(range(NS-1, 0, -1)), [0]]
ways = {"batch20": lambda: run(U20), "batch20_perm": lambda: dict(zip(perm.tolist(), run(U20[perm]))),
        "single": lambda: {k: run(U20[[k]])[0] for k in range(NS)},
        "groups3_rev": lambda: {k: r for g in grp for k, r in zip(g, run(U20[g]))},
        "batch20_serial": lambda: run(U20, serial=True), "batch20_order": lambda: run(U20, order_seed=11)}
R = {}
for w, f in ways.items():
    for rep in (1, 2):
        r = f(); R[f"{w}#{rep}"] = dict(enumerate(r)) if isinstance(r, list) else r
        print(f"{w}#{rep} done", flush=True)
ref = R["batch20#1"]; res = {"recipe": JM.RECIPE, "backend": PL.BACKEND, "bank": bank, "logged_chi2": C20.tolist(), "rows": {}}
print(f"\n{JM.RECIPE} [{PL.BACKEND}] bank {bank}: chi2 per model; '=' bit-identical to batch20#1, else first differing stage")
for k in range(NQ):
    row = {}
    for name, r in R.items():
        if k not in r:
            continue
        a, b = r[k], ref[k]
        stage = ("=" if a["chi2"] == b["chi2"] and np.array_equal(a["y"], b["y"]) else
                 "ic" if not (np.array_equal(a["ic"], b["ic"]) and np.array_equal(a["t0"], b["t0"])) else
                 "y" if not np.array_equal(a["y"], b["y"]) else "score")
        row[name] = dict(chi2=a["chi2"], stage=stage, ic_maxabs=float(np.abs(a["ic"]-b["ic"]).max()),
                         y_maxabs=float(np.abs(a["y"]-b["y"]).max()), n_y_diff=int(np.sum(np.any(a["y"] != b["y"], 1))),
                         natt_diff=int(np.sum(a["natt"] != b["natt"])))
    res["rows"][k] = row
    print(f"{k:2d} logged {C20[k]:9.3f} | " + "  ".join(f"{n.split('#')[0][:10]}{n[-2:]} {v['chi2']:.3f}{'' if v['stage'] == '=' else ' ['+v['stage']+' n'+str(v['n_y_diff'])+']'}"
                                            for n, v in row.items()), flush=True)
nd = {n: sum(res["rows"][k][n]["stage"] != "=" for k in res["rows"] if n in res["rows"][k]) for n in R}
res["n_differ"] = nd; print("models differing from batch20#1:", nd)
print("logged vs batch20#1 identical:", int(np.sum(C20 == np.array([ref[k]["chi2"] for k in range(NQ)]))), "of", NQ)
OUTF.write_text(json.dumps(res, indent=1))
