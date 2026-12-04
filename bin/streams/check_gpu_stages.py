#!/usr/bin/env python3
"""GPU cross-process reproducibility test, one process (docs/reviews/gpu_repeat_review_20261204.md, 2026-12-04).

Evaluates fixed model sets (CONFIG.json: list of {name, inputs, recipe, u (B, 9)} or {name, inputs, recipe, log: first logged batch
of an earlier run}) with pilots.Evaluator._models (bank 7), one batch per set, and records per model a SHA-256 hash of every stage:
params (to_params), host tables (tb: axi, orb, ...), orbit_r, release (rj, ic, t0), integration (y, chi, natt), score (m, e), chi2.
Run in several processes (and under different XLA_FLAGS) and compare with gpu_stages_compare.py: the first stage whose hash
differs names where the processes part.
Options: --save-full K: also save the release outputs (tb arrays, orbit_r, ic, t0, rj) of the first K models of each set
(for --replay); --replay DIR: use those saved release outputs instead of this process's release (integration and scoring only);
--release-cpu: run to_params / release_prepare / release_finish with JAX on the CPU (jax.default_device), the rest unchanged.
Usage: OCEN_BACKEND=cuda PYTHONPATH=src python bin/streams/check_gpu_stages.py CONFIG.json OUTDIR NAME [--save-full 3]
       [--replay DIR] [--release-cpu]
"""
import argparse, glob, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/"src")]
from ocen_stream import pilots as PL, jaxmodel as JM  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("config"); ap.add_argument("out"); ap.add_argument("name")
ap.add_argument("--save-full", type=int, default=0); ap.add_argument("--replay"); ap.add_argument("--release-cpu", action="store_true")
a = ap.parse_args(); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
CPU = jax.devices("cpu")[0]


def h(x):
    """SHA-256 (first 16 hex) of an array, or of a dict of arrays / numbers (sorted keys)."""
    if isinstance(x, dict):
        return hashlib.sha256("".join(k+h(x[k]) for k in sorted(x)).encode()).hexdigest()[:16]
    return hashlib.sha256(np.ascontiguousarray(np.asarray(x, np.float64 if np.asarray(x).dtype.kind == "f" else None)).tobytes()).hexdigest()[:16]


def on_cpu(f):
    def g(*args, **kw):
        with jax.default_device(CPU):
            return f(*args, **kw)
    return g


def run_set(S, ev):
    """one batch through ev._models with every stage captured; returns per model dict of hashes and chi2."""
    U = np.ascontiguousarray(np.clip(np.asarray(S["u"], np.float64), 0, 1)); cap = {"par": {}, "pre": {}, "rel": [], "int": []}
    tp0, rp0, rf0 = PL.to_params, JM.release_prepare, JM.release_finish
    from ocen_stream import cuspray, cspray
    integ = cuspray if PL.BACKEND == "cuda" else cspray; ig0 = integ.integrate
    rep = None
    if a.replay:
        rep = {int(Path(f).stem.split("_")[-1]): np.load(f) for f in glob.glob(f"{a.replay}/full_{S['name']}_*.npz")}

    def tp(u, ht):
        p = (on_cpu(tp0) if a.release_cpu else tp0)(u, ht); cap["par"][np.asarray(u).tobytes()] = p; return p

    def rp(params, *r):
        out = (on_cpu(rp0) if a.release_cpu else rp0)(params, *r); cap["pre"][id(out[0])] = (params, out); return out

    def rf(tb, orbit_r, *r, **k):
        out = (on_cpu(rf0) if a.release_cpu else rf0)(tb, orbit_r, *r, **k); k_ = len(cap["rel"])
        if rep is not None and k_ in rep:                                                    # replay: the saved release of process 1
            z = rep[k_]; tb2 = dict(out[0]); tb2.update({q[3:]: z[q] for q in z.files if q.startswith("tb_")})
            out = (tb2, z["ic"], z["t0"], z["rj"]); orbit_r = z["orbit_r"]
        cap["rel"].append((out, orbit_r)); return out
    PL.to_params, JM.release_prepare, JM.release_finish = tp, rp, rf
    integ.integrate = lambda *x, **k: cap["int"].append(ig0(*x, **k)) or cap["int"][-1]
    JM.RECIPE = S["recipe"]; ev.n_cost, ev.slot_cost = 0, None
    try:
        t1 = time.perf_counter(); c2, _, M, E = ev._models(U, 7); dt = time.perf_counter()-t1
    finally:
        PL.to_params, JM.release_prepare, JM.release_finish, integ.integrate = tp0, rp0, rf0, ig0
    assert len(cap["rel"]) == len(U), f"{S['name']}: {len(U)-len(cap['rel'])} models failed in the release"
    ints = cap["int"][0] if PL.BACKEND == "cuda" else cap["int"]
    rows = []
    for k in range(len(U)):
        (tb, ic, t0, rj), orbit_r = cap["rel"][k]; y, chi, natt = ints[k]
        tbh = {q: v for q, v in tb.items() if np.ndim(v) > 0}
        rows.append(dict(chi2=float(c2[k]), params=h({q: float(v) for q, v in cap["par"][U[k].tobytes()].items()}),
                         axi=h(tb["axi"]), orb=h(tb["orb"]), tb=h(tbh), orbit_r=h(orbit_r), rj=h(rj), ic=h(ic), t0=h(t0),
                         y=h(y), chi=h(chi), natt=h(natt), m=h(M[k]), e=h(E[k]), ic_device=str(getattr(ic, "devices", lambda: "numpy")())))
        if k < a.save_full:
            np.savez(O/f"full_{S['name']}_{k}.npz", ic=np.asarray(ic), t0=np.asarray(t0), rj=np.asarray(rj), orbit_r=np.asarray(orbit_r),
                     **{"tb_"+q: np.asarray(v) for q, v in tbh.items()})
    return rows, dict(dt=dt, **{q: float(v) for q, v in getattr(ev, "stage", {}).items() if np.ndim(v) == 0})


cfg = json.loads(Path(a.config).read_text()); res = dict(name=a.name, xla_flags=os.environ.get("XLA_FLAGS", ""), backend=PL.BACKEND,
                                                       release_cpu=a.release_cpu, replay=a.replay, host=os.uname().nodename,
                                                       jax=jax.__version__, devices=[str(d) for d in jax.devices()], sets={})
for k in ("JAX_COMPILATION_CACHE_DIR", "JAX_PLATFORMS"):
    res[k] = os.environ.get(k)
res["jax_compilation_cache_dir"] = jax.config.jax_compilation_cache_dir
evs = {}
for S in cfg:
    if "log" in S:
        z = np.load(sorted(glob.glob(f"{S['log']}/log/*.npz"))[0]); S = dict(S, u=z["u"].tolist(), logged=z["chi2"].tolist())
    if "n" in S:                                                                             # first n models only (quick tests)
        S = dict(S, u=S["u"][:S["n"]], logged=(S.get("logged") or [None]*S["n"])[:S["n"]])
    if S["inputs"] not in evs:
        evs[S["inputs"]] = PL.Evaluator(S["inputs"], O/f"ev_{a.name}_{len(evs)}")
    rows, t = run_set(S, evs[S["inputs"]]); res["sets"][S["name"]] = dict(recipe=S["recipe"], rows=rows, time=t, logged=S.get("logged"))
    print(f"{a.name} {S['name']}: {len(rows)} models, {t['dt']:.1f} s, chi2 {[round(r['chi2'], 3) for r in rows[:5]]} ...; ic on {rows[0]['ic_device']}", flush=True)
(O/f"stages_{a.name}.json").write_text(json.dumps(res, indent=1))
