"""CMA-ES best-fit search on the unit box (2026-12-04): refits under the Fardal and Chen release laws (docs/CHEN_RELEASE_PLAN.md).

Objective: chi2(u) of pilots.Evaluator (score bank 7, the same as the SMC runs); u in [0, 1]^9 (pilots.to_params; flat box = pilots.LIM,
as the main run). Release law from OCEN_SPRAY_RECIPE (recorded in the evaluator provenance, so one --out per recipe).
Optimiser: pycma (Hansen, arXiv:1604.00772; https://github.com/CMA-ES/pycma), bounds [0, 1] (pycma BoundTransform), population
--popsize (default 20 = one GPU batch), several independent starts:
  named starts from --starts-json {name: u}, e.g. main_best (sigma0 --sigma-seeded);
  'clump': best bank-7 model with angle < --clump-angle deg in the log of --clump-from (the low-angle clump of the main run);
  'randN': uniform random start (seed --seed + N; sigma0 --sigma-random).
Stop per start: --budget evaluations, or pycma tolx (--tolx, unit-box units). chi2 = inf (failed model) is passed as 1e10.
Model chi2 is a rugged (chaotic, ~ +-2) function of u, so after the searches the --top best distinct bank-7 points of each start, plus
the final CMA mean, are rescored with banks --rescore-banks; the start ranking uses the mean over those banks.
State: OUT/cma_<start>.pkl after every generation (resume; already-evaluated points come from the evaluator cache), OUT/cma_<start>.json
(trace: evaluations, best and median chi2 per generation; stop reason), OUT/summary.json.
Usage: OCEN_SPRAY_RECIPE=fardal|chen python -m ocen_stream.cmaes --inputs DIR --out DIR --starts-json STARTS.json
       [--starts main_best,clump,rand1,rand2] [--clump-from RUNDIR] [--budget 1000] [--fake]   (--fake: analytic two-basin target, no GPU)
"""
import argparse, json, os, pickle, time
from pathlib import Path
import numpy as np
from . import pilots as PL

D = PL.D
BIG = 1e10


def clump_start(rundir, max_angle=12.):
    """best bank-7 chi2 among logged models with angle < max_angle (unit coordinate u0 < max_angle / angle range)."""
    lo, hi = PL.LIM["angle"]; umax = (max_angle-lo)/(hi-lo); best = (np.inf, None)
    for f in sorted((Path(rundir)/"log").glob("[0-9]*.npz")):
        z = np.load(f); k = (z["bank"] == 7) & (z["u"][:, 0] < umax) & np.isfinite(z["chi2"])
        if k.any():
            j = np.argmin(np.where(k, z["chi2"], np.inf))
            if z["chi2"][j] < best[0]:
                best = (float(z["chi2"][j]), z["u"][j].copy())
    if best[1] is None:
        raise RuntimeError(f"no model with angle < {max_angle} in {rundir}")
    return best[1], best[0]


def run_start(ev, out, name, x0, sigma0, budget, popsize, seed, tolx, log=print):
    """one CMA-ES run; resumes from OUT/cma_<name>.pkl; returns the trace dict."""
    import cma
    pk, js = out/f"cma_{name}.pkl", out/f"cma_{name}.json"
    if js.exists() and json.loads(js.read_text()).get("stop"):
        return json.loads(js.read_text())
    if pk.exists():
        es, tr = pickle.loads(pk.read_bytes())
    else:
        es = cma.CMAEvolutionStrategy(list(np.clip(x0, 1e-3, 1-1e-3)), sigma0,
                                      dict(bounds=[0, 1], popsize=popsize, maxfevals=budget, seed=seed, tolx=tolx, tolfun=1e-1,
                                           tolfunhist=1e-1, verbose=-9))
        tr = dict(name=name, x0=list(map(float, x0)), sigma0=sigma0, nev=[], best=[], median=[], sigma=[],
                  chi2_x0=float(ev(np.asarray(x0)[None], f"cma_{name}_x0")[0]))                # reference: chi2 at the start point
        log(f"{name}: start chi2 {tr['chi2_x0']:.2f}", flush=True)
    while not es.stop():
        X = np.array(es.ask()); c = ev(X, f"cma_{name}"); f = np.where(np.isfinite(c), c, BIG); es.tell(list(X), list(f))
        tr["nev"].append(int(es.countevals)); tr["best"].append(float(f.min())); tr["median"].append(float(np.median(f)))
        tr["sigma"].append(float(es.sigma)); pk.write_bytes(pickle.dumps((es, tr)))
        if len(tr["nev"]) % 5 == 1:
            log(f"{name}: {es.countevals} models, gen best {f.min():.2f} median {np.median(f):.2f}, run best {es.result.fbest:.2f}, "
                f"sigma {es.sigma:.3g}", flush=True)
    tr.update(stop={k: (float(v) if np.isscalar(v) else str(v)) for k, v in es.stop().items()}, fbest=float(es.result.fbest),
              xbest=list(map(float, es.result.xbest)), xmean=list(map(float, es.result.xfavorite)), nev_total=int(es.countevals))
    js.write_text(json.dumps(tr, indent=1)); return tr


def rescore(ev, out, names, top, banks, min_sep=0.01):
    """bank-7 best `top` distinct points (L_inf separation > min_sep) of each start + its final mean, rescored with `banks`."""
    S = {}
    for nm in names:
        U, C, _, _ = ev.log.records(f"cma_{nm}"); tr = json.loads((out/f"cma_{nm}.json").read_text()); o = np.argsort(C); P = []
        for i in o:
            if np.isfinite(C[i]) and all(np.abs(U[i]-q).max() > min_sep for q in P):
                P.append(U[i])
            if len(P) == top:
                break
        P.append(np.clip(np.array(tr["xmean"]), 0, 1)); P = np.array(P); c7 = ev(P, f"cma_{nm}_mean")
        R = np.array([ev(P, f"cma_{nm}_rescore", seed=b) for b in banks]).T                     # (points, banks)
        S[nm] = [dict(u=p.tolist(), params=PL.to_params(p, ev.ht) if not ev.fake else None, chi2_bank7=float(a),
                      chi2_mean=float(np.mean(r)), chi2_sd=float(np.std(r, ddof=1)), chi2_banks=r.tolist(), is_mean=(j == len(P)-1))
                 for j, (p, a, r) in enumerate(zip(P, c7, R))]
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None); ap.add_argument("--out", required=True); ap.add_argument("--starts-json", default=None)
    ap.add_argument("--starts", default="main_best,clump,rand1,rand2"); ap.add_argument("--clump-from", default=None)
    ap.add_argument("--clump-angle", type=float, default=12.); ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--popsize", type=int, default=20); ap.add_argument("--sigma-seeded", type=float, default=0.1)
    ap.add_argument("--sigma-random", type=float, default=0.25); ap.add_argument("--tolx", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--rescore-banks", default="101,102,103,104,105,106,107,108"); ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    if not a.fake:
        import jax
        jax.config.update("jax_enable_x64", True)
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True); ev = PL.Evaluator(a.inputs, O, fake=a.fake); t0 = time.time()
    recipe = os.environ.get("OCEN_SPRAY_RECIPE", "fardal"); print(f"recipe {recipe}  out {O}", flush=True)
    SJ = json.loads(Path(a.starts_json).read_text()) if a.starts_json else {}; names = a.starts.split(","); info = {}
    for k, nm in enumerate(names):
        if nm == "clump":
            x0, c = clump_start(a.clump_from, a.clump_angle); sig = a.sigma_seeded; info[nm] = dict(source=a.clump_from, chi2_there=c)
        elif nm.startswith("rand"):
            x0 = np.random.default_rng(a.seed+int(nm[4:])).uniform(0.05, 0.95, D); sig = a.sigma_random; info[nm] = dict(source="uniform")
        else:
            x0 = np.array(SJ[nm], float); sig = a.sigma_seeded; info[nm] = dict(source=a.starts_json)
        n0, w0 = ev.nev, time.time()
        tr = run_start(ev, O, nm, x0, sig, a.budget, a.popsize, a.seed+100*k, a.tolx)
        print(f"{nm}: done, {tr['nev_total']} models, best chi2 (bank 7) {tr['fbest']:.2f}, stop {list(tr['stop'])}; "
              f"this session {ev.nev-n0} models {time.time()-w0:.0f} s", flush=True)
    banks = [int(b) for b in a.rescore_banks.split(",")]; S = rescore(ev, O, names, a.top, banks)
    best = {nm: min(S[nm], key=lambda r: r["chi2_mean"]) for nm in names}
    for nm in names:
        b = best[nm]; print(f"{nm:10s} best: chi2 bank7 {b['chi2_bank7']:.2f}  mean over banks {b['chi2_mean']:.2f} +- {b['chi2_sd']:.2f}"
                            f"  {'(CMA mean)' if b['is_mean'] else ''}  u {np.round(b['u'], 3).tolist()}", flush=True)
    (O/"summary.json").write_text(json.dumps(dict(recipe=recipe, starts=info, rescore_banks=banks, results=S,
                                                  best={nm: best[nm] for nm in names}, models=ev.nev, wall_s=time.time()-t0), indent=1))
    print(f"done: {ev.nev} models this session, {time.time()-t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
