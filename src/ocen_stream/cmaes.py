"""CMA-ES best-fit search on the unit box, with noise-aware selection and reporting (2026-12-04; review: docs/reviews/cma_review_20261204.md).

Objective: chi2(u) of pilots.Evaluator on score bank 7 (as the SMC runs); u in [0, 1]^9 (pilots.to_params; flat box pilots.LIM, as the
main run). Release law from OCEN_SPRAY_RECIPE (recorded in the evaluator provenance: one --out per recipe).

chi2 noise has three parts: (a) the score bank; (b) chaos at fixed release draws (offsets of ~1e-4 in u decorrelate the particles,
JOURNAL jitter test: |dchi2| 0.27 / 1.7 / 8.5 at 1e-6 / 1e-4 / 1e-2); (c) the release realisation (spray-input SEED). The best of
many bank-7 evaluations is biased low by (a)+(b); recipes are compared with (a)+(b)+(c).

Steps (each resumable; evaluations are cached by the evaluator log):
  prescan    (--prescan N) N points on bank 7: per-bin bests (10 angle x 5 distance bins) of the log of --prescan-from, if given,
             + scrambled Sobol; the --n-starts best distinct points (L_inf separation > --min-sep-start) become starts pre1..preK.
  search     pycma (Hansen arXiv:1604.00772; https://github.com/CMA-ES/pycma), bounds [0, 1], --popsize (40 = two GPU batches; step-0 fake validation: 20 failed),
             sigma0 --sigma-seeded (named / prescan starts) or --sigma-random (randN). Stop = --budget evaluations (tolfun / tolx do
             not fire on this noisy surface). Starts: names in --starts-json, 'clump' (best bank-7 model with angle < --clump-angle in
             the log of --clump-from), 'randN' (uniform), and the prescan starts.
  continue   (--continue-best K, 2026-12-05) after a first selection, the K starts with the best selected means run on from their
             saved state to --continue-budget models each (one long valley needs more than 25 generations: mock recovery
             2026-12-05, Fable + Codex reviews); then the selection is redone over all starts.
  select     per start: the start point, the --top best distinct bank-7 points and the final CMA mean, each scored at --n-off points
             (itself + offsets of --off in random directions) x --select-banks on the main inputs; the best per start by that mean;
             the --n-final best over all starts are the finalists.
  report     finalists and the --reference points (named in --starts-json) at --n-off offsets x --report-banks x every input set
             (--inputs + --alt-inputs, which differ only in the release SEED); the mean (failed models excluded, counted) and a variance
             split into bank / offset / release-seed parts.
Outputs: OUT/cma_<start>.pkl (state), cma_<start>.json (trace), cma_<start>_evals.npz (all evaluated u, chi2), prescan.npz,
summary.json. --fake edge: analytic test target with all three noise parts, failed models and its optimum on the u4 = 1 edge.
Usage: OCEN_SPRAY_RECIPE=fardal|chen python -m ocen_stream.cmaes --inputs DIR --out DIR [--alt-inputs DIR2,DIR3] [--starts-json F]
       [--starts main_best,clump,rand1] [--prescan 500 --prescan-from RUNDIR --n-starts 6] [--reference main_best] [--budget 1000]
       [--continue-best 3 --continue-budget 4000 --n-final 3]
       Calibration only (no search): --starts "" --reference main_best
"""
import argparse, json, os, pickle, time, zlib
from pathlib import Path
import numpy as np
from . import pilots as PL

D = PL.D
BIG = 1e10


# ----------------------------------------------------------------------------------------------------------------------------- fake
class FakeEdge:
    """analytic stand-in for the Evaluator with the three noise parts (step 0 of the review programme).
    truth t(u): curved valley u1 = 0.4 + 1.5 (u0 - 0.5)^2 (width 0.02), u0 ~ shallow (scale 0.25), u4 wants 1.08 (scale 0.05; optimum on
    the u4 = 1 edge), others 0.5 (scale 0.04); minimum 120 + edge term. A second basin (min ~ +12) at u0 = 0.12.
    noise: chaos 1.5 sin(1e4 u.k) (decorrelates at offsets ~1e-4, not at 1e-6); bank: N(0, 4) per (u, bank); release seed r: smooth
    3 sin(2 pi u.a_r + phi_r); ~3% failed models (inf)."""
    def __init__(self, rseed=0):
        self.rseed, self.fake, self.nev, self.ht = rseed, "edge", 0, None
        g = np.random.default_rng(1000+rseed); self.a, self.ph = g.normal(0, 0.7, D), g.uniform(0, 2*np.pi)
        self.k = np.arange(1., D+1); self.rec = []

    @staticmethod
    def truth(U):
        U = np.atleast_2d(U); o = [2, 3, 5, 6, 7, 8]                    # coordinates other than 0, 1, 4
        t1 = (120+((U[:, 0]-0.5)/0.25)**2+((U[:, 1]-0.4-1.5*(U[:, 0]-0.5)**2)/0.02)**2+((U[:, 4]-1.08)/0.05)**2
              + np.sum(((U[:, o]-0.5)/0.04)**2, 1))
        t2 = (134+((U[:, 0]-0.12)/0.05)**2+((U[:, 1]-0.7)/0.03)**2+((U[:, 4]-0.5)/0.1)**2+np.sum(((U[:, o]-0.5)/0.04)**2, 1))
        return np.minimum(t1, t2)

    def __call__(self, U, tag, seed=7):
        U = np.clip(np.atleast_2d(np.asarray(U, float)), 0, 1); c = self.truth(U)
        c = c+1.5*np.sin(1e4*U@self.k)+3*np.sin(2*np.pi*U@self.a+self.ph)
        c = c+np.array([np.random.default_rng([zlib.crc32(u.tobytes()), seed]).normal(0, 4) for u in U])
        c[np.modf(1e3*U@self.k)[0] % 1 < 0.03] = np.inf; self.nev += len(U); return c


# ---------------------------------------------------------------------------------------------------------------------------- starts
def _log_rows(rundir):
    for f in sorted((Path(rundir)/"log").glob("[0-9]*.npz")):
        z = np.load(f); k = (z["bank"] == 7) & np.isfinite(z["chi2"])
        if k.any():
            yield z["u"][k], z["chi2"][k]


def clump_start(rundir, max_angle=12.):
    """best bank-7 chi2 among logged models with angle < max_angle."""
    lo, hi = PL.LIM["angle"]; umax = (max_angle-lo)/(hi-lo); best = (np.inf, None)
    for U, C in _log_rows(rundir):
        k = U[:, 0] < umax
        if k.any() and C[k].min() < best[0]:
            best = (float(C[k].min()), U[k][np.argmin(C[k])].copy())
    if best[1] is None:
        raise RuntimeError(f"no model with angle < {max_angle} in {rundir}")
    return best[1], best[0]


def bin_bests(rundir, na=10, nd=5):
    """best bank-7 point in each (angle, distance) bin of a run's log."""
    best = {}
    for U, C in _log_rows(rundir):
        ia, idd = np.minimum((U[:, 0]*na).astype(int), na-1), np.minimum((U[:, 4]*nd).astype(int), nd-1)
        for j in np.argsort(C):
            key = (ia[j], idd[j])
            if key not in best or C[j] < best[key][0]:
                best[key] = (C[j], U[j].copy())
    return np.array([v[1] for v in best.values()]).reshape(-1, D)


def distinct(U, C, n, sep):
    """indices of the n best finite points, pairwise L_inf separation > sep."""
    out = []
    for i in np.argsort(C):
        if np.isfinite(C[i]) and all(np.abs(U[i]-U[j]).max() > sep for j in out):
            out.append(i)
        if len(out) == n:
            break
    return out


def prescan(ev, out, n, rundir, n_starts, sep, seed):
    f = out/"prescan.npz"
    if f.exists():
        z = np.load(f); return z["u"], z["chi2"], z["starts"]
    from scipy.stats import qmc
    B = bin_bests(rundir) if rundir else np.zeros((0, D))
    S = qmc.Sobol(D, scramble=True, seed=seed).random(max(n-len(B), 0)); U = np.vstack([B, S]); C = ev(U, "prescan")
    st = U[distinct(U, C, n_starts, sep)]; np.savez(f, u=U, chi2=C, starts=st, n_from_log=len(B)); return U, C, st


# ---------------------------------------------------------------------------------------------------------------------------- search
def run_start(ev, out, name, x0, sigma0, budget, popsize, seed, log=print):
    """one CMA-ES run; resumes from OUT/cma_<name>.pkl (budget may be raised on resume); returns the trace."""
    import cma
    pk, js, ez = out/f"cma_{name}.pkl", out/f"cma_{name}.json", out/f"cma_{name}_evals.npz"
    if js.exists() and json.loads(js.read_text()).get("nev_total", 0) >= budget:
        return json.loads(js.read_text())
    if pk.exists():
        es, tr, X, F = pickle.loads(pk.read_bytes()); es.opts.set({"maxfevals": budget})
    else:
        es = cma.CMAEvolutionStrategy(list(np.clip(x0, 1e-3, 1-1e-3)), sigma0,
                                      dict(bounds=[0, 1], popsize=popsize, maxfevals=budget, seed=seed, tolx=1e-12, tolfun=0,
                                           tolfunhist=0, tolflatfitness=10**9, verbose=-9))
        c0 = float(ev(np.asarray(x0)[None], f"cma_{name}_x0")[0])
        tr = dict(name=name, x0=list(map(float, x0)), sigma0=sigma0, seed=seed, chi2_x0=c0, nev=[], best=[], median=[], sigma=[])
        X, F = [], []; log(f"{name}: start chi2 {c0:.2f}", flush=True)
    while not es.stop():
        U = np.array(es.ask()); c = ev(U, f"cma_{name}"); f = np.where(np.isfinite(c), c, BIG); es.tell(list(U), list(f))
        X.append(U); F.append(c)
        tr["nev"].append(int(es.countevals)); tr["best"].append(float(f.min())); tr["median"].append(float(np.median(f)))
        tr["sigma"].append(float(es.sigma)); pk.write_bytes(pickle.dumps((es, tr, X, F)))
        if len(tr["nev"]) % 10 == 1:
            log(f"{name}: {es.countevals} models, gen best {f.min():.2f} median {np.median(f):.2f}, run best {es.result.fbest:.2f}, "
                f"sigma {es.sigma:.3g}", flush=True)
    tr.update(stop={k: str(v) for k, v in es.stop().items()}, fbest=float(es.result.fbest), xbest=list(map(float, es.result.xbest)),
              xmean=list(map(float, np.clip(es.result.xfavorite, 0, 1))), nev_total=int(es.countevals))
    np.savez(ez, u=np.vstack(X), chi2=np.concatenate(F)); js.write_text(json.dumps(tr, indent=1)); return tr


# ----------------------------------------------------------------------------------------------------------------- select and report
def offsets(P, n_off, off, seed):
    """each point followed by n_off - 1 copies offset by `off` (L2, random direction), clipped to the box."""
    g = np.random.default_rng(seed); Q = []
    for p in P:
        Q.append(p)
        for _ in range(n_off-1):
            d = g.standard_normal(D); Q.append(np.clip(p+off*d/np.linalg.norm(d), 0, 1))
    return np.array(Q)


def multi_score(evs, P, n_off, off, banks, tag, seed):
    """chi2 array (points, input sets, offsets, banks); one evaluator call per (input set, bank) -> full GPU batches."""
    Q = offsets(P, n_off, off, seed); S = np.empty((len(P), len(evs), n_off, len(banks)))
    for i, e in enumerate(evs):
        for j, b in enumerate(banks):
            S[:, i, :, j] = e(Q, tag, seed=b).reshape(len(P), n_off)
    return S


def summarise(S):
    """per point: mean over finite entries, n failed, and the variance split (bank, offset, release seed) from the finite cells."""
    out = []
    for s in S:
        fin = np.isfinite(s); r = dict(mean=float(np.mean(s[fin])) if fin.any() else np.inf, n=int(s.size), n_failed=int((~fin).sum()))
        with np.errstate(invalid="ignore"):
            sm = np.where(fin, s, np.nan); vb = np.nanmean(np.nanvar(sm, axis=2, ddof=1))          # within (set, offset): banks
            mo = np.nanmean(sm, axis=2); vo = np.nanmean(np.nanvar(mo, axis=1, ddof=1)) if s.shape[1] and s.shape[1] > 0 else np.nan
            ms = np.nanmean(mo, axis=1); vs = np.nanvar(ms, ddof=1) if len(ms) > 1 else np.nan
        nb, no = s.shape[2], s.shape[1]
        r.update(sd_bank=float(np.sqrt(vb)), sd_offset=float(np.sqrt(max(vo-vb/nb, 0))) if np.isfinite(vo) else None,
                 sd_seed=float(np.sqrt(max(vs-vo/no, 0))) if np.isfinite(vs) else None)
        ns = s.shape[0]; parts = [r["sd_bank"]**2/(ns*no*nb), (r["sd_offset"] or 0)**2/(ns*no), (r["sd_seed"] or 0)**2/ns]
        r["sd_of_mean"] = float(np.sqrt(sum(parts)))                                             # (needs >= 2 input sets for the seed part)
        out.append(r)
    return out


def params(ev, u):
    try:
        return PL.to_params(u, ev.ht) if getattr(ev, "ht", None) is not None else None
    except Exception as e:                                                                       # e.g. corotation not bracketed
        return dict(error=str(e))


# ------------------------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=None); ap.add_argument("--alt-inputs", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--starts-json", default=None); ap.add_argument("--starts", default="")
    ap.add_argument("--clump-from", default=None); ap.add_argument("--clump-angle", type=float, default=12.)
    ap.add_argument("--prescan", type=int, default=0); ap.add_argument("--prescan-from", default=None)
    ap.add_argument("--n-starts", type=int, default=10); ap.add_argument("--min-sep-start", type=float, default=0.15)
    ap.add_argument("--budget", type=int, default=1000); ap.add_argument("--popsize", type=int, default=40)
    ap.add_argument("--sigma-seeded", type=float, default=0.1); ap.add_argument("--sigma-random", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--n-off", type=int, default=4); ap.add_argument("--off", type=float, default=1e-4)
    ap.add_argument("--select-banks", default="101,102,103,104"); ap.add_argument("--report-banks", default="109,110,111,112")
    ap.add_argument("--n-final", type=int, default=2); ap.add_argument("--reference", default="")
    ap.add_argument("--continue-best", type=int, default=0); ap.add_argument("--continue-budget", type=int, default=4000)
    ap.add_argument("--fake", default=None, choices=[None, "edge"]); a = ap.parse_args()
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if a.fake:
        alts = [s for s in a.alt_inputs.split(",") if s]
        ev = FakeEdge(0); evs = [ev]+[FakeEdge(k+1) for k in range(len(alts))]
    else:
        import jax
        jax.config.update("jax_enable_x64", True)
        ev = PL.Evaluator(a.inputs, O, fake=False); evs = [ev]
        for d in (s for s in a.alt_inputs.split(",") if s):
            evs.append(PL.Evaluator(d, O/f"alt_{Path(d).name}", fake=False))
    recipe = os.environ.get("OCEN_SPRAY_RECIPE", "fardal"); print(f"recipe {recipe}  out {O}  input sets {len(evs)}", flush=True)
    SJ = json.loads(Path(a.starts_json).read_text()) if a.starts_json else {}
    starts, info = [], {}
    for nm in (s for s in a.starts.split(",") if s):
        if nm == "clump":
            x0, c = clump_start(a.clump_from, a.clump_angle); starts.append((nm, x0, a.sigma_seeded)); info[nm] = dict(source=a.clump_from, chi2_there=c)
        elif nm.startswith("rand"):
            x0 = np.random.default_rng([a.seed, zlib.crc32(nm.encode())]).uniform(0.05, 0.95, D); starts.append((nm, x0, a.sigma_random))
            info[nm] = dict(source="uniform")
        else:
            starts.append((nm, np.array(SJ[nm], float), a.sigma_seeded)); info[nm] = dict(source=a.starts_json)
    if a.prescan:
        U, C, st = prescan(ev, O, a.prescan, a.prescan_from, a.n_starts, a.min_sep_start, a.seed)
        print(f"prescan: {len(U)} points, best {np.nanmin(np.where(np.isfinite(C), C, np.nan)):.2f}; starts chi2 "
              f"{[round(float(C[np.flatnonzero((U == s).all(1))[0]]), 1) for s in st]}", flush=True)
        for k, s in enumerate(st):
            starts.append((f"pre{k+1}", s, a.sigma_seeded)); info[f"pre{k+1}"] = dict(source="prescan")
    # search
    def candidates(nm, x0, sig, budget):
        n0, w0 = ev.nev, time.time()
        tr = run_start(ev, O, nm, x0, sig, budget, a.popsize, a.seed*1000+zlib.crc32(nm.encode()) % 1000)
        z = np.load(O/f"cma_{nm}_evals.npz"); idx = distinct(z["u"], z["chi2"], a.top, 0.01)
        print(f"{nm}: {tr['nev_total']} models, start {tr['chi2_x0']:.2f}, best bank 7 {tr['fbest']:.2f}; this session {ev.nev-n0} "
              f"models {time.time()-w0:.0f} s", flush=True)
        return np.vstack([np.array(tr["x0"])[None], z["u"][idx], np.array(tr["xmean"])[None]])

    def select(cand):
        """per start, the best of its candidates (start point included) by the mean over select banks x offsets (cached repeats)."""
        names = list(cand); P = np.vstack([cand[n] for n in names]); owner, kind = [], []
        for n in names:
            owner += [n]*len(cand[n]); kind += ["start"]+["best"]*(len(cand[n])-2)+["cma_mean"]
        S = summarise(multi_score([ev], P, a.n_off, a.off, [int(b) for b in a.select_banks.split(",")], "cma_select", a.seed+7))
        sel = [dict(start=o, kind=k, u=p.tolist(), **s) for o, k, p, s in zip(owner, kind, P, S)]; per = {}
        for r in sel:
            if r["start"] not in per or r["mean"] < per[r["start"]]["mean"]:
                per[r["start"]] = r
        for nm, r in per.items():
            print(f"select {nm:10s} {r['kind']:8s} mean {r['mean']:.2f} (sd bank {r['sd_bank']:.2f}, failed {r['n_failed']}/{r['n']})", flush=True)
        return sel, per

    cand = {nm: candidates(nm, x0, sig, a.budget) for nm, x0, sig in starts}
    res = dict(recipe=recipe, starts=info, args=vars(a))
    fin = np.zeros((0, D)); fin_from = []
    if cand:
        sel, per = select(cand)
        if a.continue_best:
            top = [r["start"] for r in sorted(per.values(), key=lambda r: r["mean"])[:a.continue_best]]
            print(f"continue {top} to {a.continue_budget} models each", flush=True); res["stage1_best_per_start"] = per
            X0 = {nm: (x0, sig) for nm, x0, sig in starts}
            for nm in top:
                cand[nm] = candidates(nm, *X0[nm], a.continue_budget)
            sel, per = select(cand); res["continued"] = top
        best = sorted(per.values(), key=lambda r: r["mean"])[:a.n_final]; fin = np.array([r["u"] for r in best]).reshape(-1, D)
        fin_from = [r["start"] for r in best]; res["select"] = sel; res["best_per_start"] = per
    refs = [s for s in a.reference.split(",") if s]
    R = np.vstack([fin]+[np.array(SJ[r], float)[None] for r in refs]) if (len(fin) or refs) else np.zeros((0, D))
    if len(R):
        S = summarise(multi_score(evs, R, a.n_off, a.off, [int(b) for b in a.report_banks.split(",")], "cma_report", a.seed+11))
        labels = [f"final{k+1}<-{s}" for k, s in enumerate(fin_from)]+[f"ref:{r}" for r in refs]
        res["report"] = [dict(label=l, u=u.tolist(), params=params(ev, u), **s) for l, u, s in zip(labels, R, S)]
        for r in res["report"]:
            print(f"report {r['label']:22s} mean {r['mean']:.2f}  sd bank {r['sd_bank']:.2f} offset {r['sd_offset']} seed {r['sd_seed']}"
                  f"  failed {r['n_failed']}/{r['n']}", flush=True)
    res.update(models=int(sum(e.nev for e in evs)), wall_s=time.time()-t0)
    (O/"summary.json").write_text(json.dumps(res, indent=1, default=float)); print(f"done: {res['models']} models this session", flush=True)


if __name__ == "__main__":
    main()
