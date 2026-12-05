"""MCMC from the CMA-ES best fit (2026-12-05; replaces the SMC for the posterior; user decision after the mock CMA-ES recovery).

Target: p(u | data) proportional to exp(-chi2(u) / 2) on the unit box (flat prior, as smc.py), chi2 on score bank 7.
Start: the CMA-ES finalist final1 of --cma RUNDIR (summary.json, report section); walkers drawn from N(u_best, s^2 sigma^2 C) of
that start's final CMA state (cma_<start>.pkl: the valley shape CMA-ES learned), s = --init-scale, kept inside the box.
Sampler: smc.polish (emcee 3, 80% DEMove + 20% StretchMove, vectorised: each half-ensemble one evaluator batch; HDF5 backend
OUT/polish.h5, resumes; integrated autocorrelation times in OUT/polish_tau.json). More steps: resubmit with a larger --steps.
Convergence (emcee docs, https://emcee.readthedocs.io/en/stable/tutorials/autocorr/): steps >= 50 tau.
Usage: python -m ocen_stream.mcmc --inputs DIR --out DIR --cma CMA_RUNDIR [--walkers 40 --steps 500 --init-scale 1]
       Test: --fake gauss|valley --cma DIR (DIR from --make-fake-cma: a short CMA-ES run on the same analytic target)
"""
import argparse, json, pickle, time
from pathlib import Path
import numpy as np
from . import pilots as PL
from .smc import polish

D = PL.D


def cma_start(rundir, label="final1"):
    """u of the CMA finalist `label` and the covariance sigma^2 C of its start's final CMA state."""
    rundir = Path(rundir); s = json.loads((rundir/"summary.json").read_text())
    r = next(r for r in s["report"] if r["label"].startswith(label+"<-")); start = r["label"].split("<-")[1]
    es = pickle.loads((rundir/f"cma_{start}.pkl").read_bytes())[0]
    return np.asarray(r["u"], float), es.sigma**2*np.asarray(es.C, float), dict(label=r["label"], chi2_report=r["mean"], start=start)


def init_walkers(u, cov, n, scale, seed):
    """n draws from N(u, scale^2 cov), redrawn until inside (0, 1)^D."""
    g = np.random.default_rng(seed); L = np.linalg.cholesky(cov*scale**2+1e-14*np.eye(D)); out = []
    while len(out) < n:
        x = u+g.standard_normal(D)@L.T
        if np.all((x > 0) & (x < 1)):
            out.append(x)
    return np.array(out)


def make_fake_cma(out, fake, seed=1, budget=3000):
    """short CMA-ES run on the analytic target from a random start, written as a CMA run directory (summary + pickle)."""
    from .cmaes import run_start
    out = Path(out); out.mkdir(parents=True, exist_ok=True); ev = PL.Evaluator(None, out, fake=fake)
    x0 = np.random.default_rng(seed).uniform(0.2, 0.8, D)
    tr = run_start(ev, out, "pre1", x0, 0.1, budget, 40, seed, log=lambda *a, **k: None)
    (out/"summary.json").write_text(json.dumps(dict(report=[dict(label="final1<-pre1", u=tr["xmean"], mean=tr["fbest"])])))
    return tr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--inputs", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--cma", required=True); ap.add_argument("--walkers", type=int, default=40); ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--init-scale", type=float, default=1.); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--fake", default=None, choices=[None, "gauss", "valley"]); ap.add_argument("--make-fake-cma", action="store_true")
    a = ap.parse_args(); O = Path(a.out); O.mkdir(parents=True, exist_ok=True)
    if a.make_fake_cma:
        tr = make_fake_cma(a.cma, a.fake); print(f"fake CMA run: {tr['nev_total']} models, best {tr['fbest']:.2f}"); return
    if not a.fake:
        import jax
        jax.config.update("jax_enable_x64", True)
    u, cov, info = cma_start(a.cma); p0 = init_walkers(u, cov, a.walkers, a.init_scale, a.seed)
    sd = np.sqrt(np.diag(cov))
    (O/"mcmc_init.json").write_text(json.dumps(dict(cma=a.cma, u_best=u.tolist(), cma_sd=sd.tolist(), init_scale=a.init_scale, **info)))
    print(f"start {info['label']} (report chi2 {info['chi2_report']:.2f}); CMA sd {np.round(sd, 4).tolist()}", flush=True)
    ev = PL.Evaluator(a.inputs, O, fake=a.fake or False); t0 = time.time()
    polish(ev, O, p0, beta=1., nwalkers=a.walkers, nsteps=a.steps, seed=a.seed)
    tau = json.loads((O/"polish_tau.json").read_text())
    print("done", json.dumps(dict(evaluations=ev.nev, gpu_s=ev.t, wall_s=time.time()-t0, steps=tau["steps"], tau_max=max(tau["tau"]),
                                  steps_over_tau=tau["n_over_tau"])), flush=True)


if __name__ == "__main__":
    main()
