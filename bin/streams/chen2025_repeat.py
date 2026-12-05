#!/usr/bin/env python3
"""Repeat of the Chen et al. 2025 (arXiv:2408.01496, ApJS 276, 32) spray-vs-N-body comparison, Sec. IV (2026-12-05; user request).

Protocol as in the paper (Sec. II.1, IV; 'NS' = not stated there, our choice):
- Host: McMillan17 (agama data/McMillan17.ini), static; Sec. IV says that suite uses McMillan. External analytic field (NS).
- Cluster: King W = 8, M0 = 1e5 Msun, 10^4 particles of 10 Msun, outer radius = r_tid of their Eq. 1 at the start,
  (r_t/R)^3 = (M/M_g(R)) / (3 - dlnM_g/dlnR), M_g = spherical enclosed mass of the host. Sampled with agama (ergodic DF).
- N-body: falcON (pyfalcon), P1 kernel, softening 1 pc, kick-drift-kick, fixed step 2^-13 time units (kpc/(km/s), 0.1194 Myr),
  3 Gyr; snapshots every 5 Myr (NS). Orbits start at apocentre R = 40 kpc in the disc plane (x axis); circular or e = 0.6
  (Rapo/Rperi = 4, pericentre 10 kpc, velocity by bisection); polar = same speed, velocity along z instead of y.
- Bound mass M(t): energy in the cluster's own field (pyfalcon over the bound set, 3 iterations) + kinetic energy relative to the
  centre (shrinking spheres; mean velocity within 0.5 r_tid0) < 0 (NS beyond 'zero energy with self-gravity').
- Sprays (agama, the authors' reference functions from github.com/ybillchen/particle_spray agama_stream.ipynb, MIT licence,
  copied below): one particle each time M(t) (running minimum, linear between snapshots) drops by 10 Msun, trailing or leading with
  equal probability. Progenitor orbit: host-only orbit from the same start (NS). Chen: progenitor = Plummer of scale 4 pc (as the
  reference notebook; paper: point mass, a = 0-4 pc makes no difference) with mass M(t) (agama 'scale' modifier), moving on the
  orbit. Fardal: Fardal+2015 (gala_modified=False: dispersions 0.4) without progenitor gravity, as in the paper.
- Measures (Sec. IV): Galactocentric spherical frame with the x axis on the progenitor and z along its angular momentum: phi1, phi2
  [deg], R [kpc], mu_phi1, mu_phi2 [deg/Myr... reported as km/s/kpc], V_R [km/s]; progenitor values subtracted from R, mu_phi1, V_R.
  std over all escaped particles (N-body: E > 0) and per arm (NS). Snapshots: last for circular, last pericentre and apocentre for
  e = 0.6. Action-space D_KL(spray || N-body) = mean over spray particles of ln(p_spray / q_nbody), Gaussian KDE (scipy default
  bandwidth, NS) in (dJphi, dJr) for in-plane, (dJz, dJr) for polar orbits; agama Staeckel fudge.
Paper's results to compare with (text, Sec. IV): Fardal phi2 / mu_phi2 std 15-30% low (circular), 30-50% low (e = 0.6); V_R 30%
(40%) low; phi1 std 10-30% high; Chen within ~10% (circular: ~20% wider); D_KL Chen < 0.15 (circular) / < 0.1 (e = 0.6), Fardal
1.6-2 (circular in-plane), 0.6-1 (circular polar), 0.4-1 (e = 0.6).
Usage: OCEN_RUNS_DIR=... python bin/streams/chen2025_repeat.py nbody --orbit circ_plane      (one process per orbit)
       OCEN_RUNS_DIR=... python bin/streams/chen2025_repeat.py rebound --orbit circ_plane    (redo centres / bound sets of a run)
       OCEN_RUNS_DIR=... python bin/streams/chen2025_repeat.py analyse                       (sprays + measures + plots)
Outputs: $OCEN_RUNS_DIR/chen2025_repeat_20261205/<orbit>/ (snapshots, mass.npz); results/streams/chen2025_repeat.json;
plots/chen2025_repeat_*.png.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import agama
import pyfalcon

agama.setUnits(length=1, velocity=1, mass=1)
G = agama.G; TU = agama.getUnits()["time"]          # Myr per time unit
ROOT = Path(__file__).resolve().parents[2]; RUN = Path(os.environ["OCEN_RUNS_DIR"])/os.environ.get("CHEN_REPEAT_NAME", "chen2025_repeat_20261205")
POT_FILE = os.path.join(os.path.dirname(agama.__file__), "data", "McMillan17.ini")
if not os.path.exists(POT_FILE):
    POT_FILE = os.environ["AGAMA_MCMILLAN17"]
M0, NP, W0, EPS, RAPO = 1e5, 10000, 8., 1e-3, 40.
DT, TEND, SNAP = 2.**-13, float(os.environ.get("CHEN_REPEAT_TEND_MYR", 3000.))/TU, 5./TU   # (env: short smoke tests)
ORBITS = ("circ_plane", "ecc_plane", "circ_polar", "ecc_polar")


def host():
    return agama.Potential(POT_FILE)


def r_tid_eq1(pot, R, M):
    mg = lambda r: pot.enclosedMass(r)
    dl = (np.log(mg(R*1.01))-np.log(mg(R/1.01)))/np.log(1.01**2)
    return R*((M/mg(R))/(3-dl))**(1/3)


def start(pot, name):
    """phase-space start at apocentre (RAPO, 0, 0); circular: vy = v_circ; e = 0.6: speed with min r = RAPO/4 (bisection)."""
    vc = float(np.sqrt(-RAPO*pot.force([RAPO, 0, 0])[0]))
    mk = lambda v: np.array([RAPO, 0, 0, 0, v, 0.]) if "plane" in name else np.array([RAPO, 0, 0, 0, 0, v])
    if name.startswith("circ"):
        return mk(vc)
    lo, hi = 1., vc
    for _ in range(60):
        v = 0.5*(lo+hi); o = agama.orbit(potential=pot, ic=mk(v), time=3., trajsize=6001)[1]
        rmin = np.min(np.linalg.norm(o[:, :3], axis=1)); lo, hi = (v, hi) if rmin < RAPO/4 else (lo, v)
    return mk(0.5*(lo+hi))


# ------------------------------------------------------------------------------------------------------------------- N-body
def centre(x, v, guess, rt):
    c = guess.copy()
    for rad in (4*rt, 2*rt, rt, 0.5*rt, 0.25*rt):
        s = np.linalg.norm(x-c, axis=1) < rad
        if s.sum() < 20:
            break
        c = x[s].mean(0)
    s = np.linalg.norm(x-c, axis=1) < 0.5*rt
    return c, v[s].mean(0)


def bound(x, v, m, c, vc):
    b = np.ones(len(x), bool)
    for _ in range(3):
        _, phi = pyfalcon.gravity(x[b], G*m[b], EPS, kernel=1)
        e = np.full(len(x), np.inf); e[b] = 0.5*np.sum((v[b]-vc)**2, 1)+phi
        nb = e < 0
        if nb.sum() == b.sum() and np.all(nb == b):
            break
        b = nb
        if b.sum() < 2:
            break
    return b


def track(x, v, m, prev_b, c_prev, rt):
    """centre and bound set; the centre search starts at the median position of the stars bound at the previous snapshot (the
    cluster moves ~1 kpc between snapshots: starting from the previous centre lost it -- bug of the first runs, fixed 2026-12-05)."""
    guess = np.median(x[prev_b], 0) if prev_b.sum() >= 20 else c_prev
    c, vc = centre(x, v, guess, rt); return c, vc, bound(x, v, m, c, vc)


def rebound(name):
    """recompute centre, centre velocity and bound set of every saved snapshot (positions and velocities are untouched)."""
    O = RUN/name; rt = json.load(open(O/"setup.json"))["r_tid0"]; files = sorted(O.glob("snap_*.npz")); m = np.full(NP, M0/NP)
    T, MB, C, VC = [], [], [], []; b = np.ones(NP, bool); c = None
    for f in files:
        z = dict(np.load(f)); x, v = z["x"].astype(float), z["v"].astype(float)
        c, vc, b = track(x, v, m, b, z["c"] if c is None else c, rt)
        z.update(bound=b, c=c, vc=vc); np.savez(f, **z); T.append(float(z["t"])); MB.append(m[b].sum()); C.append(c); VC.append(vc)
    np.savez(O/"mass.npz", t=np.array(T), m=np.array(MB), c=np.array(C), vc=np.array(VC))
    print(f"{name}: bound mass " + "  ".join(f"{T[k]*TU:.0f} Myr {MB[k]:.0f}" for k in range(0, len(T), max(len(T)//6, 1))) + f"  final {MB[-1]:.0f}")


def nbody(name):
    pot = host(); O = RUN/name; O.mkdir(parents=True, exist_ok=True)
    rt = r_tid_eq1(pot, RAPO, M0)
    k = agama.Potential(type="King", mass=M0, scaleRadius=1., W0=W0); r = np.logspace(-3, 3, 4000)
    rout = r[k.density(np.column_stack([r, 0*r, 0*r])) > 0].max()           # truncation radius of the unit-scale model
    king = agama.Potential(type="King", mass=M0, scaleRadius=rt/rout, W0=W0)
    df = agama.DistributionFunction(type="QuasiSpherical", potential=king, density=king)
    np.random.seed(20261205); agama.setRandomSeed(20261205)
    xv, _ = agama.GalaxyModel(king, df).sample(NP); m = np.full(NP, M0/NP)
    w0 = start(pot, name); x = xv[:, :3]+w0[:3]; v = xv[:, 3:]+w0[3:]
    json.dump(dict(r_tid0=rt, king_scale=rt/rout, w0=w0.tolist(), dt=DT, tend=TEND, eps=EPS, n=NP, pot=POT_FILE), open(O/"setup.json", "w"), indent=1)
    acc = lambda x: pyfalcon.gravity(x, G*m, EPS, kernel=1)[0]+pot.force(x)
    a = acc(x); n = int(round(TEND/DT)); every = int(round(SNAP/DT)); T, MB, C, VC = [], [], [], []; c = w0[:3].copy(); b = np.ones(NP, bool); t0 = time.time()
    for i in range(n+1):
        if i % every == 0:
            c, vc, b = track(x, v, m, b, c, rt)
            T.append(i*DT); MB.append(m[b].sum()); C.append(c.copy()); VC.append(vc.copy())
            np.savez(O/f"snap_{i//every:04d}.npz", t=i*DT, x=x.astype(np.float32), v=v.astype(np.float32), bound=b, c=c, vc=vc)
            if (i//every) % 20 == 0:
                print(f"{name} t {i*DT*TU:7.1f} Myr  M_bound {MB[-1]:9.1f}  r {np.linalg.norm(c):6.2f}  {time.time()-t0:6.0f} s", flush=True)
        if i == n:
            break
        v += 0.5*DT*a; x += DT*v; a = acc(x); v += 0.5*DT*a
    np.savez(O/"mass.npz", t=np.array(T), m=np.array(MB), c=np.array(C), vc=np.array(VC))
    print(f"{name} done {time.time()-t0:.0f} s; final bound mass {MB[-1]:.0f}")


# --------------------------------------------------------------------- reference spray functions (Chen 2024, MIT; verbatim)
def get_rot_mat(x, y, z, vx, vy, vz):
    Lx = y * vz - z * vy
    Ly = z * vx - x * vz
    Lz = x * vy - y * vx
    r = (x*x + y*y + z*z)**0.5
    L = (Lx*Lx + Ly*Ly + Lz*Lz)**0.5
    R = np.zeros((len(x), 3, 3))
    R[:,0,0] = x/r
    R[:,0,1] = y/r
    R[:,0,2] = z/r
    R[:,2,0] = Lx/L
    R[:,2,1] = Ly/L
    R[:,2,2] = Lz/L
    R[:,1,0] = R[:,0,2] * R[:,2,1] - R[:,0,1] * R[:,2,2]
    R[:,1,1] = R[:,0,0] * R[:,2,2] - R[:,0,2] * R[:,2,0]
    R[:,1,2] = R[:,0,1] * R[:,2,0] - R[:,0,0] * R[:,2,1]
    return R, L, r


def get_d2Phi_dr2(pot_host, x, y, z):
    r = (x*x + y*y + z*z)**0.5
    der = pot_host.forceDeriv(np.column_stack([x,y,z]))[1]
    d2Phi_dr2 = -(x**2  * der[:,0] + y**2  * der[:,1] + z**2  * der[:,2] +
                  2*x*y * der[:,3] + 2*y*z * der[:,4] + 2*z*x * der[:,5]) / r**2
    return d2Phi_dr2


def create_ic_chen25(rng, pot_host, orb_sat, mass_sat):
    N = len(orb_sat)
    x, y, z, vx, vy, vz = orb_sat.T
    R, L, r = get_rot_mat(x, y, z, vx, vy, vz)
    d2Phi_dr2 = get_d2Phi_dr2(pot_host, x, y, z)
    Omega = L / r**2
    r_tidal = (agama.G * mass_sat / (Omega**2 - d2Phi_dr2))**(1./3)
    r_tidal = np.repeat(r_tidal, 2)
    mean = np.array([1.6, -30, 0, 1, 20, 0])
    cov = np.array([
        [0.1225,   0,   0, 0, -4.9,   0],
        [     0, 529,   0, 0,    0,   0],
        [     0,   0, 144, 0,    0,   0],
        [     0,   0,   0, 0,    0,   0],
        [  -4.9,   0,   0, 0,  400,   0],
        [     0,   0,   0, 0,    0, 484],
    ])
    posvel = rng.multivariate_normal(mean, cov, size=2*N)
    Dr = posvel[:, 0] * r_tidal
    v_esc = np.sqrt(2 * agama.G * np.repeat(mass_sat, 2) / Dr)     # (repeat: per-release mass; the notebook has a scalar)
    Dv = posvel[:, 3] * v_esc
    phi = posvel[:, 1] * np.pi / 180
    theta = posvel[:, 2] * np.pi / 180
    alpha = posvel[:, 4] * np.pi / 180
    beta = posvel[:, 5] * np.pi / 180
    dx = Dr * np.cos(theta) * np.cos(phi)
    dy = Dr * np.cos(theta) * np.sin(phi)
    dz = Dr * np.sin(theta)
    dvx = Dv * np.cos(beta) * np.cos(alpha)
    dvy = Dv * np.cos(beta) * np.sin(alpha)
    dvz = Dv * np.sin(beta)
    dq = np.column_stack([dx, dy, dz])
    dp = np.column_stack([dvx, dvy, dvz])
    ic_stream = np.tile(orb_sat, 2).reshape(2*N, 6)
    ic_stream[::2,0:3] += np.einsum('ni,nij->nj', dq[::2], R)
    ic_stream[::2,3:6] += np.einsum('ni,nij->nj', dp[::2], R)
    ic_stream[1::2,0:3] += np.einsum('ni,nij->nj', -dq[1::2], R)
    ic_stream[1::2,3:6] += np.einsum('ni,nij->nj', -dp[1::2], R)
    return ic_stream


def create_ic_fardal15(rng, pot_host, orb_sat, mass_sat, gala_modified=False):
    N = len(orb_sat)
    x, y, z, vx, vy, vz = orb_sat.T
    R, L, r = get_rot_mat(x, y, z, vx, vy, vz)
    d2Phi_dr2 = get_d2Phi_dr2(pot_host, x, y, z)
    Omega = L / r**2
    rj = (agama.G * mass_sat / (Omega**2 - d2Phi_dr2))**(1./3)
    vj = Omega * rj
    rj = np.repeat(rj, 2) * np.tile([1, -1], N)
    vj = np.repeat(vj, 2) * np.tile([1, -1], N)
    mean_x  = 2.0
    disp_x  = 0.5 if gala_modified else 0.4
    disp_z  = 0.5
    mean_vy = 0.3
    disp_vy = 0.5 if gala_modified else 0.4
    disp_vz = 0.5
    rx  = rng.normal(size=2*N) * disp_x + mean_x
    rz  = rng.normal(size=2*N) * disp_z * rj
    rvy =(rng.normal(size=2*N) * disp_vy + mean_vy) * vj * (rx if gala_modified else 1)
    rvz = rng.normal(size=2*N) * disp_vz * vj
    rx *= rj
    ic_stream = np.tile(orb_sat, 2).reshape(2*N, 6)
    ic_stream[:,0:3] += np.einsum('ni,nij->nj',
        np.column_stack([rx,  rx*0, rz ]), np.repeat(R, 2, axis=0))
    ic_stream[:,3:6] += np.einsum('ni,nij->nj',
        np.column_stack([rx*0, rvy, rvz]), np.repeat(R, 2, axis=0))
    return ic_stream


# ----------------------------------------------------------------------------------------------------------------- sprays
def release_times(t, mb, dm=M0/NP):
    """times at which the running-minimum bound mass (linear between snapshots) first drops by k*dm, and the mass then."""
    mm = np.minimum.accumulate(mb); lv = M0-dm*np.arange(1, int((M0-mm[-1])/dm)+1)
    tk = np.interp(-lv, -mm, t)                                       # mm decreasing -> -mm increasing (ties are harmless)
    return tk, lv


def spray(pot, w0, t, mb, law, tobs, seed=1):
    tk, mk = release_times(t, mb); s = tk < tobs; tk, mk = tk[s], mk[s]
    orb = np.array([w0]*len(tk)); orb = np.vstack(agama.orbit(potential=pot, ic=orb, time=tk, trajsize=1)[:, 1]) if len(tk) else orb
    # agama.orbit with time = tk from t = 0 gives the state at tk (trajsize=1 -> final point)
    rng = np.random.default_rng(seed)
    ic = (create_ic_chen25 if law == "chen" else create_ic_fardal15)(rng, pot, orb, mk)
    pick = rng.integers(0, 2, len(tk)); ic = ic[2*np.arange(len(tk))+pick]; arm = np.where(pick == 0, 1, -1)   # +1 trailing
    if law == "chen":
        tt = np.linspace(0, tobs, 3001); traj = agama.orbit(potential=pot, ic=w0, time=tobs, trajsize=3001)
        tr = np.column_stack([traj[0], traj[1]]); sc = np.column_stack([t, np.minimum.accumulate(mb)/M0, np.ones_like(t)])
        prog = agama.Potential(potential=agama.Potential(type="Plummer", mass=M0, scaleRadius=4e-3), center=tr, scale=sc)
        ptot = agama.Potential(pot, prog)
    else:
        ptot = pot
    xv = np.vstack(agama.orbit(potential=ptot, ic=ic, timestart=tk, time=tobs-tk, trajsize=1)[:, 1])
    pw = agama.orbit(potential=pot, ic=w0, time=tobs, trajsize=1)[1][-1]
    return xv, arm, pw


# --------------------------------------------------------------------------------------------------------------- measures
def frame(xv, pw):
    X, V = pw[:3], pw[3:]; ex = X/np.linalg.norm(X); ez = np.cross(X, V); ez /= np.linalg.norm(ez); ey = np.cross(ez, ex)
    B = np.array([ex, ey, ez])

    def sph(q):
        x, v = q[:, :3]@B.T, q[:, 3:]@B.T; r = np.linalg.norm(x, axis=1); p1 = np.arctan2(x[:, 1], x[:, 0]); p2 = np.arcsin(x[:, 2]/r)
        er = x/r[:, None]; e1 = np.column_stack([-np.sin(p1), np.cos(p1), 0*p1])
        e2 = np.column_stack([-np.sin(p2)*np.cos(p1), -np.sin(p2)*np.sin(p1), np.cos(p2)])
        vr = np.sum(v*er, 1); mu1 = np.sum(v*e1, 1)/(r*np.cos(p2)); mu2 = np.sum(v*e2, 1)/r
        return np.degrees(p1), np.degrees(p2), r, mu1, mu2, vr
    s, s0 = sph(xv), sph(pw[None])
    return dict(phi1=s[0], phi2=s[1], R=s[2]-s0[2], mu_phi1=s[3]-s0[3], mu_phi2=s[4], V_R=s[5]-s0[5])


def stds(f, sel):
    return {k: float(np.std(f[k][sel])) for k in f}


def kl(pot, xs, pw_s, xn, pw_n, polar):
    af = agama.ActionFinder(pot)
    from scipy.stats import gaussian_kde
    def d(xv, pw):
        a, a0 = af(xv), af(pw[None])[0]
        return np.column_stack([(a[:, 1]-a0[1]) if polar else (a[:, 2]-a0[2]), a[:, 0]-a0[0]])
    ps, qn = d(xs, pw_s), d(xn, pw_n)
    ok_s, ok_n = np.all(np.isfinite(ps), 1), np.all(np.isfinite(qn), 1)
    p, q = gaussian_kde(ps[ok_s].T), gaussian_kde(qn[ok_n].T)
    return float(np.mean(np.log(p(ps[ok_s].T)/np.maximum(q(ps[ok_s].T), 1e-300)))), ps, qn


def analyse():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pot = host(); res = {}
    for name in ORBITS:
        O = RUN/name
        if not (O/"mass.npz").exists():
            print(name, "missing"); continue
        z = np.load(O/"mass.npz"); t, mb = z["t"], z["m"]; w0 = np.array(json.load(open(O/"setup.json"))["w0"])
        r = np.linalg.norm(z["c"], axis=1); snaps = {"last": len(t)-1}
        if name.startswith("ecc"):
            k = np.arange(1, len(r)-1); pk = k[(r[k] < r[k-1]) & (r[k] <= r[k+1])]; ak = k[(r[k] > r[k-1]) & (r[k] >= r[k+1])]
            snaps = {"last_peri": int(pk[-1]), "last_apo": int(ak[-1]) if len(ak) else len(t)-1}
        res[name] = dict(final_bound_mass=float(mb[-1]), snaps={})
        fig, ax = plt.subplots(len(snaps), 4, figsize=(20, 4.2*len(snaps)), squeeze=False)
        for j, (lab, i) in enumerate(snaps.items()):
            s = np.load(O/f"snap_{i:04d}.npz"); tobs = float(s["t"])
            xn = np.column_stack([s["x"], s["v"]]).astype(float); esc = ~s["bound"]
            # N-body progenitor: its centre and centre velocity at this snapshot
            pw_n = np.concatenate([s["c"], s["vc"]])
            fn = frame(xn[esc], pw_n); out = dict(t_myr=tobs*TU, n_nbody=int(esc.sum()), nbody=stds(fn, slice(None)))
            sp = {}
            for law in ("chen", "fardal"):
                xs, arm, pw_s = spray(pot, w0, t, mb, law, tobs); fs = frame(xs, pw_s); sp[law] = (xs, fs, pw_s)
                D, _, _ = kl(pot, xs, pw_s, xn[esc], pw_n, "polar" in name)
                out[law] = dict(n=len(xs), std=stds(fs, slice(None)), D_KL=D)
                out[law]["ratio_to_nbody"] = {k: out[law]["std"][k]/out["nbody"][k] for k in fn}
            res[name]["snaps"][lab] = out
            print(f"{name} {lab} t {tobs*TU:.0f} Myr, escaped N-body {esc.sum()}, spray chen {out['chen']['n']} fardal {out['fardal']['n']}")
            for law in ("chen", "fardal"):
                print(f"   {law:6s} / N-body std: " + "  ".join(f"{k} {v:.2f}" for k, v in out[law]["ratio_to_nbody"].items())
                      + f"   D_KL {out[law]['D_KL']:.2f}")
            A = ax[j]
            for q, (lbl, ff) in enumerate((("N-body", fn), ("Chen", sp["chen"][1]), ("Fardal", sp["fardal"][1]))):
                A[0].scatter(ff["phi1"], ff["phi2"], s=1, alpha=0.3, label=lbl)
                A[1].scatter(ff["phi1"], ff["mu_phi2"], s=1, alpha=0.3); A[2].scatter(ff["phi1"], ff["V_R"], s=1, alpha=0.3)
                A[3].hist(ff["phi2"], bins=np.linspace(-0.5, 0.5, 60), histtype="step", density=True, label=lbl)
            A[0].set(xlabel="phi1 [deg]", ylabel="phi2 [deg]", title=f"{name} {lab} ({tobs*TU:.0f} Myr)"); A[0].legend(markerscale=8)
            A[1].set(xlabel="phi1 [deg]", ylabel="mu_phi2 [km/s/kpc]"); A[2].set(xlabel="phi1 [deg]", ylabel="V_R - V_R,prog [km/s]")
            A[3].set(xlabel="phi2 [deg]", title="phi2 distribution"); A[3].legend()
        fig.tight_layout(); fig.savefig(ROOT/f"plots/chen2025_repeat_{name}.png", dpi=100); plt.close(fig)
    (ROOT/"results/streams").mkdir(parents=True, exist_ok=True)
    (ROOT/"results/streams/chen2025_repeat.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nbody", "rebound", "analyse"]); ap.add_argument("--orbit", choices=ORBITS)
    a = ap.parse_args()
    {"nbody": nbody, "rebound": rebound}[a.cmd](a.orbit) if a.cmd != "analyse" else analyse()
