#!/usr/bin/env python3
"""Fardal vs Chen release laws in simple configurations with gala (2026-12-05; user request).

Purpose: (1) repeat the comparison of Chen et al. 2025 (arXiv:2408.01496, Sec. IV: Fardal streams 15-50% narrower than N-body and
Chen within ~10%; Fardal 10-30% longer; radial-velocity spread 30-40% low) in their kind of set-up; (2) step towards omega Cen one
change at a time (mass, then orbit), to see which change makes Chen narrower than Fardal, as in our omega Cen model.
Set-up: gala 1.9 MockStreamGenerator, host BovyMWPotential2014 (static, axisymmetric, no bar), progenitor = Plummer sphere of
constant mass M (scale b) whose gravity acts on the stream particles, one particle per arm per step, uniform release.
Laws: gala FardalStreamDF(gala_modified=True) (= the recipe of our pipeline), FardalStreamDF(gala_modified=False) (Fardal+2015 as
in the paper's comparison), ChenStreamDF (point-mass escape speed, as the paper's reference code and our 'chen').
Orbits start at apocentre (as the paper) and are integrated to the apocentre nearest the requested duration (eccentric cases).
Measures (in the progenitor's final orbital frame, seen from the Galactic centre): phi1 = angle along the orbit from the progenitor,
phi2 = angle out of the orbital plane [deg]; v_perp = velocity along L-hat [km/s]; v_r = spherical radial velocity [km/s]; std of
each over all particles (both arms), and 1.4826 MAD of phi2. Ratios Chen / Fardal(gala) and Chen / Fardal+2015 without progenitor gravity (the paper's comparison). Also Chen without it.
Outputs: results/streams/chen_fardal_simple_20261205/summary.json, plots/chen_fardal_simple.png (phi1-phi2 maps per case and law).
Usage: PYTHONPATH=src python bin/streams/chen_fardal_simple.py [--cases C1,C2,...]
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import astropy.units as u
import gala.potential as gp, gala.dynamics as gd
from gala.dynamics import mockstream as ms
from gala.units import galactic
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT/"results/streams/chen_fardal_simple_20261205"
H = gp.Hamiltonian(gp.BovyMWPotential2014(units=galactic))
# name: (mass Msun, Plummer b pc, apocentre kpc, pericentre kpc (None: circular), inclination deg, retrograde, duration Myr, dt Myr)
CASES = {
    "C1": (1e5, 2.5, 20., None, 0., False, 3000., 1.0),     # paper: circular in-plane, 1e5
    "C2": (1e5, 2.5, 20., 5., 0., False, 3000., 1.0),       # paper: e = 0.6 in-plane, 1e5
    "C3": (3.3e6, 5.7, 20., 5., 0., False, 3000., 1.0),     # C2 with omega Cen's mass
    "C4": (1e5, 2.5, 7., 1.9, 30., True, 1000., 0.25),      # omega Cen-like orbit (retrograde, peri 1.9), 1e5
    "C5": (3.3e6, 5.7, 7., 1.9, 30., True, 1000., 0.25),    # omega Cen-like orbit and mass
}
# law: (DF factory, progenitor gravity on the stream particles). The paper's Fardal comparison has no progenitor gravity (Sec. IV);
# our pipeline has it for both laws (moving cluster potential).
LAWS = {"fardal_gala": (lambda: ms.FardalStreamDF(gala_modified=True, random_state=np.random.RandomState(1)), True),
        "fardal_2015": (lambda: ms.FardalStreamDF(gala_modified=False, random_state=np.random.RandomState(1)), True),
        "fardal_2015_noprog": (lambda: ms.FardalStreamDF(gala_modified=False, random_state=np.random.RandomState(1)), False),
        "chen": (lambda: ms.ChenStreamDF(random_state=np.random.RandomState(1)), True),
        "chen_noprog": (lambda: ms.ChenStreamDF(random_state=np.random.RandomState(1)), False)}


def w0_at_apo(apo, peri, inc, retro, T):
    """phase-space start at apocentre (x = apo) with speed tuned (bisection) so that min r over T is peri; plane tilted by inc."""
    vc = float(H.potential.circular_velocity([apo, 0, 0]*u.kpc).to_value(u.km/u.s).ravel()[0]); s = -1 if retro else 1; ci, si = np.cos(np.radians(inc)), np.sin(np.radians(inc))
    mk = lambda v: gd.PhaseSpacePosition(pos=[apo, 0, 0]*u.kpc, vel=[0, s*v*ci, v*si]*u.km/u.s)
    if peri is None:
        return mk(vc)
    lo, hi = 1., vc
    for _ in range(50):
        v = 0.5*(lo+hi); o = H.integrate_orbit(mk(v), dt=0.5*u.Myr, t1=0, t2=T*u.Myr)
        rmin = float(np.min(np.linalg.norm(o.xyz.to_value(u.kpc), axis=0)))
        lo, hi = (v, hi) if rmin < peri else (lo, v)
    return mk(0.5*(lo+hi))


def run(case, law):
    M, b, apo, peri, inc, retro, T, dt = CASES[case]; w0 = w0_at_apo(apo, peri, inc, retro, T)
    o = H.integrate_orbit(w0, dt=dt*u.Myr, t1=0, t2=T*u.Myr); r = np.linalg.norm(o.xyz.to_value(u.kpc), axis=0)
    if peri is not None:                                       # stop at the apocentre nearest T
        k = np.where((r[1:-1] > r[:-2]) & (r[1:-1] >= r[2:]))[0]+1; n = int(k[np.argmin(abs(k-len(r)+1))])
    else:
        n = len(r)-1
    df, pg = LAWS[law]
    gen = ms.MockStreamGenerator(df(), H, progenitor_potential=gp.PlummerPotential(m=M*u.Msun, b=b*u.pc, units=galactic) if pg else None)
    st, prog = gen.run(w0, M*u.Msun, dt=dt*u.Myr, n_steps=n)
    x, v = st.xyz.to_value(u.kpc).T, st.v_xyz.to_value(u.km/u.s).T
    xp, vp = prog.xyz.to_value(u.kpc).ravel(), prog.v_xyz.to_value(u.km/u.s).ravel()
    L = np.cross(xp, vp); L /= np.linalg.norm(L); e1 = xp/np.linalg.norm(xp); e2 = np.cross(L, e1)
    rr = np.linalg.norm(x, axis=1); phi2 = np.degrees(np.arcsin(x@L/rr)); phi1 = np.degrees(np.arctan2(x@e2, x@e1))
    vperp = v@L; vr = np.sum(x*v, axis=1)/rr
    mad = lambda a: 1.4826*np.median(abs(a-np.median(a)))
    return dict(n=len(x), t_end=float(n*dt), r_prog=float(np.linalg.norm(xp)), std_phi2=float(np.std(phi2)), mad_phi2=float(mad(phi2)),
                std_vperp=float(np.std(vperp)), std_phi1=float(np.std(phi1)), std_vr=float(np.std(vr))), (phi1, phi2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", default=",".join(CASES)); a = ap.parse_args()
    cases = a.cases.split(","); OUT.mkdir(parents=True, exist_ok=True); S, P = {}, {}
    for c in cases:
        for law in LAWS:
            t1 = time.time(); S[(c, law)], P[(c, law)] = run(c, law)
            print(f"{c} {law:12s} {time.time()-t1:6.1f} s  " + "  ".join(f"{k} {v:.3g}" for k, v in S[(c, law)].items()), flush=True)
        f, c_ = S[(c, "fardal_gala")], S[(c, "chen")]
        for ref in ("fardal_gala", "fardal_2015_noprog"):
            f = S[(c, ref)]
            print(f"{c} Chen/{ref}: " + "  ".join(f"{k} {c_[k]/f[k]:.2f}" for k in ("std_phi2", "mad_phi2", "std_vperp", "std_phi1", "std_vr")), flush=True)
    (OUT/"summary.json").write_text(json.dumps(dict(cases={c: CASES[c] for c in cases}, results={f"{c}/{l}": v for (c, l), v in S.items()}), indent=1))
    fig, ax = plt.subplots(len(cases), len(LAWS), figsize=(25, 2.8*len(cases)), squeeze=False)
    for i, c in enumerate(cases):
        M, b, apo, peri, inc, retro, T, dt = CASES[c]; lim = max(np.percentile(abs(P[(c, l)][1]), 99) for l in LAWS)
        for j, l in enumerate(LAWS):
            p1, p2 = P[(c, l)]; s = S[(c, l)]; A = ax[i, j]
            A.scatter(p1, p2, s=1, c="k", alpha=0.3, rasterized=True); A.set_ylim(-lim, lim); A.set_xlim(-180, 180)
            A.set_title(f"{c} {l}: M {M:.1e}, apo {apo:g}/peri {peri if peri else apo:g} kpc{' retro, inc %g' % inc if retro else ''}, "
                        f"{s['t_end']:.0f} Myr\nstd phi2 {s['std_phi2']:.3f} deg, std phi1 {s['std_phi1']:.1f} deg, std v_r {s['std_vr']:.1f} km/s", fontsize=8)
            A.set_xlabel("phi1 (along orbit, from progenitor) [deg]"); A.set_ylabel("phi2 (out of orbital plane) [deg]")
    fig.tight_layout(); fig.savefig(ROOT/"plots/chen_fardal_simple.png", dpi=110); print("plot plots/chen_fardal_simple.png")


if __name__ == "__main__":
    main()
