#!/usr/bin/env python3
"""Our GPU-pipeline release (jaxmodel) vs the Chen+2025 reference spray code (github.com/ybillchen/particle_spray, agama notebook;
functions copied verbatim in chen2025_repeat.py), on identical inputs (2026-12-05; user request).

Inputs: the real pipeline at pop1 (results/gpu-style inputs dir: host tables, spray inputs with bank and bank_chen): our centre orbit
at the release epochs, our host d2Phi/dr2 along it, our random draws. The reference functions get the same orbit; their
get_d2Phi_dr2 is replaced by ours (they call it on an agama potential); their random generator is replaced by one returning our draws
(Chen: the 6-column array of their multivariate_normal built from our 5 normals with corr(r, alpha) = -0.7; Fardal: our 4 rows in
their call order); mass_sat = our cluster mass inside r_J (we use M(<r_J), they the total mass: a deliberate difference, measured
separately below). Checks: frame matrices (theirs get_rot_mat vs our Rm), r_J, and the initial conditions of every particle,
trailing and leading: max |difference| relative to the offset size; pass < 1e-10. Fardal: gala_modified=True (ours).
Then the deliberate difference: Chen speed with total mass (reference) vs M(<r_J)-based r_J and total-mass speed (ours) -> size.
Usage: PYTHONPATH=src python bin/streams/check_spray_vs_reference.py INPUTS_DIR TRUTH.json
"""
import json, os, sys
from pathlib import Path
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/"src"), str(Path(__file__).resolve().parent)]
os.environ.setdefault("OCEN_RUNS_DIR", "/nonexistent")                                   # chen2025_repeat needs it at import
from ocen_stream import jaxspray as J, jaxmodel as JM  # noqa: E402
import chen2025_repeat as REF  # noqa: E402

I = Path(sys.argv[1]); p = json.loads(Path(sys.argv[2]).read_text())
ht, inp = J.load_host(I/"host_tables.npz"), JM.load_inputs(I/"spray_inputs.npz")
off = json.loads((I/"points.json").read_text())["_epoch_offset"]; trel, keep = JM.schedule(inp, off)
tb, orbit_r = JM.release_prepare(p, ht, inp, trel); trel = jnp.asarray(trel)
rj, vj, Rm = JM.rj_vj_R(orbit_r, trel, tb, inp)
orb = np.asarray(orbit_r); N = len(orb)
# our d2Phi/dr2 along the orbit (as in rj_vj_R)
x = orbit_r[:, :3]; e0 = x/jnp.linalg.norm(x, axis=1)[:, None]
g = lambda y: jax.grad(lambda z: jnp.sum(J.phi_host(z, trel, tb)))(y)
d2 = np.asarray(jnp.sum(e0*jax.jvp(g, (x,), (e0,))[1], 1))
m_in = np.asarray(jnp.interp(jnp.log(rj), inp["lrm"], inp["mr"]))                          # M(<r_J), ours
G = float(inp["G"]); REF.agama.G = G if abs(REF.agama.G-G)/G > 1e-12 else REF.agama.G    # (both kpc, km/s, Msun)
print(f"N release points {N}; G ours {G:.10e} agama {REF.agama.G:.10e}; M(<r_J)/M_tot {m_in.min()/float(inp['mtot']):.4f}-{m_in.max()/float(inp['mtot']):.4f}")

R_ref = REF.get_rot_mat(*orb.T)[0]; print(f"frame: max |R_ref - R_ours| {np.abs(R_ref-np.asarray(Rm)).max():.2e}")
REF.get_d2Phi_dr2 = lambda pot, x, y, z: d2                                               # their helper, fed our host
L = np.linalg.norm(np.cross(orb[:, :3], orb[:, 3:]), axis=1); Om = L/np.linalg.norm(orb[:, :3], axis=1)**2
rj_ref = (REF.agama.G*m_in/(Om**2-d2))**(1/3); print(f"r_J: max rel |ref - ours| {np.abs(rj_ref/np.asarray(rj)-1).max():.2e}")


class FakeRng:
    def __init__(self, rows=None, mvn=None):
        self.rows, self.mvn = list(rows) if rows is not None else [], mvn

    def normal(self, size):
        r = self.rows.pop(0); assert r.shape == (size,); return r

    def multivariate_normal(self, mean, cov, size):
        assert np.allclose(mean, [1.6, -30, 0, 1, 20, 0]) and self.mvn.shape == (size, 6); return self.mvn


def rel(a, b, base):
    d = np.abs(np.asarray(a)-np.asarray(b)); s = np.abs(np.asarray(base))
    return d[:, :3].max()/s[:, :3].max(), d[:, 3:].max()/s[:, 3:].max()


ok = True
# Fardal (gala-modified): our bank rows in their call order rx, rz, rvy, rvz
bank = np.asarray(inp["bank"])[:, :2*N]
ours_f = np.asarray(JM.release_ic(orbit_r, rj, vj, Rm, jnp.asarray(bank))[0])
ref_f = REF.create_ic_fardal15(FakeRng(rows=bank), None, orb, m_in, gala_modified=True)
base = ours_f-np.repeat(orb, 2, axis=0); dp, dv = rel(ours_f, ref_f, base); ok &= max(dp, dv) < 1e-10
print(f"Fardal ICs, {2*N} particles: max |diff| / max offset: position {dp:.2e}, velocity {dv:.2e} -> {'PASS' if max(dp, dv) < 1e-10 else 'FAIL'}")
# Chen: their 6-column draw from our 5 normals
b = np.asarray(inp["bank_chen"])[:, :2*N]; rho = JM.CHEN_R_ALPHA
mvn = np.column_stack([1.6+0.35*b[0], -30+23*b[1], 0+12*b[2], np.ones(2*N), 20+20*(rho*b[0]+np.sqrt(1-rho**2)*b[3]), 0+22*b[4]])
tbm = dict(tb, mtot=jnp.asarray(np.repeat(m_in, 2)))                                         # speed with the same mass as theirs
ours_c = np.asarray(JM.release_ic_chen(orbit_r, rj, Rm, jnp.asarray(b), tbm)[0])
ref_c = REF.create_ic_chen25(FakeRng(mvn=mvn), None, orb, m_in)
base = ours_c-np.repeat(orb, 2, axis=0); dp, dv = rel(ours_c, ref_c, base); ok &= max(dp, dv) < 1e-10
print(f"Chen ICs, {2*N} particles: max |diff| / max offset: position {dp:.2e}, velocity {dv:.2e} -> {'PASS' if max(dp, dv) < 1e-10 else 'FAIL'}")
# deliberate difference: ours = r_J from M(<r_J), speed from M_tot; reference = both from M_tot
ours_real = np.asarray(JM.release_ic_chen(orbit_r, rj, Rm, jnp.asarray(b), tb)[0])
mt = float(inp["mtot"]); ref_tot = REF.create_ic_chen25(FakeRng(mvn=mvn), None, orb, np.full(N, mt))
o_off, r_off = ours_real-np.repeat(orb, 2, axis=0), ref_tot-np.repeat(orb, 2, axis=0)
q = lambda a: (np.median(np.linalg.norm(a[:, :3], axis=1)), np.median(np.linalg.norm(a[:, 3:], axis=1)))
(po, vo), (pr, vr) = q(o_off), q(r_off)
print(f"Deliberate difference (Chen): median |dx| ours {po*1e3:.1f} pc vs reference (total mass) {pr*1e3:.1f} pc ({po/pr-1:+.1%}); "
      f"median |dv| {vo:.2f} vs {vr:.2f} km/s ({vo/vr-1:+.1%})")
print("ALL PASS" if ok else "FAILURES")
