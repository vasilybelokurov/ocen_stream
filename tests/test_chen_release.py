"""Chen+2025 release in the GPU spray (docs/CHEN_RELEASE_PLAN.md, tests T2-T4).

T2 bank_chen = escape.chen_normals(default_rng(seed)) exactly; T3 JAX chen_sat ICs = CPU spray.release_ic(escape_recipe='chen24')
for the same orbit, r_J, basis and escape-speed function; T4 the ICs mapped back to the cluster frame recover the Chen
distribution (means, sds, corr(r, alpha)), |dv| = point-mass escape speed (chen) and zero energy in the cluster potential (chen_sat).
Needs results/gpu/{host_tables,spray_inputs}.npz (bank_chen: gpu_spray_export.py --add-chen) and the final_c0_2 run json.
"""
import json
from pathlib import Path
import numpy as np
import pytest

jax = pytest.importorskip("jax"); jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]; G = ROOT/"results/gpu"
RUN = ROOT/"results/streams/fitknot_20261025/runs/final_c0_2.json"
pytestmark = pytest.mark.skipif(not all(p.exists() for p in (G/"host_tables.npz", G/"spray_inputs.npz", RUN)),
                                reason="needs results/gpu inputs and the final_c0_2 run")


@pytest.fixture(scope="module")
def setup():
    from ocen_stream import jaxspray as J, jaxmodel as JM
    run = json.loads(RUN.read_text()); p = run["params"]
    ht, inp = J.load_host(G/"host_tables.npz"), JM.load_inputs(G/"spray_inputs.npz")
    if "bank_chen" not in inp:
        pytest.skip("no bank_chen: run gpu_spray_export.py --add-chen")
    trel, _ = JM.schedule(inp, run["epoch_offset"])
    tb, orbit_r = JM.release_prepare(p, ht, inp, trel)
    rj, vj, Rm = JM.rj_vj_R(orbit_r, jnp.asarray(trel), tb, inp)
    return J, JM, inp, tb, np.asarray(orbit_r), np.asarray(rj), np.asarray(vj), np.asarray(Rm)


def sat_phi_np(tb):
    """numpy twin of the JAX cluster-potential table (for T3, so CPU and GPU use the same escape-speed function)."""
    from ocen_stream import jaxspray as J
    f = jax.jit(lambda r: jnp.where((jnp.log(r)-tb["lr0"])/tb["dlr"] < tb["nr"]-1,
                                    J._spline1(tb["sat"], jnp.maximum((jnp.log(r)-tb["lr0"])/tb["dlr"], 0.), tb["nr"]), -tb["G"]*tb["mtot"]/r))
    return lambda r: np.asarray(f(jnp.asarray(r)))


def test_bank_matches_cpu_draws(setup):                                                       # T2
    from ocen_stream.escape import chen_normals
    *_, inp, tb, orbit, rj, vj, Rm = setup
    z = np.load(G/"spray_inputs.npz")
    ref = chen_normals(np.random.default_rng(int(z["seed"])), 2*int(z["nrel"])).T
    assert np.array_equal(np.asarray(inp["bank_chen"]), ref)


def test_chen_sat_equals_cpu(setup):                                                          # T3
    from ocen_stream.spray import release_ic
    J, JM, inp, tb, orbit, rj, vj, Rm = setup
    z = np.load(G/"spray_inputs.npz"); phi = sat_phi_np(tb)
    ic_cpu, arm = release_ic(orbit, rj, vj, Rm, np.random.default_rng(int(z["seed"])), escape_recipe="chen24",
                             escape_speed=lambda r: np.sqrt(-2*phi(r)))
    ic_gpu, s = JM.release_ic_chen(jnp.asarray(orbit), jnp.asarray(rj), jnp.asarray(Rm), inp["bank_chen"], tb, sat_speed=True)
    ic_gpu = np.asarray(ic_gpu); off_c = ic_cpu-np.repeat(orbit, 2, axis=0); off_g = ic_gpu-np.repeat(orbit, 2, axis=0)
    assert np.array_equal(arm, np.asarray(s).astype(np.int8))
    dx = np.abs(off_g[:, :3]-off_c[:, :3]).max()/np.abs(off_c[:, :3]).max(); dv = np.abs(off_g[:, 3:]-off_c[:, 3:]).max()/np.abs(off_c[:, 3:]).max()
    assert dx < 1e-10 and dv < 1e-10, (dx, dv)


def cluster_frame(ic, orbit, Rm, rj):
    """offsets in the cluster basis (rows of Rm), leading arm inverted: (r/rJ, phi, theta, |dv|, alpha, beta) [deg]."""
    s = np.tile([1., -1.], len(rj)); R2 = np.repeat(Rm, 2, axis=0); o = np.repeat(orbit, 2, axis=0)
    dx = s[:, None]*np.einsum("nij,nj->ni", R2, ic[:, :3]-o[:, :3]); dv = s[:, None]*np.einsum("nij,nj->ni", R2, ic[:, 3:]-o[:, 3:])
    r = np.linalg.norm(dx, axis=1); v = np.linalg.norm(dv, axis=1)
    return (r/np.repeat(rj, 2), np.degrees(np.arctan2(dx[:, 1], dx[:, 0])), np.degrees(np.arcsin(dx[:, 2]/r)), v,
            np.degrees(np.arctan2(dv[:, 1], dv[:, 0])), np.degrees(np.arcsin(dv[:, 2]/v)), r)


@pytest.mark.parametrize("sat_speed", [False, True])
def test_chen_distribution(setup, sat_speed):                                                 # T4
    J, JM, inp, tb, orbit, rj, vj, Rm = setup
    ic, _ = JM.release_ic_chen(jnp.asarray(orbit), jnp.asarray(rj), jnp.asarray(Rm), inp["bank_chen"], tb, sat_speed=sat_speed)
    q, ph, th, v, al, be, Dr = cluster_frame(np.asarray(ic), orbit, Rm, rj)
    n = q.size
    for x, m, sd in zip((q, ph, th, al, be), JM.CHEN_MEAN, JM.CHEN_SD):
        assert abs(x.mean()-m) < 5*sd/np.sqrt(n), (x.mean(), m)
        assert abs(x.std()-sd) < 5*sd*np.sqrt(2/n), (x.std(), sd)
    rho = np.corrcoef(q, al)[0, 1]
    assert abs(rho-JM.CHEN_R_ALPHA) < 5*(1-JM.CHEN_R_ALPHA**2)/np.sqrt(n), rho
    G_, M = float(tb["G"]), float(tb["mtot"])
    if sat_speed:
        E = 0.5*v**2+sat_phi_np(tb)(Dr)
        assert np.abs(E).max() < 1e-12*np.abs(sat_phi_np(tb)(Dr)).max()
    else:
        assert np.allclose(v, np.sqrt(2*G_*M/Dr), rtol=1e-12, atol=0)
