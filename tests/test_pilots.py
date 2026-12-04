"""pilots.py on the analytic fake likelihood: Nelder-Mead converges, both pilots and their diagnostics run, a restart repeats no
evaluation and retraces the SMC bit for bit, a log with other provenance is refused."""
import json
import numpy as np
import pytest
from ocen_stream import pilots as PL


def run_nm(f, x0, budget=4000):
    ch = PL.NM(np.asarray(x0, float))
    while ch.n < budget and ch.size() > 1e-9:
        a = ch.ask(); ch.tell([f(u) for u in a])
    return ch.best()


def test_nm_quadratic_and_rosenbrock():
    c = np.linspace(0.2, 0.8, PL.D)
    x, fx = run_nm(lambda u: float(np.sum((u-c)**2*np.arange(1, PL.D+1))), np.full(PL.D, 0.5))
    assert np.max(np.abs(x-c)) < 1e-4 and fx < 1e-8
    r = lambda u: float(np.sum(100*(u[1:]-u[:-1]**2)**2+(1-u[:-1])**2))        # minimum at u = 1 (box edge)
    x, fx = run_nm(r, np.full(PL.D, 0.3), budget=20000)
    assert fx < 1e-3


def test_pilots_fake_restart_and_provenance(tmp_path, monkeypatch):
    out = tmp_path/"p"
    for job in ("jitter", "smc", "scan"):
        monkeypatch.setattr("sys.argv", ["pilots", "--fake", "--out", str(out), "--run", job]); PL.main()
    smc = np.load(out/"smc_final.npz"); d = np.load(out/"scan_diag.npz")
    assert float(smc["beta"]) > 0 and np.min(d["cmin"]) < 170                     # the 166 basin found by the scan
    assert np.any(np.abs(d["cmin"]-351) < 30)                                      # and the 351 basin
    (out/"smc_state.npz").unlink(); (out/"smc_final.npz").unlink()
    ev = PL.Evaluator(None, out, fake=True); x, c, b = PL.smc(ev, out); assert ev.nev == 0
    assert np.array_equal(x, smc["x"])
    (out/"manifest.json").write_text(json.dumps(dict(fake=False)))
    with pytest.raises(RuntimeError):
        PL.Evaluator(None, out, fake=True)


def test_log_refuses_other_environment(tmp_path):
    """a log (and so a resume) written in one environment is refused in another (Colab vs CSD3 chi2 differ, 2026-10-29)."""
    env = PL.environment(); assert {"python", "libc", "numpy", "jax", "cpu", "cc", "gpu"} <= set(env)
    PL.Log(tmp_path, dict(a=1, environment=env)); PL.Log(tmp_path, dict(a=1, environment=env))   # same environment: accepted
    with pytest.raises(RuntimeError):
        PL.Log(tmp_path, dict(a=1, environment=dict(env, gpu="another GPU")))


def test_log_ignores_tmp_left_by_kill(tmp_path):
    """a process killed inside Log.write leaves an empty .NNNNNN.tmp.npz; the next Log must ignore it (GPU ladder, 2026-12-04)."""
    import numpy as np
    from ocen_stream.pilots import Log
    L = Log(tmp_path); u = np.full((2, 9), 0.5); u[1, 0] = 0.25
    L.write(dict(u=u, chi2=np.array([1., 2.]), chi2ld=np.array([3., 4.]), bank=np.array([7, 7]), tag=np.array(["t", "t"]), s=np.zeros(2)))
    (tmp_path/"log"/".000001.tmp.npz").write_bytes(b"")
    L2 = Log(tmp_path)
    assert L2.n == 1 and L2.cache[(u[1].tobytes(), 7)] == (2., 4.)
