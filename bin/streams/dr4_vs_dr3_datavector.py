#!/usr/bin/env python3
"""DR3 vs DR4: the numbers the stream models are fitted to (docs/index.md data vector), same pipeline, absolute values.

PM knots: stream_spline_fit.json [pmra, pmdec] knot values m are offsets from that release's frozen track (stream_masks.json),
so absolute = track_c(knot) + m; errors from the covariance diagonal. Sky windows: stream_sky_local_nostrip.json c is relative to
that release's sky-window centre, so absolute = centre(phi_k) + c; width s absolute.
Outputs: plots/dr4/dr4_vs_dr3_datavector.png and a table on stdout (difference / combined error).
Usage: PYTHONPATH=src python bin/streams/dr4_vs_dr3_datavector.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
P = {"DR3": ROOT/"results/plot_data", "DR4": ROOT/"results/plot_data/dr4"}
J = lambda rel, n: json.loads((P[rel]/f"{n}.json").read_text())


def pm(rel, q):
    F, R = J(rel, "stream_spline_fit")[q], J(rel, "stream_masks"); G = np.array(R["grid"])
    k = np.array(F["fit"]["m"]["knots"]); n = len(k); v = np.array(F["fit"]["m"]["values"]); e = np.sqrt(np.diag(np.array(F["cov"])[:n, :n]))
    return k, np.interp(k, G, R["tracks"][q]["c"])+v, e


def sky(rel):
    L, R = J(rel, "stream_sky_local_nostrip")["windows"], J(rel, "stream_masks"); G = np.array(R["grid"])
    pk = np.array([0.5*sum(w["phi1"]) for w in L]); cen = np.interp(pk, G, R["sky_window"]["centre"])
    return (pk, cen+np.array([w["c"] for w in L]), np.array([w["c_err"] for w in L]),
            np.array([w["s"] for w in L]), np.array([w["s_err"] for w in L]))


def main():
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.5), constrained_layout=True); ax = ax.ravel()
    sty = {"DR3": dict(color="0.35", marker="s", mfc="none"), "DR4": dict(color="C3", marker="o")}
    for rel in ("DR3", "DR4"):
        for i, q in enumerate(("pmra", "pmdec")):
            k, v, e = pm(rel, q); ax[i].errorbar(k+(0.15 if rel == "DR4" else -0.15), v, e, ls="none", capsize=3, ms=6, label=rel, **sty[rel])
        pk, c, ce, s, se = sky(rel)
        ax[2].errorbar(pk+(0.15 if rel == "DR4" else -0.15), c, ce, ls="none", capsize=3, ms=6, label=rel, **sty[rel])
        ax[3].errorbar(pk+(0.15 if rel == "DR4" else -0.15), s, se, ls="none", capsize=3, ms=6, label=rel, **sty[rel])
    for a, t, yl in zip(ax, ("proper motion along RA (pmra*) at the knots", "proper motion along Dec (pmdec) at the knots",
                             "sky track (3-deg windows)", "sky width (3-deg windows)"),
                        ("mas/yr", "mas/yr", r"$\Delta\phi_2$ [deg]", "Gaussian width [deg]")):
        a.set(title=t, xlabel=r"$\phi_1$ [deg]", ylabel=yl); a.legend()
    fig.suptitle("The numbers the stream models are fitted to: DR3 vs DR4, same pipeline (DR4 run from the orbit start)")
    out = ROOT/"plots/dr4/dr4_vs_dr3_datavector.png"; fig.savefig(out, dpi=100); print(out)
    print("\nDR4 - DR3 at common knots/windows (difference / sqrt(e3^2 + e4^2)):")
    for q in ("pmra", "pmdec"):
        k3, v3, e3 = pm("DR3", q); k4, v4, e4 = pm("DR4", q)
        for kk in k3:
            j = np.where(np.isclose(k4, kk, atol=0.3))[0]
            print(f"  {q:6s} phi1 {kk:5.1f}: DR3 {v3[k3 == kk][0]:+7.2f} +- {e3[k3 == kk][0]:.2f}" +
                  (f"  DR4 {v4[j[0]]:+7.2f} +- {e4[j[0]]:.2f}  diff/sig {(v4[j[0]]-v3[k3 == kk][0])/np.hypot(e4[j[0]], e3[k3 == kk][0]):+5.1f}" if j.size else "  (no DR4 knot here)"))
    S3, S4 = sky("DR3"), sky("DR4")
    for i, p in enumerate(S3[0]):
        j = np.where(np.isclose(S4[0], p))[0][0]
        print(f"  sky    phi1 {p:5.1f}: track {S3[1][i]:+.2f}+-{S3[2][i]:.2f} -> {S4[1][j]:+.2f}+-{S4[2][j]:.2f} ({(S4[1][j]-S3[1][i])/np.hypot(S3[2][i], S4[2][j]):+.1f} sig); "
              f"width {S3[3][i]:.2f}+-{S3[4][i]:.2f} -> {S4[3][j]:.2f}+-{S4[4][j]:.2f} ({(S4[3][j]-S3[3][i])/np.hypot(S3[4][i], S4[4][j]):+.1f} sig)")


if __name__ == "__main__":
    main()
