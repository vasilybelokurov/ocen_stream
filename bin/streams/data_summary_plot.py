#!/usr/bin/env python3
"""Data summary: every stream observable vs phi1, DR3 (the fitted data vector) and DR4 (same pipeline, orbit start).

Panels (shared phi1):
  1 sky track Delta phi2 [deg]   -- local 3-deg window fits (stream_sky_local_nostrip.json), absolute = sky-window centre + c
  2 sky width [deg]              -- same windows, Gaussian intrinsic width
  3 pmra* [mas/yr], 4 pmdec      -- spline track values at the knots (stream_spline_fit.json), absolute = mask track + offset
  5 distance-modulus offset from omega Cen, Delta mu [mag]
       CMD: per-4-deg-bin template fits (stream_dm_fit.json, msc_dm +- msc_err; filled = accepted bins) and the adopted relation
            (DR3 poly, DR4 anchored quadratic);
       parallax (DR4, MS, zero-point corrected; stream_parallax.json): Delta mu = 5 log10(plx_cluster / plx_stream),
            sigma = 5/ln10 x err_tot/plx (cluster error negligible).
Points removed from the fitted data vector (sky window 6-9) are drawn open/grey. PM fits end at phi1 25 (user, 2026-12-04).
Output: plots/data_summary.png
Usage: PYTHONPATH=src python bin/streams/data_summary_plot.py
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams")]
import dr4_vs_dr3_datavector as DV  # noqa: E402  (pm(), sky(): absolute values per release)

P = {"DR3": ROOT/"results/plot_data", "DR4": ROOT/"results/plot_data/dr4"}
STY = {"DR3": dict(color="k", marker="s", ms=6), "DR4": dict(color="C3", marker="o", ms=5)}
DX = {"DR3": -0.2, "DR4": 0.2}
SKY_DROP, PM_DROP = (7.5,), (28.,)


def eb(a, rel, x, y, e, drop):
    """errorbar with dropped points open."""
    x, y, e = map(np.asarray, (x, y, e)); d = np.isin(np.round(x, 2), drop); s = STY[rel]
    a.errorbar(x[~d]+DX[rel], y[~d], e[~d], ls="none", capsize=2.5, mfc=s["color"], label=rel, **s)
    if d.any():
        a.errorbar(x[d]+DX[rel], y[d], e[d], ls="none", capsize=2.5, mfc="none", alpha=0.6, **s)


def dm_relation(R, rel):
    g = np.linspace(-2, 30, 200)
    if rel == "DR4":
        q = R["relation_anchored_quad"]; p = np.clip(g, 0, 30); return g, q["a"]*p+q["b"]*p**2, "anchored quadratic"
    return g, np.polyval(R["relation_poly"]["coef"], g), "quadratic"


def main():
    fig, ax = plt.subplots(5, 1, figsize=(10, 15), sharex=True, constrained_layout=True)
    for rel in ("DR3", "DR4"):
        pk, c, ce, s, se = DV.sky(rel)
        eb(ax[0], rel, pk, c, ce, SKY_DROP); eb(ax[1], rel, pk, s, se, SKY_DROP)
        for i, q in ((2, "pmra"), (3, "pmdec")):
            k, v, e = DV.pm(rel, q); eb(ax[i], rel, k, v, e, PM_DROP)
        R = json.loads((P[rel]/"stream_dm_fit.json").read_text()); B = R["bins"]
        x = np.array([b["phi1"] for b in B]); y = np.array([b["msc_dm"] for b in B]); e = np.array([b["msc_err"] for b in B])
        acc = np.array([b["accepted"] for b in B]); st = STY[rel]
        ax[4].errorbar(x[acc]+DX[rel], y[acc], e[acc], ls="none", capsize=2.5, label=f"{rel} CMD, accepted bins", **st)
        ax[4].errorbar(x[~acc]+DX[rel], y[~acc], e[~acc], ls="none", capsize=2.5, mfc="none", alpha=0.6, label=f"{rel} CMD, not accepted", **st)
        g, m, name = dm_relation(R, rel); ax[4].plot(g, m, "-" if rel == "DR3" else "--", color=st["color"], lw=1, label=f"{rel} adopted relation ({name})")
    X = json.loads((P["DR4"]/"stream_parallax.json").read_text()); pc = X["cluster"]["corrected"]["plx"]
    bins = {k: v for k, v in X["bins"]["MS"]["corrected"].items() if ".." in k}
    xp = np.array([0.5*sum(map(float, k.split(".."))) for k in bins]); plx = np.array([v["plx"] for v in bins.values()])
    pe = np.array([v["err_tot"] for v in bins.values()])
    ax[4].errorbar(xp+0.5, 5*np.log10(pc/plx), 5/np.log(10)*pe/plx, ls="none", capsize=3, color="C0", marker="D", ms=6,
                   label=f"DR4 parallax (MS, corrected; cluster {pc:.3f} mas)")
    ax[4].axhline(0, color="0.7", lw=0.6)
    lab = [(r"sky track $\Delta\phi_2$ [deg]", "sky track (3-deg windows; open = dropped window 6-9)"),
           ("sky width [deg]", "sky width (Gaussian, intrinsic)"),
           (r"$\mu_{\alpha*}$ [mas/yr]", "pmra* at the spline knots (fit range -2 to 25)"),
           (r"$\mu_\delta$ [mas/yr]", "pmdec at the spline knots (fit range -2 to 25)"),
           (r"$\Delta\mu$ = distance modulus $-$ $\omega$ Cen [mag]", "distance: CMD template fits (4-deg bins) and DR4 parallax")]
    for a, (yl, t) in zip(ax, lab):
        a.set(ylabel=yl, title=t); a.grid(alpha=0.25)
    ax[0].legend(); ax[4].legend(fontsize=8, loc="lower left"); ax[4].set(xlabel=r"$\phi_1$ [deg]", xlim=(-3.5, 29.5), ylim=(-1.8, 1.0))
    ax2 = ax[4].secondary_yaxis("right", functions=(lambda d: 10**(d/5), lambda f: 5*np.log10(np.clip(f, 1e-3, None))))
    ax2.set_ylabel(r"$d/d_{\omega\,\rm Cen}$")
    fig.suptitle("omega Cen stream: all observables, DR3 (fitted data vector, black) and DR4 (same pipeline, red)")
    out = ROOT/"plots/data_summary.png"; fig.savefig(out, dpi=100); print(out)


if __name__ == "__main__":
    main()
