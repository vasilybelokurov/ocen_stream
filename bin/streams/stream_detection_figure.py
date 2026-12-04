#!/usr/bin/env python3
"""Stream detection figure: 3 observables (rows: Delta phi2, pmra*, pmdec) x 3 views (columns).

  col 1  selected stars: CMD mask + GC masks + the final masks of the OTHER dimensions (raw_data_tracks_plot.py cache),
         counts divided by the median of each phi1 column (removes the smooth density gradient along phi1);
  col 2  same selection, background subtracted, (N - B)/sqrt(B); B as in raw_data_tracks_plot.background()
         (sky: quadratic per phi1 column in the 4-12 deg bands; PMs: off-sky stars, scaled per column);
  col 3  col 2 in greyscale with the spline fits: track (solid) and +- intrinsic width (band), stream_spline_fit.json
         (sky: dphi2_sky_final main track, and the upper branch dashed; PMs: pmra / pmdec, fit range phi1 -2..25).
Needs the histogram cache of raw_data_tracks_plot.py for the release.
Usage: PYTHONPATH=src python bin/streams/stream_detection_figure.py [--rel dr3|dr4]
       -> plots[/dr4]/stream_detection.png and .pdf
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
from matplotlib.colors import PowerNorm
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
import raw_data_tracks_plot as RD  # noqa: E402
from stream_spline_fit import basis  # noqa: E402

REL = sys.argv[sys.argv.index("--rel")+1] if "--rel" in sys.argv else "dr3"
XL = (-3, 29)
VMIN1, VMAX1 = 0.5, 6.0                # col 1 range (N / column median), sqrt stretch, all rows
SM1 = dict(dphi2=1.6, pmra=1.0, pmdec=1.0)   # col 1 smoothing [pixels]   # col 1 upper limits (N / column median), sqrt stretch
YL = dict(dphi2=(-9, 9), pmra=(-21, 1), pmdec=(-14, -3))
YLAB = dict(dphi2=r"$\Delta\phi_2$ [deg]", pmra=r"$\mu_{\alpha*}$ [mas yr$^{-1}$]", pmdec=r"$\mu_\delta$ [mas yr$^{-1}$]")
SEL = dict(dphi2=r"$\mu_{\alpha*}$ + $\mu_\delta$ masks", pmra=r"sky + $\mu_\delta$ masks", pmdec=r"sky + $\mu_{\alpha*}$ masks")


def fits():
    """track and width (absolute) of each observable, plus the sky upper branch."""
    T = RD.tracks(REL); F = json.loads((RD.P[REL]/"stream_spline_fit.json").read_text())
    R = json.loads((RD.P[REL]/"stream_masks.json").read_text()); G = np.array(R["grid"])
    cen = lambda x: np.interp(x, G, R["sky_window"]["centre"])
    f = F["dphi2_sky_final"]; g = np.array(f["grid"]); ok = (g >= 0) & (g <= 25)
    out = dict(dphi2=dict(g=g[ok], m=cen(g[ok])+np.array(f["m"])[ok], s=np.array(f["s"])[ok]))
    b = f["fit"]; g2 = T["dphi2"]["g2"]; smin, smax = 0.1, f["smax"]
    s2 = smin+(smax-smin)/(1+np.exp(-(basis(b["s2"]["knots"], g2)@np.array(b["s2"]["values"]))))
    out["branch"] = dict(g=g2, m=T["dphi2"]["m2"], s=s2)
    for q in ("pmra", "pmdec"):
        out[q] = dict(g=T[q]["g"], m=T[q]["m"], s=T[q]["s"])
    return T, out


def main():
    plt.rcParams.update({"font.size": 11, "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True})
    H = np.load(RD.P[REL]/"raw_data_tracks_hist.npz"); T, Fi = fits()
    col, halo = plt.cm.plasma(0.10), [pe.Stroke(linewidth=3.4, foreground="w"), pe.Normal()]
    band = plt.cm.plasma(0.55)
    fig, ax = plt.subplots(3, 3, figsize=(16, 10.5), sharex=True, gridspec_kw=dict(hspace=0.06, wspace=0.07))
    ext = lambda q: (RD.E1[0], RD.E1[-1], RD.EY[q][0], RD.EY[q][-1])
    ims = [None]*3
    for i, q in enumerate(("dphi2", "pmra", "pmdec")):
        h = H[q]; B = RD.background(H, q, T)
        hs = gaussian_filter(h, SM1[q]); cm = np.nanmedian(np.where(hs > 0, hs, np.nan), axis=1)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = hs/np.where(cm > 0, cm, np.nan)
        z = gaussian_filter((h-B)/np.sqrt(np.maximum(B, 1)), 1.0)
        kw = dict(origin="lower", aspect="auto", extent=ext(q), interpolation="bicubic")
        ims[0] = ax[i, 0].imshow(raw.T, cmap="Greys", norm=PowerNorm(0.5, vmin=VMIN1, vmax=VMAX1), **kw)
        ims[1] = ax[i, 1].imshow(z.T, cmap="RdBu_r", vmin=-4, vmax=4, **kw)
        ims[2] = ax[i, 2].imshow(z.T, cmap="Greys", vmin=-0.5, vmax=4.5, **kw)
        a = ax[i, 2]
        for key, ls in ((q, "-"), ("branch", "--")) if q == "dphi2" else ((q, "-"),):
            t = Fi[key]
            a.fill_between(t["g"], t["m"]-t["s"], t["m"]+t["s"], color=band, alpha=0.28, lw=0)
            for sg in (-1, 1):
                a.plot(t["g"], t["m"]+sg*t["s"], ":", color=col, lw=1.1, path_effects=halo)
            a.plot(t["g"], t["m"], ls, color=col, lw=1.8, path_effects=halo,
                   label={"dphi2": "main track", "branch": "upper branch"}.get(key, "track"))
        for j in range(3):
            ax[i, j].set(xlim=XL, ylim=YL[q])
            if j:
                ax[i, j].tick_params(labelleft=False)
        ax[i, 0].set_ylabel(YLAB[q])
        ax[i, 0].text(0.02, 0.95, "selection: CMD + "+SEL[q], transform=ax[i, 0].transAxes, va="top", fontsize=9,
                      bbox=dict(fc="w", ec="none", alpha=0.8, pad=2))
    ax[0, 2].legend(loc="lower right", fontsize=9, framealpha=0.85, handlelength=2.5)
    for j, t in enumerate(("selected stars (counts / column median)", r"background subtracted, $(N-B)/\sqrt{B}$",
                           r"spline fits: track $\pm$ intrinsic width")):
        ax[0, j].set_title(t, fontsize=12)
        ax[-1, j].set_xlabel(r"$\phi_1$ [deg]")
    for j, lab in enumerate(("N / median", r"$(N-B)/\sqrt{B}$", r"$(N-B)/\sqrt{B}$")):
        cb = fig.colorbar(ims[j], ax=ax[:, j], orientation="horizontal", fraction=0.025, pad=0.07, aspect=40)
        cb.set_label(lab, fontsize=10)
    fig.suptitle(rf"$\omega$ Cen stream in Gaia {REL.upper()}", fontsize=14, y=0.93)
    od = ROOT/("plots" if REL == "dr3" else "plots/dr4")
    for ext_ in ("png", "pdf"):
        fig.savefig(od/f"stream_detection.{ext_}", dpi=200, bbox_inches="tight")
    print(od/"stream_detection.png")


if __name__ == "__main__":
    main()
