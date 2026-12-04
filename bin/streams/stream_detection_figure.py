#!/usr/bin/env python3
"""Stream detection figure: 3 observables (rows: Delta phi2, pmra*, pmdec) x 3 views (columns).

  col 1  selected stars: CMD mask + GC masks + the final masks of the OTHER dimensions (raw_data_tracks_plot.py cache),
         counts divided by the median of each phi1 column (removes the smooth density gradient along phi1);
  col 2  same selection, background subtracted, (N - B)/sqrt(B); B as in raw_data_tracks_plot.background()
         (sky: quadratic per phi1 column in the 4-12 deg bands; PMs: off-sky stars, scaled per column);
  col 3  col 2 in greyscale with what the models are fitted to (stream_model_compare.data_vector):
         sky -- single-Gaussian 3-deg window fits, no branch cut (stream_sky_local_nostrip.json): track c (slope g fixed),
                +- width s, error bar on c; the 6-9 window (dropped) grey;
         PMs -- spline knot values +- 1 sigma (stream_spline_fit.json, fit range phi1 -2..25) with the spline track; the
                +- intrinsic width is drawn for reference (not in the data vector).
Needs the histogram cache of raw_data_tracks_plot.py for the release.
Usage: PYTHONPATH=src python bin/streams/stream_detection_figure.py [--rel dr3|dr4]
       -> plots[/dr4]/stream_detection.png
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
from matplotlib.colors import PowerNorm, AsinhNorm
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
import raw_data_tracks_plot as RD  # noqa: E402
import dr4_vs_dr3_datavector as DV  # noqa: E402  (pm(): knot values, absolute, with errors)
from stream_spline_fit import basis  # noqa: E402

REL = sys.argv[sys.argv.index("--rel")+1] if "--rel" in sys.argv else "dr3"
XL = (-3, 29)
SKY_DROP = ((6., 9.),)                    # as stream_model_compare.DROP
ZMAX, ZLIN = 15.0, 2.0   # cols 2-3: asinh stretch, linear below ZLIN sigma, saturates at ZMAX
VMIN1, VMAX1 = 0.5, 6.0                # col 1 range (N / column median), sqrt stretch, all rows
SM2 = dict(dphi2=(1, 2), pmra=(1, 2), pmdec=(1, 1.5))   # cols 2-3 kernel sigma [pixels]: phi1 1 deg; dphi2 0.5 deg,
                                                         # pmra 0.5, pmdec 0.3 mas/yr (about the stream width)
SM1 = dict(dphi2=(0.8, 1.6), pmra=(0.5, 1.0), pmdec=(0.5, 1.0))   # col 1 smoothing [pixels] (phi1, y)   # col 1 upper limits (N / column median), sqrt stretch
YL = dict(dphi2=(-15, 15), pmra=(-21, 1), pmdec=(-14, -3))
YLAB = dict(dphi2=r"$\Delta\phi_2$ [deg]", pmra=r"$\mu_{\alpha*}$ [mas yr$^{-1}$]", pmdec=r"$\mu_\delta$ [mas yr$^{-1}$]")
SEL = dict(dphi2=r"$\mu_{\alpha*}$ + $\mu_\delta$ masks", pmra=r"sky + $\mu_\delta$ masks", pmdec=r"sky + $\mu_{\alpha*}$ masks")


NB1 = 2                                  # phi1 rebinning factor: cached 0.5-deg columns -> 1-deg bins
E1 = RD.E1[::NB1]


def rebin(h):
    """sum NB1 adjacent phi1 columns."""
    return h[:len(h)//NB1*NB1].reshape(-1, NB1, h.shape[1]).sum(1)


def significance(N, B, sig):
    """matched-filter significance: Gaussian-smoothed excess / its Poisson error,
    S = K*(N - B) / sqrt(K^2*B), K normalised Gaussian (sigma in pixels, per axis); K^2*B = G_{sigma/sqrt2}*B / (4 pi sx sy)."""
    sx, sy = sig
    var = gaussian_filter(B, (sx/np.sqrt(2), sy/np.sqrt(2)))/(4*np.pi*sx*sy)
    return gaussian_filter(N-B, sig)/np.sqrt(np.maximum(var, 1e-3))


def draw_sky_windows(a, col, halo, halo_thin):
    """sky data vector: per 3-deg window (stream_sky_local_nostrip.json) track c + g (phi1 - phi_k) (g fixed), +- width s,
    error bar on c at phi_k; windows in stream_model_compare.DROP drawn grey."""
    R = json.loads((RD.P[REL]/"stream_masks.json").read_text()); G = np.array(R["grid"])
    cen = lambda x: np.interp(x, G, R["sky_window"]["centre"])
    L = json.loads((RD.P[REL]/"stream_sky_local_nostrip.json").read_text())["windows"]
    first = dict(t=True, d=True)
    for w in L:
        x0, x1 = w["phi1"]; pk = 0.5*(x0+x1); x = np.linspace(x0, x1, 31); y = cen(x)+w["c"]+w["g"]*(x-pk)
        drop = tuple(w["phi1"]) in SKY_DROP; c_ = "0.55" if drop else col
        for sg in (-1, 1):
            a.plot(x, y+sg*w["s"], "--", color=c_, lw=1.0, dashes=(4, 2.5), path_effects=halo_thin,
                   label=r"$\pm$ width $s$ (fitted)" if (sg > 0 and not drop and first["t"]) else None)
        a.plot(x, y, "-", color=c_, lw=1.6, path_effects=halo, label=None if drop else ("track $c$ (fitted)" if first["t"] else None))
        a.errorbar(pk, cen(pk)+w["c"], w["c_err"], fmt="o", color=c_, ms=5, mec="w", capsize=3, lw=1.5, zorder=5,
                   mfc="none" if drop else c_, label=("window dropped" if drop and first["d"] else None))
        if drop:
            first["d"] = False
        else:
            first["t"] = False
        for xe in (x0, x1):
            a.plot([xe, xe], [cen(xe)-6, cen(xe)-5.3], color="0.4", lw=0.8)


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
    halo_thin = [pe.Stroke(linewidth=2.4, foreground="w"), pe.Normal()]
    fig, ax = plt.subplots(3, 3, figsize=(16, 10.5), sharex=True, gridspec_kw=dict(hspace=0.06, wspace=0.07))
    ext = lambda q: (E1[0], E1[-1], RD.EY[q][0], RD.EY[q][-1])
    ims = [None]*3
    for i, q in enumerate(("dphi2", "pmra", "pmdec")):
        h, B = rebin(H[q]), rebin(RD.background(H, q, T))   # background on the cached 0.5-deg columns, then summed
        hs = gaussian_filter(h, SM1[q]); cm = np.nanmedian(np.where(hs > 0, hs, np.nan), axis=1)[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = hs/np.where(cm > 0, cm, np.nan)
        z = significance(h, B, SM2[q])
        kw = dict(origin="lower", aspect="auto", extent=ext(q), interpolation="bicubic")
        ims[0] = ax[i, 0].imshow(raw.T, cmap="Greys", norm=PowerNorm(0.5, vmin=VMIN1, vmax=VMAX1), **kw)
        ims[1] = ax[i, 1].imshow(z.T, cmap="RdBu_r", norm=AsinhNorm(ZLIN, vmin=-ZMAX, vmax=ZMAX), **kw)
        ims[2] = ax[i, 2].imshow(z.T, cmap="Greys", norm=AsinhNorm(ZLIN, vmin=0., vmax=ZMAX), **kw)
        a = ax[i, 2]
        if q == "dphi2":
            draw_sky_windows(a, col, halo, halo_thin)
        else:
            t = Fi[q]
            for sg in (-1, 1):
                a.plot(t["g"], t["m"]+sg*t["s"], "--", color=col, lw=0.9, dashes=(4, 2.5), path_effects=halo_thin, alpha=0.8,
                       label=r"$\pm$ intrinsic width (not fitted)" if sg > 0 else None)
            a.plot(t["g"], t["m"], "-", color=col, lw=1.3, path_effects=halo, label="spline track")
            k, v, e = DV.pm(REL.upper(), q)
            a.errorbar(k, v, e, fmt="D", color=col, ms=6, mec="w", mew=1.0, capsize=3, lw=1.6, zorder=5,
                       label=r"knot values $\pm 1\sigma$ (fitted)")
        for j in range(3):
            ax[i, j].set(xlim=XL, ylim=YL[q])
            if j:
                ax[i, j].tick_params(labelleft=False)
        ax[i, 0].set_ylabel(YLAB[q])
        ax[i, 0].text(0.02, 0.95, "selection: CMD + "+SEL[q], transform=ax[i, 0].transAxes, va="top", fontsize=9,
                      bbox=dict(fc="w", ec="none", alpha=0.8, pad=2))
    ax[0, 2].legend(loc="lower right", fontsize=8.5, framealpha=0.85, handlelength=2.5)
    ax[2, 2].legend(loc="lower left", fontsize=8.5, framealpha=0.85, handlelength=2.5)
    for j, t in enumerate(("selected stars (counts / column median)", "background subtracted: significance",
                           "what the models are fitted to")):
        ax[0, j].set_title(t, fontsize=12)
        ax[-1, j].set_xlabel(r"$\phi_1$ [deg]")
    for j, lab in enumerate(("N / median", r"smoothed $(N-B)$ / its Poisson error [$\sigma$]", r"significance [$\sigma$]")):
        cb = fig.colorbar(ims[j], ax=ax[:, j], orientation="horizontal", fraction=0.025, pad=0.07, aspect=40)
        cb.set_label(lab, fontsize=10)
        if j:
            cb.set_ticks([t for t in (-15, -5, -2, 0, 2, 5, 15) if j == 1 or t >= 0]); cb.set_ticklabels([f"{t:g}" for t in cb.get_ticks()])
            cb.ax.minorticks_off()
    fig.suptitle(rf"$\omega$ Cen stream in Gaia {REL.upper()}", fontsize=14, y=0.93)
    od = ROOT/("plots" if REL == "dr3" else "plots/dr4")
    fig.savefig(od/"stream_detection.png", dpi=200, bbox_inches="tight")
    print(od/"stream_detection.png")


if __name__ == "__main__":
    main()
