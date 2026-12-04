#!/usr/bin/env python3
"""Raw data (counts / column median, as the left column of gaia_xsel_marked_cmd.png) with the extracted stream track and width.

Selection per release, final products of that release: CMD mask (k = 2, the release's dm relation), GC masks, and the final masks
of stream_masks.json (sky window; PM masks |mu - track| < 2 sqrt(s^2 + e^2)). Each row uses the masks of the OTHER dimensions:
  dphi2: both PM masks;  pmra: sky window + pmdec mask;  pmdec: sky window + pmra mask.
Overlays (dark plasma line, white halo):
  dphi2 -- two-component global sky fit (stream_spline_fit.json dphi2_sky_final: main track m, upper branch m2) and the local
           3-deg window fits (stream_sky_local_nostrip.json: track c, bar = +- intrinsic width s);
  PMs   -- spline track (stream_spline_fit.json pmra/pmdec: track = mask track + m) and +- intrinsic width s (dashed).
Run once per release to cache the histograms, then combine:
  OCEN_RELEASE=dr3 PYTHONPATH=src python bin/streams/raw_data_tracks_plot.py
  OCEN_RELEASE=dr4 PYTHONPATH=src python bin/streams/raw_data_tracks_plot.py
  PYTHONPATH=src python bin/streams/raw_data_tracks_plot.py --combine [--bgsub] -> plots/raw_data_tracks[_bgsub].png
--bgsub: background subtracted, (N - B)/sqrt(B), B as in gaia_xsel_marked.py (sky: quadratic per phi1 column in the 4-12 deg
bands; PMs: off-sky stars with the same other-PM mask, scaled per column by the on/off star-count ratio).
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]

E1 = np.arange(-8, 32.01, 0.5)
EY = dict(dphi2=np.arange(-15, 15.01, 0.25), pmra=np.arange(-28, 4.01, 0.25), pmdec=np.arange(-18, 2.01, 0.2))
P = {"dr3": ROOT/"results/plot_data", "dr4": ROOT/"results/plot_data/dr4"}


def cache():
    from ocen_stream.release import REL, rp, catalogue
    from gaia_cmd_mask import cmd_pass
    from gaia_footprint_plots import gc_masked
    raw = np.load(catalogue()); lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
    keep = cmd_pass(2.0) & ~gc_masked(lg, raw["b"].astype(float))
    S = {k: raw[k][keep].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec", "pmra_error", "pmdec_error")}
    R = json.loads(rp("results/plot_data/stream_masks.json").read_text()); G = np.array(R["grid"]); u = S["phi1"]
    ev = lambda q, k="c": np.interp(u, G, R["tracks"][q][k])
    sky = np.abs(S["dphi2"]-np.interp(u, G, R["sky_window"]["centre"])) < np.interp(u, G, R["sky_window"]["half_width"])
    pm = {q: np.abs(S[q]-ev(q)) < 2*np.sqrt(ev(q, "s")**2+S[q+"_error"]**2) for q in ("pmra", "pmdec")}
    sel = dict(dphi2=pm["pmra"] & pm["pmdec"], pmra=sky & pm["pmdec"], pmdec=sky & pm["pmra"])
    H = {q: np.histogram2d(u[sel[q]], S[q][sel[q]], (E1, EY[q]))[0] for q in EY}
    # background for the PM rows (as gaia_xsel_marked.py): off-sky stars, 4 < |dphi2 - centre| < 12 deg and > 2 deg from the fitted
    # upper branch, with the same other-PM mask, scaled per phi1 column by N(sky window) / N(off-sky) of all CMD-pass stars
    T = tracks(REL); y = S["dphi2"]-np.interp(u, G, R["sky_window"]["centre"])
    br = np.abs(S["dphi2"]-np.interp(u, T["dphi2"]["g2"], T["dphi2"]["m2"], left=np.nan, right=np.nan)) < 2
    off = (np.abs(y) > 4) & (np.abs(y) < 12) & ~br
    n_on, n_off = np.histogram(u[sky], E1)[0], np.histogram(u[off], E1)[0]; rat = np.divide(n_on, n_off, out=np.zeros(len(n_on)), where=n_off > 0)
    for q, o in (("pmra", pm["pmdec"]), ("pmdec", pm["pmra"])):
        H["B_"+q] = np.histogram2d(u[off & o], S[q][off & o], (E1, EY[q]))[0]*rat[:, None]
    out = rp("results/plot_data/raw_data_tracks_hist.npz"); np.savez(out, **H); print(f"{REL}: {keep.sum()} stars after CMD + GC masks -> {out}")


def tracks(rel):
    """absolute tracks and widths of one release."""
    from stream_spline_fit import basis
    R = json.loads((P[rel]/"stream_masks.json").read_text()); G = np.array(R["grid"]); F = json.loads((P[rel]/"stream_spline_fit.json").read_text())
    cen = lambda x: np.interp(x, G, R["sky_window"]["centre"]); T = {}
    for q in ("pmra", "pmdec"):
        g = np.array(F[q]["grid"]); c = np.interp(g, G, R["tracks"][q]["c"])
        T[q] = dict(g=g, m=c+np.array(F[q]["m"]), s=np.array(F[q]["s"]), k=np.array(F[q]["fit"]["m"]["knots"]))
    f = F["dphi2_sky_final"]["fit"]; g = np.linspace(0, 25, 251); g2 = np.linspace(10, 23, 131)
    T["dphi2"] = dict(g=g, m=cen(g)+basis(f["m"]["knots"], g)@np.array(f["m"]["values"]), g2=g2,
                      m2=cen(g2)+basis(f["m2"]["knots"], g2)@np.array(f["m2"]["values"]))
    L = json.loads((P[rel]/"stream_sky_local_nostrip.json").read_text())["windows"]
    pk = np.array([0.5*sum(w["phi1"]) for w in L]); T["win"] = dict(pk=pk, c=cen(pk)+np.array([w["c"] for w in L]), s=np.array([w["s"] for w in L]))
    return T


def background(H, q, T):
    """B for one row: sky -- per phi1 column, quadratic fit in dphi2 to the counts 4-12 deg from the fitted main track (and > 2 deg
    from the upper branch); PMs -- the cached off-sky histogram."""
    if q != "dphi2":
        return H["B_"+q]
    h = H["dphi2"]; cy = 0.5*(EY[q][1:]+EY[q][:-1]); c1 = 0.5*(E1[1:]+E1[:-1]); B = np.zeros_like(h)
    tm = np.interp(c1, T["dphi2"]["g"], T["dphi2"]["m"]); t2 = np.interp(c1, T["dphi2"]["g2"], T["dphi2"]["m2"], left=np.nan, right=np.nan)
    for j in range(len(c1)):
        ok = (np.abs(cy-tm[j]) > 4) & (np.abs(cy-tm[j]) < 12) & ~(np.abs(cy-t2[j]) < 2)
        if ok.sum() > 10:
            B[j] = np.clip(np.polyval(np.polyfit(cy[ok], h[j, ok], 2), cy), 0, None)
    return B


def combine():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import matplotlib.patheffects as pe
    from scipy.ndimage import gaussian_filter
    col, halo = plt.cm.plasma(0.12), [pe.Stroke(linewidth=3.2, foreground="w"), pe.Normal()]
    fig, ax = plt.subplots(3, 2, figsize=(18, 13), sharex=True, constrained_layout=True)
    lab = dict(dphi2=(r"$\Delta\phi_2$ [deg]", "both PM masks"), pmra=(r"$\mu_{\alpha*}$ [mas/yr]", r"sky window + $\mu_\delta$ mask"),
               pmdec=(r"$\mu_\delta$ [mas/yr]", r"sky window + $\mu_{\alpha*}$ mask"))
    for j, rel in enumerate(("dr3", "dr4")):
        H = np.load(P[rel]/"raw_data_tracks_hist.npz"); T = tracks(rel)
        for i, q in enumerate(("dphi2", "pmra", "pmdec")):
            a = ax[i, j]; ext = (E1[0], E1[-1], EY[q][0], EY[q][-1])
            if BG:
                B = background(H, q, T); a.imshow(gaussian_filter((H[q]-B)/np.sqrt(np.maximum(B, 1)), 1.).T, origin="lower", aspect="auto",
                                                  cmap="RdBu_r", vmin=-4, vmax=4, extent=ext)
            else:
                Hs = gaussian_filter(H[q], 0.6); cm = np.nanmedian(np.where(Hs > 0, Hs, np.nan), axis=1)[:, None]
                a.imshow((Hs/np.where(cm > 0, cm, np.nan)).T, origin="lower", aspect="auto", cmap="Greys", vmin=0.5, vmax=3, extent=ext)
            t = T[q]
            if q == "dphi2":
                a.plot(t["g"], t["m"], "-", color=col, lw=1.6, path_effects=halo, label="global fit: main track")
                a.plot(t["g2"], t["m2"], "--", color=col, lw=1.4, path_effects=halo, label="global fit: upper branch")
                w = T["win"]; a.errorbar(w["pk"], w["c"], w["s"], fmt="o", color=col, ms=6, mec="w", capsize=4, lw=2, ecolor=col,
                                         label=r"local 3-deg fits: track $\pm$ width")
            else:
                a.plot(t["g"], t["m"], "-", color=col, lw=1.6, path_effects=halo, label="spline track")
                for sgn in (-1, 1):
                    a.plot(t["g"], t["m"]+sgn*t["s"], ":", color=col, lw=1.3, path_effects=halo, label=r"$\pm$ intrinsic width" if sgn > 0 else None)
                a.plot(t["k"], np.interp(t["k"], t["g"], t["m"]), "D", color=col, mec="w", ms=6, label="knots (28: dropped from fit)")
            a.set(ylim=(EY[q][0], EY[q][-1]), xlim=(E1[0], E1[-1]), ylabel=lab[q][0])
            a.set_title(f"Gaia {rel.upper()}  {lab[q][0].split(' [')[0]}: stars in CMD + {lab[q][1]} "
                        + ("(N - B)/sqrt(B)" if BG else "(counts / column median)"), fontsize=10)
            if j == 0:
                a.legend(fontsize=8, loc="lower left", framealpha=0.85)
    for a in ax[-1]:
        a.set_xlabel(r"$\phi_1$ [deg]")
    fig.suptitle("omega Cen stream: " + ("background-subtracted data" if BG else "raw data") + " (final masks of each release) and the extracted track and width", fontsize=12)
    out = ROOT/f"plots/raw_data_tracks{'_bgsub' if BG else ''}.png"; fig.savefig(out, dpi=100); print(out)


BG = "--bgsub" in sys.argv


if __name__ == "__main__":
    combine() if "--combine" in sys.argv else cache()
