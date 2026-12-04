#!/usr/bin/env python3
"""Far-end PM test (2026-12-04): background-subtracted pmra*-pmdec maps in phi1 bins, NO PM masks (CMD + GC masks + sky window only).

Question: does the stream's PM clump at phi1 24-26 sit where the DR4 fit puts it (pmdec ~ -10.7) or where DR3 puts it (~ -11.4)?
On = inside the release's sky window; off = 4 < |dphi2 - centre| < 12 deg, > 2 deg from the fitted upper branch; B = off map x
N_on/N_off (all stars of the bin). Map = (N - B)/sqrt(B), smoothed 1 pixel (0.25 mas/yr). Markers: each release's spline track
at the bin centre (stream_spline_fit.json, range to phi1 26) with +- intrinsic width.
Usage: PYTHONPATH=src python bin/streams/pm_plane_far_end.py   (runs both releases; caches per release)
Output: plots/dr4/pm_plane_far_end.png
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
BINS = [(18, 20), (20, 22), (22, 24), (24, 26), (26, 28)]
EA, ED = np.arange(-22, -3.99, 0.25), np.arange(-14, -5.99, 0.25)
P = {"dr3": ROOT/"results/plot_data", "dr4": ROOT/"results/plot_data/dr4"}


def cache():
    from ocen_stream.release import REL, rp, catalogue
    from gaia_cmd_mask import cmd_pass
    from gaia_footprint_plots import gc_masked
    from raw_data_tracks_plot import tracks
    raw = np.load(catalogue()); lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
    keep = cmd_pass(2.0) & ~gc_masked(lg, raw["b"].astype(float)); S = {k: raw[k][keep].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec")}
    R = json.loads(rp("results/plot_data/stream_masks.json").read_text()); G = np.array(R["grid"]); u = S["phi1"]; T = tracks(REL)
    y = S["dphi2"]-np.interp(u, G, R["sky_window"]["centre"]); on = np.abs(y) < np.interp(u, G, R["sky_window"]["half_width"])
    br = np.abs(S["dphi2"]-np.interp(u, T["dphi2"]["g2"], T["dphi2"]["m2"], left=np.nan, right=np.nan)) < 2
    off = (np.abs(y) > 4) & (np.abs(y) < 12) & ~br; out = {}
    for a, b in BINS:
        c = (u >= a) & (u < b); r = (c & on).sum()/max((c & off).sum(), 1)
        out[f"N{a}"] = np.histogram2d(S["pmra"][c & on], S["pmdec"][c & on], (EA, ED))[0]
        out[f"B{a}"] = np.histogram2d(S["pmra"][c & off], S["pmdec"][c & off], (EA, ED))[0]*r
    np.savez(rp("results/plot_data/pm_plane_far_end.npz"), **out); print(REL, "cached")


def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter
    from raw_data_tracks_plot import tracks
    fig, ax = plt.subplots(2, len(BINS), figsize=(4.2*len(BINS), 8.4), sharex=True, sharey=True, constrained_layout=True)
    T = {r: tracks(r) for r in P}; mk = {"dr3": dict(color="k", marker="s"), "dr4": dict(color="C2", marker="o")}
    for i, rel in enumerate(P):
        Z = np.load(P[rel]/"pm_plane_far_end.npz")
        for j, (a, b) in enumerate(BINS):
            N, B = Z[f"N{a}"], Z[f"B{a}"]; A = ax[i, j]
            A.imshow(gaussian_filter((N-B)/np.sqrt(np.maximum(B, 1)), 1.).T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-4, vmax=4,
                     extent=(EA[0], EA[-1], ED[0], ED[-1]))
            pc = 0.5*(a+b)
            for r in P:
                t = {q: T[r][q] for q in ("pmra", "pmdec")}
                if pc > t["pmra"]["g"][-1]+0.01:
                    continue
                xa, xd = (np.interp(pc, t[q]["g"], t[q]["m"]) for q in ("pmra", "pmdec")); sa, sd = (np.interp(pc, t[q]["g"], t[q]["s"]) for q in ("pmra", "pmdec"))
                A.errorbar(xa, xd, sd, sa, ms=7, mfc="none", mew=2, capsize=3, ls="none", label=f"{r.upper()} fit track $\\pm$ width", **mk[r])
            A.set_title(f"Gaia {rel.upper()}, $\\phi_1$ {a}-{b}: N on-sky {int(N.sum())}, excess {N.sum()-B.sum():.0f}", fontsize=9)
            if j == 0:
                A.set_ylabel(r"$\mu_\delta$ [mas/yr]")
            if i == 1:
                A.set_xlabel(r"$\mu_{\alpha*}$ [mas/yr]")
    ax[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Far end: (N - B)/sqrt(B) in the PM plane, CMD + sky window only (no PM masks); fit tracks of both releases (range to phi1 26)")
    out = ROOT/"plots/dr4/pm_plane_far_end.png"; fig.savefig(out, dpi=100); print(out)


if __name__ == "__main__":
    if "--cache" in sys.argv:
        cache()
    else:
        for r in P:
            subprocess.run([sys.executable, __file__, "--cache"], env=os.environ | {"OCEN_RELEASE": r}, check=True)
        plot()
