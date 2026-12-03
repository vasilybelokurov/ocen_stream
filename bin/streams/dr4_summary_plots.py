#!/usr/bin/env python3
"""One figure per point of the DR4 summary (2026-12-03): plots/dr4/summary_<n>_<name>.png.

1 redetection  DR3 vs DR4 sky maps of the stars in the frozen DR3 PM + CMD selection (column-normalised), and S/N per 4-deg bin
               (tier A, side-averaged background).
2 windows      Amendment 1 (post hoc, exploratory): each window's Z' against its 90 PM-shifted nulls (both backgrounds), and the
               cross-stream profile behind the upper-branch window.
3 parallax     Stream parallax per bin (DR4, bias-corrected, MS), stat and stat + 0.010 mas floor, CMD expectation, cluster
               (all G and G 17-20); right axis: distance.
4 iteration    dm per bin and the relation fed back, per round: approved protocol (oscillates) vs the amended one.
5 qso          CRF4 quasars in the footprint: error scale eta and median corrected parallax vs G.
Inputs: results/plot_data/[dr4/]{tier_a*.json, fixed_windows_amend1.json, stream_parallax.json, qso_eta.json},
results/streams/dr4/iterate_current{,_anchq}/iter*/stream_dm_fit.json; maps from a per-release histogram cache made with --hist.
Usage: OCEN_RELEASE=dr3 PYTHONPATH=src:bin/streams python bin/streams/dr4_summary_plots.py --hist     (then dr4 --hist)
       PYTHONPATH=src:bin/streams python bin/streams/dr4_summary_plots.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
from ocen_stream.release import REL, shared, catalogue as fp_catalogue  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

PD, OUT = ROOT/"results/plot_data", ROOT/"plots/dr4"
E1, E2 = np.arange(-4, 32.01, 0.5), np.arange(-15, 15.01, 0.5)


def make_hist():
    """Stars in the frozen DR3 CMD mask + k = 2 PM masks (release's own errors), G < 20, GC masks: 2-D histogram phi1 x dphi2."""
    from gaia_cmd_mask import cmd_pass
    from gaia_footprint_plots import gc_masked
    raw = np.load(fp_catalogue()); M = json.loads(shared("results/plot_data/stream_masks.json").read_text()); G = np.array(M["grid"])
    lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
    k = cmd_pass(2.0, json_path=shared("results/plot_data/gaia_cmd_mask.json")) & ~gc_masked(lg, raw["b"].astype(float)) & (raw["g"] < 20)
    u = raw["phi1"][k].astype(float); pm = np.ones(u.size, bool)
    for q in ("pmra", "pmdec"):
        c, s = np.interp(u, G, M["tracks"][q]["c"]), np.interp(u, G, M["tracks"][q]["s"])
        pm &= np.abs(raw[q][k]-c) < 2*np.sqrt(s**2+raw[q+"_error"][k].astype(float)**2)
    x = raw["dphi2"][k].astype(float); H = np.histogram2d(u[pm], x[pm], (E1, E2))[0]
    # background: the same stars in PM masks shifted off the stream (prereg amendment-1 lattice, 90 shifts), averaged
    gl = np.arange(-12, 12.01, 1.5); shifts = [(a, d) for a in gl for d in gl if abs(a) >= 6 and 6 <= np.hypot(a, d) <= 12]
    c = {q: np.interp(u, G, M["tracks"][q]["c"]) for q in ("pmra", "pmdec")}
    w = {q: 2*np.sqrt(np.interp(u, G, M["tracks"][q]["s"])**2+raw[q+"_error"][k].astype(float)**2) for q in ("pmra", "pmdec")}
    dra, dde = raw["pmra"][k]-c["pmra"], raw["pmdec"][k]-c["pmdec"]
    Hs = np.mean([np.histogram2d(u, x, (E1, E2), weights=((np.abs(dra-a) < w["pmra"]) & (np.abs(dde-d) < w["pmdec"])).astype(float))[0]
                  for a, d in shifts], axis=0)
    f = PD/f"summary_map_{REL}.npz"; np.savez(f, H=H, Hs=Hs); print(f, int(pm.sum()))


def fig0():
    """DR3 vs DR4, same frozen selection, same background method: significance maps and cross-stream profiles."""
    from scipy.ndimage import gaussian_filter
    y2 = 0.5*(E2[1:]+E2[:-1]); M = json.loads(shared("results/plot_data/stream_masks.json").read_text()); G = np.array(M["grid"])
    sig, B4 = {}, {}
    for rel in ("dr3", "dr4"):
        Z = np.load(PD/f"summary_map_{rel}.npz"); H, Hs = gaussian_filter(Z["H"], 1.0), gaussian_filter(Z["Hs"], 1.0)
        off = np.abs(y2) > 5                                       # scale the shifted-mask map to the real one off the stream, per column
        sc = H[:, off].sum(1, keepdims=True)/np.maximum(Hs[:, off].sum(1, keepdims=True), 1e-9); B = sc*Hs
        sig[rel] = (H-B)/np.sqrt(np.maximum(B, 0.5)); B4[rel] = (Z["H"], sc*Z["Hs"])
    fig = plt.figure(figsize=(15, 13), constrained_layout=True); gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 0.8, 0.8])
    c, h = np.array(M["sky_window"]["centre"]), np.array(M["sky_window"]["half_width"])
    for i, rel in enumerate(("dr3", "dr4")):
        a = fig.add_subplot(gs[i, :])
        im = a.imshow(sig[rel].T, origin="lower", extent=(E1[0], E1[-1], E2[0], E2[-1]), aspect="auto", cmap="RdBu_r", vmin=-6, vmax=6)
        a.set(ylabel=r"$\Delta\phi_2$ [deg]", xlim=(-4, 31), title=f"Gaia {rel.upper()}: excess over background [sigma per pixel, smoothed], "
              "same proper-motion + colour-magnitude selection (frozen DR3)")
        a.axvspan(-4, -1.5, color="w", alpha=0.6)
        if i == 1:
            a.set_xlabel(r"$\phi_1$ [deg]  (omega Cen at 0)")
        fig.colorbar(im, ax=a, pad=0.01, label="sigma")
    edges = [(-2, 2), (2, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, 26), (26, 30)]
    for j, (lo, hi) in enumerate(edges):
        a = fig.add_subplot(gs[2+j//4, j % 4]); cols = (E1[:-1] >= lo) & (E1[:-1] < hi)
        for rel, col, lab in (("dr3", "0.45", "DR3"), ("dr4", "C3", "DR4")):
            H, B = B4[rel]; n, b = H[cols].sum(0), B[cols].sum(0)
            n2, b2 = n.reshape(-1, 2).sum(1), b.reshape(-1, 2).sum(1); y = y2.reshape(-1, 2).mean(1)   # 1-deg bins
            sn_win = (n-b)[np.abs(y2-np.interp(0.5*(lo+hi), G, c)) < np.interp(0.5*(lo+hi), G, h)].sum() / \
                np.sqrt(b[np.abs(y2-np.interp(0.5*(lo+hi), G, c)) < np.interp(0.5*(lo+hi), G, h)].sum())
            a.step(y, (n2-b2)/np.sqrt(np.maximum(b2, 1)), where="mid", color=col, lw=1.6 if rel == "dr4" else 1.2, label=f"{lab}: S/N {sn_win:.1f}")
        a.axhline(0, color="0.7", lw=0.6); a.axvspan(np.interp(0.5*(lo+hi), G, c)-np.interp(0.5*(lo+hi), G, h),
                                                     np.interp(0.5*(lo+hi), G, c)+np.interp(0.5*(lo+hi), G, h), color="C0", alpha=0.08)
        a.set(xlim=(-12, 12), ylim=(-4, 20), title=rf"$\phi_1$ {lo} to {hi}", xlabel=r"$\Delta\phi_2$ [deg]" if j >= 4 else None,
              ylabel="excess / sqrt(bkg)\nper 1-deg strip" if j % 4 == 0 else None); a.legend(fontsize=8, loc="upper left")
    fig.suptitle("Omega Cen stream: Gaia DR3 vs DR4 in the same selection (background = same stars with the PM selection shifted off the stream; "
                 "blue band: stream window)", fontsize=11)
    fig.savefig(OUT/"summary_0_dr3_vs_dr4.png", dpi=100); plt.close(fig)


def fig1():
    A4, A3 = json.loads((PD/"dr4/tier_a.json").read_text())["bins"], json.loads((PD/"tier_a_dr3.json").read_text())["bins"]
    fig, ax = plt.subplots(3, 1, figsize=(11, 11), constrained_layout=True, gridspec_kw=dict(height_ratios=[1, 1, 0.8]))
    M = json.loads(shared("results/plot_data/stream_masks.json").read_text()); G = np.array(M["grid"])
    for a, rel in zip(ax[:2], ("dr3", "dr4")):
        from scipy.ndimage import gaussian_filter
        H = gaussian_filter(np.load(PD/f"summary_map_{rel}.npz")["H"], 1.0); y2 = 0.5*(E2[1:]+E2[:-1])
        ref = H[:, np.abs(y2) > 5].mean(axis=1, keepdims=True)           # off-stream level of each phi1 column
        a.imshow((H/np.where(ref > 0, ref, np.nan)).T, origin="lower", extent=(E1[0], E1[-1], E2[0], E2[-1]), aspect="auto", cmap="Greys", vmin=0.5, vmax=4)
        c, h = np.array(M["sky_window"]["centre"]), np.array(M["sky_window"]["half_width"])
        for sgn in (-1, 1):
            a.plot(G, c+sgn*h, color="C3", lw=0.6, ls=":")
        a.set(ylabel=r"$\Delta\phi_2$ [deg]", title=f"Gaia {rel.upper()}: stars in the frozen DR3 proper-motion + CMD selection, G < 20\n"
              "(smoothed; each column / its level at |dphi2| > 5; dotted: DR3 sky window)")
    ax[1].set_xlabel(r"$\phi_1$ [deg]")
    keys = list(A4); xc = np.array([np.mean([float(v) for v in k.split("..")]) for k in keys])
    s3, s4 = [A3[k]["G<20"]["sn_sym"] for k in keys], [A4[k]["G<20"]["sn_sym"] for k in keys]
    ax[2].bar(xc-0.8, s3, 1.6, color="0.6", label="DR3"); ax[2].bar(xc+0.8, s4, 1.6, color="C3", label="DR4")
    ax[2].axhline(5, color="k", lw=0.7, ls=":"); ax[2].set(xlabel=r"$\phi_1$ [deg] (4-deg bins)", ylabel="S/N",
                                                         title="excess in the frozen selection, S/N per bin (background averaged over both sides)")
    ax[2].legend(); fig.savefig(OUT/"summary_1_redetection.png", dpi=100); plt.close(fig)


def fig2():
    R = json.loads((PD/"dr4/fixed_windows_amend1.json").read_text())
    names = dict(gap="gap\n(phi1 6-14)", upper="upper branch\n(14-23.5)", farend="far end\n(26-30)", farend_variant="far end,\ndm variant")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.2, 1]))
    for i, w in enumerate(names):
        for j, (est, col) in enumerate((("pool", "C0"), ("side", "C1"))):
            r = R[w][est]; x = i+0.18*(2*j-1); z = np.array(r["Zp_nulls"])
            ax[0].plot(x+0.05*np.random.default_rng(i).standard_normal(z.size), z, ".", color="0.6", ms=3)
            ax[0].plot([x-0.12, x+0.12], [z.max()]*2, "k-", lw=1.5)
            ax[0].plot(x, r["Zp_real"], "*", color=col, ms=15, mec="k", label=("real window, " + ("pooled" if est == "pool" else "side-averaged") + " background") if i == 0 else None)
    ax[0].plot([], [], "k-", label="highest of the 90 nulls"); ax[0].plot([], [], ".", color="0.6", label="nulls (PM masks shifted 6-12 mas/yr)")
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(names.values()); ax[0].set_ylabel(r"Z' = (N - B)/$\sqrt{B + (sB)^2}$")
    ax[0].set_title("Is the window excess bigger than every fake one? (exploratory, amendment 1)"); ax[0].legend(fontsize=8, loc="upper right")
    P = R["upper_profile"]; E = np.array(P["edges"]); c = 0.5*(E[1:]+E[:-1]); H, B = np.array(P["real"]), np.array(P["bg"])
    ax[1].axvspan(*P["main_window"], color="C0", alpha=0.15, label="main stream window"); ax[1].axvspan(*P["upper_window"], color="C1", alpha=0.3, label="upper-branch window")
    ax[1].errorbar(c, H-B, np.sqrt(np.maximum(B, 1)), fmt="o", ms=4, color="k"); ax[1].axhline(0, color="0.6", lw=0.8)
    ax[1].set(xlabel=r"$\Delta\phi_2$ above the lower-branch track [deg]", ylabel="excess stars per 0.5 deg",
              title=r"profile across the stream, $\phi_1$ 14-23.5 (real minus fake PM masks)"); ax[1].legend(fontsize=8)
    fig.savefig(OUT/"summary_2_windows.png", dpi=100); plt.close(fig)


def fig3():
    R = json.loads((PD/"dr4/stream_parallax.json").read_text()); B = R["bins"]["MS"]["corrected"]; keys = ["14..18", "18..22", "22..26"]
    xc = np.array([16., 20., 24.]); p = np.array([B[k]["plx"] for k in keys]); e = np.array([B[k]["err"] for k in keys])
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    ax.errorbar(xc, p, np.hypot(e, 0.010), fmt="none", ecolor="C3", alpha=0.4, lw=6, label="stream, stat + 0.010 mas systematic")
    ax.errorbar(xc, p, e, fmt="o", color="C3", capsize=4, ms=8, label="stream (DR4, bias-corrected, main sequence)")
    ax.plot(xc, [R["meta"]["expect"][k] for k in keys], "ks--", mfc="none", ms=8, label="expected from the CMD distances")
    ax.axhspan(0.1900-0.0010, 0.1900+0.0010, color="C0", alpha=0.5, label="cluster, same magnitudes (G 17-20): 0.190")
    ax.axhline(R["cluster"]["corrected"]["plx"], color="C0", ls=":", label=f"cluster, G 13-19: {R['cluster']['corrected']['plx']:.3f}")
    ax.set(xlabel=r"$\phi_1$ [deg] (distance along the stream from the cluster)", ylabel="parallax [mas]", xlim=(13, 27), ylim=(0.17, 0.31),
           title="Stream is closer than the cluster and gets closer along it")
    sec = ax.secondary_yaxis("right", functions=(lambda v: 1/np.maximum(v, 1e-3), lambda d: 1/np.maximum(d, 1e-3))); sec.set_ylabel("distance [kpc]")
    ax.legend(fontsize=8, loc="upper left"); fig.savefig(OUT/"summary_3_parallax.png", dpi=110); plt.close(fig)


def fig4():
    from gaia_cmd_mask import dm_of
    fig, ax = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True, sharey=True); ph = np.linspace(-2, 30, 200)
    for a, run, title in ((ax[0], "iterate_current", "approved protocol: does not settle"),
                          (ax[1], "iterate_current_anchq", "amended: anchored at the cluster, fixed bins")):
        its = sorted((ROOT/"results/streams/dr4"/run).glob("iter*"), key=lambda d: int(d.name[4:]))
        for i, d in enumerate(its):
            F = json.loads((d/"stream_dm_fit.json").read_text()); col = plt.cm.viridis(i/max(len(its)-1, 1))
            x = np.array([b["phi1"] for b in F["bins"]]); y = np.array([b["all_dm"] for b in F["bins"]]); acc = np.array([b["accepted"] for b in F["bins"]])
            el, eh = y-np.array([b["all_lo"] for b in F["bins"]]), np.array([b["all_hi"] for b in F["bins"]])-y
            a.errorbar(x[acc]+0.2*i, y[acc], [el[acc], eh[acc]], fmt="o", color=col, ms=5, capsize=2)
            a.plot(x[~acc]+0.2*i, y[~acc], "x", color=col, ms=7)
            key = "relation_anchored_quad" if "anchq" in run else "relation_poly"
            a.plot(ph, dm_of({"dm_relation": F[key]}, ph), color=col, lw=1.2, label=f"round {i}")
        a.axhline(0, color="0.7", lw=0.6); a.set(xlabel=r"$\phi_1$ [deg]", title=title); a.legend(fontsize=8)
    ax[0].set_ylabel("distance-modulus offset from the cluster, dm [mag]\n(points: per bin; x: bin left out; lines: relation fed back)")
    fig.savefig(OUT/"summary_4_iteration.png", dpi=100); plt.close(fig)


def fig5():
    Q = json.loads((PD/"dr4/qso_eta.json").read_text()); rows = Q["rows"]; gx = np.array([17.5, 18.5, 19.25, 19.75, 20.25])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for j, lab in ((6, "parallax"), (8, "pmra"), (9, "pmdec")):
        ax[0].plot(gx, [r[j] for r in rows], "o-", label=lab)
    ax[0].axhline(1, color="k", lw=0.7); ax[0].axhline(1.3, color="0.6", ls=":", label="x1.3 (DR4 documentation, stars)")
    ax[0].set(xlabel="G", ylabel="spread of (value / quoted error)", title=f"Quasars in the footprint ({sum(r[1] for r in rows)}): error scale", ylim=(0.9, 1.4)); ax[0].legend(fontsize=8)
    ax[1].plot(gx, [1e3*r[2] for r in rows], "o-", color="0.5", label="raw"); ax[1].plot(gx, [1e3*r[4] for r in rows], "o-", color="C3", label="minus tentative bias")
    ax[1].axhline(0, color="k", lw=0.7); ax[1].set(xlabel="G", ylabel="median quasar parallax [uas]", title="zero point (true value 0)"); ax[1].legend(fontsize=8)
    fig.savefig(OUT/"summary_5_qso.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    if "--hist" in sys.argv:
        make_hist()
    else:
        for f in (fig0, fig1, fig2, fig3, fig5, fig4):
            try:
                f(); print("ok", f.__name__)
            except Exception as ex:       # fig4 needs the amended iteration outputs
                print("FAILED", f.__name__, repr(ex))
