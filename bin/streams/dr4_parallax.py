#!/usr/bin/env python3
"""Step 5 of the DR4 plan: stream parallax by a mixture likelihood (docs/STREAM_DR4_PREREG.md, "Parallax").

Per 4-deg bin at phi1 14-26, stars in the frozen DR3 selection (sky window, k = 2 PM masks with the release's per-star errors,
frozen DR3 CMD mask, GC masks, G < 20):
    L(plx) = prod_i [ f N(plx_i | plx, sigma_i) + (1 - f) p_bg(plx_i | G_i) ],   f = (N - B_side)/N (fixed),
p_bg = Gaussian KDE of the parallaxes of the off-sky band stars (5-14 deg, both sides) in the same masks, in G bins
(< 18, 18-19, 19-19.5, 19.5-20). Flat prior on plx, posterior on a 0.0005 mas grid -> mean and sd.
Samples: "MS" = CMD mask as used for detection (template-frame G0 >= 17), "MS+RGB" = the same mask without the bright cut.
Parallax: raw, and (DR4) bias-corrected plx - tentative_parallax_bias (Lindegren et al. 2026, doi:10.1051/0004-6361/202661211);
stars with a NULL bias (SEAPipe / SIF-CF) are dropped from the corrected sample. No error scaling (eta, x1.3) is applied:
that needs the user's approval (plan step 5); QSO-based eta is measured separately.
Cluster: omega Cen stars 20-40' from the centre, |PM - (-3.25, -6.75)| < 0.7, G 13-19, AGIS solutions (DR4), RUWE < 1.4,
inverse-variance mean with 3-sigma clipping, same raw / corrected choices.
Systematic floor quoted (not added to the likelihood): 0.010 mas (Lindegren et al. 2026: angular covariance > 10 uas on
< 10 deg scales at G > 19; 7-8 uas on > 1 deg). The stream - cluster difference shares the zero point to first order.
Outputs: results/plot_data[/dr4]/stream_parallax.json, plots[/dr4]/stream_parallax.png.
Usage: OCEN_RELEASE=dr4 PYTHONPATH=src python bin/streams/dr4_parallax.py   (OCEN_RELEASE=dr3: DR3 baseline, raw only)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import gaussian_kde
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
from ocen_stream.release import REL, rp, shared, catalogue as fp_catalogue  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

K, BAND, FLOOR = 2.0, (5.0, 14.0), 0.010
BINS = [(14, 18), (18, 22), (22, 26)]
GB = [(0, 18), (18, 19), (19, 19.5), (19.5, 20)]
EXPECT = {"14..18": 0.213, "18..22": 0.235, "22..26": 0.260, "cluster": 0.184}
OC, PMC = (201.697, -47.4795), (-3.25, -6.75)
GRID = np.arange(-0.3, 0.8, 0.0005)


def posterior(p, e, gmag, f, pbg_by_g):
    """Mixture posterior on GRID (flat prior). pbg_by_g: list of (glo, ghi, kde)."""
    pb = np.full(p.size, np.nan)
    for lo, hi, kde in pbg_by_g:
        m = (gmag >= lo) & (gmag < hi)
        if m.any():
            pb[m] = kde(p[m])
    assert np.isfinite(pb).all(), "background density missing for some stars"
    lnL = np.zeros(GRID.size)
    for j in range(0, p.size, 2000):
        s = slice(j, j+2000)
        ps = np.exp(-0.5*((p[s, None]-GRID[None, :])/e[s, None])**2)/(np.sqrt(2*np.pi)*e[s, None])
        lnL += np.log(f*ps+(1-f)*pb[s, None]+1e-300).sum(0)
    w = np.exp(lnL-lnL.max()); w /= w.sum(); mu = float((w*GRID).sum())
    return mu, float(np.sqrt((w*(GRID-mu)**2).sum())), w


def cluster(raw, plx):
    ra, dec = raw["ra"].astype(float), raw["dec"].astype(float)
    sep = np.degrees(np.arccos(np.clip(np.sin(np.radians(dec))*np.sin(np.radians(OC[1]))+np.cos(np.radians(dec))*np.cos(np.radians(OC[1]))
                                       *np.cos(np.radians(ra-OC[0])), -1, 1)))*60
    m = (sep > 20) & (sep < 40) & (np.hypot(raw["pmra"]-PMC[0], raw["pmdec"]-PMC[1]) < 0.7) & (raw["g"] > 13) & (raw["g"] < 19) \
        & (raw["ruwe"] < 1.4) & np.isfinite(plx)
    if "origin" in raw.files:
        m &= raw["origin"] == 0
    p, e = plx[m], raw["parallax_error"][m].astype(float); k = np.ones(p.size, bool)
    for _ in range(10):
        w = 1/e[k]**2; mu = np.sum(w*p[k])/w.sum(); k_new = np.abs(p-mu) < 3*e
        if np.array_equal(k_new, k):
            break
        k = k_new
    w = 1/e[k]**2; mu = np.sum(w*p[k])/w.sum()
    return dict(plx=float(mu), err=float(1/np.sqrt(w.sum())), n=int(k.sum()), chi2r=float(np.sum(w*(p[k]-mu)**2)/max(k.sum()-1, 1)))


def main():
    from gaia_cmd_mask import cmd_pass
    from gaia_footprint_plots import gc_masked
    raw = np.load(fp_catalogue())
    M = json.loads(shared("results/plot_data/stream_masks.json").read_text()); grid = np.array(M["grid"])
    lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
    base = ~gc_masked(lg, raw["b"].astype(float)) & (raw["g"] < 20) & (raw["phi1"] >= 13) & (raw["phi1"] < 27)
    fj = shared("results/plot_data/gaia_cmd_mask.json")
    samples = {"MS": cmd_pass(2.0, json_path=fj), "MS+RGB": cmd_pass(2.0, g_bright=-99.0, json_path=fj)}
    plx_raw = raw["parallax"].astype(float)
    versions = {"raw": plx_raw}
    if "tentative_parallax_bias" in raw.files:
        versions["corrected"] = plx_raw-raw["tentative_parallax_bias"].astype(float)   # NULL bias -> NaN -> dropped
    res = dict(cluster={v: cluster(raw, p) for v, p in versions.items()}, bins={}, meta=dict(release=REL, floor=FLOOR, expect=EXPECT))
    print("cluster:", {v: f"{c['plx']:.4f}+-{c['err']:.4f} (n {c['n']}, chi2r {c['chi2r']:.2f})" for v, c in res["cluster"].items()}, flush=True)
    post = {}
    for sname, cp in samples.items():
        sel = base & cp
        D = {k: raw[k][sel].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec", "pmra_error", "pmdec_error", "parallax_error", "g")}
        u = D["phi1"]; ev = lambda q, key: np.interp(u, grid, M["tracks"][q][key])
        y = D["dphi2"]-np.interp(u, grid, M["sky_window"]["centre"]); H = np.interp(u, grid, M["sky_window"]["half_width"])
        pm = np.isfinite(D["pmra"]) & np.isfinite(D["pmdec"])
        for q in ("pmra", "pmdec"):
            pm &= np.abs(D[q]-ev(q, "c")) < K*np.sqrt(ev(q, "s")**2+D[q+"_error"]**2)
        on, band = np.abs(y) < H, (np.abs(y) > BAND[0]) & (np.abs(y) < BAND[1])
        for vname, pv in versions.items():
            P = pv[sel]; ok = np.isfinite(P) & np.isfinite(D["parallax_error"])
            for a, b in BINS:
                c = (u >= a) & (u < b)
                # B_side from all CMD stars (parallax-independent), as in tier A / the prereg
                lo_, hi_ = c & band & (y < 0), c & band & (y > 0)
                fs = 0.5*((lo_ & pm).sum()/lo_.sum()+(hi_ & pm).sum()/hi_.sum()); Ntot = (c & on & pm).sum(); Bs = (c & on).sum()*fs
                f = max(Ntot-Bs, 0)/Ntot
                w_on, w_bg = c & on & pm & ok, c & band & pm & ok
                # G bins with <= 20 background stars use the pooled KDE (Codex review: their stars got uninitialised densities)
                pooled = gaussian_kde(P[w_bg])
                kdes = [(lo, hi, gaussian_kde(P[w_bg & (D["g"] >= lo) & (D["g"] < hi)]) if (w_bg & (D["g"] >= lo) & (D["g"] < hi)).sum() > 20
                         else pooled) for lo, hi in GB]
                mu, sd, w = posterior(P[w_on], D["parallax_error"][w_on], D["g"][w_on], f, kdes)
                key = f"{a}..{b}"; post[(sname, vname, key)] = w
                res["bins"].setdefault(sname, {}).setdefault(vname, {})[key] = dict(
                    plx=mu, err=sd, err_tot=float(np.hypot(sd, FLOOR)), N=int(w_on.sum()), f=float(f), n_bg=int(w_bg.sum()),
                    minus_cluster=mu-res["cluster"][vname]["plx"], expect=EXPECT[key])
                print(f"{sname:7s} {vname:9s} {key}: plx {mu:.4f} +- {sd:.4f} (N {w_on.sum()}, f {f:.2f}, bg {w_bg.sum()}); "
                      f"minus cluster {mu-res['cluster'][vname]['plx']:+.4f}; expected {EXPECT[key]}", flush=True)
            R = res["bins"][sname][vname]; xc = np.array([(a+b)/2 for a, b in BINS])
            pv_, ev_ = np.array([R[f"{a}..{b}"]["plx"] for a, b in BINS]), np.array([R[f"{a}..{b}"]["err"] for a, b in BINS])
            A = np.vstack([np.ones(3), xc-20]).T; Wt = np.diag(1/ev_**2); cov = np.linalg.inv(A.T@Wt@A); cf = cov@A.T@Wt@pv_
            wm = float(np.sum(pv_/ev_**2)/np.sum(1/ev_**2)); wme = float(1/np.sqrt(np.sum(1/ev_**2)))
            R["summary"] = dict(mean=wm, mean_err=wme, mean_minus_cluster=wm-res["cluster"][vname]["plx"],
                                diff_err=float(np.hypot(wme, res["cluster"][vname]["err"])), grad_per_deg=float(cf[1]), grad_err=float(np.sqrt(cov[1, 1])),
                                expected_grad=(EXPECT["22..26"]-EXPECT["14..18"])/8)
            s_ = R["summary"]
            print(f"   {sname} {vname}: mean {wm:.4f}+-{wme:.4f}; stream - cluster {s_['mean_minus_cluster']:+.4f}+-{s_['diff_err']:.4f} "
                  f"({s_['mean_minus_cluster']/s_['diff_err']:.1f} sigma); gradient {cf[1]*1e3:+.2f}+-{np.sqrt(cov[1, 1])*1e3:.2f} uas/deg "
                  f"(expected {s_['expected_grad']*1e3:+.2f})", flush=True)
    out = rp("results/plot_data/stream_parallax.json"); json.dump(res, open(out, "w"), indent=1, default=float); print(out)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    xc = np.array([(a+b)/2 for a, b in BINS]); i = 0
    for sname in samples:
        for vname in versions:
            R = res["bins"][sname][vname]; dx = 0.3*(i-1.5); i += 1
            ax[0].errorbar(xc+dx, [R[f"{a}..{b}"]["plx"] for a, b in BINS], [R[f"{a}..{b}"]["err"] for a, b in BINS], fmt="o", capsize=3,
                           label=f"{sname}, {vname}")
            ax[0].axhline(res["cluster"][vname]["plx"], ls=":", lw=0.8, color="k" if vname == "raw" else "C3")
            for (a, b) in BINS:
                ax[1].plot(GRID, post[(sname, vname, f"{a}..{b}")]/0.0005, lw=0.8, label=f"{sname} {vname} {a}-{b}" if sname == "MS" else None)
    ax[0].plot(xc, [EXPECT[f"{a}..{b}"] for a, b in BINS], "ks--", mfc="none", label="expected (CMD distances)")
    ax[0].set(xlabel=r"$\phi_1$ [deg]", ylabel="stream parallax [mas]", title=f"{REL.upper()}: mixture likelihood per bin (dotted: cluster raw/corrected)")
    ax[0].legend(fontsize=7); ax[1].set(xlim=(0, 0.5), xlabel="parallax [mas]", ylabel="posterior density", title="posteriors"); ax[1].legend(fontsize=6)
    f_ = rp("plots/stream_parallax.png"); fig.savefig(f_, dpi=110); print(f_)


if __name__ == "__main__":
    main()
