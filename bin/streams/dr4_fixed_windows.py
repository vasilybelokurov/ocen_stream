#!/usr/bin/env python3
"""Step 5 of the DR4 plan: the pre-registered fixed-window tests (docs/STREAM_DR4_PREREG.md, 2026-12-03).

Windows (frozen DR3 selection, as in tier A: GC masks, CMD mask results/plot_data/gaia_cmd_mask.json of DR3, k = 2 PM masks
|mu - c| < 2 sqrt(s_int^2 + e^2) from the DR3 results/plot_data/stream_masks.json, per-star errors of the release):
  gap        phi1 6-14,     |dphi2 - centre| < half_width (frozen sky window)
  upper      phi1 14-23.5,  dphi2 - lower(phi1) in [+2.5, +4.5]; lower = the marked lower-branch track of gaia_xsel_marked.py
  far end    phi1 26-30,    frozen sky window; CMD dm relation frozen (clipped quadratic) and, as the pre-registered variant,
             linear through dm_frozen(24) and dm = -1.0 at phi1 28 (only phi1 26-30 is used, so a straight line is exact there)
Statistic: N = window stars in both PM masks; bands = 5-14 deg from the window centre in dphi2 (both sides, same phi1 range,
inside the footprint); B_pool = band in-mask stars x (window CMD stars / band CMD stars); B_side = window CMD stars x mean of
the per-side in-mask fractions; Z = (N - B)/sqrt(B).
Nulls: PM masks shifted by (dpmra, dpmdec) in {-9,-6,0,6,9} x {-6,-3,0,3,6} with |shift| >= 6 and
pmra shifted (pmdec-only shifts stay in the stream's PM wings; prereg count 20), at sky offsets
{0, -10, +10, +12} deg in dphi2; a placement is kept if the window lies inside the footprint (|dphi2| <= 15), < 1% of its
stars are at |b| < 10, and it holds >= 50 stars. Threshold: null 99.9th percentile, or the null maximum when < 1000
placements (then Shapiro-Wilk; p > 0.01 -> mean + 3.1 sd also reported). >= 50 placements required.
Implementation choices not spelled out in the prereg (stated in the output): bands are cut at the footprint edge |dphi2| = 15,
and a side is used only if at least half of its band (5-14 deg) lies inside it; an offset window near the edge then has
one band side, and B_pool and B_side use that side alone. Sky-offset windows always
carry a PM shift (>= 6 mas/yr), so stream stars that fall in their bands are outside the shifted PM masks.
Decision: detection in a window only if Z > threshold for both B estimators; otherwise Z and a 95% upper limit on S
(Poisson on N with B fixed).
Outputs: results/plot_data[/dr4]/fixed_windows.json, plots[/dr4]/fixed_windows_nulls.png.
Usage: OCEN_RELEASE=dr4 PYTHONPATH=src python bin/streams/dr4_fixed_windows.py     (OCEN_RELEASE=dr3: the DR3 baseline)
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats, optimize
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
from ocen_stream.release import REL, rp, shared, catalogue as fp_catalogue  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

K, BAND, EDGE = 2.0, (5.0, 14.0), 15.0
SHIFTS = [(a, d) for a in (-9, -6, 6, 9) for d in (-6, -3, 0, 3, 6)]   # |shift| >= 6; pure-pmdec shifts excluded (prereg: 20)
OFFSETS = (0.0, -10.0, 10.0, 12.0)
assert len(SHIFTS) == 20


def upper_limit(N, B, cl=0.95):
    """S such that P(n <= N | B + S) = 1 - cl (0 if N is already below B at that level)."""
    f = lambda s: stats.poisson.cdf(N, B+s)-(1-cl)
    return 0.0 if f(0) < 0 else float(optimize.brentq(f, 0, 10*(N+10)))


def farend_variant_json():
    """Pre-registered far-end CMD variant: frozen DR3 mask with dm linear from dm_frozen(24) to -1.0 at phi1 28."""
    from gaia_cmd_mask import dm_of
    P = json.loads(shared("results/plot_data/gaia_cmd_mask.json").read_text())
    d24 = float(dm_of(P, [24.0])[0]); slope = (-1.0-d24)/4.0
    P["dm_relation"] = dict(form="poly", coef=[slope, -1.0-28*slope], phi1_lo=-2.0, phi1_hi=40.0,
                            note=f"far-end variant (prereg): linear from dm_frozen(24) = {d24:.3f} to -1.0 at phi1 28; valid for phi1 26-30 only")
    f = rp("results/plot_data/gaia_cmd_mask_farend_variant.json"); f.write_text(json.dumps(P, indent=1)); return f, d24, slope


def main():
    from gaia_cmd_mask import cmd_pass, dm_of
    from gaia_footprint_plots import gc_masked
    from gaia_xsel_marked import MARK, track
    raw = np.load(fp_catalogue())
    M = json.loads(shared("results/plot_data/stream_masks.json").read_text()); grid = np.array(M["grid"])
    lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float); b_all = raw["b"].astype(float)
    gcm = gc_masked(lg, b_all)
    fj, d24, slope = farend_variant_json()
    P3 = json.loads(shared("results/plot_data/gaia_cmd_mask.json").read_text())
    cmds = {"frozen": cmd_pass(2.0, json_path=shared("results/plot_data/gaia_cmd_mask.json")), "variant": cmd_pass(2.0, json_path=fj)}
    ml = np.array(MARK["lower"]); tl = track(MARK["lower"], lambda p: np.where(p < ml[0, 0], 0., ml[-1, 1])+0.*p)
    g = raw["g"].astype(float)
    windows = dict(gap=(6.0, 14.0, "frozen"), upper=(14.0, 23.5, "frozen"), farend=(26.0, 30.0, "frozen"), farend_variant=(26.0, 30.0, "variant"))
    res = {}
    for wname, (lo, hi, cv) in windows.items():
        sel = cmds[cv] & ~gcm & (g < 20) & (raw["phi1"] >= lo) & (raw["phi1"] < hi)
        D = {k: raw[k][sel].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec", "pmra_error", "pmdec_error")}; bb = b_all[sel]
        u, x = D["phi1"], D["dphi2"]; ev = lambda q, key: np.interp(u, grid, M["tracks"][q][key])
        if wname == "upper":
            cen0, hw = tl(u)+3.5, np.full(u.size, 1.0)                    # [+2.5, +4.5] above the lower track
        else:
            cen0, hw = np.interp(u, grid, M["sky_window"]["centre"]), np.interp(u, grid, M["sky_window"]["half_width"])
        fin = np.isfinite(D["pmra"]) & np.isfinite(D["pmdec"]) & np.isfinite(D["pmra_error"]) & np.isfinite(D["pmdec_error"])
        wid = {q: K*np.sqrt(ev(q, "s")**2+D[q+"_error"]**2) for q in ("pmra", "pmdec")}
        dra, dde = D["pmra"]-ev("pmra", "c"), D["pmdec"]-ev("pmdec", "c")

        def place(off, sh):
            y = x-(cen0+off)
            win = np.abs(y) < hw
            if (cen0+off+hw).max() > EDGE or (cen0+off-hw).min() < -EDGE:   # window must lie inside the footprint
                return None
            if win.sum() < 50 or np.mean(np.abs(bb[win]) < 10) > 0.01:
                return None
            pm = fin & (np.abs(dra-sh[0]) < wid["pmra"]) & (np.abs(dde-sh[1]) < wid["pmdec"])
            band = (np.abs(y) > BAND[0]) & (np.abs(y) < BAND[1])          # catalogue is |dphi2| <= 15: bands cut at the edge
            lo_, hi_ = band & (y < 0), band & (y > 0)
            N = int((win & pm).sum()); nw = int(win.sum())
            mid =np.median(cen0)+off                                      # a side counts if >= half its band is in the footprint
            use = (mid-0.5*sum(BAND) > -EDGE, mid+0.5*sum(BAND) < EDGE)    # (2026-12-03: a sliver at the edge gave noisy fractions)
            use = tuple(ok_ and s.sum() >= 100 for s, ok_ in zip((lo_, hi_), use))   # same eligible sides for both estimators (Codex)
            fr = [(s & pm).sum()/s.sum() for s, ok_ in zip((lo_, hi_), use) if ok_]
            band = (lo_ & use[0]) | (hi_ & use[1])
            if not fr:
                return None
            Bp = float((band & pm).sum()*nw/max(band.sum(), 1))
            Bs = float(nw*np.mean(fr))
            return dict(N=N, n_window=nw, B_pool=Bp, B_side=Bs, Z_pool=(N-Bp)/np.sqrt(max(Bp, 1.)), Z_side=(N-Bs)/np.sqrt(max(Bs, 1.)),
                        sides=len(fr))
        real = place(0.0, (0.0, 0.0))
        nulls = []
        for off in OFFSETS:
            for sh in SHIFTS:
                r = place(off, sh)
                if r is not None:
                    nulls.append(dict(offset=off, shift=sh, **r))
        out = dict(real=real, n_null=len(nulls), nulls=nulls)
        for est in ("pool", "side"):
            z = np.array([n[f"Z_{est}"] for n in nulls]); r_ = {}
            if len(z) >= 50:
                thr = float(np.percentile(z, 99.9)) if len(z) >= 1000 else float(z.max())
                sw = float(stats.shapiro(z).pvalue)
                r_ = dict(threshold=thr, rule="99.9th pct" if len(z) >= 1000 else "null max", shapiro_p=sw,
                          gauss_thr=float(z.mean()+3.1*z.std(ddof=1)) if sw > 0.01 else None)
            else:
                r_ = dict(threshold=None, rule=f"unavailable ({len(z)} < 50 placements)")
            r_.update(null_mean=float(z.mean()) if len(z) else None, null_sd=float(z.std(ddof=1)) if len(z) > 1 else None,
                      null_max=float(z.max()) if len(z) else None,
                      pass_=bool(r_["threshold"] is not None and real[f"Z_{est}"] > r_["threshold"]),
                      S95=upper_limit(real["N"], real[f"B_{est}"]))
            out[est] = r_
        out["detected"] = bool(out["pool"]["pass_"] and out["side"]["pass_"])
        res[wname] = out
        print(f"{wname:15s} N={real['N']:5d}  B_pool={real['B_pool']:7.1f} Z={real['Z_pool']:5.2f} thr={out['pool']['threshold']} | "
              f"B_side={real['B_side']:7.1f} Z={real['Z_side']:5.2f} thr={out['side']['threshold']} | nulls {len(nulls)} "
              f"(mean/sd pool {out['pool']['null_mean']:.2f}/{out['pool']['null_sd']:.2f}, side {out['side']['null_mean']:.2f}/{out['side']['null_sd']:.2f}) "
              f"-> {'DETECTED' if out['detected'] else 'not detected'}; S95 pool/side {out['pool']['S95']:.0f}/{out['side']['S95']:.0f}", flush=True)
    res["far_end_claim"] = bool(res["farend"]["detected"] and res["farend_variant"]["detected"])
    res["meta"] = dict(release=REL, farend_variant=dict(dm24_frozen=d24, slope=slope, dm28_frozen=float(dm_of(P3, [28.0])[0])),
                       shifts=SHIFTS, offsets=OFFSETS, band=BAND, edge=EDGE,
                       notes="bands cut at |dphi2| = 15 (one-sided band -> B_side from that side); upper bands not cleared of the lower branch")
    out = rp("results/plot_data/fixed_windows.json"); json.dump(res, open(out, "w"), indent=1, default=float); print(out)
    fig, ax = plt.subplots(2, 4, figsize=(17, 7), constrained_layout=True)
    for j, w in enumerate(windows):
        for i, est in enumerate(("pool", "side")):
            z = [n[f"Z_{est}"] for n in res[w]["nulls"]]; a = ax[i, j]
            a.hist(z, bins=25, color="0.6"); a.axvline(res[w]["real"][f"Z_{est}"], color="C3", lw=2, label=f"window Z = {res[w]['real'][f'Z_{est}']:.1f}")
            if res[w][est]["threshold"] is not None:
                a.axvline(res[w][est]["threshold"], color="k", ls="--", label=f"threshold ({res[w][est]['rule']}) {res[w][est]['threshold']:.1f}")
            a.set(title=f"{w}, B_{est}: {len(z)} null placements", xlabel="Z = (N - B)/sqrt(B)", ylabel="placements"); a.legend(fontsize=7)
    fig.suptitle(f"Gaia {REL.upper()}: pre-registered fixed windows vs nulls (PM shifts >= 6 mas/yr x sky offsets)")
    f = rp("plots/fixed_windows_nulls.png"); fig.savefig(f, dpi=110); print(f)


if __name__ == "__main__":
    main()
