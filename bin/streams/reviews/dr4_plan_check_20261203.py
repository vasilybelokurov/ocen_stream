#!/usr/bin/env python3
"""Fable review of docs/STREAM_DR4_PLAN.md (2026-12-03): cheap forecasts from the local DR3 footprint catalogue. No database access.

Emulation of DR4: per-star PM errors x FPM (0.38, DPACP-297 Sect. 5.1.1), parallax errors x FPLX (0.72); optional inflation ETA.
Assumptions (stated, not tested here): (i) the k = 2 masks |q - c| < k sqrt(s_int^2 + e_i^2) keep the same fraction of stream stars
in both releases (true if s_int in stream_masks.json is the deconvolved width and the errors are right); (ii) the field PM
distribution is smooth on the mask scale, so the background in a mask scales with the mask area (measured, not assumed: the
DR3 off-sky stars are counted in the narrower masks); (iii) same stars, same CMD mask, G < 20.
Sections:
 A  PM errors vs G in the sky window (CMD-pass stars) and the mask half-widths DR3 -> DR4.
 B  per 4-deg phi1 bin: on-window count, background (off-sky 5-14 deg bands, scaled by the on/off ratio of all CMD-pass stars),
    excess S, S/N = S/sqrt(B); background ratio B4/B3 from the off-sky stars in the DR4-width masks; forecast S/N gain sqrt(B3/B4).
 C  where the S/N comes from in G (bins 14-26): S, B per 0.5-mag slice and the cumulative S/N vs the faint limit.
 D  stacked parallax: weighted mean on / off, stream fraction f, stream parallax (on - (1-f) off)/f with its error in DR3,
    forecast for DR4 (errors x 0.72, background x B4/B3, field parallax scatter sig_int kept; "floor" = stream stars alone),
    control-band asymmetry (hi - lo band mean; systematic = half of it x (1-f)/f).
Usage: PYTHONPATH=src python bin/streams/reviews/dr4_plan_check_20261203.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
from gaia_cmd_mask import cmd_pass
from gaia_footprint_plots import gc_masked

FPM, FPLX, K = 0.38, 0.72, 2.0
OFF = (5.0, 14.0)
BINS = [(a, a+4) for a in range(-2, 30, 4)]


def main():
    raw = np.load(ROOT/"results/streams/gaia_footprint_dr3.npz")
    M = json.loads((ROOT/"results/plot_data/stream_masks.json").read_text()); grid = np.array(M["grid"])
    lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
    keep = cmd_pass(2.0) & ~gc_masked(lg, raw["b"].astype(float))
    D = {k: raw[k][keep].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec", "pmra_error", "pmdec_error", "g", "parallax", "parallax_error")}
    u = D["phi1"]; print(f"CMD-pass, GC-masked stars: {u.size}")
    ev = lambda q, key: np.interp(u, grid, M["tracks"][q][key])
    y = D["dphi2"]-np.interp(u, grid, M["sky_window"]["centre"]); H = np.interp(u, grid, M["sky_window"]["half_width"])
    on = np.abs(y) < H; off = (np.abs(y) > OFF[0]) & (np.abs(y) < OFF[1])
    ok = np.isfinite(D["pmra"]) & np.isfinite(D["pmdec"]) & np.isfinite(D["pmra_error"])

    def pm_mask(f):
        m = ok.copy()
        for q in ("pmra", "pmdec"):
            m &= np.abs(D[q]-ev(q, "c")) < K*np.sqrt(ev(q, "s")**2+(f*D[q+"_error"])**2)
        return m
    m3 = pm_mask(1.0); m4 = pm_mask(FPM); m4i = pm_mask(FPM*1.3)

    print("\nA. median PM error (mas/yr) of CMD-pass stars in the sky window, DR3 and x0.38; intrinsic widths for reference")
    print("   G      N     e_pmra  e_pmdec |  x0.38: e_pmra e_pmdec")
    for g0 in np.arange(17.0, 20.0, 0.5):
        k = on & (D["g"] >= g0) & (D["g"] < g0+0.5) & (u > 10) & (u < 26)
        a, d = np.nanmedian(D["pmra_error"][k]), np.nanmedian(D["pmdec_error"][k])
        print(f"   {g0:.1f}-{g0+0.5:.1f} {k.sum():7d} {a:6.3f} {d:6.3f}  | {FPM*a:6.3f} {FPM*d:6.3f}")
    for c in (4, 12, 16, 20, 24):
        print(f"   phi1 {c:2d}: s_int pmra {np.interp(c, grid, M['tracks']['pmra']['s']):.2f}, pmdec {np.interp(c, grid, M['tracks']['pmdec']['s']):.2f} mas/yr")

    print("\nB. counts in the k = 2 PM masks + sky window (CMD pass). B = off-sky count x (all CMD on / all CMD off)")
    print("   phi1      N_on    B3     S    S/N3 |  B4/B3  gain  S/N4 | B4/B3 (x1.3 errors) gain | B4/B3 at G>19  G<19")
    res = {}
    for a, b in BINS:
        c = (u >= a) & (u < b); scale = (c & on).sum()/max((c & off).sum(), 1)
        N = (c & on & m3).sum(); B3 = (c & off & m3).sum()*scale; S = N-B3
        r4 = (c & off & m4).sum()/max((c & off & m3).sum(), 1); r4i = (c & off & m4i).sum()/max((c & off & m3).sum(), 1)
        f_ = c & off & (D["g"] > 19); b_ = c & off & (D["g"] <= 19)
        rf, rb = (f_ & m4).sum()/max((f_ & m3).sum(), 1), (b_ & m4).sum()/max((b_ & m3).sum(), 1)
        sn3 = S/np.sqrt(max(B3, 1)); res[(a, b)] = dict(N=N, B3=B3, S=S, r4=r4, scale=scale)
        print(f"   {a:3d}..{b:<3d} {N:6d} {B3:7.0f} {S:6.0f} {sn3:5.1f} | {r4:5.2f} {1/np.sqrt(r4):5.2f} {sn3/np.sqrt(r4):5.1f} |"
              f" {r4i:5.2f} {1/np.sqrt(r4i):5.2f} | {rf:5.2f} {rb:5.2f}")

    print("\nC. phi1 14..26: S and B per G slice (DR3 masks) and cumulative S/N vs faint limit; last column = DR4-mask forecast")
    c = (u >= 14) & (u < 26); scale = (c & on).sum()/(c & off).sum(); cS = cB = cB4 = 0.
    for g0 in np.arange(17.0, 20.0, 0.5):
        s_ = c & (D["g"] >= g0) & (D["g"] < g0+0.5); N = (s_ & on & m3).sum(); B = (s_ & off & m3).sum()*scale; B4 = (s_ & off & m4).sum()*scale
        cS += N-B; cB += B; cB4 += B4
        print(f"   G {g0:.1f}-{g0+0.5:.1f}: N {N:5d} B {B:7.0f} S {N-B:6.0f} S/N {(N-B)/np.sqrt(B):5.1f} | cumulative S/N {cS/np.sqrt(cB):5.1f} | DR4 B {B4:6.0f}"
              f" S/N {(N-B)/np.sqrt(max(B4, 1)):5.1f} cum {cS/np.sqrt(cB4):5.1f}")

    print("\nD. stacked parallax (mas; DR3, no zero-point correction: it cancels to first order in on - off)")
    print("   phi1     N_on  f=S/N  plx_on+-err  plx_off+-err  chi2r_off  sig_int | plx_stream+-err (DR3) | DR3 formula, floor | DR4 forecast, floor, x1.3 errors | hi-lo band diff -> syst")
    w = 1/D["parallax_error"]**2; okp = np.isfinite(D["parallax"]) & np.isfinite(w)
    def wm(k, sint=0., fe=1.):
        ww = 1/((fe*D["parallax_error"][k])**2+sint**2); mu = np.sum(ww*D["parallax"][k])/ww.sum()
        return mu, 1/np.sqrt(ww.sum()), np.sum(((D["parallax"][k]-mu)**2)*ww)/max(k.sum()-1, 1)
    for a, b in BINS:
        c = (u >= a) & (u < b) & okp; R = res[(a, b)]; f = R["S"]/max(R["N"], 1)
        kon, kof = c & on & m3, c & off & m3
        if kon.sum() < 20 or kof.sum() < 20 or f <= 0.02:
            print(f"   {a:3d}..{b:<3d} skipped (N_on {kon.sum()}, f {f:.2f})"); continue
        # intrinsic field parallax scatter: sig_int such that chi2_red(off) = 1
        lo, hi = 0., 2.
        for _ in range(40):
            mid = 0.5*(lo+hi); lo, hi = (mid, hi) if wm(kof, mid)[2] > 1 else (lo, mid)
        sint = 0.5*(lo+hi)
        mo, eo, _ = wm(kon, sint); mb, eb, _ = wm(kof, sint); chi = wm(kof)[2]
        ps = (mo-(1-f)*mb)/f; es = np.sqrt(eo**2+((1-f)*eb)**2)/f
        # forecast of the same estimator: weights w = 1/((F sig)^2 + sig_int^2); stream stars (fraction f) have variance (F sig)^2,
        # field stars 1/w; field count x r (control-sample error neglected). floor = stream stars alone, no contamination
        def fc(F, r):
            ww = 1/((F*D["parallax_error"][kon])**2+sint**2); A = ww.sum(); A2 = np.sum(ww**2*(F*D["parallax_error"][kon])**2)
            fw = f/(f+(1-f)*r); return np.sqrt(f*A2+(1-f)*r*A)/(f*A+(1-f)*r*A)/fw, 1/np.sqrt(f*np.sum(1/(F*D["parallax_error"][kon])**2))
        e3, fl3 = fc(1., 1.); e4, fl4 = fc(FPLX, R["r4"]); e4i, _ = fc(FPLX*1.3, R["r4"])
        ylo, yhi = kof & (y < 0), kof & (y > 0)
        dd = (wm(yhi, sint)[0]-wm(ylo, sint)[0]) if (ylo.sum() > 50 and yhi.sum() > 50) else np.nan
        print(f"   {a:3d}..{b:<3d} {kon.sum():5d} {f:5.2f}  {mo:+.3f}+-{eo:.3f}  {mb:+.3f}+-{eb:.3f}  {chi:5.2f}  {sint:5.3f} |"
              f" {ps:+.3f} +- {es:.3f} | {e3:.3f} {fl3:.3f} | {e4:.3f} {fl4:.3f} {e4i:.3f} | {dd:+.3f} -> {abs(dd)/2*(1-f)/f:.3f}")
    print("   expected: 0.184 (5.43 kpc, cluster), 0.213 (4.70, phi1 16), 0.235 (4.25, phi1 20), 0.260 (3.85, phi1 24) -> gradient 0.076 mas")


if __name__ == "__main__":
    main()
