#!/usr/bin/env python3
"""Tier A of the DR4 plan (docs/STREAM_DR4_PLAN.md, 2026-12-03): Gaia DR4 stars in the FROZEN DR3 selection.

Frozen from DR3: chord frame, GC masks, sky window and k = 2 PM masks (results/plot_data/stream_masks.json: centres and intrinsic
widths s_int; the mask half-width per star is k sqrt(s_int^2 + e_i^2) with the star's own PM error, so DR4's smaller errors
narrow the masks automatically), the CMD mask (results/plot_data/gaia_cmd_mask.json: segments, widths, dm relation), the
off-sky background bands (5-14 deg from the window centre), the 4-deg phi1 bins. Same statistic as the Fable forecast
(bin/streams/reviews/dr4_plan_check_20261203.py, section B): S = N_on - B, B = N_off x (all CMD-pass on / off), S/N = S/sqrt(B).
DR4-specific inputs, derived the same way as in DR3: SFD x 0.86 dereddening (gaia_cmd_excess.deredden), median photometric
errors per G (stars > 60' from omega Cen; formula and floors of gaia_cmd_mask.py).
Variants: G < 20 (DR3 limit) and G < 20.5; all stars and NOT unreliable_astrometry (NULL counted as reliable: NSS solutions).
Pre-registered expectation (plan step 2): DR4 S/N 7.8 (14-18), 19.3 (18-22), 17.3 (22-26), 4.5 (26-30).
Pass: every bin with DR3 S/N > 5 detected at S/N > 5 in DR4.
Outputs: results/plot_data/dr4/tier_a.json, plots/dr4/tier_a_sn.png (S/N per bin), console table.
Run 2026-12-03 on the G < 20.5 catalogue (then the primary file; it is now *_g205.npz, and the primary is G < 20,
so a rerun gives only the G < 20 variants).
Usage: OCEN_RELEASE=dr4 PYTHONPATH=src python bin/streams/dr4_tier_a.py
"""
import json, os, shutil, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
from ocen_stream.release import REL, rp, shared, catalogue as fp_catalogue  # noqa: E402
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402

K, OFF = 2.0, (5.0, 14.0)
BINS = [(a, a+4) for a in range(-2, 30, 4)]
SN3 = {(-2, 2): 1.6, (2, 6): 6.8, (6, 10): 0.4, (10, 14): 1.2, (14, 18): 6.9, (18, 22): 17.4, (22, 26): 15.4, (26, 30): 3.9}
SN4F = {(-2, 2): 2.1, (2, 6): 7.8, (6, 10): 0.4, (10, 14): 1.4, (14, 18): 7.8, (18, 22): 19.3, (22, 26): 17.3, (26, 30): 4.5}


def prepare():
    """DR4 dereddening cache, DR4 photometric-error medians, frozen DR3 CMD json (copied once)."""
    from gaia_cmd_excess import deredden
    from gaia_cmd_mask import FLOOR, OC
    raw = dict(np.load(fp_catalogue()))
    f = rp("results/streams/gaia_footprint_dered.npz")
    if not f.exists():
        D = {k: raw[k].astype(float) for k in ("ra", "dec", "g", "bp_rp")}
        g0, c0, ebv = deredden(D)
        np.savez(f, source_id=raw["source_id"], g0=g0.astype(np.float32), c0=c0.astype(np.float32), ebv=ebv.astype(np.float32))
        print(f"{f}: dereddened {len(g0)}", flush=True)
    fe = rp("results/plot_data/gaia_cmd_mask_errors.npz")
    if not fe.exists():
        sig = lambda foe, fl: np.sqrt((1.0857/raw[foe].astype(float))**2+fl**2)
        sg, sc = sig("g_foe", FLOOR["g"]), np.hypot(sig("bp_foe", FLOOR["bp"]), sig("rp_foe", FLOOR["rp"]))
        ra, dec, graw = raw["ra"], raw["dec"], raw["g"].astype(float)
        sep = np.degrees(np.arccos(np.clip(np.sin(np.radians(dec))*np.sin(np.radians(OC[1]))+np.cos(np.radians(dec))*np.cos(np.radians(OC[1]))
                                           *np.cos(np.radians(ra-OC[0])), -1, 1)))*60
        rnd = (sep > 60) & np.isfinite(sc); Gb = np.arange(10, 20.51, 0.1); gcen = 0.5*(Gb[1:]+Gb[:-1])
        med_sc = np.array([np.nanmedian(sc[rnd & (graw >= a) & (graw < a+0.1)]) for a in Gb[:-1]])
        med_sg = np.array([np.nanmedian(sg[rnd & (graw >= a) & (graw < a+0.1)]) for a in Gb[:-1]])
        np.savez(fe, gcen=gcen, med_sc=med_sc, med_sg=med_sg); print(f"{fe}: median sigma(BP-RP) at G 19/20 = "
                                                                     f"{np.interp(19, gcen, med_sc):.3f}/{np.interp(20, gcen, med_sc):.3f}", flush=True)
    fj = rp("results/plot_data/gaia_cmd_mask.json")
    if not fj.exists():
        shutil.copy(shared("results/plot_data/gaia_cmd_mask.json"), fj); print(f"{fj}: frozen DR3 CMD mask copied", flush=True)


def main():
    if REL == "dr4":
        prepare()                                   # DR3 run (OCEN_RELEASE=dr3): same code on the DR3 catalogue, for comparison
    from gaia_cmd_mask import cmd_pass
    from gaia_footprint_plots import gc_masked
    raw = np.load(fp_catalogue())
    M = json.loads(shared("results/plot_data/stream_masks.json").read_text()); grid = np.array(M["grid"])
    lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
    cp = cmd_pass(2.0, json_path=shared("results/plot_data/gaia_cmd_mask.json")); keep = cp & ~gc_masked(lg, raw["b"].astype(float))
    print(f"DR4 catalogue {len(cp)}, CMD pass {cp.sum()}, + GC masks {keep.sum()}", flush=True)
    D = {k: raw[k][keep].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec", "pmra_error", "pmdec_error", "g")}
    D["unrel"] = raw["unreliable_astrometry"][keep] if "unreliable_astrometry" in raw.files else np.zeros(keep.sum(), np.int8)
    u = D["phi1"]; ev = lambda q, key: np.interp(u, grid, M["tracks"][q][key])
    y = D["dphi2"]-np.interp(u, grid, M["sky_window"]["centre"]); H = np.interp(u, grid, M["sky_window"]["half_width"])
    on = np.abs(y) < H; off = (np.abs(y) > OFF[0]) & (np.abs(y) < OFF[1])
    pm = np.isfinite(D["pmra"]) & np.isfinite(D["pmdec"]) & np.isfinite(D["pmra_error"])
    for q in ("pmra", "pmdec"):
        pm &= np.abs(D[q]-ev(q, "c")) < K*np.sqrt(ev(q, "s")**2+D[q+"_error"]**2)
    variants = {"G<20": D["g"] < 20, "G<20, reliable": (D["g"] < 20) & (D["unrel"] != 1)}
    if D["g"].max() > 20:
        variants.update({"G<20.5": D["g"] < 20.5, "G<20.5, reliable": (D["g"] < 20.5) & (D["unrel"] != 1)})
    res = {}
    print("\n   phi1    |  DR3 S/N  forecast |" + "|".join(f" {v:^22s}" for v in variants))
    print("           |                    |" + "|".join(f" {'N':>5s} {'B':>6s} {'S':>5s} {'S/N':>4s}" for _ in variants))
    for a, b in BINS:
        c = (u >= a) & (u < b); row = {}
        for name, sel in variants.items():
            cc = c & sel; scale = (cc & on).sum()/max((cc & off).sum(), 1)
            N = int((cc & on & pm).sum()); B = float((cc & off & pm).sum()*scale); S = N-B
            # side-averaged background (added after the run, 2026-12-03): the pooled scaling above is dominated by the dense
            # -dphi2 side (omega Cen, lower latitude: 3x the stars), whose in-mask fraction differs from the +dphi2 side
            lo_, hi_ = cc & off & (y < 0), cc & off & (y > 0)
            fs = 0.5*((lo_ & pm).sum()/max(lo_.sum(), 1)+(hi_ & pm).sum()/max(hi_.sum(), 1)); Bs = float((cc & on).sum()*fs)
            row[name] = dict(N=N, B=B, S=S, sn=S/np.sqrt(max(B, 1.)), B_sym=Bs, S_sym=N-Bs, sn_sym=(N-Bs)/np.sqrt(max(Bs, 1.)))
        res[f"{a}..{b}"] = row
        print(f"   {a:3d}..{b:<3d} |  {SN3[(a, b)]:5.1f}   {SN4F[(a, b)]:5.1f}    |" +
              "|".join(f" {r['N']:5d} {r['B']:6.0f} {r['S']:5.0f} {r['sn']:4.1f}" for r in row.values()) +
              "  | side-avg S/N: " + " ".join(f"{r['sn_sym']:5.1f}" for r in row.values()))
    det = {k: v["G<20"]["sn"] > 5 for k, v in res.items() if SN3[tuple(int(x) for x in k.split(".."))] > 5}
    print(f"\nPASS criterion (bins with DR3 S/N > 5 detected at S/N > 5 in DR4, G < 20): {det} -> {'PASS' if all(det.values()) else 'FAIL'}")
    json.dump(dict(bins=res, sn_dr3={f"{a}..{b}": v for (a, b), v in SN3.items()}, sn_forecast={f"{a}..{b}": v for (a, b), v in SN4F.items()},
                   pass_bins=det, passed=bool(all(det.values()))), open(rp(f"results/plot_data/tier_a{'_dr3' if REL == 'dr3' else ''}.json"), "w"), indent=1, default=float)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True); xc = np.array([(a+b)/2 for a, b in BINS])
    ax.plot(xc, [SN3[k] for k in BINS], "ko-", label="DR3 (frozen masks)")
    ax.plot(xc, [SN4F[k] for k in BINS], "s--", color="0.5", mfc="none", label="DR4 forecast (Fable)")
    for i, (name, mk) in enumerate(zip(variants, ("o", "^", "D", "v"))):
        ax.plot(xc+0.25*(i-1.5), [res[f"{a}..{b}"][name]["sn"] for a, b in BINS], mk+"-", ms=5, lw=1, label=f"{REL.upper()} {name}")
    if REL == "dr4" and rp("results/plot_data/tier_a.json").parent.joinpath("..", "tier_a_dr3.json").exists():
        R3 = json.loads(rp("results/plot_data/tier_a.json").parent.joinpath("..", "tier_a_dr3.json").read_text())["bins"]
        ax.plot(xc, [R3[f"{a}..{b}"]["G<20"]["sn_sym"] for a, b in BINS], "k^:", ms=6, mfc="none", label="DR3, side-averaged background")
    ax.plot(xc, [res[f"{a}..{b}"]["G<20"]["sn_sym"] for a, b in BINS], "r^:", ms=6, mfc="none", label=f"{REL.upper()} G<20, side-averaged background")
    ax.axhline(5, color="0.7", lw=0.8, ls=":"); ax.axhline(0, color="0.7", lw=0.6)
    ax.set(xlabel=r"$\phi_1$ [deg] (4-deg bins)", ylabel=r"S/N = S/$\sqrt{B}$ in the frozen DR3 masks",
           title=f"Tier A: Gaia {REL.upper()} in the frozen DR3 sky + PM + CMD selection"); ax.legend(fontsize=7.5)
    out = rp(f"plots/tier_a_sn{'_dr3' if REL == 'dr3' else ''}.png"); fig.savefig(out, dpi=110); print(out)


if __name__ == "__main__":
    main()
