"""Far-end check (2026-12-04): background-subtracted PM centroids in 1-deg phi1 bins (CMD + sky window, box +-2.5/+-1.5 mas/yr around the DR3 track, same box for both releases), bootstrap errors. Usage: OCEN_RELEASE=dr3|dr4 PYTHONPATH=src python bin/streams/pm_centroid_far_end.py"""
import sys, json, numpy as np
sys.path[:0] = ["bin/streams", "src"]
from ocen_stream.release import REL, rp, catalogue
from gaia_cmd_mask import cmd_pass
from gaia_footprint_plots import gc_masked
from raw_data_tracks_plot import tracks
raw = np.load(catalogue()); lg = np.where(raw["l"] > 180, raw["l"]-360, raw["l"]).astype(float)
keep = cmd_pass(2.0) & ~gc_masked(lg, raw["b"].astype(float)); S = {k: raw[k][keep].astype(float) for k in ("phi1", "dphi2", "pmra", "pmdec")}
R = json.loads(rp("results/plot_data/stream_masks.json").read_text()); G = np.array(R["grid"]); u = S["phi1"]; T3 = tracks("dr3")
y = S["dphi2"]-np.interp(u, G, R["sky_window"]["centre"]); on = np.abs(y) < np.interp(u, G, R["sky_window"]["half_width"])
off = (np.abs(y) > 4) & (np.abs(y) < 12)
ta = np.interp(u, T3["pmra"]["g"], T3["pmra"]["m"]); td = np.interp(u, T3["pmdec"]["g"], T3["pmdec"]["m"])   # SAME box for both releases: DR3 track
box = (np.abs(S["pmra"]-ta) < 2.5) & (np.abs(S["pmdec"]-td) < 1.5)
rng = np.random.default_rng(1)
for a in (22, 23, 24, 25):
    c = (u >= a) & (u < a+1); r = (c & on).sum()/(c & off).sum()
    xo, xf = S["pmdec"][c & on & box], S["pmdec"][c & off & box]; ao, af = S["pmra"][c & on & box], S["pmra"][c & off & box]
    def cen(xo, xf): return (xo.sum()-r*xf.sum())/(len(xo)-r*len(xf))
    bs = [cen(rng.choice(xo, len(xo)), rng.choice(xf, len(xf))) for _ in range(500)]
    bsa = [cen(rng.choice(ao, len(ao)), rng.choice(af, len(af))) for _ in range(500)]
    print(f"{REL} phi1 {a}-{a+1}: excess {len(xo)-r*len(xf):5.1f} of {len(xo)}; pmdec centroid {cen(xo, xf):+6.2f} +- {np.std(bs):.2f}; "
          f"pmra {cen(ao, af):+6.2f} +- {np.std(bsa):.2f} | DR3 track pmdec {np.interp(a+0.5, T3['pmdec']['g'], T3['pmdec']['m']):+.2f}, "
          f"DR4 track {np.interp(a+0.5, tracks('dr4')['pmdec']['g'], tracks('dr4')['pmdec']['m']):+.2f}")
