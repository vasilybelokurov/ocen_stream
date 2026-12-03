#!/usr/bin/env python3
"""Gaia DR3 stars in the omega Cen stream footprint with minimal selection, for visualisation (2026-10-23).

Footprint: chord frame (results/plot_data/stream54_gc_frame_chord.json) phi1 -8..32, |dphi2| < 15, b > 8 deg (~1060 deg2).
q3c_poly_query cannot take polygons wider than ~23 deg, so the footprint is queried in 10 tiles (phi1 strips of 8 deg x
dphi2 halves; convex hull + 0.2 deg pad), then trimmed to the exact footprint and de-duplicated by source_id.
Cuts (SQL): G < 20; parallax - 3 parallax_error < 0.5 mas (removes only stars clearly nearer than 2 kpc; the model debris in
this footprint is at d > 2.4 kpc for 99 per cent of particles). Nothing else (no PM, CMD, ruwe cut).
Output: results/streams/gaia_footprint_dr3.npz (float32 columns + int64 source_id; per-tile parts in results/streams/gaia_footprint_tiles/,
deleted once merged).
Usage: PYTHONPATH=src python bin/streams/gaia_footprint_query.py            (DR3, as before)
       OCEN_RELEASE=dr4 PYTHONPATH=src python bin/streams/gaia_footprint_query.py   (DR4, 2026-12-03)

DR4 (docs/STREAM_DR4_PLAN.md step 1): one server-side table vasily.ocen_fp_dr4 built from the same 10 tile polygons in one
UNION ALL statement, de-duplicated by source_id; G < 20.5; parallax cut on the bias-corrected parallax with
COALESCE(tentative_parallax_bias, -0.055) (the bias is NULL for SEAPipe sources). Then a per-tile check: the table's
count in each tile polygon vs a fresh-session count on gaia_dr4.gaia_source (q3c 2.0.6 on WSDB returns wrong results when
the same polygon is reused later in one session: JOURNAL 2026-12-03). Then one download and the same exact-footprint trim
as DR3. Types: int64 source_id, int8 flags (-1 = NULL), int8 origin code (ORIGINS), float32 data (NULL -> NaN; NULL counts
logged), float64 ra/dec/l/b. Outputs results/streams/dr4/gaia_footprint_dr4.npz (G < 20, primary) and
_g205.npz (G < 20.5).
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT/"bin/streams"), str(ROOT/"src")]
OUT = ROOT/"results/streams/gaia_footprint_dr3.npz"; TILES = ROOT/"results/streams/gaia_footprint_tiles"
COLS = "source_id, ra, dec, l, b, parallax, parallax_error, pmra, pmdec, pmra_error, pmdec_error, pmra_pmdec_corr, phot_g_mean_mag AS g, bp_rp, ruwe"


ORIGINS = ("all_source_astrometry", "gaia_source_environment", "crowded_field_source", "nss_two_body_orbit",
           "nss_acceleration_astro", "nss_multiple_orbits", "nss_vim_fl")
COLS4 = ("source_id, ra, dec, l, b, parallax, parallax_error, pmra, pmdec, pmra_error, pmdec_error, pmra_pmdec_corr, "
         "parallax_pmra_corr, parallax_pmdec_corr, tentative_parallax_bias, phot_g_mean_mag AS g, bp_rp, ruwe, "
         "phot_g_mean_flux_over_error AS g_foe, phot_bp_mean_flux_over_error AS bp_foe, phot_rp_mean_flux_over_error AS rp_foe, "
         "blended, unreliable_astrometry, astrometry_origin")
F64 = ("ra", "dec", "l", "b")


def tile_polygons():
    """The 10 DR3 tile polygons (phi1 strips of 8 deg x dphi2 halves, b > 8, hull + 0.2 deg pad), flat RA/Dec lists."""
    import astropy.coordinates as coord, astropy.units as u
    from ocen_stream.path import project_gc
    from branch_search_gaia import hull_polygon, GC
    L, B = np.meshgrid(np.arange(-110., 10.01, 0.2), np.arange(-20., 75.01, 0.2)); L, B = L.ravel(), B.ravel()
    uu, xx = project_gc(L, B, GC); out = {}
    for a in range(-8, 32, 8):
        for x0, x1 in ((-15, 0), (0, 15)):
            k = (uu >= a) & (uu <= a+8) & (xx >= x0) & (xx <= x1) & (B > 8)
            c = coord.SkyCoord(L[k]*u.deg, B[k]*u.deg, frame="galactic").icrs
            out[(a, x0)] = hull_polygon(c.ra.deg, c.dec.deg, pad=0.2)
    return out


def _arr(p):
    return "ARRAY[" + ",".join(f"{v:.4f}" for v in p) + "]"


WHERE4 = ("phot_g_mean_mag < 20.5 AND (parallax - COALESCE(tentative_parallax_bias, -0.055)) - 3*parallax_error < 0.5")


def main_dr4(rebuild=False):
    import subprocess
    import sqlutilpy as sq
    from ocen_stream.path import project_gc
    from branch_search_gaia import GC
    from ocen_stream.release import rp
    out = rp("results/streams/gaia_footprint_dr4.npz"); polys = tile_polygons()
    exists = sq.get("SELECT count(*) FROM pg_tables WHERE schemaname = 'vasily' AND tablename = 'ocen_fp_dr4'")[0][0] > 0
    if rebuild or not exists:
        sel = (" UNION ALL ".join(f"(SELECT {COLS4} FROM gaia_dr4.gaia_source WHERE q3c_poly_query(ra, dec, {_arr(p)}) AND {WHERE4})"
                                  for p in polys.values()))
        sql = (f"DROP TABLE IF EXISTS vasily.ocen_fp_dr4; CREATE TABLE vasily.ocen_fp_dr4 AS SELECT DISTINCT ON (source_id) * FROM "
               f"({sel}) t ORDER BY source_id;")
        r = subprocess.run(["psql", "-d", "wsdb", "-v", "ON_ERROR_STOP=1", "-c", "SET statement_timeout='1800s'", "-c", sql],
                           capture_output=True, text=True)
        print(r.stdout, r.stderr, flush=True); r.check_returncode()
    # per-tile check, each count in its own session (fresh connection per sq.get call)
    bad = []
    for key, p in polys.items():
        n_t = sq.get(f"SELECT count(*) FROM vasily.ocen_fp_dr4 WHERE q3c_in_poly(ra, dec, {_arr(p)})")[0][0]
        n_g = sq.get(f"SELECT count(*) FROM gaia_dr4.gaia_source WHERE q3c_poly_query(ra, dec, {_arr(p)}) AND {WHERE4}", preamb="SET statement_timeout='600s'")[0][0]
        print(f"tile {key}: table {n_t}, fresh {n_g}", flush=True)
        if n_t != n_g:
            bad.append(key)
    if bad:
        raise RuntimeError(f"tile counts differ: {bad}")
    # typed download: origin as a small-int code, flags as int (-1 = NULL) in SQL (sqlutilpy truncates text at strLength 20
    # and returns NULL ints as intNullVal)
    case = " ".join(f"WHEN '{o}' THEN {i}" for i, o in enumerate(ORIGINS))
    cols = [c.split(" AS ")[-1].strip() for c in COLS4.split(",")]
    sel = ", ".join(f"(CASE astrometry_origin {case} ELSE -2 END)::smallint AS origin" if c == "astrometry_origin" else
                    f"COALESCE(unreliable_astrometry::int, -1)::smallint AS unreliable_astrometry" if c == "unreliable_astrometry" else
                    f"COALESCE(blended, -1)::smallint AS blended" if c == "blended" else
                    f"round({c}::numeric, 7)::float8 AS {c}" if c in ("ra", "dec") else c if c == "source_id" else
                    f"{c}::real AS {c}" for c in cols if c not in ("l", "b"))
    # lean transfer (2026-12-03): text protocol costs ~410 B/row with full doubles; ra/dec rounded to 1e-7 deg (0.4 mas), the
    # rest cast to real, l/b recomputed locally from ra/dec
    q = sq.get(f"SELECT {sel} FROM vasily.ocen_fp_dr4", asDict=True, intNullVal=-1)
    D, nnull = {}, {}
    for k, v in q.items():
        if k == "source_id":
            D[k] = np.asarray(v, np.int64)
        elif k in ("origin", "unreliable_astrometry", "blended"):
            D[k] = np.asarray(v, np.int8); nnull[k] = int((D[k] == -1).sum())
            if k == "origin" and (D[k] == -2).any():
                raise ValueError(f"{(D[k] == -2).sum()} sources with an astrometry_origin outside ORIGINS")
        else:
            a = np.asarray(v, float); nnull[k] = int((~np.isfinite(a)).sum()); D[k] = a if k in F64 else a.astype(np.float32)
    print("NULL / non-finite counts:", nnull, flush=True)
    if "l" not in D:
        import astropy.coordinates as coord, astropy.units as u
        g = coord.SkyCoord(D["ra"]*u.deg, D["dec"]*u.deg).galactic; D["l"], D["b"] = g.l.deg, g.b.deg
    l = np.where(D["l"] > 180, D["l"]-360, D["l"])
    phi1, dphi2 = project_gc(l, D["b"], GC)
    keep = (phi1 >= -8) & (phi1 <= 32) & (np.abs(dphi2) <= 15) & (D["b"] > 8)
    D = {k: v[keep] for k, v in D.items()}; D["phi1"] = phi1[keep].astype(np.float32); D["dphi2"] = dphi2[keep].astype(np.float32)
    # origin codes index ORIGINS (kept in code: an extra short array in the npz breaks per-star loaders)
    # full G < 20.5 sample kept as *_g205.npz; the primary DR4 catalogue is G < 20 (same limit as DR3; plan step 1)
    np.savez(rp("results/streams/gaia_footprint_dr4_g205.npz"), **D); write_photerr_dr4()
    m = D["g"] < 20; np.savez(out, **{k: v[m] for k, v in D.items()})
    print(f"{out}: {m.sum()} stars at G < 20 ({keep.sum()} at G < 20.5; table {len(keep)})")


def write_photerr_dr4():
    """Photometric flux-over-error file in the format of the DR3 subset (gaia_cmd_mask.py reads sid, g_foe, bp_foe, rp_foe);
    in DR4 every footprint star has them, so the 'subset' is the whole footprint."""
    from ocen_stream.release import rp
    D = np.load(rp("results/streams/gaia_footprint_dr4_g205.npz"))
    np.savez(rp("results/streams/gaia_footprint_photerr_subset.npz"), sid=D["source_id"], g_foe=D["g_foe"], bp_foe=D["bp_foe"],
             rp_foe=D["rp_foe"])


def main():
    import astropy.coordinates as coord, astropy.units as u
    import sqlutilpy as sq
    from ocen_stream.path import project_gc
    from branch_search_gaia import hull_polygon, GC
    TILES.mkdir(parents=True, exist_ok=True)
    L, B = np.meshgrid(np.arange(-110., 10.01, 0.2), np.arange(-20., 75.01, 0.2)); L, B = L.ravel(), B.ravel()
    uu, xx = project_gc(L, B, GC)
    for a in range(-8, 32, 8):
        for x0, x1 in ((-15, 0), (0, 15)):
            f = TILES/f"tile_{a}_{x0}.npz"
            if f.exists():
                continue
            k = (uu >= a) & (uu <= a+8) & (xx >= x0) & (xx <= x1) & (B > 8)
            c = coord.SkyCoord(L[k]*u.deg, B[k]*u.deg, frame="galactic").icrs; poly = hull_polygon(c.ra.deg, c.dec.deg, pad=0.2)
            q = sq.get(f"""SELECT {COLS} FROM gaia_dr3.gaia_source WHERE q3c_poly_query(ra, dec, ARRAY[{','.join(f'{v:.4f}' for v in poly)}])
                          AND phot_g_mean_mag < 20 AND parallax - 3*parallax_error < 0.5""", asDict=True)
            q = {k_: (np.asarray(v, np.int64) if k_ == "source_id" else np.asarray(v, np.float32)) for k_, v in q.items()}
            np.savez(f, **q); print(f"tile {a} {x0}: {len(q['source_id'])} rows", flush=True)
    parts = [dict(np.load(f)) for f in sorted(TILES.glob("tile_*.npz"))]
    D = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, i = np.unique(D["source_id"], return_index=True); D = {k: v[i] for k, v in D.items()}
    l = np.where(D["l"] > 180, D["l"]-360, D["l"]).astype(np.float64)
    phi1, dphi2 = project_gc(l, D["b"].astype(np.float64), GC)
    keep = (phi1 >= -8) & (phi1 <= 32) & (np.abs(dphi2) <= 15) & (D["b"] > 8)
    D = {k: v[keep] for k, v in D.items()}; D["phi1"] = phi1[keep].astype(np.float32); D["dphi2"] = dphi2[keep].astype(np.float32)
    np.savez(OUT, **D); print(f"{OUT}: {keep.sum()} stars")
    for f in TILES.glob("tile_*.npz"):
        f.unlink()
    TILES.rmdir()


if __name__ == "__main__":
    from ocen_stream.release import REL
    main_dr4("--rebuild" in sys.argv) if REL == "dr4" else main()
