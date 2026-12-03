# Redetecting the omega Cen stream in Gaia DR4: plan (draft, 2026-12-03)

Status: PROPOSAL, not approved. Nothing has been queried yet.

## Goal

Redo the DR3 detection (JOURNAL 2026-10-23/24: footprint query, cross-selection, data-driven masks, CMD mask, spline
knots) on Gaia DR4, then use DR4 to test what DR3 could not settle.

## What DR4 changes for this stream

Sources: papers/DR4_release (DPACP-297 content, DPACP-215 validation, DPACP-204 crowded fields) in the Gaia_DR4 reference
pack; WSDB skill notes (`references/surveys/gaia_dr4.md`).

| Item | DR3 | DR4 | Consequence |
|---|---|---|---|
| Baseline | 34 months | 66 months, ref_epoch 2017.5 | PM errors x0.38 (DPACP-297). At G 19-20 the PM error falls from ~0.4-0.6 to ~0.15-0.25 mas/yr, below the stream's pmra width (0.8-1.1) and close to the pmdec width (0.2-0.3) |
| PM systematics | ~10-20 uas/yr | 3-4 uas/yr RMS on > 1 deg | negligible |
| Parallax | ZP recipe (L21) | `parallax - tentative_parallax_bias` (mean bias -55 uas); systematics 7-8 uas on > 1 deg | stacked stream parallax per bin becomes useful, but the floor is ~8 uas = 4% at 0.2 mas |
| Errors | as published | astrometric errors underestimated x1.3 (up to x4 at high RUWE) | inflating errors is a model choice: user decision (no ad hoc error inflation) |
| Quality flag | ruwe | `unreliable_astrometry` (recommended), `astrometry_origin`, `blended` | use instead of / with ruwe |
| Completeness | ~G 20.7 | G ~20.6 except extreme crowding | gain is in precision, not depth |
| omega Cen core | missing | SIF crowded-field source table (857,693 sources; G only; astrometry >= 6x worse, 1-2 mas biases) | do not use SIF-CF stars (`astrometry_origin = 'crowded_field_source'`); the cluster mask stays |
| Missing values | NaN | NULL | |
| source_id | | may differ from DR3 | DR3 members via `gaia_dr4.dr3_neighbourhood` (probable match) |

Expected gain: background in a PM window scales roughly with the window area. With per-star PM errors down by ~2.6x
the stream's PM-space footprint at G > 19 shrinks by up to ~2x per axis, so S/N per bin should rise ~1.5-2x at the
faint end (to be measured, not assumed).

## WSDB constraints (from the skill; must hold for every query)

- `gaia_dr4.gaia_source`: 2.0e9 rows, 1.36 TB; indexed only on source_id, random_index, (ra, dec), q3c. Every other
  cut is applied to rows already selected by q3c.
- Footprint ~1060 deg2 at b > 8; DR3 gave 12.1M rows at G < 20. Expect ~12-18M rows in DR4 (rough estimate, to measure).
- Do the work on the server: `CREATE TABLE vasily.ocen_stream_fp_dr4 AS ...` with one `UNION ALL` branch per tile and
  literal polygons (no LATERAL/VALUES), `statement_timeout` set, plan EXPLAINed first, foreground, no chunking or
  parallel streams.
- Download only what is needed. ~15 float32 columns x 15M rows ~ 1 GB: about 2 h at the measured off-site 0.15 MB/s.
  Measure the link first; if slow, compute phi1/dphi2 and pre-cut on the server (see step 1).
- Another of your sessions is currently running a `COPY vasily.s1_counts_dr4 TO STDOUT` on WSDB. Wait for it to finish
  before the footprint pull.

## Steps

### 0. Checks before any pull (minutes)
- EXPLAIN the exact tile query (want Bitmap Index Scan on `gaia_dr4_gaia_source_q3c_ang2ipix_idx` for each branch).
- Count one tile in DR3 and DR4 with the same cuts (G < 20, parallax cut) to measure the row ratio.
- Measure the link (`pg_stat_activity` wait_event during a small `\copy`).
- Check the omega Cen PM in DR4 against VB21 (-3.25, -6.75) from nominal (non-SIF) stars 20-40' from the centre.
  The DPACP-204 Fig. 7 caption gives (-2.89, -5.76) for the crowded-field data. That is ~0.4 and ~1.0 mas/yr off VB21,
  consistent with the stated 1-2 mas SIF-CF biases. It is one more reason to exclude SIF-CF stars, and nominal DR4
  stars must reproduce VB21.

### 1. Server-side footprint table
- Same footprint and cuts as DR3 (`gaia_footprint_query.py`): chord frame phi1 -8..32, |dphi2| < 15, b > 8, G < 20,
  `(parallax - tentative_parallax_bias) - 3 parallax_error < 0.5`.
- Extra columns: unreliable_astrometry, astrometry_origin, blended, ruwe, phot_bp/rp_mean_flux_over_error,
  tentative_parallax_bias, phot_g_mean_flux_over_error.
- A second version with G < 20.5 for a depth test (step 4).
- Output `results/streams/gaia_footprint_dr4.npz`. Code: `gaia_footprint_query.py --release dr4` (one script, both
  releases).
- Optional, if the link is slow: rotate to (phi1, phi2) in SQL and download only stars within 5 mas/yr of the PM
  track. Not the default, because the PM backgrounds use the full PM maps.

### 2. Rerun the DR3 pipeline unchanged on DR4
- In order: `gaia_footprint_plots`, `gaia_cross_selection`, `stream_masks` (marked + orbit start), `gaia_cmd_mask` (template
  rebuilt from the DR4 omega Cen annulus, non-SIF stars), `stream_dm_fit`, `stream_iterate`, `stream_spline_fit`. Each
  needs a `--release` switch and DR4 cuts (`NOT unreliable_astrometry`, `astrometry_origin <> 'crowded_field_source'`).
- Errors as published (x1.3 inflation only if you decide so).
- Compare DR3 and DR4 per spline knot (sky track, width, pmra, pmdec), plot both over the data maps.

### 3. Member-free detection (the DR3 failure, JOURNAL 2026-10-23 "--free: FAILS")
- Rerun the free start (2-D PM excess peaks, continuity tracking, no anchor) and the orbit start on DR4.
- Null tests: PM-shifted tracks (+3 and +6 mas/yr in pmra), mirrored dphi2.

### 4. Questions DR3 left open, each with a stated test
- **Gap at phi1 6-14**: S/N in the k=2 masks per 4-deg bin (DR3: 1.5 at 6-10, 5.9 at 10-14).
- **Upper branch (phi1 14-23, dphi2 +2..+4)**: excess with both PM masks (DR3: +105, 4.8 sigma formal). Also test
  whether its PM differs from the lower branch, which DR3 could not resolve.
- **Far end phi1 > 27**: DR3 had the 26-30 bin rejected (S/N 1.7) and the dm relation held flat beyond 24.
- **Distance gradient from stacked parallaxes**: weighted mean of `parallax - tentative_parallax_bias` per bin, stream
  minus off-stream control, compared with the CMD dm relation. Reported against the 7-8 uas floor. The cluster's own DR4
  parallax bears on the 5.43 vs 5.76 kpc tension (0.184 vs 0.174 mas: a 10 uas difference, at the systematic floor).
- **Depth**: G < 20 vs G < 20.5 S/N per bin.

### 5. Deliverables and next decisions
- DR4 spline knots + covariance in the same format as the DR3 data vector.
- Plots: DR3 vs DR4 cross-selection maps, knot comparison, parallax gradient.
- Journal entry. Commit scripts (no local paths: `$OCEN_CATALOGUES` / env vars).
- Decisions for you: (a) adopt DR4 knots as the fit data vector; (b) error inflation x1.3 or not; (c) a refit on CSD3
  with the DR4 data vector (~40-60 GPU-h, as the main run).

## Acceptance criteria

| Test | Pass |
|---|---|
| Pipeline rerun on DR4 | knots agree with DR3 within combined errors (chi2 per observable ~ n_knots) and DR4 errors smaller |
| S/N gain | per-bin S/N in masks >= DR3 in every accepted bin at phi1 14-26 |
| Member-free start | marked and free/orbit starts agree within 0.3 mas/yr and 0.3 deg in every >= 4 sigma bin |
| Nulls | no bin accepted for shifted tracks |
| Branch / gap / far end | reported as S/N with null-calibrated significance; no claim below 5 sigma |

## Open questions for you

1. G limit: keep G < 20 (direct DR3 comparison), or go to 20.5 from the start?
2. Should step 4 (gap, branch, far end, parallax) be pre-registered in the journal before any DR4 maps are looked at,
   as was done for the DR3 second-branch search?
3. The x1.3 error inflation recommended by DPACP-215: use it in the knot errors or not?
