# Omega Cen stream in Gaia DR4: pragmatic plan (v2, 2026-12-03)

Status: PROPOSAL, not approved. Nothing queried yet. v1 and its review: docs/reviews/dr4_plan_fable_codex_20261203.md.

## What DR4 can and cannot do here (from the review)

- Detection: in the current masks S/N rises only ~1.1x (Fable's forecast; masks set by intrinsic widths, not errors).
- Gains: tighter track/width knots, a stream parallax (stream vs cluster ~4 sigma; gradient 1.5-2 sigma), and room for
  physically narrower masks later.
- Not decidable: 5.43 vs 5.76 kpc (10 uas against a 7-8 uas systematic floor).
- Therefore: confirm the stream with frozen DR3 choices, re-derive the data vector from DR4, and make claims only from
  fixed, pre-registered windows calibrated on many nulls. No adaptive-search significance, no member-free detection.

## Principles (cheap versions of Codex's blocking items)

1. Every product carries the release in its path (`results/streams/dr4/...`); caches are keyed on a catalogue hash. One
   module (`src/ocen_stream/release.py`) gives paths from `OCEN_RELEASE=dr3|dr4`. DR3 rerun through it must reproduce the
   current DR3 products exactly (regression test) before any DR4 run.
2. Typed ingestion: int64 ids, bool flags, text origin kept as a small int code, float32 data, NULL -> NaN with a count
   per column logged.
3. Claims (gap, upper branch, far end) come only from windows frozen before DR4 maps are looked at, with thresholds from
   >= 50 null placements of the same windows.

## Steps

### 0. Checks (about 1 h, no bulk transfer)
- `pg_stat_activity`: no other own job running (one was running on 2026-12-03).
- EXPLAIN the exact tile query (Bitmap Index Scan on q3c only).
- One tile in DR3 and DR4: row counts; NULL counts of `tentative_parallax_bias` by `astrometry_origin`.
- omega Cen 20-40' annulus: counts by `astrometry_origin` and G (it lies inside the SIF-CF region, 1.83 deg2).
  Nominal-only cluster PM vs VB21 (-3.25, -6.75). If the annulus is depleted, use 40-60' for the CMD template.
- Link speed (one small `\copy`).

### 1. Footprint table (server-side, one pull)
- `vasily.ocen_fp_dr4`: same footprint as DR3, G < 20.5,
  `(parallax - COALESCE(tentative_parallax_bias, -0.055)) - 3 parallax_error < 0.5`. Literal-polygon tiles with `UNION ALL`,
  deduplicated by source_id and trimmed to the exact footprint on the server (phi1/dphi2 in SQL, checked against Python on
  1e4 stars to < 1e-6 deg).
- Columns: DR3 set + parallax_pmra_corr, parallax_pmdec_corr, tentative_parallax_bias, unreliable_astrometry,
  astrometry_origin, blended, phot fluxes over error.
- Download once to `results/streams/dr4/gaia_footprint.npz` (cached; rerun-safe). G < 20 vs 20.5 is a local cut.
- Also: DR3 member matches via `dr3_neighbourhood` (probable match; multiplicity checked).

### 2. Pre-registration (commit before any DR4 map)
- `docs/STREAM_DR4_PREREG.md` + `configs/dr4_prereg.json`:
  - Tier A forecast per bin (Fable): S/N 7.8 (14-18), 19.3 (18-22), 17.3 (22-26), 4.5 (26-30), 0.4-1.4 (6-14).
  - Fixed windows: gap 6-14; upper branch dphi2 +2.5..+4.5 at phi1 14-23.5 (DR3 +105); far end 26-30 with dm both clipped
    quadratic and the -1.0 extrapolation.
  - Null set: >= 50 placements (PM shifts >= 6 mas/yr in pmra and/or pmdec, sky offsets avoiding the stream and b < 10).
    Threshold = null 99.9th percentile of the same statistic (or 3 sigma if the nulls are Gaussian).
  - Parallax: estimator (mixture likelihood), bins, control bands, expected values (0.184 cluster; 0.213/0.235/0.260).
  - Track comparison statistic and its expectation (below).

### 3. Tier A: DR4 in the frozen DR3 selection (about 1 day)
- Frozen: frame, bins, tracks, k=2 masks, CMD mask, dm relation. DR4 photometry dereddened as DR3.
- Counts, B and S/N per bin, with and without `NOT unreliable_astrometry`.
- Pass: every bin with DR3 S/N > 5 detected; S/N consistent with the forecast (within the S/N's own Poisson scatter).
  This is the redetection result.

### 4. Tier B: DR4 measurements (2-3 days)
- Order (Codex's dependency graph): dereddening -> photometric-error cache -> CMD template from nominal DR4 stars
  (MIST colour shift and extinction coefficients re-derived) -> masks from the ORBIT start (not hand marks), width floors
  lowered to 0.05 mas/yr -> dm fit and iteration (stop on non-convergence) -> spline knots.
- Compare absolute tracks (pmra, pmdec, sky, widths) on a common phi1 grid. Because DR3 and DR4 share stars and data,
  expect var(diff) ~ s3^2 - s4^2. Pass: chi2 of the differences with that variance consistent with n; tracks shifting by
  more than 3 sigma of that are flagged and looked at, not fixed.
- Plots: DR3 vs DR4 tracks over the DR4 cross-selection maps (data, model, residual).

### 5. Fixed-window tests and parallax (1 day)
- Gap, upper branch, far end: statistic in the frozen windows vs the null distribution (step 2 threshold).
- Parallax: mixture likelihood (stream + background from control bands), MS + RGB stars, raw and bias-corrected parallax,
  per bin. Report: stream minus cluster, gradient, and per-bin values vs the CMD distances. Error scale eta measured from
  QSOs in the footprint (`qso_candidates`), reported; applied only if you approve.
- The DR3 stack is run first as a baseline (Fable's numbers above).

### 6. Output and decisions
- DR4 data vector (knots + covariance, DR3 format) in `results/streams/dr4/`; journal entry; review by Fable + Codex of the
  tier B and step 5 results before any use.
- Your decisions after that: adopt DR4 knots for a refit on CSD3 (~40-60 GPU-h); narrower physical masks (PM along/across
  the track) as the next detection gain.

## Deferred (and why)

- Member-free detection: DR3 failure was background-systematic; DR4 does not change it (Fable). Revisit only with
  area-corrected backgrounds.
- Full injection-before-selection programme and global calibration of the adaptive search (Codex): needed only if claims
  come from the adaptive search. Here claims come from fixed windows. Before DR4 knots enter a refit: one injection test of
  tier B (a model stream injected into the catalogue, full tier B rerun, recovery of the knots).
- Separate G < 20.5 analysis: one pull, local cut; S/N gain beyond G 19.5 is nil in the current masks.

## Decision needed now

Error scale (x1.3, or eta from QSOs): it affects only parallax and width errors. Proposed: measure and report, do not apply
without your OK.

## Amendment (2026-12-03): tier-B iteration protocol (user-approved, Fable's fix)
The approved iteration did not converge (period-2 flip of bins phi1 0 and 20 at the null gate; docs/reviews/dr4_step5_*).
Changes, DR4 only (OCEN_RELEASE=dr4; DR3 protocol untouched):
1. Relation fed back: anchored quadratic dm = a phi1 + b phi1^2 through the accepted bins, phi1 clipped to [0, 30]
   (dm(0) = 0 at the cluster; still curved, so it goes through the points, as required on 2026-10-23).
2. Bin set fixed once, by the signal criterion alone (significance >= 3, not at the grid edge) in round 0 of the earlier run:
   phi1 0, 4, 8, 16, 20, 24. The null significance is reported per bin, not used as a gate.
3. Convergence on what enters the data vector: per-bin dm change < 0.5 sigma, relation change at the fixed bins < 0.5 x the
   bin's dm error, and PM/sky track change at every bin accepted in both rounds < 1 x that bin's track error (mu_err).
   The absolute track tolerances (0.05 mas/yr, 0.1 deg) and the CMD-pass 2% criterion are dropped (tighter than the
   reproducibility of the track estimate). At most 6 rounds; non-convergence still stops tier B.
