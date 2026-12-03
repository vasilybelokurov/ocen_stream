# Gaia DR4 redetection plan (docs/STREAM_DR4_PLAN.md): Fable and Codex (2026-12-03)

Plan as reviewed: docs/STREAM_DR4_PLAN.md (draft of 2026-12-03). Neither reviewer queried WSDB.

## Fable (computed on the DR3 catalogue; reproduced: bin/streams/reviews/dr4_plan_check_20261203.py, 12 s)
DR4 emulated by shrinking per-star errors (PM x0.38, parallax x0.72) in the current k=2 masks; background from DR3 off-sky stars in
the narrower masks. Assumes the fitted s_int is the true intrinsic width and the capture fraction is unchanged.
1. (blocking) Expected S/N gain is ~1.1x, not 1.5-2x: B4/B3 = 0.75-0.81 at phi1 2-30 (0.69 at G > 19); S/N 6.9 -> 7.8 (14-18),
   17.4 -> 19.3 (18-22), 15.4 -> 17.3 (22-26). The masks are set by the intrinsic width (s_int pmra 0.9-1.2, pmdec 0.33-0.46 mas/yr;
   the plan's 0.2-0.3 for pmdec was wrong), not by the errors (DR3 median 0.33/0.26 at G 19-19.5, 0.48/0.37 at 19.5-20).
   A real gain needs physically narrower masks (PM along/across the track, finer gradient removal: pmra moves ~0.7 mas/yr per deg).
2. (blocking) Acceptance criteria miscalibrated: DR3 and DR4 share stars and half the observations, so var(diff) ~ s3^2 - s4^2 and the
   knot chi2 should be well below n; "S/N >= DR3" tests a 10% effect; two or three nulls cannot calibrate 5 sigma (JOURNAL 2026-10-24:
   1 of 8 null windows > 5 sigma; +3 mas/yr pmra null is stream-contaminated). Use >= 50 null placements, empirical threshold.
3. (important) Member-free start will likely fail again: the DR3 failure was background-systematic (Z 6-13 residuals, Z 90 b = 8 edge
   artefact), which a 0.8x background does not change. State it up front or change the method.
4. (important) Rerun in tiers: (a) DR4 in frozen DR3 masks/tracks/dm, counts only, with and without NOT unreliable_astrometry;
   (b) widths and tracks refitted from the orbit start; (c) CMD template rebuilt.
5. (important) The template annulus (20-40') lies inside the omega Cen SIF-CF region (1.83 deg2, ~0.76 deg radius; DPACP-204 Table 1,
   checked). Count astrometry_origin by G there first; fall back to DR3 PMs via dr3_neighbourhood or a 40-60' annulus.
6. (important) tentative_parallax_bias may be NULL for SEAPipe sources (DPACP-215 Table 3: compute it yourself); a NULL silently drops
   them from the parallax cut. COALESCE and count NULLs in one tile. The cut is also tighter in DR4 (sigma x0.72).
7. (important) Stacked parallax, DR3 already (mixture-corrected on - off, no ZP): 0.206 +- 0.042, 0.266 +- 0.025, 0.277 +- 0.025 mas at
   14-18/18-22/22-26 vs 0.213/0.235/0.260 expected from the CMD. DR4 forecast +-0.028/0.016/0.016. Stream vs cluster (~60 uas) ~4 sigma;
   in-stream gradient (47 uas) 1.5-2 sigma; 5.43 vs 5.76 kpc (10 uas) not decidable. Add RGB stars (excluded by cmd_pass).
8. (minor) G limit: DR4 cumulative S/N flat from 19.5 to 20 (22.1, 22.1); pull one G < 20.5 table and cut locally.
9. (minor) x1.3 inflation changes mask backgrounds by 3%; matters only for parallax and widths; measure eta from QSO PMs in the footprint.
10. (minor) MIST +0.085 colour shift and SFD x 0.86 coefficient to be re-derived; b > 8 artefact persists.

## Codex (code reading, high effort; one mocked regression test of the CMD cache)
1. (blocking) Separate comparison from redetection: a DR3-frozen DR4 run (frame, footprint, G < 20, bins, tracks, masks, template, dm)
   and, separately, a DR4 detection re-derived under a pre-registered procedure. Matched-source and full samples.
2. (important) "Member-free" is only partly independent: load_data applies cmd_pass and builds the sky track from the marked points;
   the free path seeds the PM search at the cluster PM (stream_masks.py:96-99, 335; checked). Call it "PM initialisation robustness".
3. (blocking) Release switch can reuse stale products: cmd_pass cache is keyed on the CMD json only and loads gaia_footprint_dr3.npz by
   name (gaia_cmd_mask.py:296-301; checked); iteration and spline fits write shared files. Namespace everything by release + run id.
4. (blocking) Step order in the plan omits prerequisites: masks need cmd_pass, which needs dereddening (gaia_cmd_excess.py), the
   photometric-error cache and the CMD shift. Write the dependency graph; require a clean run with no DR3 intermediates.
5. (blocking) Ingestion: query hard-codes DR3, casts all non-id columns to float32 (astrometry_origin is text). Typed schema, NULL policy.
6. (important) Deduplicate and trim the footprint on the server; download only what the unbinned fits need; check SQL vs Python frame.
7. (blocking for significance) Nulls do not calibrate an adaptive search (pooled refits of failed bins); the spline "gain vs no stream"
   subtracts the initial fitted stream model, not a background-only model. Calibrate the maximum statistic over the whole search.
8. (important) Compare absolute tracks on a common grid with the difference covariance (incl. DR3-DR4 cross-covariance); AIC-selected
   knots make knot-by-knot comparison ill-posed.
9. (important) Injection before selection with the full pipeline rerun (displaced tracks, narrow widths, two branches, gaps, far-end,
   population/reddening mismatch, edge backgrounds); existing tests hold masks fixed.
10. (blocking for distance) on - off mean parallax is contamination-dependent: joint signal/background parallax model; the query lacks
   parallax-PM correlations. 10.6 uas (5.43 vs 5.76) is ~1.3x the 8 uas floor: the cluster parallax is a consistency check only.
11. (important) x1.3 must enter upstream (masks, widths), not on final knots; DR3 width floors may reject narrow DR4 components; the dm
   relation is a quadratic clipped at [-2, 30], not flat beyond 24 (checked: the plan was wrong); non-convergence does not stop use.
12. (important) Pre-register everything, including the primary detection; commit a dated protocol + machine-readable config.
Against itself: the frozen rerun understates DR4 and the independent detector is much more work; if the goal is only to confirm the
known stream, an isolated conditional rerun suffices.

## Agreed
- The plan's acceptance criteria do not work (correlated DR3/DR4 errors; too few nulls for 5 sigma).
- "Rerun unchanged" must be split: a frozen-DR3 comparison vs re-derived DR4 measurements.
- The member-free test, as coded, is not member-free and (Fable) will likely fail on the same background systematics.
- Parallax: 5.43 vs 5.76 kpc not decidable; on - off means must become a mixture model; stream vs cluster offset is measurable.
- Pre-register before looking at DR4 maps; x1.3 only matters for parallax and widths.

## Different (user to decide)
- Scope. Codex: full program (two analyses, release-namespaced pipeline, injection before selection, global null calibration).
  Fable: three tiers on the existing pipeline, >= 50 null placements; lighter.
- What DR4 is for. Fable's numbers: ~1.1x S/N in the current masks; the value of DR4 is in narrower physical masks, parallax, and
  tighter knots, not in detection. Codex did not quantify the gain.
- G limit. Codex: G < 20 primary, 20.5 a separate experiment. Fable: one G < 20.5 table, cut locally (compatible: one pull, two cuts).
