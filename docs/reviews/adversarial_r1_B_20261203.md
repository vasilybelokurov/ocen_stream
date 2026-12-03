# Adversarial audit, round 1, adversary B (statistics, methodology, inference), 2026-12-03

Scope: the stream detection and selection, the fitted data vector, the DR4 redetection and its claims (tier A, prereg windows,
Amendment 1, parallax, amended iteration). Read-only on the repository; checks are numpy runs on local products (scratch
scripts, not in the repository: `dump_windows.py` re-implements the real placements of `bin/streams/dr4_fixed_windows.py`
and reproduces N = 529 / 169 / 36 exactly; `match.py`, `decomp.py`, `lee.py`, `endknot.py`). No WSDB query. Findings of
docs/reviews/dr4_step5_*_20261203.md are not repeated unless they are worse than stated there.

## Summary

- **DR4 is not an independent redetection.** 89% of the DR4 in-window, in-mask stars are DR3 in-mask stars, and their DR4 PMs
  correlate with DR3 at r = 0.96-0.98. Stars new to the DR4 masks carry no excess. The upper window has Z_side = 6.71 in DR3
  and 6.67 in DR4. The tier A "PASS" and the Amendment-1 upper-window "pass" repeat the DR3 measurement on DR3-chosen windows.
- **The background model has systematics of the size of the signal near the cluster and in the gap.** Between DR3 and DR4 the
  excess S grows 2.0x / 1.3x / 3.6x / 1.4x at phi1 -2..14 without new signal stars. DR4 drops DR3 in-mask stars from the
  window at about half the rate the bands predict (106 against 221 expected at -2..2). The quoted DR3 -> DR4 S/N gains in
  these bins come from changes in the background estimate. They are not detection gains.
- **The Amendment-1 verdicts depend on a detail of the s estimator.** Estimate s from nulls whose B is within a factor 3 of
  the window's B, and the far end changes from fail to pass with both estimators, while the gap's B_side pass is lost. No
  empirical p is below 1/91 (2.3 sigma), so "passes" carries at most that weight.
- **The upper-window excess is better described as a broad envelope of the main stream than as a separate branch.** The fit
  prefers it by Delta lnL = 7.6 with the same number of parameters.
- **The PM knots in weak bins carry a procedure scatter that their Hessian errors do not include.** The knots that misfit in
  DR3 are at the locations where the DR4 iteration moves the knots by up to 5.5 x mu_err (inferred for DR3).

## Findings, ranked

### C1 (critical). The DR4 "redetection" and the upper-window "pass" re-measure DR3 (VERIFIED)

Mechanism. The analysis keeps every DR3 choice fixed (frame, sky windows, PM tracks anchored to the hand marks, the CMD mask,
and the upper window placed where DR3 showed +105 stars). It then counts DR4 stars in those windows. DR4 has the same
stars at the same sky positions with nearly the same photometry. Its astrometry includes the DR3 epochs, and the mask widths
are set by the intrinsic widths s_int, not by the errors. The DR4 count therefore carries almost every DR3 fluctuation and
every selection effect of the DR3 window placement.

Evidence: DR4 stars matched to DR3 by position within 0.5 arcsec; the same frozen DR3 masks with each release's per-star errors.

| window | DR4 N | in DR3 N too | corr(pmra DR3, DR4) | DR4-only stars: N, B_side, excess | Z_side DR3 / DR4 |
|---|---|---|---|---|---|
| gap 6-14 | 529 | 471 (89%) | 0.976 | 58, 72.2, -14 | 1.94 / 5.79 |
| upper | 169 | 150 (89%) | 0.961 | 19, 20.3, -1.3 | 6.71 / 6.67 |
| far end | 36 | 28 (78%) | 0.961 | 8, 2.8, +5 | 3.93 / 4.80 |
| whole stream -2..30 | 1988 | 1771 (89%) | 0.964 | 217, 205, +12 +- 14 | - |

Columns: "in DR3 N too" = DR4 window stars in both PM masks that were also in the window and both masks in DR3. The DR4-only
stars are those in the DR4 masks but not in the DR3 masks, with B from the same stars in the bands. Median pmra mask half-width:
2.41 (DR3) and 2.33 (DR4) mas/yr in the upper window.

- Over the whole stream, the stars new to the DR4 masks hold 12 +- 14 excess stars out of 884. DR4 adds no member set that
  was not already selected in DR3.
- The upper window's significance does not change from DR3 to DR4 (6.71 vs 6.67). Its DR4 "pass" (Amendment 1) is the DR3
  excess in the window that was placed on that excess. DR4 cannot remove the look-elsewhere effect of placing it there.
- The tier A pass rule ("bins with DR3 S/N > 5 have DR4 S/N > 5") cannot fail when 89% of the stars are shared and their PMs
  correlate at 0.96. It has no power against a DR3 artefact.

Affected claims: JOURNAL 2026-12-03 ("PASS", "the DR4 gain is real in every bin"); "upper branch passes" (Amendment 1);
plots/dr4/summary_0_dr3_vs_dr4.png and summary_1 (redetection).
Test that settles it: an independent test needs either (a) windows and tracks fixed blind to DR3, from the orbit or the models,
applied to DR4; or (b) the DR4-minus-DR3 epoch information (a late-epoch PM is not published, so (b) is not available). Until
then, state that DR4 reproduces the DR3 measurement on largely the same stars, not that it confirms it.

### C2 (critical for the S/N-gain claims; major for the near-cluster data). The background estimate has errors as large as the signal at phi1 -2..14 (VERIFIED)

Mechanism. B is a two-point estimate from the bands 5-14 deg on either side of the window: pooled, side-averaged, or (in the
summary plots) from PM-shifted masks. The field in-mask fraction is strongly non-uniform across these bands. Changes in the
catalogue between releases (DR4 cleaning, the parallax cut with the tentative bias, crowding near omega Cen) change the
window and the bands by different fractions. If the estimator were unbiased, removing stars from both should leave S unchanged.

Evidence 1 (side-averaged B, frozen DR3 masks, 4-deg bins):

| phi1 | S DR3 | S DR4 | S ratio | B ratio | DR3 in-mask stars dropped by DR4: N (window) vs B (band prediction) |
|---|---|---|---|---|---|
| -2..2 | 107 | 215 | 2.01 | 0.49 | 106 vs 221 |
| 2..6 | 110 | 140 | 1.28 | 0.59 | 90 vs 113 |
| 6..10 | 19 | 68 | 3.62 | 0.65 | 89 vs 139 |
| 10..14 | 41 | 58 | 1.41 | 0.67 | 113 vs 139 |
| 14..18 | 134 | 151 | 1.13 | 0.71 | 103 vs 105 |
| 18..22 | 206 | 227 | 1.10 | 0.66 | 56 vs 61 |
| 22..26 | 104 | 91 | 0.87 | 0.69 | 37 vs 20 |

These numbers reproduce the tier A side-averaged S/N. In the last column, uniform attrition of the field would give N close to B
(minus a few stream members). At -2..2 the window loses 106 stars where the bands predict 221, a deficit of about 7 Poisson
sigma. At 6..10 the deficit is 50 and at 10..14 it is 26. In those bins the DR4 "gain" in S (+108, +49, +17) is this
differential attrition. It is not new signal.

Evidence 2: in DR3 the field in-mask fraction in the -dphi2 band at phi1 -2..2 rises from 4.3 to 12.3 per 1000 between 2 and
20 deg from omega Cen. On the +dphi2 side it is 2.5 per 1000. In DR4 the corresponding values are 2.7 -> 4.8 and 2.2. A
side-average over a gradient that varies by a factor of 3 and is curved is model-dependent at the tens-of-percent level of B.
The systematic, 26-115 stars per 4-deg bin, compares with sqrt(B) = 13-19.

Consequences:
- The tier A S/N gains at -2..14 (1.6 -> 14.6, 0.4 -> 4.8, 1.2 -> 3.4) and the summary-plot S/N gains (1.6 -> 12.3, 0.2 -> 3.0)
  are not detection gains. The JOURNAL reading "the near-cluster DR3 non-detection was partly the background estimator" is
  supported, but it applies with equal force to DR4.
- The spline PM fits use the pooled band histogram, dominated by the dense -dphi2 side, as the background PM shape b(v|phi1)
  (`bin/streams/stream_spline_fit.py` load(), `offb`). Near the cluster this shape is the one shown above to be non-uniform.
  The pmra knot at phi1 -2 (0.913 +- 0.139 mas/yr off the frozen track) is one of the misfitting knots. That the background
  shape biases it is INFERRED.

Test: (i) recompute S per bin with a background fitted as a smooth function of (dphi2, b) or of distance from omega Cen, and
show that DR3 and DR4 give the same S for the shared stars; (ii) refit the PM spline with b(v|phi1) taken from each side
separately, and compare the end knots with their errors.

### M1 (major). The Amendment-1 pass/fail verdicts depend on an unspecified detail of the s estimator (VERIFIED)

Mechanism. `bin/streams/dr4_fixed_windows.py:172` uses s^2 = var((N-B)/B) - mean(1/B) over all 90 nulls with equal weights. The
null B spans 1-2900 (median 10 for the far end and 53 for the upper window, against real B of 16 and 102). The method-of-moments
term is dominated by placements with B of a few stars, where B is floored at 1 and the Poisson ratio is far from Gaussian. The
value of s that the statistic uses is therefore not the fractional systematic at the window's own B.

Evidence (Z' real vs null maximum, p = empirical rank):

| window, B | all 90 nulls (as run) | nulls with B in [B_real/3, 3 B_real] | nulls with B >= 10 |
|---|---|---|---|
| gap, side | s 0.055: 3.84 vs 3.80 PASS, p 0.011 | s 0.111: 2.35 vs 2.41 fail | s 0.068: 3.39 vs 3.39 tie |
| upper, pool | s 0: 6.15 vs 3.07, p 0.011 | s 0.069: 5.01 vs 2.41, p 0.026 | s 0.065: 5.10 vs 2.45 |
| far end, pool / side | s 0.61/0.64: 1.91/1.74 vs 4.27/4.22 FAIL | s 0.25: 3.59/3.39 vs 2.70/2.74 PASS | s 0.11/0.09: 4.60/4.51 vs 3.28/2.74 PASS |
| far end variant, pool / side | s 0.47/0.45: fail | s 0.23/0.26: 3.73/3.42 vs 2.64/2.74 PASS | PASS |

- Choosing among three defensible estimators reverses the far-end verdict for both background estimators and for the dm
  variant. The gap's B_side pass rests on a margin of 0.04. The amendment's outcome is therefore not decided by the data.
  Adopting the B-matched version now would itself be another post-hoc fork, and it is not recommended.
- The rank p cannot be below 1/91 = 0.011 (one-sided 2.3 sigma). With 4 windows, 2 estimators and an "exceed the maximum"
  rule, the family-wise p for "at least one window passes" is of order 0.03-0.1. A real Z' of 6.7 has no calibrated meaning
  beyond "above the null maximum of about 3.1". The 90 lattice placements overlap: the union of the masks covers about 38
  independent mask areas.

Test: fix one s estimator (for example, weighted by B or restricted to B-matched nulls) in a new dated amendment before
running it, apply it to DR3 and DR4 alike, and report p together with its resolution limit.

### M2 (major). The upper-window excess is better described as a broad envelope of the main stream than as a separate branch (VERIFIED, with a caveat)

Evidence: Poisson fits to the Amendment-1 cross-stream profile (results/plot_data/dr4/fixed_windows_amend1.json, upper_profile;
v = dphi2 - lower track, -6 < v < 8, scaled PM-shifted background with a free scale):
- core + broad component: core sigma 0.65 deg at v = -0.2, plus sigma 1.94 deg centred at v = +0.82; -lnL = -4126.1;
- core + narrow branch (centre restricted to 2.5-4.5, sigma < 0.8): the centre runs to the bound 2.5; -lnL = -4118.5;
- Delta lnL = 7.6 in favour of the envelope, with the same number of parameters. A single Gaussian with the background
  accounts for 37 of the 68 excess stars in the upper window; a broad, asymmetric second component accounts for the rest.

The PM-shift nulls test only "excess at the stream PM versus other PMs". The main stream's wing passes that test equally well.
Caveat: the profile is stacked over phi1 14-23.5. A branch whose separation from the lower track changes with phi1 would be
smeared in this stack (INFERRED).
Test: build the profile in 2-deg phi1 slices, with v measured from the marked upper track, and fit envelope vs branch per slice.
Fit the same profile to a model (for example, the c0 best spray) measured through the same masks: if the model's main stream
shows the same +v shoulder, there is no evidence for a separate branch.

### M3 (major, INFERRED for DR3). The knot errors omit the mask and iteration procedure scatter, and the misfit sits where that scatter is largest

Mechanism. The PM knots are spline values at knots chosen greedily by AIC, with covariance from the inverse Hessian at fixed knots,
a fixed empirical background, and frozen masks (`bin/streams/stream_spline_fit.py` header). None of the following is included:
the knot choice, the background-shape uncertainty (C2), and the dependence on the masks, which are iterated, anchored to the hand
marks, and centred on tracks fitted inside them.
Evidence: in the amended DR4 iteration (results/streams/dr4/iterate_current_anchq/summary.txt), the relation settles (0.16-0.27
sigma), but the track knots move between rounds by up to 3.4 x (pmra) and 5.5 x (pmdec) mu_err. The movement is in the gap
(phi1 9-13) and at the ends (-1, 25, 27); phi1 15-23 is stable. In DR3 the knots that drive the misfit are pmra -2 (0.913
+- 0.139), pmra 28, pmdec 28 (0.351 +- 0.093) and pmdec -2 (JOURNAL 2026-10-28). These are the end regions where the
procedure is not reproducible in DR4.
Test: rerun the DR3 stream_masks from the orbit start and from the marked start, refit the splines, and compare the end knots.
If they move by more than 1 sigma, the end-knot misfit cannot be attributed to the model.

### M4 (major for the gap and the far end; none for the upper window). The hand-placed tracks bring a look-elsewhere effect that the PM-shift nulls do not include (VERIFIED in size)

Mechanism. The PM tracks are anchored within 1.5 (pmra) and 1.0 (pmdec) mas/yr of hand marks read off the DR3
background-subtracted maps (`bin/streams/stream_masks.py` header). The member-free start fails (JOURNAL 2026-10-23). The real
mask centre was therefore chosen with the DR3 noise in view; the null masks were not.
Evidence: Z_side maximised over mask-centre offsets inside the anchoring range (step 0.5) for each of the 90 lattice nulls:

| | real Z (fixed) | nulls, maximised: median / max | fraction of nulls >= real |
|---|---|---|---|
| DR3 gap | 1.94 | -0.15 / 7.17 | 0.10 |
| DR3 far end | 3.93 | 1.95 / 5.97 | 0.08 |
| DR4 gap | 5.79 | 1.36 / 8.43 | 0.04 |
| DR4 far end | 4.80 | 2.64 / 5.85 | 0.10 |
| DR3 / DR4 upper | 6.71 / 6.67 | 0.93 / 3.42; 1.06 / 3.12 | 0 |

The gap and far-end excesses fall within the range that placement freedom produces in nulls, so the far end would not survive
even with the B-matched s of M1. The upper window survives this test; its open question is M2, not placement.

### Minor

- m1. docs/index.md says that each model is "measured exactly like the data (same masks, same fits)". This is not true for the
  PMs: the data are natural-spline knot values (a non-local estimator), while the model uses local +-1.5 deg truncated-Gaussian
  fits on true particle PMs (`bin/streams/stream_model_compare.py` pm()). Measuring the model with the data's estimator
  changes the pmdec chi2 from 59.7 to 103.5 (JOURNAL 2026-10-28). Whatever the reason for the misfit, chi2 depends on the
  estimator at the level of Delta chi2 = 44. The doc statement should be corrected (VERIFIED).
- m2. Sky c and s enter chi2 as independent (`stream_model_compare.py` chi2()). Their covariance is not stored
  (stream_sky_local_nostrip.json holds only c_err and s_err). At phi1 12-18 the shoulder of M2 pulls c to 1.43 and s to 2.0,
  so a c-s correlation is likely (INFERRED). Test: store the 3x3 covariance from the Hessian and use it in chi2.
- m3. Model particles take the PM errors of random CMD-pass window stars, which are mostly field stars. The stream excess has
  17% of its stars at G 19.5-20 against 27% for the window, and 3.5% against 8.4% at G < 17 (DR3, phi1 14-26; VERIFIED). The
  model masks are therefore applied with the wrong error distribution. The effect is second-order for the mask membership
  (INFERRED). Test: draw the errors from the background-subtracted excess G distribution.
- m4. Three background estimators are in use (pooled, side-averaged, PM-shifted for the summary plots), chosen or added after
  results were seen. With C2, the S/N quoted in any bin at phi1 < 14 depends on the estimator by more than its formal error.

## Attacks tried that found nothing (or nothing beyond earlier reviews)

- Asymmetric support at the end knots (model particles at +-1.5 deg extend beyond the data's phi1 range [-2, 28)): restricting
  the particles to [-2, 28) changes the chi2 of c0_final_agama only from 48.4 to 52.4 (pmra) and from 55.9 to 53.3 (pmdec).
  This is not the cause of the end misfit.
- Omega Cen envelope stars contaminating the -dphi2 band near phi1 0: the in-mask fraction rises with distance from the
  cluster rather than falling, so there is no cluster signal. What there is is a field gradient, which feeds C2.
- The upper window under placement look-elsewhere: robust (nulls maximised reach 3.4 against 6.7).
- Over-dispersion of the PM-shifted nulls in the upper window: the null Z has sd 0.96 at B > 30, close to Poisson.
- Parallax pulled towards the CMD dm by the CMD mask: the mask's magnitude half-width (about 0.3 mag) is much wider than the
  per-bin parallax precision (about 0.09 mag), so the pull is below about 2 uas (INFERRED, not run). The G-matched cluster point
  and the error floor are already in the Fable step-5 review.
- DR4 narrowing the masks: it does not. The widths are dominated by s_int (2.41 -> 2.33 mas/yr), consistent with Fable's 1.1x
  forecast. This is also why C1 holds.
