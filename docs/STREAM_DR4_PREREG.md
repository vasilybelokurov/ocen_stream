# DR4 fixed-window tests: pre-registration (2026-12-03)

**Deviation, stated up front.** The plan (docs/STREAM_DR4_PLAN.md, step 2) required this file before any DR4 map was
seen. It was written after tier A (S/N per 4-deg bin in the frozen DR3 masks, and the DR4 cross-selection maps,
JOURNAL 2026-12-03). Already fixed before any DR4 data (plan v2, commit 759d2d1): the tier A forecast, the three
windows, the null set (>= 50 placements, PM shifts >= 6 mas/yr, sky offsets avoiding the stream and b < 10), the
threshold rule (null 99.9th percentile), the parallax estimator (mixture likelihood). Added here, after tier A: the
exact null placements and the background statistic. Because tier A showed that the background estimator matters
(pooled vs side-averaged off-sky bands), a claim must pass with BOTH estimators.

## Statistic (per window)
Stars: DR4 primary catalogue (G < 20), GC masks, frozen DR3 CMD mask (results/plot_data/gaia_cmd_mask.json, DR3),
k = 2 PM masks |mu - c| < 2 sqrt(s_int^2 + e^2) from the frozen DR3 results/plot_data/stream_masks.json, shifted for nulls.
- N = stars in the window and both PM masks.
- B_pool = in-mask stars in the off-sky bands (5-14 deg from the window centre, both sides) x (all CMD stars in the window /
  all CMD stars in the bands).
- B_side = all CMD stars in the window x mean(in-mask fraction on the -dphi2 side, on the +dphi2 side).
- Z = (N - B) / sqrt(B), for each B.

## Windows (unchanged from plan v2)
1. Gap: phi1 6-14, sky window and PM masks as frozen.
2. Upper branch: phi1 14-23.5, dphi2 from +2.5 to +4.5 above the lower-branch track (DR3 window; DR3 excess +105, 4.8 sigma
   formal), PM masks as frozen.
3. Far end: phi1 26-30, sky window and PM masks as frozen, CMD dm relation as frozen (clipped quadratic) and, as a variant,
   extrapolated linearly to dm = -1.0 at phi1 28. Claim only if both pass.

## Nulls
For each window, the same Z with the PM masks shifted by (dmu_ra, dmu_dec) in {-9, -6, 0, +6, +9} x {-6, -3, 0, +3, +6} mas/yr
excluding |shift| < 6 (in quadrature) -> 20 shifts, times sky offsets of the window by {-10, +10, +12} deg in dphi2 where the
window stays inside the footprint and at b > 10 (pmdec shift alone does not leave the stream's PM wings: +3 is excluded on its
own, as in DR3). Placements with fewer than 50 stars in the window are dropped; at least 50 placements per window are
required, otherwise the threshold is reported as unavailable.
Threshold: 99.9th percentile of the null Z (interpolated); if the nulls have fewer than 1000 placements the threshold is the
maximum null Z, and Gaussianity is checked (Shapiro-Wilk p > 0.01 -> also report mean + 3.1 sd).

## Decision
Claim a detection in a window only if Z > threshold for both B_pool and B_side. Otherwise report Z and an upper limit on S
(95%, Poisson on N with B fixed).

## Parallax (step 5, unchanged from plan v2)
Mixture likelihood per 4-deg bin at phi1 14-26 (stream: parallax_true common in the bin, convolved with the per-star errors;
background: empirical parallax distribution of the off-sky band stars in the same masks, normalised by B_side/N), MS and RGB
stars, raw and bias-corrected parallax (SEAPipe stars without tentative_parallax_bias excluded). Expected: 0.213, 0.235,
0.260 mas (CMD distances) and 0.184 for the cluster. Systematic floor per Lindegren et al. 2026 Table 5 / Eq. 26.

## Result under this pre-registration (2026-12-03)
No claim in any window. Deviation found in review (docs/reviews/dr4_step5_*_20261203.md): the run added sky offset 0, which is
not in the list above; under the literal list the windows have 40 (gap), 20, 20 placements, so the threshold is unavailable
in all three. The 20-shift count implies pmra-shifted shifts only, which the run used.

## Amendment 1 (2026-12-03): PM-shift-only nulls. POST HOC, EXPLORATORY
Written after the step-5 null distributions had been seen (not the new ones), and committed before any of the new nulls is
computed. The user chose this option (Fable's) on 2026-12-03. Results under it are exploratory, not pre-registered detections.
- Placements: the real sky window only (offset 0, two-sided bands, the same stars), PM masks shifted on a lattice: all
  (dpmra, dpmdec) with steps of 1.5 mas/yr, |dpmra| >= 6 and 6 <= sqrt(dpmra^2 + dpmdec^2) <= 12 -> 90 placements.
- Statistic: Z' = (N - B)/sqrt(B + (s B)^2), for B_pool and B_side separately, with the fractional background scatter s from the
  same 90 nulls: s^2 = max(0, var((N - B)/B) - mean(1/B)). Raw Z = (N - B)/sqrt(B) also reported.
- Threshold: maximum null Z' (fewer than 1000 placements); empirical p = (1 + number of nulls >= real)/(1 + 90).
- Exploratory claim only if Z' > threshold for both estimators. Same windows as above (gap, upper, far end and its dm variant).
- Diagnostic, no threshold: the cross-stream profile (dphi2 - lower track, phi1 14-23.5) in the PM + CMD selection minus the
  scaled PM-shifted profile, to tell a separate upper branch from the wing of the main stream (Fable review, finding 3).
- Implementation note (2026-12-03, found on the first run): far-end placements with PM shifts of 10-12 mas/yr can have B = 0;
  B is floored at 1 star in Z' and in s, as in the raw Z (sqrt(max(B, 1))).
