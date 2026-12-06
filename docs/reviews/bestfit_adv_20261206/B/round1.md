# Reviewer B, round 1: physics and data (2026-12-06)

All chi2 below are bank 7, CPU (jaxscore), the same as plot_cma_bestfit.py. Files in this directory:
`perpoint.py` -> `perpoint_out.txt` (per-knot chi2 from results/streams/cma_bestfit_20261205/summary.json);
`density.py` -> `density_out.txt` (counts along the stream, from the particle files); `slices.py` -> `slices.json`, `slices_log.txt`
(20 model evaluations: 1-D slices through each CMA final1, OMP 4, both data vectors; run with
`OMP_NUM_THREADS=4 PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/B/slices.py`).
"Slice" means only one parameter changes and the rest stay at final1. It is not a profile.

## Summary
- The December gain for Fardal (104.6 -> 81.3) comes almost entirely from one pmdec knot (phi1 = 7: 27.4 -> 8.6). On the old
  25-number vector the December Fardal point scores **159.6**, against 96.5 for main_best. The new optimum exists only under the new data vector.
- Both fits use cluster pmra as an orbit knob. Putting it back at the Gaia value (-3.250), others fixed, costs +52 (Fardal) and +69 (Chen).
  Most of that cost is in the far-end sky track, not in the near-cluster PM knot.
- Both best-fit bar angles (9.5 and 47 deg) lie far outside the literature range of 28-33 deg. October's 30 deg agreed with it.
- Chen puts about 2x too much of its stream near the cluster (67% of in-window particles at phi1 < 12, data 35%). The chi2 cannot see
  this by construction, so C2 is a statement about the 24-number vector, not about the data.
- chi2_min ~ 80 on 15 dof (p ~ 1e-10). Within one law the parameters sit on very narrow ridges: slices move by hundreds to thousands
  for 10 deg in angle, 0.1 in q, or 0.2 kpc in d. C3 should read "fixed within a law; the release law is the dominant systematic".

## Findings

### F1. C1 is a product of the data-vector change, not a better optimum of one problem (MAJOR)
Evidence (verified):
- Per-knot chi2 (`perpoint_out.txt`), Fardal CMA vs main_best on the new vector: total 81.3 vs 104.6 (delta -23.3).
  By block: pmdec -20.1 (knot 7: 8.6 vs 27.4), sky c -2.8, sky s -2.9, pmra **+2.4 (worse)**. One knot carries 80% of the gain.
- On the old vector, the same points: Fardal CMA **159.6**, main_best 96.5; Chen CMA 121.8 (`slices_log.txt`;
  results/streams/chen_test_20261204/summary.json for main_best). On the old vector October's region is better by 63, so the SMC did not
  miss this mode under the old vector.
- The new vector also moved main_best by +8. pmra went 15.9 -> 29.4 because the knots moved (18 -> 16, 28 -> 25), and main_best's pmra
  offset changes by 0.48 mas/yr between phi1 16 and 18 (-0.477 vs +0.003). pmdec went 41.5 -> 36.1: the knot -2 contribution moved
  to knot 7 through the new covariance (corr -0.60).
- Estimator mismatch: the data are spline-knot values with their covariance (stream_model_compare.py:7-8). The model is a local
  +-1.5 deg linear fit at each knot (l.15). Where the model PM curves steeply (phi1 16-18), where the knots sit decides the score.
  The JOURNAL test (l.2846) swapped the estimator; it did not move the knots.

Test that settles it: refit the spline with knots shifted by +-1 deg (same data), rescore main_best, pop1 and both CMA finals.
If the ranking flips, the December-vs-October verdict is driven by the estimator.

### F2. The cluster pmra edge is a symptom of model inadequacy, and its cost is in the far sky track (C5, MAJOR)
Evidence (verified, `slices.json`): pmra = -3.250 with the rest fixed: Fardal 81.3 -> 133.5, Chen 79.0 -> 147.6.
- Fardal: sky c 11.8 -> 54.6 (knots 16.5/19.5/22.5: 14/13/19). The near-cluster pmra knot 0.25 improves (9.4 -> 2.1).
- Chen: sky c 9.5 -> 55.2 (19.5/22.5: 22/20).
- So a +0.087 mas/yr shift (2.2 km/s at 5.4 kpc, from 4.74 x 5.4 x 0.087) steers the orbit and puts the far track in place.
- October pulled the other way (pmra -3.297, -2 sigma). Across the fits the cluster PM swings by 0.13 mas/yr, about 6 sigma of the
  box unit.

Reference: the cluster PM is from Vasiliev & Baumgardt 2021, https://ui.adsabs.harvard.edu/abs/2021MNRAS.505.5978V . The
0.022 mas/yr error is taken from pilots.py; I did not check it against the paper's table.

C5 is true, but it is a model-adequacy failure: the potential or the progenitor orbit cannot place the far track without moving a
well-measured cluster PM. A Gaussian prior instead of the flat box would be a model change, so it needs the user's decision.
Test: profile the fit at pmra fixed to -3.25 (re-optimise the rest, about 2k models per law). If the profiled delta is below ~10,
C5 is cosmetic; if it is above 25, report the tension.

### F3. Both best-fit bar angles are far from the literature, while Omega_b and R_CR/L are typical (physics, MAJOR for interpretation)
Literature (verified URLs, values from the abstracts):
- Wegg, Gerhard & Portail 2015: long-bar angle 28-33 deg, bar half-length 5.0 +- 0.2 kpc.
  https://ui.adsabs.harvard.edu/abs/2015MNRAS.450.4050W
- Portail et al. 2017: Omega_b = 39.0 +- 3.5, R_CR = 6.1 +- 0.5 kpc. https://ui.adsabs.harvard.edu/abs/2017MNRAS.465.1621P
- Sanders, Smith & Evans 2019: 41 +- 3 (statistical; 5-10 systematic), R_CR 5.7 +- 0.4. https://ui.adsabs.harvard.edu/abs/2019MNRAS.488.4552S
- Eilers et al. 2019: v_c(R0) = 229.0 +- 0.2, with 2-5% systematics. https://ui.adsabs.harvard.edu/abs/2019ApJ...871..120E
- Baumgardt & Vasiliev 2021, distances: https://ui.adsabs.harvard.edu/abs/2021MNRAS.505.5957B . The omega Cen value of 5.43 +- 0.05
  is taken from JOURNAL; I did not check the table.

| fit | angle | Omega | L = size x 4.25 kpc | R_CR | R_CR/L | v_c | d |
|---|---|---|---|---|---|---|---|
| Fardal Dec | 9.5 | 37.3 | 6.01 | 6.36 | 1.06 | 239 (+4%) | 5.41 (-0.4 sigma) |
| Chen Dec | 47.0 | 38.7 | 4.96 | 5.57 | 1.12 | 216 (-6%) | 5.64 (+4.2 sigma) |
| October | 30.3 | 33.0 | 6.32 | 6.66 | 1.05 | 219 (-4%) | 5.78 (+7 sigma) |

R_CR comes from pilots.r_cr. I am assuming that "size x 4.25 kpc" maps to the bar half-length; check that in jaxspray.

Reading:
- Pattern speed and R_CR are better in December (37-39, R_CR 5.6-6.4, fast bars) than in October (33).
- Both December angles fail the literature: 9.5 by more than 18 deg, 47 by 14 deg. They bracket 28-33 almost symmetrically.
- Fardal gets the distance right; Chen and October do not.
- No single fit is consistent with all of the literature values.

### F4. C3 is overstated: within a law the stream pins the parameters to a narrow ridge (MAJOR)
Slices (verified):
- Fardal angle 0/20/30/40: 672/557/6482/9687 (81 at 9.5).
- Chen angle 10/20/30/40/50: 1571/1318/326/135/92 (79 at 47).
- Chen q 0.9/1.0/1.1: 717/423/126 (79 at 1.20). Fardal q 1.05/1.2: 494/657 (81 at 0.91).
- Chen d 5.43: 2170. The cost is real misfit with no empty knots: sky c at 19.5 = 955, pmdec 16/25 = 292/264.
- Fardal d 5.78: 1347 (the pmdec knot at 25 is empty, so the 1e3 penalty applies).

The parameters are strongly coupled: a profile is flat along the ridge (Fardal angle 9.5 -> 16.8 costs about 6). Off the ridge, each
parameter costs 10^2 to 10^3. Pop1 gives one profile point on the Fardal ridge at angle 29.2: 94.6 vs 81.3, delta 13.
Better wording of C3: "conditional on the release law, angle/q/d are fixed along a 1-D Fardal valley (angle 9.5-30, delta ~13) and a
tight Chen point; the release law shifts them by more than the literature spread".
Test: profiled delta-chi2 at angle 30 for Chen (re-optimise the rest). Fardal already has pop1.

### F5. C2 holds only for the 24 numbers; the along-stream density picks a law (MAJOR)
Evidence (verified, `density_out.txt`): share of in-window, PM-masked model particles per 3-deg window, compared with the data
stream amplitude r (score_inputs `sky_r`), kept windows only.

| | phi1 0-12 share | phi1 12-24 share | ratio of windows 15-18 to 3-6 |
|---|---|---|---|
| data | 0.35 | 0.65 | 1.9 |
| Fardal Dec | 0.48 | 0.52 | 0.98 |
| October | 0.47 | 0.53 | 1.27 |
| Chen Dec | **0.67** | 0.33 | **0.42** |

- The chi2 fits the sky (c, s) with the model scaled to the data count in each window, so it cannot see this.
- The contour plots are normalised per column (see their caption), so they hide it too.
- Every model puts too much stream near the cluster; a selection or crowding difference could explain part of that.
- But Chen vs Fardal is a factor 1.4 difference at the same selection. That is about 10 sigma if r ~ counts/deg with N ~ 1000; the units
  of r are UNVERIFIED.

JOURNAL l.2160-2163 already says the along-stream density separates models.
Test: compare the model phi1 profile with the data member counts under the same masks; the user decides whether a density block goes in.

### F6. C6: neither fit is acceptable, and the misfit pattern is shared across fits (MAJOR)
- chi2 81.3 and 79.0 on 15 dof give p = 4e-11 and 1e-10 (scipy chi2.sf).
- Model bootstrap errors are 0.02-0.3 of the data errors (`perpoint_out.txt`), so the model's own noise does not lower the score.
- The misfits are more than "far-end width plus two pmdec knots":
  - Fardal has 6 knots with |z| > 2.5: s19.5 -3.65; pmra 0.25 -2.5, 16 +3.35, 25 -2.7; pmdec -2 +3.3, 7 -3.4.
  - Chen has all four pmdec knots at |z| 2.2-3.0, plus s at 1.5/19.5/22.5 near -3.
- Fardal, Chen and October all share the same pmdec pattern: the model is ~-0.15 at phi1 -2 and +0.13 to +0.24 at +7, while the
  data are flat within 0.03. That is a ~0.3 mas/yr (~8 km/s) gradient across the cluster that no fit removes. It is structural, not
  two bad knots.

A consequence for C1-C3: with chi2/nu ~ 5, the deltas of 1.6 (Chen vs Fardal) and 13 (Fardal at angle 9.5 vs 29) cannot be read
with the delta-chi2 = 1 rule. I do not propose any error inflation (project rule). How to quote intervals is the user's decision.

### F7. October: its "angle 28-32" was a valid optimum of the old vector, and the distance edge is a cliff, not physics (MINOR/MAJOR)
- On the old vector the December points are much worse (F1), so October's region was the real old-vector optimum.
- Its d = 5.78 edge pile-up sits beside the knot-coverage walls: Fardal d 5.78 at December parameters empties a knot (1347).
  JOURNAL l.3113: at pop1, d 5.53 empties far knots.
- With 1e3 penalties for missing knots, the allowed d is a band set by window coverage, not a smooth likelihood. "Piled at the edge"
  can come from the coverage walls interacting with the box.
- "Angle 28-32" survives only as "the best Fardal region under the old vector". Under the new vector it is delta ~13 worse, with
  chi2/nu ~ 5 (F6).

## Argument against my strongest finding (F1)
The data-vector change was a reasoned user decision: the phi1 28 knots tracked the mask, not the stream. If the new vector is the
better measurement, a large jump in the best fit is exactly what should happen, and "exists only under the new vector" is not a
criticism. The counter-point stands only if the knot-shift test (F1) moves the ranking. Until then, F1 says the result is fragile to
knot placement; it does not say the result is wrong.

## Verified vs assumed
- Verified by my runs: all chi2 numbers, the per-knot splits, the density shares, R_CR, and the literature numbers from the abstracts.
- Assumed or not checked:
  - the units of r;
  - size x 4.25 = bar half-length;
  - the omega Cen PM error and distance values from BV21/VB21 (taken from repo and JOURNAL, not from the tables);
  - BHG16's bar angle of 27 +- 2 deg (UNVERIFIED, so not used).
  - Slices use bank 7 and one release seed. Noise is about 1, negligible next to the 10^2-10^3 effects.
