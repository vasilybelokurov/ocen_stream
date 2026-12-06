# Reviewer A, round 2: verification of reviewer B's round 1 (2026-12-06)

New checks (CPU, OMP_NUM_THREADS=4; 12 model evaluations; the rest are re-measurements of the saved particle files in
results/streams/cma_bestfit_20261205/; no new particle files written):
- `knot_checks.txt`: PM blocks with one knot deleted (marginalised), from the bank-7 m, e in that summary.json.
- `estimator.py` -> `estimator.txt`: model PM values from the pipeline's local fit (+-1.5 deg linear fit) vs a natural cubic spline on
  the data knots (what the data use, stream_spline_fit.py l.46-50), fitted to the same model particles; also local fits at knot +-1 deg.
- `density_age.py` -> `density_age.txt`: B's along-stream share for several age cuts and at matched parameters.
- `lines.py` -> `lines_{fardal,chen}.json`, `lines.txt`: chi2 (bank 7) along straight lines in u between good points.

## B-F1: the December gain comes almost entirely from one pmdec knot (phi1 = 7). Verdict: PARTLY CONFIRMED
- B's per-knot "contrib" splits a correlated block (corr(-2, 7) = -0.60), so it is not a unique attribution. A cleaner test is to
  delete knot 7 (marginalise it). Fardal CMA minus main_best is then -11.4 instead of -23.3 (pmdec block 16.0 -> 12.1 vs 36.1 -> 20.3).
  So knot 7 carries about half of the gain (12 of 23), not 19. The other half is spread out: sky c -2.8, sky s -2.9, and pmdec knots -2/16.
- Knot placement / estimator mismatch: CONFIRMED as material, and wider than B said.
  - The model's PM value at a knot moves strongly with a 1-deg shift. Fardal CMA pmra at knot 0.25: 0.635 at -0.75, 0.212 at 0.25,
    -0.078 at 1.25 (data sd 0.07). Chen pmdec at -2: 0.026 / -0.145 / -0.222 (data sd 0.045).
  - Same model particles, end knots (-2, 25) deleted so that edge effects drop out:

    | point | local-fit PM chi2 | spline PM chi2 |
    |---|---|---|
    | Fardal CMA | 46.0 | 49.5 |
    | main_best | 61.1 | 53.4 |
    | Chen CMA | 37.6 | 107.6 |

  - With the spline estimator, Fardal CMA's PM advantage over main_best falls from 15 to 4, and Chen loses 70 (pmdec -2: spline
    minus local = -0.20, i.e. 4.4 data sd).
  - At the end knots the model fit uses particles outside the data fit domain (-2 to 25), so it is one-sided for the data and
    two-sided for the model. That is a second mismatch.
  - Caveat: my spline is an unweighted least-squares fit, not the data's mixture likelihood. At the 25 knot it gives implausible values
    (0.6-1.0), so treat the numbers as an order of magnitude. The direction is clear, though: the estimator choice moves PM chi2 by 10
    to 70 and could reverse both C1 and C2.
  - Settling test: run the data estimator (stream_spline_fit mixture fit, same knots and domain) on Asimov stars drawn from the model,
    and score spline against spline. This is stronger than B's +-1 deg data refit.

## B-F2: the cluster pmra edge is a model-adequacy symptom whose cost sits in the far sky track. Verdict: CONFIRMED
It agrees with my F2. My pmra parabola gives a conditional 1-sigma of 0.011 mas/yr. Extrapolating to -3.25:
(0.087/0.011)^2 ~ 60, the same as B's +52/+69. B shows the cost sits in the far sky track; I show the October basin cannot take
pmra -3.16 (142.7). Both readings hold: pmra selects the basin.

## B-F4: within a law the parameters are tightly fixed. Verdict: REFUTED for Fardal, open for Chen
1-D slices cut across a curved valley. Straight lines (an upper bound on the profile) give:
- Fardal final1 -> final2 (angle 9.5 -> 15.8): 81.3, 88.8, 88.8, 94.0, 86.6. B's slice at angle 20 is 557.
- Fardal final1 -> pop1 (angle 9.5 -> 29.2; d 5.41 -> 5.78; v_c 239 -> 222): 81.3, 97.5, 108.7, 99.3, 93.9.
  - The barrier is at most 27, and a curved path would lower it. Angle 24 costs at most 18.
  - So Fardal does not fix angle, d, v_c or q. It allows a 1-D family from angle 9.5 to 29 at Delta chi2 <~ 13-27, which with
    chi2/nu ~ 5 is not significant.
  - C3 ("not determined") is right for Fardal. B's "fixed within a law" is wrong.
- Chen final1 -> final3 (pre9) and final1 -> pop1: 486-1125 at every interior point.
  - No straight valley to angle 30 or to pre9, so Chen looks isolated.
  - Straight lines cannot exclude a curved valley, and the CMA covariances (cma_<start>.pkl) are not in the repo, so I could not
    move along the CMA principal axes.
- Test: a profile (CMA with the angle fixed at 20/30/40 under Chen; about 2k models each).

## B-F5: along-stream density picks a law. Verdict: REFUTED as a law test; a parameter test at most
- At matched parameters (main_best under both laws) the shares are identical: phi1 0-12 is 0.47 for Fardal and 0.47 for Chen.
  The ratio 15-18 / 3-6 is 1.27 vs 1.61, and Chen is the closer of the two to the data (1.93) there (`density_age.txt`).
  B's 0.48 vs 0.67 contrast comes from the different CMA parameters (angle 47 vs 9.5, d, q), not from the release law.
- Data counts are not mass-weighted:
  - The far stream is nearer. Stacked parallaxes 0.21-0.28 mas at phi1 14-26 (JOURNAL 2026-12-03) give roughly 3.6-4.8 kpc,
    against 5.4 kpc at the cluster.
  - At G < 20 that alone raises far-end counts relative to the cluster region by an estimated factor of ~1.5. This assumes a
    luminosity-function slope dlogN/dm ~ 0.25 and Delta m ~ 0.75, both UNVERIFIED.
  - Crowding and masking near the cluster lower the near-end counts.
  - The model has no luminosity function and a uniform release history over 700 Myr (all particles are younger than 700 Myr, so the
    age cut changes nothing above 500 Myr).
  - Every model fails the data ratio (0.4-1.6 vs 1.9) by an amount comparable to this selection effect.
- A density test needs model photometry (isochrone + LF + the G and CMD masks) and a stated release history. Until then it is not
  fair evidence for or against a law.

## Other B findings, briefly
- B-F6 (chi2/nu 5.4; model errors small): CONFIRMED. Independently the same as my round-1 numbers (model_error_share.txt).
- B-F3 (literature bar angles): not my angle; I did not check the URLs. The Fardal valley reaches angle 24 at Delta chi2 <= 18,
  so "Fardal disagrees with the literature angle" is not established at this chi2/nu.
- B-F7 (coverage walls set the d edge): plausible; not checked.

## My round-1 findings revisited
- **A-F1 (data-vector dependence):** STANDS. B independently gets the same 159.6 / 96.5 / 121.8. It is strengthened: the PM
  estimator (above) is a further analyst choice of the same size.
- **A-F2 (pmra tension):** STANDS, confirmed by B.
- **A-F3 (C2 not separable):** STANDS and widens. The estimator check moves Chen by much more than the 1.6 gap.
- **A-F4 (no global optimum):** STRENGTHENED for Fardal. The 9.5-29 deg valley is shallow (straight-line barrier <= 27), so the CMA
  finalists are points on a flat valley floor, and the 81 vs 94.6 gap is a valley-floor slope, not a separate basin.
  - Correction to my round-1 wording: pop1 lies on the same Fardal valley as final1, not in a separate "October basin". The pmra
    difference between them is part of that valley (pmra -3.16 -> -3.24 along the line).

## Against my strongest round-2 finding (estimator mismatch)
My spline is a crude stand-in for the data's mixture fit. Its end-knot values are clearly wrong, and the interior differences
(0.03-0.29 mas/yr) partly reflect the model's real small-scale structure, which a 9-deg knot spline smooths away for the data as
well. That is an argument for the spline estimator, but my implementation could still exaggerate it. Only a like-for-like run (the
data estimator on model Asimov stars) settles it. Until then the Chen +70 figure is indicative only.
