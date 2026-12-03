# Adversarial audit, round 2, adversary B (statistics, methodology, inference), 2026-12-03

Scope: cross-examination of adversary A's findings A1 and A2; stress tests of my round-1 findings C2, M1 and M2; an attack on
docs/reviews/adversarial_r1_verification_20261203.md; an honest DR4 result statement. Repository read-only except this file.
Checks are numpy runs on local products. The scratch scripts are outside the repository: `r2/c2null2.py`, `c2ring.py`,
`pmshape.py`, `endslice.py`, `a2sky.py`, `m1est.py`, `m1tail.py`, `m2b.py`. They reuse the round-1 per-star dumps
(`win_dr3.npz`, `win_dr4.npz`), which reproduce the real N and B of results/plot_data/dr4/fixed_windows_amend1.json. No WSDB query.
Total CPU was about 15 min.

## Summary

- **A2 is critical for the sky data vector, at phi1 18-21.** I refitted the data's 18-21 window with the upper-branch cells
  left out of the 4-12 deg background-band fit. Its width goes from s = 1.05 +- 0.14 to 1.93 +- 0.22 deg, and its track from
  c = 0.05 to 0.38. Before the refit the model was too wide there (1.55); after it, the model is too narrow. The 21-24 window
  hardly changes (1.25 -> 1.31), so A2 does not explain the "too wide at 21-24" misfit. A1 is minor: it moves the dm relation by
  <= 0.03 mag at phi1 4-22 and 0.04-0.10 at 24-28, which is 0.2-0.3 of the relation's own 1 sigma.
- **C2 is settled.** The biased background is DR3's. On the same sky, PM-shifted field masks show that DR3's side-averaged B
  overestimates the window background by 7-9% at phi1 6-26, independent of the shift. Near the stream PM at -2..6, the
  overestimate is 16-21%. DR4's B is biased by 0-6% at 14-22. After calibration with the nearest-PM nulls, DR3 and DR4 give the
  same S in every bin (largest difference +44 +- ~30 at -2..2). The DR4 "gain" in S is the removal of the DR3 bias. C2 does not
  reach the PM knots: the PM spline fits the background fraction freely, and swapping the background side moves the end knots
  by <= 0.5 sigma.
- **M2 is withdrawn as stated.** Delta lnL = 7.6 was an optimisation artefact. With better optimisation, "broad envelope"
  vs "narrow branch" gives |Delta lnL| <= 3.2, and the sign flips with the background model. Both beat a single component by
  5-10 in lnL. The profile cannot tell the two apart.
- **M1, revised.** Full-sample maximum-likelihood estimators of s (negative binomial, or Gaussian with B >= 10) give the same
  verdicts as the run: upper passes, gap fails, far end fails. My round-1 B-matched variant was the outlier.
- **New (major): the misfitting end PM knots are fitted to components only 0.06-0.2 mas/yr wide, or to a degenerate one.**
  Their Hessian errors do not measure the stream's mean PM.
- **DR4 parallax survives C1.** 63-73% of its statistical information is new. The error correlation with DR3 is about 0.5-0.6.
  The part from the new epochs alone gives stream - cluster = +0.065 +- 0.008 mas (stat).

## 1. Cross-examination of A's findings

### A2 (CRITICAL for one data-vector entry; VERIFIED). The upper branch in the sky background bands sets the 18-21 width

Mechanism. `stream_spline_fit.load` (extended sky set-up) fits a quadratic in y per 0.5-deg row to the 4 <= |y| <= 12 deg
bands. At phi1 18-23 the upper branch sits at y = +3.7..+5.3, inside the + band. It raises the quadratic, and the fixed
background lam_b inside the +-6 deg fit window absorbs part of the branch. The data vector uses the single-Gaussian fit without
a branch cut (`--strip 0`).

Test (`a2sky.py`). I reran `stream_sky_local.window`/`fit` unchanged, with lam_b recomputed after leaving out the cells with
|y - v_branch| < HB from the band fit. v_branch comes from the marked upper track.

| window | stored (HB = 0) c / s / r | HB = 1.25 | HB = 2.0 |
|---|---|---|---|
| 12-15 | +1.43 / 1.74 +- 0.24 / 49.4 | +1.43 / 1.74 / 49.3 | +1.43 / 1.77 / 51.7 |
| 15-18 | +1.42 / 2.02 +- 0.22 / 67.4 | +1.42 / 2.09 / 73.5 | +1.42 / 2.11 / 75.8 |
| 18-21 | +0.05 +- 0.12 / 1.05 +- 0.14 / 60.0 | +0.38 +- 0.21 / 1.93 +- 0.22 / 82.8 | +0.40 / 1.97 / 84.1 |
| 21-24 | +0.20 / 1.25 +- 0.17 / 36.9 | +0.19 / 1.31 / 39.6 | +0.19 / 1.27 / 37.8 |

Units: c and s in deg, r in stars/deg. HB = 0 reproduces the stored stream_sky_local_nostrip.json exactly.

- At 18-21 the width moves by +0.88 deg, which is 6 x its stored error, and the track moves by 2.8 sigma. The result does not
  depend on the hole size (1.25 vs 2.0). That entry measures how the branch is split between background and stream. It does
  not measure the main-stream width.
- Direction: the model width at 19.5 is 1.55 (JOURNAL 2026-11-01). The "model too wide" tension (+3.6 sigma) becomes "model too
  narrow" (-1.7 sigma). The model side does not change to first order: the Asimov fit uses the same lam_b to generate and to
  fit (INFERRED).
- 21-24 and 0-3: A2 changes s by <= 0.06 at 21-24, and the branch does not reach 0-3. **A2 does not explain the "model too
  wide at 0-3 and 21-24" misfit.**
- Settling test: a two-component (main + branch) local fit at 15-24, with the same treatment for the model particles. Failing
  that, drop the 18-21 window from the data vector until the branch treatment is fixed.

### A1 (MINOR in effect; mechanism confirmed by the verification). dm background over +-median(hw)

I refitted the quadratic relation_poly through the six accepted bins with A's shifts (12: -0.08; 24: +0.04). The relation changes
by +0.07 (phi1 -2), <= 0.03 in absolute value at 2-22, and +0.04 / +0.07 / +0.10 at 24 / 26 / 28. The relation's own 1-sigma error
(chi2-scaled) is 0.12-0.16 at 4-22 and 0.24-0.35 at 26-28. The effect on the CMD mask is therefore 0.2-0.3 sigma of the relation,
largest at the far end, where the relation is extrapolated. It has no preferred sign for the misfits. VERIFIED (arithmetic);
the downstream knot shift is not run.

Side finding (VERIFIED, results/plot_data/stream_dm_fit.json): relation_poly has chi2 = 17.2 for 3 dof (p ~ 7e-4). The bin dm values
(-0.11, +0.25, 0.00, -0.09, -0.57, -0.70 at 4..24) scatter about 2.4x more than their quoted errors allow. That understatement
matters more than A1. Through the DR4 iteration's sensitivity (tracks move 0.26 mas/yr per 0.04 mag in weak bins; JOURNAL), it
feeds M3. Test: bootstrap the dm bins, or rescale their errors by sqrt(chi2/dof) and propagate to the relation.

## 2. Stress tests of my round-1 findings

### C2: which release's background is biased? SETTLED: DR3's (VERIFIED)

Test (`c2null2.py`, `c2ring.py`). The 90 Amendment-1 PM-shifted masks on the same sky contain no stream stars, so for each
4-deg bin the ratio r = sum(N_window)/sum(B_side) over these masks measures the estimator's bias in the field. r = 1 means no
bias. The "near" set is the 16 shifts with |shift| <= 7.6 mas/yr, the closest to the stream PM.

| phi1 | DR3 S_side | DR3 r (near) | DR3 S calibrated | DR4 S_side | DR4 r (near) | DR4 S calibrated |
|---|---|---|---|---|---|---|
| -2..2 | 107 | 0.79 +- 0.05 | 181 +- 29 | 215 | 0.94 +- 0.05 | 225 +- 22 |
| 2..6 | 110 | 0.84 +- 0.03 | 145 +- 20 | 140 | 0.91 +- 0.03 | 152 +- 17 |
| 6..10 | 19 | 0.87 +- 0.02 | 57 +- 19 | 68 | 0.98 +- 0.03 | 72 +- 17 |
| 10..14 | 41 | 0.88 +- 0.02 | 79 +- 20 | 58 | 0.91 +- 0.03 | 76 +- 17 |
| 14..18 | 134 | 0.93 +- 0.03 | 153 +- 21 | 151 | 0.98 +- 0.04 | 154 +- 19 |
| 18..22 | 206 | 0.91 +- 0.03 | 218 +- 19 | 227 | 1.00 +- 0.04 | 227 +- 18 |
| 22..26 | 104 | 0.92 +- 0.04 | 108 +- 12 | 91 | 0.95 +- 0.05 | 92 +- 11 |
| 26..30 | 19 | 1.04 +- 0.06 | 18 +- 7 | 20 | 1.09 +- 0.06 | 18 +- 6 |

Columns: S calibrated = N - r B_side. The errors on r come from the scatter of the per-shift ratios with about 38
independent mask areas. The two releases' errors are strongly correlated (89% shared stars).

- After calibration, S agrees between the releases in every bin. The differences are +44, +7, +15, -2, +1, +10, -15, 0.
- In DR3, the bias at 6-26 does not depend on the shift: r = 0.88-0.94 in every |shift| ring. It is therefore a sky-geometry
  effect: a convex field profile across the window, which the side average overestimates. It is not a PM-shape effect.
- At -2..6 r depends strongly on the shift in both releases. In DR3 at -2..2, r = 0.79 / 1.01 / 1.10 / 1.12 in the 6-7.5 / 7.5-9 /
  9-10.5 / 10.5-12 mas/yr rings. The bias at the stream PM therefore cannot be extrapolated from the nulls there. Near-cluster S
  carries a systematic of order +-20% of B in both releases.
- Correction to my round-1 wording. C2 said the background systematic "applies with equal force to DR4". That is wrong: DR4's
  side-averaged B is the less biased one. What stands is that the DR3 -> DR4 rise in S is not new signal.
- Propagation into the PM data vector (`pmshape.py`). The spline fits f(phi1) freely, so the normalisation of the background
  cancels. For the shape, I ran a 1-D mixture with b(v) from the pooled, -side or +side bands at phi1 -2..1, 1..4 and 25..28. It
  moves m by <= 0.03 mas/yr (pmra -2..1: 0.000; pmdec -2..1: +0.03 for the +side only, about 1 sigma, from the side with 980 stars).
  My round-1 inference that the background shape biases the pmra knot at -2 is **not supported**. Withdrawn.

### M2: is Delta lnL = 7.6 robust? NO: WITHDRAWN (VERIFIED)

`m2b.py` uses the same profile (DR4, phi1 14-23.5) with 12 random starts per model. It varies the background (scaled PM-shifted
profile with a free scale, or a linear polynomial), the bin size (0.5 and 1 deg), the range and the branch-centre bound
(2.5-4.5 or 2.5-6).

| bins, range, background | 2nd comp. vs single: envelope / branch | Delta lnL (envelope - branch) |
|---|---|---|
| 0.5, -6..8, shifted | 10.1 / 7.9 | +2.3 |
| 0.5, -6..8, linear | 4.8 / 8.0 | -3.2 |
| 0.5, -6..8, quadratic | 6.7 / 5.2 | +1.5 |
| 1.0, -6..8, shifted | 7.0 / 5.5 | +1.5 |
| 1.0, -6..8, linear | 3.2 / 5.7 | -2.5 |
| 0.5, -8..10 / -5..6.5, shifted | 9.8 / 7.9 ; 9.9 / 8.0 | +1.9 ; +1.9 |

In the first column, each entry is the gain in lnL from adding that second component to a single Gaussian.

The round-1 value of 7.6 came from a branch fit stuck at its bound. A second component is wanted (Delta lnL 5-10, about 3-4
sigma), but its form is not determined. State it as "an excess at +2.5..+4.5 deg whose form, branch or envelope, the stacked
profile cannot decide". Settling test (unchanged from round 1): profiles in 2-deg phi1 slices measured from the marked upper
track, and the same profile measured on the best model through the same masks.

### M1: the pre-specifiable s estimator. Round-1 verdict REVISED (VERIFIED, reproduction approximate at the far end)

`m1est.py` and `m1tail.py` use the 90 nulls, my reproduction of B. The real N and B match the json; my far-end null B
leaves out the eligible-side rule, so the null maxima there differ from the json.

| DR4 window | as run (MoM, equal weights) | negative binomial ML | Gaussian ML, B >= 10 |
|---|---|---|---|
| gap, pool / side | s 0.12 / 0.05: fail / pass (3.95 vs 3.89) | s 0.14 / 0.10: fail / fail (2.57 vs 2.61) | s 0.15 / 0.10: fail / fail |
| upper, pool / side | s 0 / 0: pass, p 0.011 | s 0.02 / 0.01: pass | s 0.02 / 0.01: pass |
| far end, pool / side | s 0.60 / 0.63: fail | s 0.15 / 0.12: Z' 4.35 / 4.33, fail (one null above) | same, fail |

- The defensible pre-specifiable choice is the **NB maximum-likelihood s, with the rank taken on the NB tail probability**
  P(N >= n | B, s), not on Z'. It weights each null by its information and needs no B floor. Z' is mis-calibrated at small B,
  which is why the far-end maxima come from B ~ 1 placements.
- Under it the DR4 verdicts are the same as the run's. Upper: tail z = 5.5-6.0 against a null minimum of z 2.9-3.0; rank p =
  1/91 (the resolution limit). Gap: fail. Far end: tail z 3.6, but 1 of 90 nulls is more extreme (z 4.0-4.6), rank p 0.022.
- The nulls' tails are heavier than NB: 9-10% of upper-pool and far-end nulls have p < 0.05. With 90 placements, p cannot
  go below 0.011.
- My round-1 statement "the amendment's outcome is not decided by the data" overstated the case. Only the B-matched subset
  flips the far end, and that subset is itself a post-hoc fork. The gap's B_side "pass" does rest on the MoM estimator.

### M4 and the far end
With M1 revised, the far end fails under every full-sample estimator, and M4 (hand-placed tracks) explains it anyway. No change.

## 3. Attack on the verification file

1. **C1 "stars new to the DR4 masks carry +12 +- 15 ... +33 +- 7 at phi1 14-23.5, consistent with zero elsewhere"**: confirmed,
   but read too readily. My round-1 line "stars new to the DR4 masks carry no excess" is false at 14-23.5. There, the new stars
   hold a 4.7-sigma excess, about 5% of the signal, which is what smaller DR4 errors should give. The whole-stream sum near zero
   means a negative contribution elsewhere, near the cluster, where the bands are biased (C2). This new-star excess is the only
   DR4 statistic that is independent of the DR3 window noise: the star set is disjoint from the DR3 in-mask stars. Neither of us
   used it as such. Per window (round-1 numbers): gap -14 (B 72), upper -1.3 (B 20), far end +5 (B 2.8, Poisson p ~ 0.01). See §4.
2. **C2 "whether DR3 or DR4 B is the biased one is NOT settled"**: now settled (§2): DR3. The verification's own number, "DR3-shared
   stars give S = +219 in DR4 vs +107 in DR3", fits this. The same stars give the larger S with the less biased background.
3. **A1 rated "Major"**: the effect is 0.2-0.3 sigma of the relation (§1). It should be minor. The relation's chi2 of 17/3 matters more.
4. **A2 "effect on the fitted sky widths not tested"**: tested here. It is critical for the 18-21 entry. A's text links it to the
   19.5 / 22.5 misfit. It explains (and reverses) 19.5, not 22.5.
5. M1-M4 were not checked. M2 and M1 are revised above.

## 4. New finding

### N1 (MAJOR, VERIFIED). The misfitting end PM knots are fitted to components only 0.06-0.2 mas/yr wide, or to a degenerate one

Evidence (results/plot_data/stream_spline_fit.json, DR3 data vector; my local 1-deg mixture fits, `endslice.py`):

| knot | m +- err (stored) | spline log s at knot | spline logit f | local 1-deg fit |
|---|---|---|---|---|
| pmra -2 | 0.913 +- 0.139 | -1.49 (s = 0.23) | -2.84 (f = 0.055) | -2..-1: m 0.64, s 0.19, f 0.13 (about 31 stars) |
| pmra 28 | 0.141 +- 0.300 | 13.0 +- 12.8 (s unbounded) | -0.66 | 26.5..28: m 0.89, s 0.10, f 0.11 (about 5 stars) |
| pmdec 28 | 0.351 +- 0.093 | -2.80 +- 0.69 (s = 0.06) | -2.08 (f = 0.11) | 26.5..28: diverges |
| pmdec -2 | -0.007 +- 0.044 | -1.26 (s = 0.28) | -4.18 (f = 0.015) | -2..-1: f 0.04 |

At the ends the stream component is 4-30x narrower than at phi1 8-18 (pmdec s 0.34-0.40, pmra s 1.7-1.9 mas/yr), or infinitely
wide (pmra 28). Its fraction is 1.5-13%. In these knots the mean is the position of a clump of a few stars, or it is
unconstrained, and the Hessian error is conditional on that width. The model is measured with a local truncated Gaussian of
free width on many particles (round-1 m1). It cannot reproduce a 5-star clump 0.06 mas/yr wide. The chi2 at these knots
compares two different estimands. Settling test: refit with log s at the end knots tied to the neighbouring knot (or a smooth
prior on log s), and see whether pmdec 28 and pmra -2 move by more than 1 sigma. Alternatively, drop the knots with s or f at
a degenerate value from the data vector.

## 5. An honest DR4 result statement (given C1)

Defensible now:

> In Gaia DR4, with every selection choice frozen from DR3, the omega Cen stream is recovered at phi1 14-26 at the DR3 level.
> 89% of the selected stars are the same, so this is a reproduction of the DR3 measurement, not an independent detection. Once
> each release's background is calibrated on PM-shifted field masks on the same sky, DR3 and DR4 give the same excess in every
> 4-deg bin. The apparent DR4 gains near the cluster came from a background estimate that was biased high in DR3. An excess at
> +2.5..+4.5 deg above the main track (phi1 14-23.5) exceeds all 90 PM-shifted nulls in both releases (p = 1/91, the resolution
> limit). Whether it is a separate branch or a broad envelope of the main stream is not decided. The fixed windows in the gap
> (phi1 6-14) and at the far end (26-30) are not detected under the exploratory amendment. The new information in DR4 is the
> parallax: the selected excess at phi1 14-26 lies 0.057-0.064 mas (stat +-0.005-0.006; about 5 sigma with a 0.010 mas floor)
> above the cluster, consistent with the CMD distances.

Parallax and C1 (VERIFIED arithmetic; the nested-estimator assumption is INFERRED):
- If the DR4 solution contains the DR3 epochs and both are least-squares estimators on nested data, Cov(DR3, DR4) = Var(DR4).
  The error correlation is then sigma4/sigma3 = 0.52 / 0.61 / 0.60 in the three bins (stack errors 0.013/0.009/0.012 vs
  0.026/0.015/0.020). The baseline alone predicts sqrt(34/66) = 0.72. The new-information fraction is 1 - (sigma4/sigma3)^2 =
  0.73 / 0.63 / 0.65.
- The part from the new epochs alone, x_new = (x4/v4 - x3/v3)/(1/v4 - 1/v3), gives stream - cluster = 0.041 +- 0.016, 0.054 +- 0.011
  and 0.105 +- 0.015, a mean of **+0.065 +- 0.008 mas (stat)**. It is consistent with DR4's +0.075 +- 0.006 (raw MS). The DR4 - DR3
  differences under the nested variance are z = -0.2, -2.2, -0.6 (chi2 5.3 for 3 dof).
- Caveats: the zero points of the two releases differ (DR3 raw, no L21 correction, cluster vs stream G and colour). The star sets
  differ by about 10%.
- The parallax is therefore mostly new information, and it survives C1. What it tests is the distance of the population in the
  DR3-chosen windows. It is not a detection of the stream. It covers only phi1 14-26.

What would make a genuinely independent DR4 test:
1. Windows and tracks fixed blind from the models, for example the best-fit spray's track and width predicted for the gap and
   the far end. The models were fitted to the DR3 data vector, but through the global orbit, not the local noise.
   Pre-register them, with the NB-ML s and an NB-tail rank (§2 M1), on 1000+ nulls if possible.
2. The disjoint-star statistic: excess among stars new to the DR4 masks, controlled by band stars new to the DR4 masks. Its
   power is low. The expected new-star excess is about 5% of S: about 5 stars in the gap against sqrt(B) of about 8.5, below 1
   sigma, and about 1 at the far end. It can confirm only where S is large (14-23.5: +33 +- 7). It cannot test the gap.
3. Masks narrowed where DR4 errors dominate: pmdec at G > 19, where e (DR3 0.3-0.6) is >= s_int (0.33-0.46). Report the S/N per
   star in that subset with a pre-registered mask. It still shares the stars, so it is a precision gain, not independence.
4. The parallax as a selection-independent membership test: a mixture fit of the parallax in the gap and far-end windows, with
   the dm prediction fixed. A stream at the predicted parallax vs the band parallax distribution is a test whose noise (63-73%
   new) is mostly independent of DR3.

## 6. Consolidated ranked list: what must change in the claims and in the data vector

1. **Data vector, sky 18-21 window (A2, critical):** the entry depends on how the branch is treated in the background
   (s 1.05 <-> 1.93). Refit 15-24 with a two-component model (or with branch cells removed from the bands), measure the model the
   same way, or drop the window. The current "model too wide at 19.5" is not a result.
2. **Claims, DR4 (C1 + C2):** replace "PASS / the DR4 gain is real in every bin" (JOURNAL 2026-12-03, summary_0/1 plots) with the
   statement in §5. The S/N gains are DR3's background bias. Quote background-calibrated S, with the near-cluster +-20% systematic.
3. **Data vector, end PM knots (N1, major):** pmra -2, pmra 28 and pmdec 28 are fitted with degenerate widths or fractions. Tie
   log s at the ends, or drop those knots, before reading the end misfit as a model failure.
4. **dm relation (side finding, major):** chi2 17.2 / 3 dof. Rescale the bin errors and propagate them to the CMD mask. This
   matters more than A1, which is minor (<= 0.3 sigma of the relation).
5. **Upper-window claim (M2, revised):** "exceeds every null (p = 1/91)" stands. "Branch" is not supported over "envelope", and
   the reverse is also not supported (|Delta lnL| <= 3.2). Word it as an excess of undetermined form.
6. **Next pre-registration (M1):** NB-ML s plus an NB-tail rank, at least 1000 nulls if the claim needs p < 0.001, and windows fixed
   from the models (§5, item 1). The Amendment-1 verdicts stand under this estimator. The gap's B_side "pass" does not.
7. **Withdrawn from round 1:** C2's inference that the background shape biases the pmra -2 knot; "C2 applies with equal force to
   DR4"; M2's Delta lnL = 7.6; "stars new to the DR4 masks carry no excess" (false at 14-23.5).
