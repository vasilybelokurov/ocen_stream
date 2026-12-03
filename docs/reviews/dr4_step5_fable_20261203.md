# DR4 step 5 (fixed windows, parallax, QSO eta) and the tier B non-convergence: review by Fable, 2026-12-03

Scope: `bin/streams/dr4_fixed_windows.py`, `bin/streams/dr4_parallax.py`, `bin/streams/dr4_qso_eta.sql`, their DR4 products,
`results/streams/dr4/iterate_current/`, against `docs/STREAM_DR4_PLAN.md` and `docs/STREAM_DR4_PREREG.md`.
Method: code reading plus numpy checks on the local products (`fixed_windows.json`, `stream_parallax.json`, the iteration
outputs, `gaia_footprint_dr4.npz`). No database query, no file changed, no long run. The check script reused
`dr4_parallax.posterior` and the cached frozen-DR3 CMD masks; it is not in the repository (can be added under
`bin/streams/reviews/` on request).

## Summary

- No claim is available from any of the three windows under the prereg, and the gap is the weakest, not merely "below 11.2":
  with the same-sky nulls' own 10% fractional background scatter its Z falls to 2.3-2.6.
- The gap threshold (11.2) is set entirely by one-sided-band placements. Every sky-offset null in every window is
  one-sided. The only like-for-like nulls are the 20 at offset 0, and offset 0 is not in the prereg's offset list.
- Upper branch and far end exceed all 40 nulls (empirical p < 1/41). The least post-hoc route is a dated amendment with a
  PM-shift-only null set, labelled exploratory; the prereg outcome stays "threshold unavailable, no claim".
- Parallax: stream - cluster = +0.06 mas is the expected size. Against a G-matched cluster (0.190 mas at G 17-20) the
  difference is +0.060 and the three bins agree with the CMD distances within 1 sigma. No bug changes the numbers; the
  result is stable to f, eta, background side and G binning to 3 uas.
- The quoted "10 sigma" is statistical only. With the 0.010 mas floor it is about 5 sigma, and the per-bin errors omit
  2-4 uas of background-KDE noise.
- Non-convergence is caused by a hard null gate sitting at its own noise level combined with an unanchored quadratic fed
  back from 4 points. The per-bin dm values are stable. Fix: anchored relation, fixed bin set, null as a diagnostic.

## Findings, by severity

### 1. Gap: not detected, and the like-for-like nulls do not rescue it (verified)

Evidence from `fixed_windows.json`:

| null subset (gap) | n | band sides | Z_pool min / max | Z_side min / max | fractional (N-B)/B rms, B > 50 |
|---|---|---|---|---|---|
| offset 0 (PM shift only) | 20 | 2 | -5.6 / +3.5 | -3.2 / +2.7 | 0.12 |
| offset -10 | 20 | 1 | -14.8 / +11.2 | same | 0.29 |
| offset +10 | 20 | 1 | -5.5 / +8.3 | same | 0.30 |

Columns: n = placements; band sides = number of off-sky band sides used for B; Z = (N-B)/sqrt(B); last column = rms of the
fractional excess over placements with B > 50.

- The real gap window has N 529, B 421/412, a fractional excess of +26%/+29%. A same-sky null (shift (-6, +3)) has -24%
  (Z_pool -5.6). Background errors of the size of the signal occur on the same sky with the same bands.
- Z = (N-B)/sqrt(B) is not a pivot here: the null scatter is fractional (about 10% two-sided, about 30% one-sided), so Z
  grows as sqrt(B), and null B spans 10-5500 against the real 420. Using var = B + (sB)^2 with s = 0.10 from the offset-0
  nulls, the real gap Z is 2.3 (pool) / 2.6 (side).
- Conclusion: "not detected" is right, for a stronger reason than the 11.2 threshold. The 95% upper limits (148/157) assume
  B is exact; with a 10% background systematic they should be about 40 stars larger.

Recommendation: report the gap as not detected, quote the fractional-scatter-calibrated Z next to the raw one, and widen
the upper limit by the 10% background systematic. Do not present 5.3/5.8 as near-significant.

### 2. Null set: all sky-offset placements are one-sided; the offset-0 nulls are a deviation from the prereg (verified)

- For all four windows every placement at offset -10/+10 has `sides = 1`. A one-sided band extrapolates B across a
  5-14 deg density and PM gradient, so B_pool = B_side exactly and the "both estimators" requirement is vacuous for them.
  Offset-10 gap windows also hold 102,276 stars against 52,707 in the real window (denser, lower-latitude sky).
- The prereg lists sky offsets {-10, +10, +12} only. The script adds offset 0 (`OFFSETS = (0.0, -10.0, 10.0, 12.0)`).
  Under the literal prereg the counts are 40 (gap), 20 (upper), 20 (far end): the threshold is unavailable for all three,
  including the gap. The gap's 60 placements, and therefore its 11.2 threshold, exist only because of the unlisted
  offset-0 nulls. The script's docstring states the offset list but not that it differs from the prereg.
- The offset-0 nulls are nonetheless the only fair ones (same stars in the window, same two-sided bands).

Recommendation: state this deviation in the prereg deviations list. Treat the gap threshold as unavailable under the
literal prereg, with finding 1 as the substantive result.

### 3. The fewer-than-50-nulls problem: least post-hoc remedy

Status under the prereg as written: threshold unavailable, so no claim for the upper branch and far end. That must be the
headline. What the data do show (verified):

| window | N | B pool / side | Z raw | Poisson-exact Z | Z with fractional scatter from offset-0 / offset-10 nulls | null max (40) |
|---|---|---|---|---|---|---|
| upper | 169 | 106 / 102 | 6.1 / 6.7 | 5.6 / 6.1 | 6.0-6.7 / 3.2-3.6 | 3.0 |
| far end | 36 | 16.0 / 16.5 | 5.0 / 4.8 | 4.2 / 4.1 | 4.7 / 3.8-4.0 | 3.5 |
| far end, variant dm | 37 | 16.4 / 16.7 | 5.1 / 5.0 | 4.3 | 4.5 / 4.0-4.1 | 4.2 (pool), 3.3 (side) |

- (N-B)/sqrt(B) overstates the far end: at B = 16 the exact Poisson tail gives 4.1-4.2 sigma, not 5.0.
- The far-end variant's pooled null maximum (4.2, shift (9, 6), offset 0) is within 0.9 of the real Z (5.1). The far end is
  the less secure of the two.

Options, least post-hoc first:

1. No claim (prereg as written). Report Z, the null maximum and "exceeds all 40 nulls, empirical p < 0.024".
2. Dated amendment, written and committed before any new null is computed, declared post hoc: nulls from PM shifts only
   (offset 0, two-sided bands, same stars), on a fixed lattice, for example all (dpmra, dpmdec) on a 1.5 mas/yr grid with
   6 <= |shift| <= 12 and |dpmra| >= 6 (about 100 placements); statistic with variance B + (sB)^2, s taken from the nulls;
   threshold rule unchanged (null maximum for fewer than 1000). Its design uses nothing about the real Z beyond what is
   already known, but the null distributions have been seen, so the result is exploratory, not a pre-registered detection.
3. A hold-out the analysis has not touched: the G 20-20.5 stars in `gaia_footprint_dr4_g205.npz`, same frozen windows.
   Expected S/N is low (tier A found no gain from the extra half magnitude), so it can corroborate but not decide.

I recommend 1 as the stated result and 2 as a clearly labelled supplement. Enlarging the footprint beyond |dphi2| = 15 to
make the offsets fit needs a new database pull and still gives one-sided bands near the edge; not recommended.

Also unresolved by any null: the upper window (lower track +2.5 to +4.5) starts 0.3-0.5 deg above the main sky window
(centre + half-width = 2.4 at phi1 16, 3.0 at phi1 20). An excess there can be the wing of the main stream rather than a
separate branch. A PM-shift null cannot separate these; a cross-stream profile in the PM+CMD selection can.

### 4. Parallax: stream - cluster is physically plausible; the comparison should be G-matched (verified)

Cluster corrected parallax in G slices (20-40 arcmin, |dPM| < 0.7 mas/yr, RUWE < 1.4, AGIS, 3-sigma clipped weighted mean):

| G | n | corrected parallax [mas] | median tentative bias [mas] |
|---|---|---|---|
| 13-15 | 226 | 0.1847 +- 0.0009 | -0.062 |
| 15-16 | 184 | 0.1865 +- 0.0017 | -0.059 |
| 16-17 | 337 | 0.1823 +- 0.0021 | -0.055 |
| 17-18 | 1750 | 0.1880 +- 0.0016 | -0.049 |
| 18-19 | 5201 | 0.1921 +- 0.0016 | -0.043 |
| 19-20 | 8565 | 0.1898 +- 0.0024 | -0.036 |
| 17-20 | 15516 | 0.1900 +- 0.0010 | -0.039 |

- The 0.1862 used in the script is dominated by G < 16 stars (errors 0.015-0.04 mas). The stream sample has median G 18.8
  (5-95%: 17.0-19.9), median bias -0.039. At matched G the cluster is 0.190: a residual G trend of the corrected parallax
  of about +5 uas between G < 17 and G > 17 (4 sigma). A tighter PM cut (0.4) or the outer annulus (30-40 arcmin) gives
  the same trend, so field contamination or crowding near the centre is not the cause.
- Matched difference: 0.2502 - 0.1900 = +0.060 +- 0.006 (stat). Expected from CMD distances, weighting the bins as the
  script does: 0.237 - 0.184 = +0.053 for the prereg values. The stream mean is 13 uas (prereg scale) or 5 uas
  (G-matched scale, 0.245 expected) above expectation: 0.8-2 sigma statistical, under 1 sigma with the 0.010 mas floor.
- Per bin, scaling the expectation to the matched cluster (plx = 0.190 x 10^(-dm/5)):
  DR3 dm (-0.32, -0.53, -0.75): 0.220 / 0.243 / 0.268; DR4 dm fit (-0.23, -0.53, -0.80): 0.211 / 0.243 / 0.275;
  measured 0.218 +- 0.013 / 0.245 +- 0.009 / 0.285 +- 0.012. The 22-26 bin's "+0.025, 2 sigma" becomes +0.010 to +0.017
  (about 1 sigma). The gradient expected from the DR4 dm values is +7.8 uas/deg against the measured +8.5 +- 2.2.
- The prereg expectations (0.213/0.235/0.260, cluster 0.184) must stay the stated comparison; the G-matched and DR4-dm
  versions are post hoc and should be labelled so.

Tests of the other suspected causes (MS sample, corrected parallax; baseline 0.2179 / 0.2447 / 0.2853, mean 0.2502):

| variant | mean [mas] | gradient [uas/deg] |
|---|---|---|
| f + 0.1 / f - 0.1 | 0.2502 / 0.2508 | 8.3 / 8.8 |
| f per G bin | 0.2506 | 8.3 +- 2.4 |
| background from the -dphi2 side only | 0.2508 | 8.7 |
| errors x 1.06 (QSO eta) | 0.2504 | 8.4 +- 2.3 |
| one KDE for all G / two G bins | 0.2535 / 0.2513 | 8.6 / 9.5 |
| stream stars G < 19 only | 0.2473 | 10.0 +- 2.3 |
| stream stars G 19-20 only | 0.279 +- 0.021 | -6.8 +- 7.8 |
| on-off weighted mean, no mixture, per bin | 0.187 +- 0.042, 0.256 +- 0.019, 0.286 +- 0.018 | - |

- Background mis-modelling: spread 3 uas in the mean. The background sample is 3-6 times larger on the -dphi2 side, so
  the pooled KDE is the -dphi2 field while f uses the side-averaged B; the +dphi2 side alone is too sparse to test at 22-26
  (3-13 stars per G bin). Inconsistent in principle, no measurable effect.
- Query truncation (plx - bias) - 3 err < 0.5: the largest value of that quantity among on-window stars is 0.41, and
  2-5% exceed 0.2. A stream star at 0.25 mas is cut only beyond +3 sigma + 0.25 mas, i.e. > 4.8 sigma at the median error
  (0.14 mas) and > 3.5 sigma at 0.5 mas; the implied bias is below 0.5 uas. The cut removes foreground background stars
  equally on and off. Not a cause.
- PM-mask / parallax correlation: mean rho(plx, pmra) = +0.09 to +0.12, rho(plx, pmdec) = +0.04 to +0.10 in the on-window
  samples; the regression of parallax on the PM offset from the track gives +0.002 +- 0.003 (pmra) and -0.015 +- 0.008
  (pmdec) mas per mas/yr; mean PM offsets are +0.13 to +0.24 (pmra) and 0.00 to +0.10 (pmdec) mas/yr. Implied shift
  below 2 uas. Not a cause.

Inferred, not verified: the cluster annulus lies in a crowded field where the tentative bias may be less accurate; the
literature cluster parallax (about 0.19 mas from Gaia EDR3 analyses; UNVERIFIED here, check ADS for Soltis et al. 2021 and
Vasiliev & Baumgardt 2021 before citing) is consistent with either 0.186 or 0.190.

Recommendation: adopt the G-matched cluster value (same G weighting as the stream sample, or the G 17-20 slice) for
stream - cluster and report both; add the DR4-dm expectation next to the prereg one, labelled post hoc.

### 5. Parallax error budget is understated (verified in part)

- The printed significance ("10.0 sigma", "11.6 sigma") uses statistical errors only. With the 0.010 mas floor on the
  difference: 0.060 / hypot(0.006, 0.010) = 5.1 sigma. The stream (b = 34-38 deg) and cluster (b = 15 deg) are 15-25 deg
  apart, so the zero point is shared only on the largest scales; the floor applies to the difference in full.
- Bootstrap of the background KDE sample (40 resamples): sd 4.4 / 2.0 / 1.7 uas per bin, not in the posterior width
  (13.4 / 9.1 / 11.9 uas). f is fixed, with no uncertainty propagated (effect about 1 uas for a 0.1 change in f).
- The gradient error (2.2 uas/deg) omits the correlated systematic over 8 deg (7-8 uas on > 1 deg scales gives about
  1 uas/deg). Gradient versus expectation: (8.5 - 5.9)/2.4 = 1.1 sigma; no tension.
- eta = 1.05-1.06 changes the errors by 3-6% and the values by under 1 uas. Applying it or not does not matter here.

Recommendation: quote stream - cluster as +0.060 +- 0.006 (stat) +- 0.010 (sys), and add the KDE bootstrap term per bin.

### 6. Latent bugs and estimator notes (code reading; none changes the present numbers)

`dr4_parallax.py`
- `posterior`: `pb = np.empty(p.size)` is filled only for G bins that have a KDE (more than 20 background stars). An
  on-window star in a G bin without a KDE gets uninitialised memory as its background density. Not triggered in this run
  (smallest background G-bin count is 26, at 22-26), but 26 is close to the limit. Fix: initialise with NaN and assert
  all finite, or merge sparse G bins.
- KDEs from 26-43 stars (bin 22-26) with the default bandwidth are coarse; the bootstrap term in finding 5 covers it.
- `cluster`: G 13-19 with inverse-variance weights gives a G-weighting unlike the stream's (finding 4).
- The weighted mean over bins and the linear fit treat the bins as independent; the zero-point systematic is common.

`dr4_fixed_windows.py`
- Z ignores the variance of B and the fractional background scatter (findings 1, 3).
- `use` takes the window's median centre to decide whether a band side is inside the footprint; for a window whose
  centre moves by 3.6 deg along phi1 (far end) part of the "used" band can still be cut at the edge. Affects only offset
  nulls, which are one-sided in any case.
- The `np.mean(|b| < 10) > 0.01` rule keeps placements with up to 1% of stars at |b| < 10; the prereg says b > 10.
- Upper window: the lower band (5-14 deg below) includes the upper 0.7 deg of the main stream's sky window, at the real
  PM. B is slightly too high, so the real Z is conservative. Stated in the output notes.
- `upper_limit` and the 20-shift choice are correct as implemented.

`dr4_qso_eta.sql`
- (p84 - p16)/2 of parallax/error includes the intrinsic spread of the zero point over the footprint and any stellar
  contaminants, so eta is an upper bound on the formal-error scale; fine as reported. The corrected medians (+0.7 to
  +4.3 uas) are per G bin and do not test the G < 17 regime where the cluster mean is formed.

### 7. Non-convergence of `stream_iterate`: cause and a principled fix

Evidence (iteration logs and mask files):
- Per-bin dm is stable across rounds (16: -0.33 to -0.17; 20: -0.55 to -0.53; 24: -0.80; changes <= 0.42 inflated sigma)
  although the input relation changed by 0.13-0.22 mag. The dm fit applies no CMD cut; the relation acts only through
  the masks. The measurement has converged; the bookkeeping has not.
- The flipping bins (0 and 20) are the two most significant (10-11 sigma). They are rejected because the null
  significance is 2.2 / 2.2-2.6 with one input relation and 1.4-1.7 / 1.5-2.0 with the other, against a gate at 2.0.
  The gate statistic is the larger of two PM-shifted nulls, each maximised over 51 dm values with A >= 0. For 3-5
  effective dm trials the chance that at least one of 8 bins exceeds 2.0 by noise alone is 0.67-0.84 (0.31 for a single
  trial). The gate fires on noise by construction. In bin 0 the null's best dm is +0.50, the edge of the grid: a
  background-mismatch feature, not a stream-like one, and the edge flag is applied to the real fit only.
- When bins 0 and 20 drop out, the quadratic is fitted to 4 points (1 dof) and gives dm(0) = -0.31 / -0.34, although
  bin 0 measures -0.08 to +0.04 at 10-11 sigma and the cluster defines dm = 0. The script's docstring lists "anchor
  dm(0) = 0" as frozen, but `relation_poly`, which is fed back, is not anchored. The wrong relation near the cluster
  changes the masks, the nulls fall below 2, the bins return: a period-2 cycle of a discontinuous map.
- Even with the same accepted set the tolerances are not met: rounds 1 and 3 have input relations within 0.043 mag, and
  their tracks differ by 0.26 mas/yr in pmra (phi1 15) and 0.25 deg on the sky (phi1 23), against tolerances of 0.05
  and 0.1. The orbit-start masks with 0.05 floors amplify small relation changes; the tolerances are tighter than the
  reproducibility of the track estimate.

Fix (changes the protocol, so it needs approval before use):
1. Feed back a relation that cannot swing: anchored at dm(0) = 0, as the docstring already says (anchored quadratic
   dm = a phi1 + b phi1^2, or the anchored linear form, whose slope moved only between -0.0283 and -0.0313 across all
   four rounds while the quadratic moved 0.13-0.22 mag).
2. Take the hard null gate out of the loop. Fix the bin set once, by the signal criterion alone (significance >= 3, not
   at the grid edge), or freeze it at the round-0 set. Report the null significance as a diagnostic, calibrated on many
   PM shifts (the 20 of step 5) rather than the maximum of two against a fixed 2.0, and apply the edge flag to nulls.
3. Set the track tolerances from the knot uncertainties (for example a change below 1 sigma of the knot error) rather
   than absolute 0.05 mas/yr and 0.1 deg; optionally damp the update (mean of the last two relations).
4. Declare convergence on what enters the data vector: per-bin dm and the knots within their errors.

With 1 and 2 the map is continuous and, given the dm stability above, should settle in two or three rounds; this is an
expectation from the logs, not a tested result. If the protocol is to stay as approved, the stop is correct and DR4 knots
should not be produced.

## What was verified by running code, and what is inferred

Verified (numpy on local products): all numbers in the tables of findings 1, 3, 4 and 5; the one-sided status and counts
of the null placements; the background counts per G bin (no uninitialised density in this run); the track differences
between iteration rounds; the Poisson tail significances.

Inferred from reading code or from general knowledge: the cycle mechanism in finding 7 (consistent with the logs, not
tested by rerunning the iteration); the expected behaviour of the proposed fix; the wing-versus-branch ambiguity of the
upper window; the crowding caveat and the literature value for the cluster parallax (UNVERIFIED).

## Suggested next steps

1. Record the offset-0 deviation and the "unavailable for all three windows under the literal prereg" status; report the
   gap as not detected with the calibrated Z.
2. Decide on the PM-shift-only amendment (option 2 of finding 3) before any further null is computed.
3. Decide on the iteration protocol change (finding 7); rerun only after approval.
