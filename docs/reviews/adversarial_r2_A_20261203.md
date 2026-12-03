# Adversarial audit, round 2, adversary A: code correctness and data provenance (2026-12-03)

Scope as in round 1 (docs/reviews/adversarial_r1_A_20261203.md). The round includes a cross-examination of adversary B
(docs/reviews/adversarial_r1_B_20261203.md) from the code side, end-to-end sizes for A1 and A2, an attack on
docs/reviews/adversarial_r1_verification_20261203.md, and new ground. The repository was read-only. The scratch scripts are
outside the repository (advA/r2/: c2fate, c2err, c2dist, c2why, c1new, a1e2e, a1cmd, a1sky, pmknots, a2, a2model, m2null,
m2range, m3iter). Each one imports the production functions (`stream_dm_fit`, `stream_spline_fit.Model`,
`stream_sky_local.fit/window`, `stream_model_compare.measure/chi2`, `gaia_cmd_mask.CMDMask/dm_of`,
`dr4_fixed_windows.cross_profile`). Each script that changes an input first reproduces the stored product: the dm bins, cmd_pass,
bg_coef, the PM knots, the local sky fits, the best model's chi2 = 165.5, and the Amendment-1 profile. VERIFIED = reproduced by a run; INFERRED = from
reading the code.

## Summary

- **A2 is now critical for one data-vector number (VERIFIED).** Take the upper branch out of the 4-12 deg sky background
  bands and the data width at phi1 18-21 moves from 1.05 +- 0.14 to 1.93 deg (+6.3 sigma); its track moves +2.7 sigma. Both
  sides were rescored, so the model measurement uses the same background. The best model's chi2 then drops from 165.5 to
  139.9 (sky_s 46.9 -> 28.7, sky_c 14.4 -> 6.9). The documented misfit at phi1 18-21 (data narrower than the model) changes
  sign. The size holds for exclusion half-widths of 0.75-2 deg (+5.2 to +6.6 sigma).
- **A1 is minor for the DR3 data vector (VERIFIED, downgraded from major).** Fixing the dm-fit background width changes the
  relation by <= 0.05 mag at phi1 0-24 and 0.10 mag at phi1 28 (extrapolated). It changes 3.7% of CMD passes, but only 61 of
  4069 stars in the sky-fit set. The data vector moves by <= 0.22 sigma (sky) and <= 0.48 sigma (PM knots). This is smaller
  than the non-convergence of the DR3 iteration that produced the masks.
- **C2 (B) is strengthened, and the question of which release is biased is answered: DR3.** With the background from the
  +dphi2 band alone, S at phi1 -2..2 is 241 in DR3 and 240 in DR4. The DR3 -dphi2 band (b ~ 8-17 deg) has an inflated
  in-mask fraction (5.5 per 1000 against 2.9 in DR4; the + side is 2.5 and 2.2). DR4 removes 70% of those DR3 in-mask band
  stars, against 23% in the window. They are faint (median G 19.64) and at low latitude. The CMD error table explains <= 20 of
  the +108.
- **B's C2 inference about the pmra knot at -2 is refuted (VERIFIED).** A one-sided background shape moves it by -0.48 / +0.09
  sigma. Other knots move by up to 1.8 sigma between the two sides (pmra at phi1 8), and pmdec at 18 moves by 1.34 sigma.
- **M1 is reproduced only in part. M2 is weakened.** B's far-end "pass" holds only if the null reference set is also cut to
  the B-matched nulls. The null maxima are set by placements with B = 0.3-0.6 that are built from 1-2 band stars; the code
  treats B as exact. For M2, I measure envelope against branch at Delta lnL = 2.3, not 7.6. A broad Gaussian over the
  PM-shifted background gives Delta lnL >= 6.9 in 10% of the nulls.
- **Verification file.** It is too generous on C1 ("DR4 adds no member set"): its own +33 +- 7 at phi1 14-23.5 contradicts
  that sentence. It leaves A1 at major. It leaves "which B is biased" open, although it can be settled (above).

## 1. Cross-examination of B

### C2: strengthened; the biased release is DR3 (VERIFIED)

Checks, all with frozen DR3 masks, B's 4-deg bins and the production `cmd_pass`:

1. **B's numbers are not an artefact of a different CMD selection.** Recomputing cmd_pass with each error table (scratch
   c2err.py) reproduces B's S exactly (DR3 107/110/19/41/134/206/104; DR4 215/140/68/58/151/227/91). With the error tables
   swapped (DR3 photometry with the DR4 table, and the reverse), S at -2..2 becomes 128 (DR3) and 207 (DR4). The narrower
   DR4 CMD mask (median colour error at G 19.65: 0.062 against 0.085 in DR3) therefore explains about 20 of the +108. Side
   finding: the "frozen DR3 CMD mask" in tier A and the fixed windows is not frozen. Its width comes from the release's
   error table (`gaia_cmd_mask.py:312`). This is minor.
2. **Fate of DR3 in-mask stars in DR4** (c2fate.py; DR4 sample matched by source_id; 97.6% of DR3 sample stars are in the
   DR4 catalogue, 71% in its CMD sample):

| phi1 | region | n (DR3 in-mask) | dropped in DR4 | absent from catalogue | fail DR4 CMD | out of DR4 PM mask |
|---|---|---|---|---|---|---|
| -2..2 | window | 467 | 0.23 | 0.02 | 0.11 | 0.10 |
| -2..2 | band - | 1175 | 0.70 | 0.06 | 0.32 | 0.33 |
| -2..2 | band + | 160 | 0.44 | 0.03 | 0.23 | 0.19 |
| 6..10 | window / band - / band + | 320 / 946 / 243 | 0.28 / 0.51 / 0.42 | | | |
| 14..18 | window / band - / band + | 385 / 1038 / 257 | 0.27 / 0.49 / 0.34 | | | |

   The parallax cut plays no part (no dropped star lies near the DR3 cut). The -dphi2 band loses stars to both the CMD and
   the PMs. At -2..2 its dropped in-mask stars have median G 19.64 and b 11.6, against G 18.93 and b 12.6 for the kept ones.
   The drop rate rises away from omega Cen (0.64 at 2-4 deg, 0.87 at 9-20 deg), so cluster crowding is not the cause; the
   low-latitude field is.
3. **The side-resolved backgrounds** (c2dist.py) decide between the releases:

| phi1 | DR3 in-mask fraction -/+ (per 1000) | DR4 -/+ | S side-avg DR3 / DR4 | S from + side only DR3 / DR4 |
|---|---|---|---|---|
| -2..2 | 5.5 / 2.5 | 2.9 / 2.2 | 107 / 215 | 241 / 240 |
| 2..6 | 4.9 / 4.4 | 3.4 / 3.5 | 110 / 140 | 123 / 138 |
| 6..10 | 8.5 / 7.4 | 6.4 / 6.3 | 19 / 68 | 40 / 68 |
| 10..14 | 13.1 / 10.4 | 10.2 / 8.8 | 41 / 58 | 77 / 74 |

   The + side gives the same S in both releases at -2..2 and 10..14. DR4 also makes the two sides agree. The DR3 side-average
   is therefore biased high in B near the cluster, through spurious faint low-latitude in-mask stars on the - side. The DR3
   near-cluster S (and Z) are underestimates. The DR4 "gain" there is a correction of the DR3 background, not new signal; B's
   reading holds.
4. **Consequence for the DR3 data vector: the PM background shape** (pmknots.py; knots fixed at the stored positions; the
   production refit reproduces the stored values to 0.00 sigma). Each b(v|phi1) is built from one band only, and each result
   is given as (m - stored)/error:

| knot (phi1) | pmra -2 | 0.5 | 2.4 | 8 | 18 | 28 | pmdec -2 | 8 | 18 | 25.5 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| + band only (2,852 / 6,092 stars) | -0.48 | -0.53 | -0.35 | -0.84 | +0.89 | -0.71 | -0.01 | +0.39 | +1.34 | -0.17 | +0.30 |
| - band only | +0.09 | +0.27 | +0.14 | +0.98 | +0.22 | +0.29 | -0.01 | -0.02 | -0.17 | +0.13 | -0.13 |

   The misfitting end knot pmra -2 (0.913 +- 0.139) is stable to <= 0.5 sigma. B's INFERRED "background shape biases the
   pmra -2 knot" is refuted. The background-shape systematic reaches 1.8 sigma between the sides at pmra 8 (0.41 mas/yr) and
   1.3 sigma at pmdec 18. These knots carry errors that leave this systematic out (M3).

### C1: one sub-claim is wrong (VERIFIED)

c1new.py, using B's own dumps. Stars new to the DR4 masks carry S = +33.0 +- 7.4 in the main window at phi1 14-23.5
(+37.8 with the + side only). That is 7.7% of the 429 there. The near-zero total (+12 +- 15) comes from cancellation: -14.5
+- 8.7 in the gap 6-14 and +4 +- 8 at -2..6. B's sentences "Stars new to the DR4 masks carry no excess" and "DR4 adds no
member set" are therefore false where the stream is strong. The rest of C1 (89% shared stars; DR3-placed windows; the tier A
rule has no power) stands. Side result (INFERRED, low weight): if the gap excess were stream-like, new DR4 members there
would add about +9 (7.7% of 117). The observed -14.5 +- 8.7 is about 2.7 sigma below that.

### M1: reproduced in part (VERIFIED against the production json)

Recomputed from results/plot_data/dr4/fixed_windows_amend1.json (the stored s and Z' reproduce exactly). The B-matched s values
reproduce: 0.111 gap side, 0.069 upper pool, 0.229 / 0.246 far end, against B's 0.25. The verdict reversal at the far end
needs a second choice that B does not state. The real Z' must be compared with the maximum over the B-matched subset only
(2.76 / 2.74; p resolution 1/35 or 1/36), not over all 90 nulls. Over all 90 nulls, the frozen far end still fails with every
s (3.70 against 4.87 B-matched; 4.60 against 4.97 for B >= 10). The variant far end passes with every alternative s.

Code-side root cause (`dr4_fixed_windows.py:143-145, 171-173`). The null maxima at the far end are set by placements with
B_pool = 0.56 and 0.35 (floored to 1) and N = 6. B_pool is built from about 1-2 band in-mask stars (B = n_band_inmask x
window / band stars). Neither Z nor Z' carries the variance of B itself, about B^2/n_band_inmask. That term, not a fractional
systematic, dominates the method-of-moments s at the far end (0.61). Severity: major for the amendment's far-end verdict.
Minimal fix: Z = (N - B)/sqrt(B + B^2/n_b + s^2 B^2) with n_b stored per placement, or a conditional binomial test of the
window against the band in-mask counts. The test: the far-end null distribution should lose its B < 1 tail, and the
Shapiro p should rise.

### M2: weakened (VERIFIED, production profile)

m2null.py and m2range.py rebuild the profile with `dr4_fixed_windows.cross_profile`; it equals the stored json bin for bin.
The fits are Poisson, with a free background scale and a core of sigma 0.2-1.2 deg at |v| < 1.5:
- On B's range (-6 < v < 8): core + broad (sigma 1-3 deg) beats core + narrow branch (centre 2.5-4.5, sigma 0.2-0.8) by
  Delta lnL = 2.3, not 7.6. On the full profile (-10..11) the margin is 1.9. Both extra components improve on the core alone
  by 10-13.
- Leave-one-out on the 90 PM-shifted masks (each null as "real", the other 89 scaled as background): one broad Gaussian
  improves on the background by Delta lnL median 1.0, 90th percentile 6.9, maximum 16.1. The real broad component (12.1)
  is exceeded by 2% of the nulls.

So the real excess beyond the core is significant (p ~ 0.02 against the shifted-mask background). It cannot be split into
"envelope" and "branch" at this background accuracy: the shifted-mask background alone produces broad structures of this
size in 10% of cases. B's preference for an envelope is not supported at the claimed strength. B's per-slice test is still
the right next step.

### M3: strengthened for DR3 (VERIFIED)

The DR3 iteration (results/streams/iterate_current/summary.txt) did NOT converge. The production masks are iter 3. The
production CMD relation is the iter-2 output; a fresh dm fit with the production masks gives a relation 0.03-0.08 mag away,
and the accepted set flips at phi1 28. Between iterations the frozen pmra track moved by up to 0.54 mas/yr at phi1 -1 and
0.33 at phi1 27. These are the end-knot locations, where the knot errors are 0.139 and 0.30.

Refit of the absolute knot values (frozen track + m), at the stored knots, with the masks and CMD relation of earlier
iterations (m3iter.py), in units of the knot errors:

| masks of | pmra -2 | 0.5 | 2.4 | 8 | 18 | 28 | pmdec -2 | 8 | 18 | 25.5 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| iter 1 | -0.54 | +0.15 | -0.09 | -0.50 | +0.29 | +0.35 | +0.20 | -0.26 | -0.23 | +1.18 | -0.56 |
| iter 2 | -1.05 | -0.42 | +0.43 | -0.72 | +0.33 | +0.31 | +0.08 | +0.10 | -0.38 | +1.02 | -0.20 |

The choice of iteration moves the misfitting pmra -2 knot by 1.05 sigma and pmdec 25.5 by 1.0-1.2 sigma. Together with the
background-side systematic (up to 1.8 sigma; C2 item 4), the DR3 knot errors miss a procedure term of about 1 sigma at these
knots. This is B's M3, now VERIFIED for DR3. It does not by itself explain a chi2 of about 50 per PM component (5-6 knots),
but it is of the same order as the end-knot residuals.

### M4: direction right, size an upper bound (INFERRED)

`lee.py` maximises each null's Z over 35 constant mask-centre offsets and compares that with the real Z at a fixed offset.
The real tracks came from a global fit over phi1 -2..28 anchored to the hand marks; they were not maximised in each window.
The "fraction of nulls >= real" is therefore an upper bound on the look-elsewhere penalty. The comparison that matches the
procedure is the real Z maximised over the same 35 offsets (B prints it as real_max but does not report it). No code defect.

## 2. A1 and A2 end to end

### A1 (dm-fit background width): minor for DR3 (VERIFIED)

a1e2e.py reruns all 8 bins with the production acceptance rule (sig >= 3, null < 2, no edge). In the fixed version, the band
quadratic is integrated over +-hw(phi1) on 41 phi1 points per bin. Same accepted set (4-24).

| phi1 | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 |
|---|---|---|---|---|---|---|---|---|
| relation, production dm fit | -0.067 | -0.020 | -0.042 | -0.134 | -0.296 | -0.527 | -0.828 | -1.198 |
| relation, fixed background | -0.021 | -0.017 | -0.066 | -0.168 | -0.321 | -0.527 | -0.786 | -1.097 |
| relation in the CMD mask (iter-2 output) | -0.067 | -0.047 | -0.084 | -0.178 | -0.328 | -0.535 | -0.799 | -1.120 |

Units: mag relative to the cluster. Per-bin dm errors are 0.03-0.15 mag. The change is <= 0.05 mag at phi1 0-24, about the
size of the iteration's non-convergence (0.04-0.06 mag per iteration).

Effect on the selection and the data vector (a1cmd.py, a1sky.py, pmknots.py; CMD-pass recomputed without writing caches,
matching the production cache with 0 differences):
- CMD-pass at phi1 -2..28 changes for 64,429 stars (3.7%). The sky-fit set (both PM masks, |v| < 6) changes for 61 of 4069.
- Local sky fits: |dc|, |ds| <= 0.22 sigma in all kept windows. Switching to the production dm-fit relation (the next
  iteration) moves them by up to 0.30 sigma.
- PM knots at fixed knots: <= 0.48 sigma (pmra 0.5), <= 0.33 sigma (pmdec -2).

The fix is still right (one line), but it does not change the DR3 data vector beyond its procedure scatter. The DR4 case
(median half-width 3.0 against a mean of 2.14 at phi1 10-14) was not refitted.

### A2 (upper branch inside the sky background bands): critical for sky_s at 18-21 (VERIFIED)

a2.py refits the background quadratic per 0.5-deg row with the cells |y - v_branch| < 1.25 removed from the 4-12 deg bands
(marked upper track). It keeps the 3-row smoothing and recomputes lam_b. The production bg_coef is reproduced exactly when
nothing is removed. Then `stream_sky_local.fit` runs on each window:

| window | stored c, s (errors) | branch-cleared c, s | dc/err, ds/err | r [stars/deg] |
|---|---|---|---|---|
| 0-12 (4 windows) | unchanged | unchanged | 0.00 | unchanged |
| 12-15 | +1.43, 1.74 (0.30, 0.24) | +1.43, 1.74 | 0.00, -0.01 | 49 |
| 15-18 | +1.42, 2.02 (0.27, 0.22) | +1.42, 2.09 | 0.00, +0.32 | 67 -> 74 |
| 18-21 | +0.05, 1.05 (0.12, 0.14) | +0.38, 1.93 | +2.70, +6.33 | 60 -> 83 |
| 21-24 | +0.20, 1.25 (0.18, 0.17) | +0.20, 1.31 | -0.03, +0.37 | 37 -> 40 |

Exclusion half-width 0.75 / 2.0 deg: 18-21 ds = +5.15 / +6.58 sigma, dc = +2.03 / +2.88 sigma.

Rescoring the best model (a2model.py; results/streams/fitknot_20261025/runs/final_c0_2.npz) uses the same cleared background
in the model's Asimov fits. The production chi2 is reproduced exactly (seed 3):

| measurement seed | production chi2 (sky_c, sky_s, pmra, pmdec; total) | branch-cleared |
|---|---|---|
| 3 | 14.4, 46.9, 48.4, 55.9; 165.5 | 6.9, 28.7, 48.4, 55.9; 139.9 |
| 4 | 14.4, 45.8, 48.0, 56.6; 164.8 | 6.9, 28.1, 48.0, 56.6; 139.6 |

The model's widths do not move (18-21: 1.61 in both). Its lam_true contains the same additive background, so the Asimov fit
returns its own stream. The data's width moves because, in production, part of the branch is absorbed by the inflated
background. This is the data-model asymmetry predicted in round 1, now measured. With the branch cleared, the data at 18-21
are wider than the model (1.93 against 1.61), not narrower (1.05). The "remaining misfits" bullet of docs/index.md and the
width diagnostics built on this window should be re-examined.

Before adoption, plot the data-minus-background maps at phi1 15-24 for both backgrounds.
The cleared quadratic loses band cells next to the window at v 4-6.5, so its curvature should be checked against the data.
The choice of background is a data-model decision for the user; this review only measures it.

Minimal fix (proposal): clear the branch cells from the band fit in `stream_spline_fit.load` (`stream_spline_fit.py:105-107`),
then regenerate stream_sky_local_nostrip.json and results/gpu/score_inputs.npz. Alternatively, keep the production bands and
remove the same branch strip from the data and from the model particles (the existing `--strip` machinery), so both sides
match. The test: data and model rescored with each choice, with the 18-21 width and its residual map shown.

## 3. Attack on the verification file

- **C1 "CONFIRMED independently": too generous.** The file's own number (+33 +- 7 from stars new to the DR4 masks at phi1
  14-23.5, 4.5 sigma) refutes B's statements "DR4 adds no member set" and "Stars new to the DR4 masks carry no excess".
  Only the core of C1 is confirmed: shared stars, DR3-chosen windows, and no power in the tier A rule.
- **C2 "Whether DR3 or DR4 B is the biased one is NOT settled": can be settled.** The + side alone gives 241 / 240 at -2..2.
  The DR3 -dphi2 band has spurious faint low-b in-mask stars (section 1). DR3 is the biased release.
- **A1 "MECHANISM CONFIRMED", carried as major.** It should be minor for the DR3 data vector (<= 0.48 sigma end to end). My
  round-1 severity was too high.
- **A2 "effect on the fitted sky widths not tested".** Tested now: +6.3 sigma at 18-21, Delta chi2 = -25.6 on the best model.
  Raise it to critical.
- **A4 "staleness not reproduced".** The production DR4 frozen-mask cache and a fresh recompute with the current DR4 error
  table differ for 1,073 stars at phi1 -2..30 (c2err.py). The effect on S is <= 1 star per bin. The cache-key defect stands;
  its numerical effect is negligible.
- **M1-M4 "NOT YET CHECKED".** See section 1: M1 is in part an artefact of the reference set, M2 is weakened, M3 is
  strengthened, and M4 is an upper bound.

## 4. New ground

- **Covariances (VERIFIED, no defect).** The PM knot blocks are well conditioned (condition numbers 27 and 14; no negative
  eigenvalues; symmetric). The largest correlations are -0.58 (pmra 18/28) and -0.61 (pmdec -2/8).
- **Bootstrap model errors (VERIFIED, no defect).** For the best model they are 3-21% of the data errors. The noise of an
  NBOOT = 8 sd therefore changes chi2 by < 1%. Changing the measurement seed (3 -> 4) changes the total by 0.7.
- **JAX vs NumPy score.** This was already tested in results/plot_data/gpu_score_check.json (|dchi2| <= 0.15 with a common
  bank). Note: the CPU rescoring (rng seed 3) and the GPU (bank) differ by measurement noise of about 2 in chi2
  (final_a12.5_0: 166.9 against 169.2). That is small against the 25.6 of A2. Not repeated.
- **Area map and sky windows (INFERRED, minor).** A = counts / robust quadratic, clipped at 1. With about 1,400 stars per cell,
  the clip biases A low by about 1% (-0.4 x 2.7%). This scales r only, not c or s. The per-star term correctly leaves out A
  (it is a constant in log lam).
- **GC masks and the parallax cut in the model measurement (INFERRED, negligible).** Model particles are not GC-masked, but
  the sky Asimov histogram is multiplied by Ag, which carries the holes. The PM knots are unaffected (round 1). The data's cut
  parallax - 3 sigma < 0.5 mas would remove a 5.4 kpc particle (0.185 mas) only at > 0.3 mas above its true value plus 3
  sigma. It is not needed on the model side.
- **DR3 provenance: the production CMD relation is the iter-2 output, the production masks are iter 3** (iter3 == production
  stream_masks.json, verified). They are consistent as a pair (the iter-3 masks were built with the iter-2 relation). The
  stored stream_dm_fit.json is the iter-3 output and is not the relation in use. Anyone reading stream_dm_fit.json as "the
  relation" gets a different curve (up to 0.08 mag). Minor; the file should say so.

## Fixes needed before the DR3 data vector or any DR4 product is used (priority order)

1. **A2 (critical, DR3 data vector).** Decide on the branch in the sky background bands, and treat data and model the same
   way (clear the branch cells from the band fit, or strip it from both). Regenerate stream_sky_local_nostrip.json and
   results/gpu/score_inputs.npz, and rescore. Test: the 18-21 width and chi2 for both choices, with residual maps.
2. **A3 (major, latent).** Make stream_sky_local.py, stream_model_compare.py and gpu_score_export.py release-aware (`rp()`), or
   make them refuse REL != dr3. Test: a dr4 dry run writes nothing under results/plot_data/ or results/gpu/ top level.
3. **C2 / M3 (major, both releases).** Give the PM knot errors a background-shape term (one-sided b(v) refits move knots by
   up to 1.8 sigma), or report the knots with a one-sided variant. Do not quote any S/N at phi1 < 14 from the DR3
   side-averaged background (biased high B on the -dphi2 side). Test: the knots and S from each side, tabulated against their
   errors.
4. **M1 / B-noise (major, DR4 Amendment 1).** Propagate the variance of B (B^2/n_band_inmask) into Z and Z', or use a
   conditional binomial test. Fix the reference-set rule before rerunning, in a dated amendment. Test: the far-end null
   distribution without its B < 1 tail.
5. **C1 wording (major, DR4 claims).** State that DR4 re-measures DR3 on shared stars, and that stars new to the DR4 masks add
   +33 +- 7 at phi1 14-23.5 and none in the gap.
6. **A4 (minor).** Put the hashes of the error table and the dered cache into the cmd_pass cache key, and delete the stale DR4
   cache. Note that the "frozen" DR3 CMD mask takes its width from the release's error table (about 20 stars of S at -2..2).
7. **A1 (minor).** Integrate the dm-fit background over +-hw(phi1) (`stream_dm_fit.py:70-77`; same construct at
   `stream_spline_fit.py:148-149`). Test: the a1e2e table above.
8. **A5, A6 (minor).** The DR4 orbit-start self-comparison and the anchq log relation string (round 1); label
   stream_dm_fit.json as the iter-3 output, not the relation in use.
