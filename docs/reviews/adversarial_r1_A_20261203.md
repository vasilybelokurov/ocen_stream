# Adversarial audit, round 1, adversary A: code correctness and data provenance (2026-12-03)

Scope: the chain that ends in the fitted Gaia DR3 data vector (footprint query, release switch, GC masks, dereddening, CMD mask and
cmd_pass cache, stream masks, dm fit, iteration, PM spline knots, local sky fits, model measurement in stream_model_compare and
jaxscore, GPU score export), and the new DR4 scripts. Repository read-only; checks run on local products in `results/`, scratch
scripts outside the repository. VERIFIED = reproduced by a run; INFERRED = from reading the code.

## Summary

- No critical defect found in the DR3 data vector as stored: its PM knots, sky windows and GPU score inputs reproduce exactly from
  the current frozen inputs, and the DR4 refactor leaves the DR3 code paths and cmd_pass output bit-identical.
- Major (VERIFIED): `stream_dm_fit.hess_on_bg` integrates the background over +-median(half-width) of the on-window stars, not over
  the actual window +-hw(phi1). In DR3 this mis-scales B by +12% (phi1 10-14) and -20% (22-26) and moves dm by up to 0.08 mag. The
  dm relation sets the CMD mask, which selects every star in the data vector.
- Major (INFERRED, numbers measured): the fixed sky background bands (4-12 deg) contain the upper branch, about 70 stars inside
  |v| < 6 at phi1 15-23. In the data these stars are absorbed into the background. In the Asimov model they are counted as stream.
- Major (latent, INFERRED): `stream_sky_local.py`, `stream_model_compare.py` and `gpu_score_export.py` do not use the release switch.
  Run with OCEN_RELEASE=dr4, they would overwrite DR3 data-vector inputs and mix DR3 knots with DR4 masks and errors.
- Minor (VERIFIED): the cmd_pass cache key leaves out the photometric-error table, so one DR4 cache is stale (1,849 stars). The DR4
  orbit-start mask run compares its output with itself and reports PASS. The anchq iteration log prints the wrong input relation.
  The model's end-knot PM fits use particles outside the data's phi1 range (0.1-0.6 sigma).

## Findings, ranked

### 1. MAJOR, VERIFIED: dm-fit background integrated over the wrong window width
`bin/streams/stream_dm_fit.py:70-77`. The on-window stars are selected with the per-star half-width |y| < hw(phi1), but the background
is the band quadratic integrated over +-h, where h = median(hw[on]). The half-width varies inside a 4-deg bin wherever the fitted
sky width changes (clip(2 s, 1, 3), and 3 where the bin is not fitted). The median of the on-window stars is weighted towards the
wider part of the bin and is unstable when the distribution is bimodal.

Reproduction (scratch `c9.py`): the code path reproduces the stored DR3 `stream_dm_fit.json` exactly (dm and significance). The
fixed version integrates the same pooled band quadratic over +-hw(u) on 41 phi1 points per bin.

| phi1 bin | h (median) | B code / B window-integrated | dm code -> fixed | significance code -> fixed |
|---|---|---|---|---|
| 10-14 | 2.71 | 680 / 606 (+12%) | +0.00 -> -0.08 | 4.8 -> 5.9 |
| 14-18 | 2.30 | 490 / 484 (+1%) | -0.09 -> -0.09 | 5.0 -> 5.1 |
| 18-22 | 2.25 | 255 / 246 (+4%) | -0.57 -> -0.57 | 11.9 -> 12.3 |
| 22-26 | 1.82 | 65 / 81 (-20%) | -0.70 -> -0.66 | 10.0 -> 8.9 |

Columns: B = background counts on the bin's domain; dm in mag relative to the cluster; significance = sqrt(2 Delta lnL) of the amplitude.

All four bins are accepted, so the shifts (at most 0.08 mag, below 1 sigma) pass into `relation_poly`, then `gaia_cmd_mask.json`,
then cmd_pass, which selects every star in the masks and the data vector. In the DR4 sky window the star-weighted median at
phi1 10-14 is 3.0 against a mean half-width of 2.14, an estimated +40% in B (not refitted). Fix: integrate B over +-hw(u) per phi1
sub-bin, as in the test. The same median-h construct is in `stream_spline_fit.py:148-149` (EXTENDED PM background, 1-deg rows, where
the effect is smaller) and in the display background `stream_model_compare.py:179`.

### 2. MAJOR, INFERRED (numbers measured): the upper branch sits in the fixed sky background bands, so data and model see it differently
`bin/streams/stream_spline_fit.py:105-111`: the background bands are 4 <= |y| <= 12 deg from the window centre. They are not cleared
of the upper branch, which lies at v = +3.7 to +5.3 at phi1 18-23, inside both the bands and the +-6 fit window (`--nohole`). The
background quadratic per 0.5-deg row, refitted with the branch cells (|y - v_branch| < 1.25) left out (scratch `c5.py`), changes
the background inside |v| < 6 by +5 to +22 stars per row at phi1 17-21. Summed over phi1 15-23 the change is +69 stars, about
10-15% of the stream counts there (r x 3 deg = 202 / 180 / 111 in windows 15-18 / 18-21 / 21-24). Individual rows scatter by
about +-5.

Consequence: in the data (`stream_sky_local.nll`), branch stars at v ~ 4-5 are partly explained by the inflated fixed background. In
the model (`stream_model_compare.Obs.sky:86`, `jaxscore.sky:85`), lam_true = the same inflated lb plus the full model particle
density, so the model's branch is fitted as stream. This asymmetry pushes the model's local width up relative to the data at
19.5 / 22.5, where the known misfit is (model 1.55 against data 1.05 / 1.25; JOURNAL 2026-11-01). It is not yet shown to explain
that misfit. Test: refit the windows at 15-24 with the branch cells masked from the band fit, then rescore the best model.

### 3. MAJOR (latent), INFERRED: the score and sky-window scripts ignore OCEN_RELEASE
- `stream_sky_local.py:107,112,146,153,175`, `stream_model_compare.py:38,144,158,227,248` and `gpu_score_export.py:18` use hard-coded
  `ROOT/"results/plot_data"`, `plots` and `results/gpu` paths.
- Their inputs follow the release: `SF.load` and `SF.sky_tracks` use `rp()`, and `cmd_pass` and `catalogue()` follow OCEN_RELEASE.
- Under `OCEN_RELEASE=dr4`, `stream_sky_local.py` would write DR4 windows over the DR3 `results/plot_data/stream_sky_local_nostrip.json`,
  which is a data-vector input.
- `gpu_score_export.py` would overwrite the published `results/gpu/score_inputs.npz`.
- `stream_model_compare.data_vector()` would pair the DR3 PM knots and covariance with DR4 masks, error tables and area maps.

The only guard is accidental: `SF.sky_tracks()` raises KeyError while the DR4 `stream_spline_fit.json` lacks `dphi2_sky_final`. The
JOURNAL's list of release-aware scripts (2026-12-03) correctly omits these three. Fix: use `rp()` throughout, or refuse to run
unless REL == "dr3".

### 4. MINOR, VERIFIED: the cmd_pass cache key leaves out two of its inputs; one DR4 cache is stale
`gaia_cmd_mask.py:303-312`: the key hashes the mask json and the catalogue's source_id. It does not include the dereddening cache or
`gaia_cmd_mask_errors.npz`.

What happened in DR4:
- `dr4_tier_a.prepare()` built the errors table up to G 20.5 (on the then-primary G < 20.5 file).
- The frozen-mask cache `gaia_cmd_pass_k2_gb17_2fa71ce6eb5d_89f3cbf9cdc6.npy` was written at 12:24.
- `gaia_cmd_mask.main` (DR4, 12:31) then overwrote the errors table with bins up to G 20.0.

Recomputing from the current files (scratch `c6.py`) gives 2,316,038 passes; the cache holds 2,317,887. The 1,849 differing stars
all have G 19.95-20.0, and 54 of them lie at phi1 14-26, |dphi2| < 4. With tier-A-style errors the cache is reproduced exactly (0
differences). This cache is used by tier A, the fixed windows, the parallax and the summary maps. Deleting the caches would change
those numbers slightly. The DR4 iteration caches were built with the later table, so the frozen and re-derived DR4 selections use
different error tables. Fix: add hashes of the errors npz and the dered cache to the key.

Related, latent: `gaia_cmd_excess.py:90-91` loads an existing dered cache without the source_id assert that `cmd_pass`,
`gaia_cmd_mask.main` and `stream_dm_fit.load` make.

### 5. MINOR, VERIFIED: the DR4 orbit-start run compares itself with itself
`stream_masks.py:66-70,473,567-574`. In DR4 the orbit start is the default, so OSTART is True but SUF is empty. The run writes
`stream_masks.json`, then `compare_default()` reads the same file back as the "default". Every DR4 iteration log has "max
|free - default| 0.00 mas/yr; PASS" for pmra and pmdec (`results/streams/dr4/iterate_current_anchq/iter*/stream_masks.log`). The run
also overwrote `plots/dr4/stream_masks_vs_default.png` with this self-comparison. Do not cite it.

### 6. MINOR, VERIFIED: the anchq iteration log misreports the input relation
`stream_iterate.py:64` prints `rel.get('coef', [rel.get('slope', 0.)])`. The anchored-quadratic relation fed back has only `a` and
`b`, so `results/streams/dr4/iterate_current_anchq.log` shows "relation in [0.0]" for iterations 1-5. The relation actually applied
is correct (`dm_of` reads `a` and `b`; the current DR4 json holds a = -0.00339, b = -0.00118).

### 7. MINOR, VERIFIED: the model's end-knot PM fits use particles outside the data's phi1 range
The data PM spline uses stars at -2 <= phi1 < 28 only (`stream_spline_fit.py:78`). The model fits +-1.5 deg about each knot with no
range cut (`stream_model_compare.py:101-103`, `jaxscore.py:115,129`), so the -2 and 28 knots use particles at -3.5..-2 and 28..29.5.

Effect on final_a12.5_0 (scratch `c2.py`), model with the data's range imposed:

| knot | as measured | with the data's range | data error |
|---|---|---|---|
| pmra -2 | 0.989 | 1.074 | 0.139 |
| pmra 28 | 1.585 | 1.475 | 0.30 |
| pmdec -2 | -0.235 | -0.249 | 0.044 |
| pmdec 28 | -0.335 | -0.356 | 0.093 |

Units: mas/yr relative to the frozen track. The shifts are 0.1-0.6 sigma, at the knots where the misfit sits; they do not explain it.

### 8. MINOR (latent), INFERRED
- `stream_masks.py:159`: `fit_pm` floors log s at FLOOR["pmdec"] for pmra as well. This is harmless while the two floors are equal
  (0.15 in DR3, 0.05 in DR4).
- `stream_dm_fit.py:144`: with `--fixed-bins`, a bin is accepted even when its dm sits at the grid edge. This did not happen in the
  DR4 anchq rounds: no accepted bin had `all_edge`.

## Attacks tried that found nothing (do not repeat)
- DR3 regression: cmd_pass through the refactored code is bit-identical to the pre-refactor cache (2,863,407 stars).
- DR3 regression: the diff of all pipeline scripts since 8d09536~1 contains only `rp()`/`catalogue()` substitutions and branches gated on
  DR4 or on flags. DR3 product timestamps are unchanged (Oct 23-25).
- Provenance: the PM spline star counts (pmra 3906, pmdec 7697) and all 8 sky windows (n and slope g) reproduce exactly from the
  current `stream_masks.json`, cmd_pass and footprint files.
- `results/gpu/score_inputs.npz`: all `D_*` arrays, PM tracks, widths and sky window equal `data_vector()` and `stream_masks.json`.
- The footprint (l -74.7..-0.4, b 8.0..45.6) lies inside the tile grid, so the tiles lose no area.
- DR4 catalogue: source_id unique; dered cache aligned; no NaN in pmra, parallax or pmra_error; the 360k NaN bp_rp are excluded by
  isfinite(c0).
- DR3 vs DR4 l,b (Gaia vs astropy Galactic): the differences are at the mas level.
- GC masks applied to model particles: omega Cen projects to phi1 0, dphi2 -8.2, outside the +-3 window, so the PM knots are unchanged.
- DR4 dm-fit template with SIF-CF stars (origin 2): there are none in the 20-40' annulus (46,900 AGIS), so the missing filter in
  `stream_dm_fit.load` does not matter.
- jaxscore vs `stream_model_compare`, checked for consistency: histogram edges, `gaussian_filter` (mode reflect = symmetric pad,
  truncate 4), error-rank draw, Poisson bootstrap vs np.repeat, the chi2 1e3 penalty, NaN handling, the age cut (700 everywhere).
- `Model.cov`: the m block is first in theta, and values at the knots equal theta (cardinal basis), so `cov[:n,:n]` is the right
  marginal.
- `stream_sky_local.fit`: the Jacobian for (c, s, r) is correct.
- GC catalogue RH is in pc (e.g. NGC 6397 2.17 at 2.48 kpc), as the mask formula assumes.
- `pm_ra_cosdec` convention: consistent between `frames.observables` and Gaia pmra.
- Array alignment of cmd_pass against `load()` after GC masking: consistent order in stream_masks, xsel_marked, spline_fit and
  stream_spline_plot.
- `dr4_qso_eta.sql`: the footprint parallax cut truncates QSOs only beyond ~4 sigma, so the 16-84% widths are unaffected; NULL bias
  is excluded by the AGIS filter.
