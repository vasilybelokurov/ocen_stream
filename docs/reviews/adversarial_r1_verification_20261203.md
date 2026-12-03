# Adversarial audit, round 1: verification by the main session (2026-12-03)

Each round-1 finding checked against the code or by an independent computation. Verdicts: CONFIRMED (reproduced or exact code
reading), MECHANISM CONFIRMED (code reading confirms the mechanism; size not reproduced), NOT YET CHECKED.

## Adversary A (docs/reviews/adversarial_r1_A_20261203.md)
- A1 dm-fit background over +-median(hw): MECHANISM CONFIRMED (bin/streams/stream_dm_fit.py:70-77: on = |yv| < hw per star,
  background integrated over yy in [-h, h], h = median(hw[on])). Same construct in bin/streams/stream_spline_fit.py:148.
  Size (+12% / -20% in B; dm 0.00 -> -0.08, -0.70 -> -0.66) not reproduced by me.
- A2 upper branch inside the fixed sky background bands (|y| 4-12, stream_spline_fit.py:105): MECHANISM CONFIRMED; +69 stars
  not reproduced; effect on the fitted sky widths not tested.
- A3 stream_sky_local.py, stream_model_compare.py, gpu_score_export.py write/read fixed DR3 paths (ROOT/"results/...") under
  OCEN_RELEASE=dr4: CONFIRMED (lines 107/112/153; 38/144; 18). Latent (not run under dr4 yet).
- A4 cmd_pass cache key omits the error table: CONFIRMED by reading (tag = k, g_bright, json hash, catalogue hash).
  Staleness of 1,849 stars not reproduced.
- A5-A8: NOT YET CHECKED (minor).

## Adversary B (docs/reviews/adversarial_r1_B_20261203.md)
- C1 DR4 re-measures DR3: CONFIRMED independently (source_id match, my own selection code): 89% of DR4 window+mask stars are
  in the DR3 masks (per 4-deg bin 0.86-0.92); stars new to the DR4 masks carry +12 +- 15 excess over phi1 -2..30 (like-for-like
  control: band stars new to the DR4 masks), +33 +- 7 at phi1 14-23.5, consistent with zero elsewhere.
- C2 background-estimate changes drive the near-cluster S/N gain: CONFIRMED in part: at phi1 -2..2 the DR3-shared stars alone
  give S = +219 in DR4 vs +107 in DR3 -> the doubling is the background estimate, not new stars. Whether DR3 or DR4 B is the
  biased one is NOT settled.
- M1 (s-estimator sensitivity), M2 (envelope vs branch, Delta lnL 7.6), M3 (knot errors omit procedure scatter), M4 (hand-placed
  track look-elsewhere): NOT YET CHECKED by me.

## Round 2, adversary B (docs/reviews/adversarial_r2_B_20261203.md): main-session checks
- A2 made quantitative (sky window 18-21 width 1.05 +- 0.14 -> 1.93 +- 0.22 deg, track +0.05 -> +0.38, when the upper-branch cells
  (|y - v_branch| < 1.25) are left out of the 4-12 deg band fit): REPRODUCED by rerunning B's script (scratchpad advB/r2/a2sky.py);
  HB = 0 reproduces the stored stream_sky_local_nostrip.json exactly; 21-24 changes little (1.25 -> 1.31); HB = 2.0 gives 1.97.
  The script changes only the data-side background; the model side reuses lam_b (as in stream_sky_local), so the data-model
  comparison at 18-21 changes. Choice of the correct entry (branch excluded from the background or not) is a data-vector decision
  for the user.
- C2 calibration, M1 revision, M2 withdrawal, end-knot degeneracy, parallax independence: NOT YET CHECKED by me.
