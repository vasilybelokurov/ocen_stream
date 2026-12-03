# Adversarial audit of the stream detection (2026-12-03): consolidated result

Two Opus adversaries, two rounds: A (code, provenance), B (statistics, inference). Reports: adversarial_r1_A/B, adversarial_r2_A/B,
main-session checks in adversarial_r1_verification_20261203.md. Code untouched by the audit.

## Agreed results
- DR3 data vector reproduces bit-for-bit from the current code (A); the DR4 refactor does not change DR3 products.
- Sky window phi1 18-21 (CRITICAL, reproduced by the main session): the upper branch sits in the 4-12 deg background bands of the
  data's sky fit but is counted as stream in the model. Branch cells left out of the band fit: width 1.05 +- 0.14 -> 1.93 +- 0.22 deg
  (+6.3 sigma), track +0.05 -> +0.38 (+2.7 sigma), stable for exclusion half-widths 0.75-2 deg; 21-24 changes little (1.25 -> 1.31).
  Best model chi2 165.5 -> 139.9 (A); the "model too wide at 19.5" misfit changes sign. Residual maps needed before adoption.
- DR4 re-measures DR3: 89% shared stars (main session reproduced); stars new to the DR4 masks add +33 +- 7 at phi1 14-23.5, ~0 elsewhere.
- DR3's side-averaged background is biased high (7-9% at phi1 6-26, 16-21% at -2..6; spurious faint low-latitude stars on the
  -dphi2 side); DR4's 0-6%. Calibrated on PM-shifted masks, DR3 and DR4 give the same excess in every bin. The DR4 "S/N gains"
  near the cluster are the removal of the DR3 bias, not new signal. PM knots not affected by the side choice beyond 0.5 sigma.
- Upper window: exceeds all 90 PM-shifted nulls in both releases (p = 1/91, the resolution limit). Branch vs broad envelope of the
  main stream not decidable (|Delta lnL| <= 3.2; round-1 7.6 withdrawn).
- End PM knots (pmra -2, pmra 28, pmdec 28): fitted to near-degenerate components (width 0.06-0.23 mas/yr or unbounded, fraction
  0.05-0.11); masks from earlier iterations move end knots by ~1 sigma; Hessian errors omit this.
- dm relation: chi2 17.2 for 3 dof -> per-bin dm errors ~2.4x too small. A1 (background over +-median(hw)) is minor (<= 0.05 mag).
- DR4 parallax is mostly new information (63-73%); new-epoch part alone: stream - cluster +0.065 +- 0.008 mas (stat).
- Amendment-1 verdicts stand under a principled (negative-binomial ML) s: upper passes, gap and far end fail; the background (B)
  variance from few band stars is not propagated (A) and should be.

## Fix list (priority)
Needs the user's decision (changes the data vector or the error model):
1. Sky 18-21 (and 15-24): exclude branch cells from the band fit for data and model alike, or fit two components, or drop the window.
2. End PM knots: tie the widths at the ends, or drop those knots.
3. Error terms: rescale dm-bin errors (chi2/dof); a background-shape / procedure term for PM knot errors; propagate B variance in Z'.
Bug fixes / tooling (no model decision):
4. Release-awareness (or a refusal for dr4) in stream_sky_local.py, stream_model_compare.py, gpu_score_export.py.
5. cmd_pass cache key: add the error-table and dereddening-cache hashes; delete the stale DR4 cache.
6. stream_dm_fit.py / stream_spline_fit.py: integrate the background over each star's own half-width (A1; with the data-vector rebuild).
7. Logs: DR4 orbit-start self-comparison; anchq "relation in" string.
Claims: replace "PASS / DR4 gain is real in every bin" with the statement in adversarial_r2_B section 5.
