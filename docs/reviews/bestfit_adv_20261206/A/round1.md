# Reviewer A, round 1: statistics and optimisation (2026-12-06)

Checks run locally (CPU, OMP_NUM_THREADS=4, 13 model evaluations + 36 re-measurements of saved particles; no spray changes):
- `rescore.py`: the four saved particle sets (results/streams/cma_bestfit_20261205/{fardal,chen}_{cma,main_best}.npz) measured on
  three data vectors: old25 (score_inputs_25knots_20261204.npz, October), v23 (score_inputs_23knots_hi28fit_20261204.npz: phi1-28
  knots dropped, PM fits still end at 28), new24 (score_inputs.npz: PM fits end at 25). Banks 7,100-102 (old25, new24), 7 (v23).
  Output rescore.txt / rescore.json. One measurement ~37 s.
- `edge.py`: chi2 (bank 7) along u_pmra through each best fit, inside and beyond the box, and at pop1 (October basin) with pmra moved
  to the edge. Output edge_{fardal,chen}.json.
- model_error_share.txt: model bootstrap error vs data error per block (bank 7, new24).

## Verified findings

**F1 (major; attacks C1 and the October claim). The ranking of the two basins is set by the data-vector version, not by the sampler.**
chi2 on bank 7 (sd over 4 banks in brackets):

| point | old25 | v23 | new24 |
|---|---|---|---|
| Fardal CMA best (angle 9.5, d 5.41) | 159.6 (1.2) | 88.6 | 81.3 (0.7) |
| main_best (Fardal, angle 30, d 5.78) | 96.5 (3.2) | **81.1** | 104.6 (0.6) |
| Chen CMA best (angle 47) | 121.8 (2.5) | 104.9 | 79.0 (0.5) |

- On the October vector the December Fardal best is 63 worse than main_best (pmdec block 103 vs 46): the October SMC did not "miss"
  this basin; it correctly ranked it low (consistent with JOURNAL 2026-11-01 distance profile: low-angle branch d < 5.62, chi2 121-131).
- On v23 (only the phi1-28 knots dropped) main_best, never re-optimised, is the best known point of all three (81.1 < 88.6 < 104.9).
- The flip happens between v23 and new24, i.e. from refitting the PM splines to end at phi1 25 (USER DECISION 2026-12-04): Fardal CMA
  pmdec block 37.5 -> 16.0, main_best 28.1 -> 36.2; pmra blocks +14/+16 for both. JOURNAL 2026-12-04 itself records that the last
  degree is unresolved (end-knot errors 0.08-0.19 vs centroid scatter 0.37; DR3/DR4 end knots differ by 2 sigma).
- Consequence: C1 is true only as "on the new24 vector". The best-fit bar angle (30 vs 9.5 vs 47) and distance move with a choice of
  PM-fit end within one unresolved degree. Neither the October "angle 28-32" nor the December angles are robust results.
- Caveat: the CMA points were optimised on new24, main_best on old25, so the off-vector numbers are upper bounds for the point that was
  not optimised there; the ranking reversal (63 and 23 units) is far larger than any noise term.
- Test: build a v24-hi26 vector (pmra_hi26/pmdec_hi26 fits exist) and a jackknife without the last PM knot; rescore the saved particles
  (~5 min per point) and, if the ranking flips again, refit (CMA) under each variant. Report results as conditional on the PM-end choice.

**F2 (major; attacks C1, C5). Both best fits need the cluster pmra 4 sigma off its measured value; the October basin does not.**
- 1-D slices in u_pmra (bank 7): Fardal 89.0/84.0/81.3/83.0/86.4, Chen 85.2/82.0/79.0/81.5/86.8 at u 0.85/0.925/edge/1.075/1.15.
  Parabola minima: Fardal pmra -3.159 (u 1.015, gain 0 within noise), Chen -3.163 (u 0.994); conditional 1-sigma 0.011 mas/yr.
  So the box edge is NOT binding (C5 is wrong as stated: moving beyond the edge gains < 0.5 in 1-D), but the stream pins the cluster pmra
  at -3.160 +- 0.011, i.e. +4.0 sigma from the input value -3.250 +- 0.022.
- pop1 (October basin, 94.6 on report banks, pmra -3.239) moved to pmra -3.162: 142.7 (and 181.4 at u 1.15). The two basins are
  distinguished by the cluster pmra.
- The flat +-4 sigma box gives the cluster-PM measurement zero weight inside the box. If the measurement were a Gaussian term
  (not proposing a change, only comparability), the cost is (z_ra^2 + z_dec^2): Fardal CMA 3.96^2+1.74^2 = 18.7 -> 100.0; Chen
  4.0^2+1.18^2 = 17.4 -> 97.0; pop1 0.51^2+0.64^2 = 0.7 -> 95.2; main_best 12.6 -> 116.0. C1 reverses (pop1 best) under that prior.
  The 81 vs 94.6 gain is bought by a 4-sigma cluster-PM shift, exactly as the October fit bought its chi2 with d at the 5.78 edge.
- Test: user decision on the cluster-PM prior (flat box vs Gaussian); report chi2 and the PM pull for every candidate either way.

**F3 (major; attacks C2). 81.25 vs 79.61 does not separate the laws, and "equally well" is vector-dependent.**
- Delta 1.64. The pre-registered rule (docs/reviews/cma_review_20261204.md finding 5: winner if delta > 3 sigma_delta with bank +
  chaos + release seed) cannot be applied: the real-data report has no release-seed term (summary sd_seed null). With the measured
  Fardal seed sd 0.5-1.4 (JOURNAL 2026-12-04 13:10) and an unmeasured Chen seed sd, sigma_delta >= ~1.1, delta < 1.5 sigma.
- Winner's curse on the release seed is not removed: ~21k models were optimised on one release realisation; held-out banks and 1e-4
  offsets do not decorrelate it. Bias per law of order sd_seed (~1), sign of the difference unknown.
- Bank noise is small at the optimum (my 4 banks: Fardal 81.60 +- 0.67, Chen 79.56 +- 0.50; bank 7 vs report differ by 0.0/0.6), so
  the bank-7 winner's curse is not the issue.
- Sensitivity: on v23 the same two points give Fardal 88.6, Chen 104.9 (not refits, so not a law comparison, but the law preference
  is as fragile as F1).
- chi2/dof = 81/(24-9) = 5.4 for both (p ~ 1e-10): both laws are rejected at face value; Delta chi2 of a few units in a misspecified
  model has no calibrated meaning. C2 should read "equally poor; not separable".

**F4 (major; attacks C1, C4). Global optimum not established; CMA convergence not shown.**
- Fardal stage 1 does not predict the end: pre8 was 3rd after 1000 models (114.85) and fell 34 to 81 in the continuation; pre2 104 -> 86.8,
  pre7 99.4 -> 87.5. Seven starts were stopped at 1000 models, four at ~122 (pre1, 4, 5, 6: angle 26-34, d at the lower edge, u_d 0.00-0.12):
  given a 34-unit drop for pre8, their stage-1 values say nothing about their basins.
- No start in the October basin on the new vector: prescan_from null, reference = main_best (old-vector best, 103.4 on new24). pop1 (94.6)
  was never optimised on new24; main_best itself moved 96.5 -> 104.6 between vectors, so a CMA run from pop1 could gain >10.
- Chen "settled": pre2 and pre5 agree (79.6/79.7) from different starts, good; but both sit at the pmra edge with angle u 0.94-0.96 and
  q u 0.91, and pre9 (90.4) is at a 3-parameter corner (d u 0.976, v_c u 0.013, pmdec u 0.972). Agreement of two runs is not global.
- Traces (cma_<start>.json: per-generation best, median, sigma) are not in the repo: no plateau/sigma-decay evidence for any finalist.
- Tests: (a) export traces and plot best/median/sigma vs models; (b) continue pre1/4/5/6 to 4000 and run CMA from pop1 on new24
  (~5 GPU-h); (c) the C1 claim stands only if these stay above ~85.

## Checked and dismissed
- **Model bootstrap error exploited by sparse models?** No: e_model/e_data medians 0.06-0.14 per block; chi2 with data errors only
  differs by < 1.8 for the best fits (82.2 vs 81.3; 80.1 vs 79.0); logdet adds < 1. Ranking unchanged.
- **Bank-7 selection bias in the reported numbers:** < 0.7 (above).

## Assumed, not verified
- Release-seed sd for Chen at its best fit (only Chen at main_best measured: 4.7).
- That pre1/4/5/6 basins contain points < 81 (unknown; test F4b).
- F2's Gaussian-prior arithmetic uses the box centre/sd from pilots.py (MU, MU_ERR) as the measurement; source of 0.022 not checked here.

## Against my strongest finding (F1)
The PM-end change was a deliberate correction (no stream signal beyond phi1 ~26), so new24 is the better vector and old-vector
rankings are moot. Response: the correction is to the right but the exact end (25 vs 26) and the end-knot values are themselves
uncertain at the level that flips the ranking (v23 vs new24 differs only in that refit). The robust statement is conditional, and a
jackknife over the last knot is cheap. If the ranking is stable under hi26 and drop-last-knot, F1 reduces to "October was right for its
vector" and C1 survives for the current data.
