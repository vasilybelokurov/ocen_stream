# Reviewer B, round 2: checks of reviewer A's round 1, and my own findings revisited (2026-12-06)

New check: `rescore2.py` -> `rescore2_log.txt`, `rescore2.json`. Run with
`OMP_NUM_THREADS=4 PYTHONPATH=src python docs/reviews/bestfit_adv_20261206/B/rescore2.py <scratch dir>`.
- What it does: re-measures the saved particle sets and pop1 (one Fardal spray) on the data vectors below, all on bank 7. For each it
  also computes a jackknife that removes the last pmra and the last pmdec knot.
- Data vectors:
  - new24 (PM fits end at phi1 25);
  - hi26 (the stored phi1-26 spline fits `pmra_hi26`/`pmdec_hi26` in results/plot_data/stream_spline_fit.json, built the way
    stream_model_compare.data_vector builds new24);
  - v23 (fits end at 28, knot 28 dropped).
- Housekeeping: pop1 particles and the hi26 npz were written outside the repo and deleted. tmp_particles/ is deleted.

Mechanism, checked from the knot lists in the log: the PM knots are evenly spaced from -2 to the fit end. Moving the end therefore
moves every interior knot:
- pmdec: 7 / 7.33 / 8 and 16 / 16.67 / 18;
- pmra: 16 / 16.67 / 18.

So "the PM end" changes the whole PM data vector, not only the last knot.

## chi2, bank 7 (in brackets: last PM knots dropped)

| point | new24 (end 25) | hi26 (end 26) | v23 (end 28) |
|---|---|---|---|
| Fardal CMA | 81.3 (79.8) | 85.3 (73.6) | 88.6 (82.2) |
| Chen CMA | 79.0 (78.4) | 86.3 (83.8) | 104.9 (86.9) |
| main_best (Oct) | 104.6 (101.0) | 113.7 (89.1) | **81.1 (75.6)** |
| pop1 (Oct basin) | 93.9 (93.7) | 96.4 (85.3) | 89.2 (77.4) |

On hi26 the order holds: Fardal CMA 85.3 < Chen 86.3 < pop1 96.4 < main_best 113.7. With the last knot dropped, Fardal CMA is still
best (73.6) and pop1 is 85.3, 11.7 worse.

## Verdicts on A's findings

**A-F1, "the data-vector version alone decides the basin": PARTLY CONFIRMED, with a narrower cause.**
- Confirmed: on v23, main_best, never re-optimised, beats both CMA points (81.1 vs 88.6 / 104.9). That matches A's numbers exactly.
- Refuted for the "unresolved last degree": moving the end from 25 to 26 keeps the ranking. CMA Fardal and Chen are 85-86, main_best
  is 113.7 (worse by 28). The jackknife without the last knot keeps it too: new24 79.8 / 78.4 / 101.0; hi26 73.6 / 83.8 / 89.1.
- The flip needs the fit to run to 28, and it survives dropping the last knot (v23: main_best 75.6 < Fardal 82.2 < Chen 86.9).
- So the flip is driven by the interior knot grid and values (pmdec at 18: Fardal CMA 15.9 vs main_best 4.2; pmdec at -2: 17 for
  both). The end knot does not drive it.
- Whether 25-28 matters: plots/dr4/pmdec_far_end.png and JOURNAL 2026-12-04 (raw_data_tracks_bgsub: "PM signal ends ~25-26 in both
  releases") show no stream sequence beyond ~26. A fit to 28 spreads 2-3 deg of stream-free data into the spline. The JOURNAL's
  "undecided last degree" is 25 vs 26, and that choice does not flip the ranking.
- Verdict: the December basin preference holds for the defensible PM ends (25 and 26) and fails only for an end at 28, where the data
  have no stream. C1 should be stated as conditional on PM fits ending at 25-26.
- This also downgrades my own F1 from major to minor: the "knot-placement" sensitivity I raised is tested here by a shift of
  +0.33 to +0.67 deg, and the ranking holds.

**A-F2, "with a Gaussian cluster-PM term the ranking reverses": ARITHMETIC CONFIRMED, CONCLUSION REFUTED (it is a tie that depends on sigma).**
The cost is ((pmra+3.250)/sigma)^2 + ((pmdec+6.746)/sigma)^2, added to the report chi2:

| sigma (mas/yr) | Fardal CMA | Chen CMA | pop1 | main_best |
|---|---|---|---|---|
| 0.022 (pilots.MU_ERR) | 99.9 | 97.0 | **95.2** | 115.9 |
| 0.025 (VB21 systematic floor) | 95.7 | **93.1** | 95.1 | 113.1 |
| 0.030 | 91.3 | **89.0** | 94.9 | 110.1 |

- Vasiliev & Baumgardt 2021 (https://ui.adsabs.harvard.edu/abs/2021MNRAS.505.5978V , abstract) give a lower limit of 0.025 mas/yr
  on the systematic error of mean PMs. pilots.py uses 0.022, which is below that floor; the omega Cen table value is UNVERIFIED.
- The order flips between sigma 0.022 and 0.025. All gaps are 0.1-4.8, inside the release-seed sd (0.5-1.4) plus the winner's curse.
- None of the points was optimised with the prior, so this is a tie, not a reversal.
- The prior form is also questionable:
  - The VB21 systematic is spatially correlated. Near the cluster the stream stars share it, so an independent Gaussian on the cluster
    PM double-counts it against the near-cluster knots.
  - With chi2/nu ~ 5 for the stream part, an unscaled prior has an ill-defined relative weight.
- The robust part of A-F2 stands: the December fits need the cluster pmra at about +4 sigma, and A's 1-D slice shows the box edge is
  not binding.

**A-F3, "laws not separable": CONFIRMED.** Delta 1.6 is below the seed noise and both fits are rejected (p ~ 1e-10). I add my F5: the
along-stream density, which the chi2 does not use, separates them, against Chen.

**A-F4, "convergence not shown": CONFIRMED** from results/streams/cma_real_20261205/summary_fardal.json.
- Stage 1 was pre8 114.8 -> 81.25 after continuation. pre1/4/5/6 stopped at 121.8-123.2 and were not continued.
- Their u give angle 26-34 deg and d 5.28-5.34, at the lower distance box edge, about 3 sigma below BV21.
- So the new24 October-angle basin was left unexplored, and where it was probed it sat on a distance edge (the other edge from
  October's 5.78).
- Chen: pre5/pre2 agree (79.6/79.7). pre9 sits in a corner.
- No traces in the repo (summary keys: stage1_best_per_start, continued, select, best_per_start, report).
- One addition: pop1 is 93.9 on new24 bank 7 without optimisation, so A's request for a CMA run from pop1 is well-founded.

## My round-1 findings revisited
- **F2 (pmra edge cost +52): overstated.** That was a slice. The profile is bounded by pop1: pmra -3.239 (0.5 sigma) at 93.9, so
  keeping the Gaia PM costs at most ~12.6 on new24. Model-inadequacy reading kept; size corrected.
- **F4 ("parameters tightly fixed within a law"): partly retracted.** The slices show steep walls off the ridge (10^2-10^3). A shows,
  and pop1 confirms, a long Fardal valley from angle 9.5 to 29 within ~13. Angle is not tightly fixed within Fardal; q, d and pmra are
  coupled along that valley. C3 is still overstated as worded, because Chen is a separate tight point, but the "fixed" wording was wrong.
- **F3 (literature):** unchanged. With the PM end at 25-26 the December angles (9.5, 47) stay outside 28-33 deg (Wegg+2015). pop1
  (29 deg) is the only literature-consistent point, and it is 12-13 worse.
- **F5 (density), F6 (misfit pattern):** unchanged.

## Against my strongest point this round (A-F1 narrowed)
hi26 and new24 are fits to almost the same stars, so their agreement is not independent evidence. A stronger test refits CMA under
hi26, because both CMA points were optimised on new24 and get a home advantage of order 5-10. The jackknife (73.6 vs 89.1 on hi26)
argues the gap is large, but a profile from pop1 on hi26 is the clean test.
