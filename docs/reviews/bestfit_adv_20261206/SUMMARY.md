# Adversarial review of the real-data best fits (Dec 5 CMA-ES vs October SMC), 2026-12-06

Two Opus reviewers, 3 rounds: A (statistics, optimisation), B (physics, data). Brief: `brief.md`; rounds: `A/round{1,2,3}.md`,
`B/round{1,2,3}.md` with scripts and outputs. CPU checks only (~50 model runs in total).

## Agreed verdicts

| Claim | Verdict | Decisive evidence |
|---|---|---|
| C1 December fits beat October | holds with caveats | margin 11-13 over pop1 (October region) needs PM fits ending at phi1 25-26 (flips for the superseded end at 28) and a cluster pmra 4 sigma off; a different PM estimator may shrink the lead (A, rough: 15 -> 4) |
| C2 laws equal | holds with caveats | gap 1.6, below the release-seed noise (not in the report); both fits rejected |
| C3 stream cannot fix bar/halo | holds for Fardal (angle 9.5-16 at chi2 81-89 and ~29 at 94, ridge <= ~26 above best); Chen locally converged at 47 deg, isolation not tested along curved paths |
| C4 Chen settled, Fardal not | holds with caveat | Chen: local, not shown global; CMA traces not in the repo |
| C5 pmra box edge limits fits | fails as worded | edge gains < 0.5; the issue is the +4 sigma pull of the cluster pmra (-3.16 vs -3.250 +- 0.022) |
| C6 fits acceptable | fails | chi2/dof ~5.4; every fit shares a pmdec gradient across the cluster the data lack |
| October "angle 28-32" | fails as a current result | it was the optimum for the old (end 28) vector; quote a valley range, not 28-32 |

## Remaining disagreements (for the user)
1. Cluster PM as a Gaussian term: A — it removes the December lead (tie or reversal); B — tie whose order depends on sigma (0.022 vs 0.025).
2. Along-stream density: B — counts against the Chen point; A — not a valid test (both laws give the same near-end share at equal
   parameters; data have a far-end selection boost).
3. Size of the PM-estimator mismatch (model local fit vs data spline knot values): A — large; B — real but magnitude unproven.

## Tests both rank highest
1. Measure model and data PMs the same way (data's spline fit applied to model stars): ~1 h CPU per point after ~1 day coding.
2. CMA-ES refit with the cluster pmra fixed at the measured value: ~1-2 GPU-h per law.
3. CMA-ES from pop1 and from the four Fardal starts stopped at 1000 models: ~5 GPU-h.
4. Release-seed rescoring of the finalists: ~0.1 GPU-h.
