# Adversarial review brief (2026-12-06): real-data best fits of the omega Cen stream, CMA-ES (Dec 5) vs October SMC

Repo (read-only for you except your review directory; write only under docs/reviews/bestfit_adv_20261206/<A or B>/ (in the repo)):
(repo root = this repository)
Python: the project venv; run with `PYTHONPATH=src`. Local CPU checks allowed: OMP_NUM_THREADS=4,
at most ~40 model evaluations per round (one model ~20 s on 4 threads). NO CSD3/GPU jobs, no git commits, no edits to repo files,
no changes to the physical model, priors or errors. JOURNAL.md (local, long; grep it, entries 2026-10-30 to 2026-12-05) has history.

## The model and fit
9 parameters on the unit box (src/ocen_stream/pilots.py: NAMES, LIM, to_params): bar angle 0-50 deg, pattern speed Omega 20-50
km/s/kpc, bar amplitude 0.6-2.0, bar size (scale on 4.25 kpc, 0.8 to corotation), distance 5.28-5.78 kpc, cluster pmra/pmdec =
(-3.250, -6.746) +- 4 x 0.022 mas/yr (flat), v_c 200-250 km/s, halo q 0.65-1.25. Particle spray (256k release epochs, ~179k kept
particles), release law "fardal" or "chen" (docs/CHEN_VS_FARDAL_20261205.md). chi2 on a 24-number data vector (sky track c and width s
in 8 phi1 windows, pmra offsets at 6 knots, pmdec at 4; results/gpu/score_inputs.npz; built by bin/streams/stream_model_compare.py).
The data vector changed on 2026-12-04 (25 -> 23 -> 24 numbers; PM fits now end at phi1 25; JOURNAL 2026-12-04 "USER DECISION").
Score noise: chi2 uses fixed random "banks" (bank 7 for fitting); other banks, 1e-4 offsets in u (chaos) and release seeds
(different random release draws, inputs) each change chi2 (JOURNAL 2026-12-04 13:10: near the Fardal best bank sd 0.5-0.8, chaos
0.1-0.3, release-seed sd 0.5-1.4).

## October result (Fardal; SMC main run smc_main_n1200, JOURNAL 2026-11-01)
Old 25-number vector. Posterior 16/50/84: angle 28.0/29.9/31.7, Omega 32.7/33.1/34.1, amp 1.20/1.24/1.28, size 1.41/1.45/1.49,
d 5.736/5.762/5.775 (piled at the 5.78 edge), pmra -3.323/-3.297/-3.261, pmdec -6.737/-6.717/-6.698, v_c 217.9/219.2/222.4,
q 0.85/0.90/0.95. Best (main_best) chi2 94.9 on bank 7. Secondary clump at angle ~5-10, chi2 ~120-125 (old vector).
On the NEW vector (JOURNAL 2026-12-04 13:10): main_best 104.5; best SMC population member pop1 94.56 +- 0.46 (angle 29.2, d 5.779,
pmra -3.239, q 0.83). Distance literature (JOURNAL 2026-11-01): modern values 5.24-5.55, Baumgardt & Vasiliev 2021 5.43 +- 0.05.

## December CMA-ES result (new vector; src/ocen_stream/cmaes.py; bin/csd3/cma_refit.sbatch; mock test passed, JOURNAL 2026-12-05)
500 Sobol prescan -> 10 starts x 1000 models (popsize 40, sigma0 0.1) -> best 3 continued to 4000 -> selection on banks 101-104 x 4
offsets -> report on banks 109-112 x 4 offsets, ONE release seed (no release-seed term). ~21.4k models per law.
Summaries: results/plot_data/cma_real_20261205/summary_{fardal,chen}.json (also under results/streams/cma_real_20261205/).
Report chi2: fardal 81.25 (pre8), 86.62 (pre2), 87.38 (pre7), main_best 103.36; chen 79.61 (pre5), 79.73 (pre2), 90.40 (pre9),
main_best 250.44.
Best-fit parameters:
| | angle | Omega | amp | size | d | pmra | pmdec | v_c | q |
| fardal final1 | 9.5 | 37.3 | 1.60 | 1.42 | 5.41 | -3.163 | -6.708 | 239 | 0.91 |
| fardal final2/3 | 15.8/16.8 | 35.2/35.1 | 1.50/1.46 | 1.40/1.42 | 5.52/5.56 | -3.17/-3.19 | -6.71 | 230 | 0.94/0.93 |
| chen final1/2 | 47.0/47.8 | 38.7/38.8 | 1.21 | 1.17/1.18 | 5.64 | -3.162 | -6.72 | 216 | 1.20/1.17 |
pmra sits at the +4 sigma box edge in both laws (u 0.995 / 1.000). Chen angle u 0.94-0.96, q u 0.91.
CPU rerun (bin/streams/plot_cma_bestfit.py) reproduces bank 7: fardal 81.26, chen 78.99; particle files
results/streams/cma_bestfit_20261205/{fardal,chen}_{cma,main_best}.npz. Plots: plots/cma_bestfit_real.png, _maps.png,
plots/stream_model_contours_cma_{fardal,chen}_20261205.png (stream_model_compare.py: 81.9 / 80.6).

## Current claims to attack
C1. CMA-ES found much better fits than October (81 vs 94.6 for Fardal on the new vector); the October posterior (angle ~30, d at 5.78)
    is no longer the best region.
C2. Fardal and Chen fit equally well (81.3 vs 79.6); the data cannot choose a release law.
C3. Bar angle, halo q, v_c and distance are not determined by the stream: the two laws give 9.5 vs 47 deg, q 0.91 vs 1.20, etc.
C4. The Chen fit is settled (two runs agree); the Fardal fit is not (runs spread along a valley).
C5. The pmra box edge limits both fits.
C6. Both best fits are acceptable descriptions of the data (residual plots), apart from the far-end width (phi1 19-23) and two pmdec knots.
Also attack the October result itself: was its posterior a local mode (angle 30) created by the old data vector, the sampler, or the
distance edge? Is the October "angle 28-32" claim still defensible?

## Output
A markdown file in your directory: numbered findings, each with claim attacked, evidence (file:line, numbers, or your check with the
command), severity (fatal / major / minor), and what test would settle it. Separate verified from assumed. Argue against your own
strongest finding once. Keep it under ~1500 words.
