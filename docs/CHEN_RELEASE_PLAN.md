# Chen et al. 2025 release in the GPU spray: plan and tests (2026-12-04)

Goal: add the Chen, Valluri, Gnedin & Ash release law ([arXiv:2408.01496](https://arxiv.org/abs/2408.01496)) to the GPU
pipeline (`src/ocen_stream/jaxmodel.py`) as an option next to Fardal+2015, validate it, and look at what it does at the
current best fit. A fair Fardal-vs-Chen comparison needs refits under both recipes; those runs are proposed at the end, not
launched here.

## Conventions (paper Eqs. 2-4; reference code github.com/ybillchen/particle_spray `agama_stream.ipynb`; gala 1.9 `ChenStreamDF`)

- Frame: cluster-centred, non-rotating; x = R/|R| (away from the Galactic centre), z = L/|L|, y = z x x. Same basis as our
  Fardal release (`rj_vj_R`). No rotating-frame velocity term is added.
- Draws: (r/r_t, phi, theta, alpha, beta) Gaussian, mean (1.6, -30, 0, 20, 0), sd (0.35, 23, 12, 20, 22) [deg],
  corr(r, alpha) = -0.7, others independent.
- Offsets: dx = Dr (cos th cos phi, cos th sin phi, sin th), dv = v (cos b cos a, cos b sin a, sin b), Dr = (r/r_t) r_t.
- r_t: the reference code and gala use the Jacobi radius with the orbit's own Omega = |L|/r^2,
  r_t = (G M / (Omega^2 - d2Phi/dr2))^(1/3) -- the same as our r_J (ours uses M(<r_J), not the total mass; < 1% here).
- Speed: reference / gala v = sqrt(2 G M_sat / Dr) (point mass, total mass). Our earlier CPU code (`escape.py`) used the escape
  speed of the actual cluster potential, sqrt(-2 Phi_sat(Dr)).
- Leading arm: point inversion of the offsets (reference code); we keep the trailing arm only, as now.
- Progenitor gravity during integration: on (essential in the paper); our moving Phi_sat already provides it.
- Release times: uniform in time (reference: one pair per orbit output point); ours: uniform epochs in the 1000-Myr window,
  trailing particles younger than 700 Myr -- unchanged.

## Implementation

1. `gpu_spray_export.py`: add `bank_chen` (5, 2 nrel) = the normal draws of `escape.chen_parameters` for
   `default_rng(SEED)` (rows with r <= 0 redrawn exactly as there), so the GPU Chen release reproduces the CPU
   `grid4_common.make_spray(seed, escape_recipe='chen24')` particle by particle. Existing arrays unchanged.
2. `jaxmodel.py`: `release_ic_chen`; recipe switch `OCEN_SPRAY_RECIPE` = `fardal` (default, bitwise unchanged) |
   `chen` (point-mass speed, as the reference) | `chen_sat` (cluster-potential escape speed, as our CPU code).
3. Score/SMC outputs record the recipe.

## Tests (pass criteria)

- T1 Fardal unchanged: Fardal release ICs bitwise identical before/after; existing `tests/test_jaxmodel.py` passes.
- T2 Bank: `bank_chen` equals the draws of `escape.chen_parameters(default_rng(SEED), 2 nrel)` exactly.
- T3 GPU vs CPU: `chen_sat` ICs equal CPU `spray.release_ic(escape_recipe='chen24')` for the same orbit, r_J and basis to
  1e-10 relative.
- T4 Distribution: ICs mapped back to the cluster frame recover the paper's means / sds / correlation within sampling error
  (5 sigma); `chen`: |dv| = sqrt(2 G M / Dr) to 1e-12; `chen_sat`: energy in the cluster potential = 0 to 1e-12.
- T5 End to end at the current best fit (main-run best, smc_main_n1200; chi2 94.9 on the 25-number vector): GPU spray under fardal / chen / chen_sat runs, particle counts, scores
  deterministic (two runs bit-identical); maps of the three streams against the data; data-vector summaries and chi2.
  Not a verdict on Chen: the parameters were fitted with Fardal.

## After the tests (needs the user's OK: compute)

Refit with both recipes on the current 24-number data vector (CMA-ES from the current best fit, a few restarts), compare best
chi2 and the width / arm-velocity residuals; full SMC posterior only for the recipe that wins.

## Results (2026-12-04)

- T1 PASS: Fardal release ICs bitwise identical to the committed code (179,200 particles, final_c0_2); tests/test_jaxmodel.py and
  test_jaxspray.py pass (8).
- T2 PASS: bank_chen = escape.chen_normals(default_rng(3150002), 512000) exactly.
- T3 PASS: chen_sat ICs = CPU spray.release_ic(escape_recipe='chen24') to < 1e-10 relative.
- T4 PASS (both speed options): means, sds and corr(r, alpha) within 5 sampling sigma of Eq. 4; |dv| = sqrt(2GM/Dr) to 1e-12
  (chen); zero energy in the cluster potential to 1e-12 (chen_sat).
- T5 (bin/streams/chen_vs_fardal_point.py, main-run best point, Mac: JAX release + C DOP853, 11 s per model on 8 threads):
  - Mac path check: the CUDA particles of this point scored on the Mac give chi2 94.8957 (= recorded, 25-knot vector); Mac-integrated
    Fardal 96.48 (release ICs differ by 1e-5 kpc / 2e-3 km/s from the CSD3 run; within the known few-unit chi2 noise). Rerun identical.
  - chi2 on the current 24-number data vector, at this Fardal-fitted point:

    | recipe | total | sky track | sky width | pmra | pmdec | max attempts |
    |---|---|---|---|---|---|---|
    | fardal | 104.6 | 14.5 | 24.6 | 29.4 | 36.1 | 8941 |
    | chen | 248.8 | 155.0 | 37.7 | 49.8 | 6.3 | 869 |
    | chen_sat | 254.0 | 157.9 | 38.2 | 49.5 | 8.4 | 739 |

  - Chen at this point: stream narrower on the sky (width 1.1-1.25 deg at phi1 10-20 vs Fardal 1.6-2.0; data 1.05-2.0) and its track
    ~2 deg below the data at phi1 0-12; pmdec much better (36 -> 6), pmra worse. Point-mass vs cluster-potential escape speed: no
    difference that matters. Plots: plots/chen_vs_fardal_point.png, plots/chen_vs_fardal_point_maps.png.
  - Expected: the point was fitted with Fardal. Only a refit under Chen can say which law fits better.
- Also fixed: pilots.Evaluator stored summaries in a fixed 25-column array (the data vector is now 24) -> sized from the score
  inputs; the release recipe is recorded in the evaluator provenance.
