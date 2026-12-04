# CMA-ES driver: adversarial review (2026-12-04, 2 Opus reviewers x 2 rounds)

Subject: src/ocen_stream/cmaes.py (322524c, 20e20b9), bin/csd3/cma_refit.sbatch, and the planned Fardal-vs-Chen refits.
A = code / optimiser; B = science / statistics. No GPU runs; the reviewers did local fake-target runs only.

## Verified by running code (A)
- pycma `ask()` never left [0, 1] (32 fake runs); `tell(list(X))` finds the stored internal coordinates.
- Optimum on the box edge (Gaussian centred at u4 = 1.05 + jitter): final mean u4 0.999; true-chi2 excess +0.2..0.9 (seeded start),
  +0.2..2.5 (random starts).
- Resume after a crash: bit-identical (the pickled strategy carries the RNG state); a second resume does 0 new evaluations.
- tolfun / tolfunhist / tolx never fire: the budget is the only stop (final sigma 0.006-0.03).

## Agreed findings
1. The test-C bar "best <~ 95" is wrong: 94.9 is the minimum of ~257k bank-7 evaluations. main_best scores 98.76 +- 4.01 on banks 0-7
   (JOURNAL 2026-11-01). The reference must be rescored on CSD3 on the new 24-number vector with the same procedure as the CMA candidates.
2. Selection bias: candidates are selected and reported on the same banks. Fix: select on one set of banks, report on held-out banks.
3. Three noise components: (a) score bank (sd ~4 at a point); (b) chaos at fixed release draws (u offsets); (c) the release realisation
   (spray-input SEED). (a)+(b) correct the within-run winner's curse; recipe comparison needs (a)+(b)+(c).
4. The planned comparison favours Fardal (starts from a 257k-model Fardal optimum; Chen at that point 248.8). Fix: equal global effort
   for both recipes (pre-scan of ~500 diverse points, then several distinct starts), plus a Fardal control without main_best.
5. Decision rule written before the runs, on measured noise only: winner if delta > 3 sigma_delta. chi2/dof ~6.5 is stated as a caveat;
   no chi2/dof rescaling (B withdrew it: equivalent to error inflation). Per-component chi2, chi2ld and particle counts reported.
6. Distance box: not a validation step. Report each recipe's best d; if at the 5.78 edge the verdict is "conditional on the box"; a
   d-prior comparison is the user's model choice.
7. Code fixes: exact tag matching (records prefix picks up _x0/_mean and would match rand10); add the start point as an explicit
   candidate; rescore in full batches of 20; try/except around to_params in rescore; finite mean + count if a bank fails; --budget
   honoured on resume; per-start seed from the start name; docstring: budget is the stop.
8. The fake target ignores the bank and has no failures: add a fake with bank-dependent offsets (sd ~4), failed models, a flat curved
   valley with its optimum at u4 = 1.

## Disagreements (for the user)
- Chaos offsets: A 1e-6; B 1e-4 (JOURNAL jitter test: |dchi2| 0.27 / 1.7 / 8.5 at 1e-6 / 1e-4 / 1e-2, so 1e-6 barely decorrelates).
- Location in the Fardal control's pass criterion: A gates on angle 28-32 and u4 > 0.9; B passes on chi2 only and reports the branch,
  since the valley floor is flat within ~5 over angle 7-32.
- If the rule is inconclusive: A, SMC only for the winner (log Z from a chi2/dof ~6.5 fit is no better than best chi2); B, offer SMC
  for both recipes (~60 GPU-h each).
- Size: A 6 starts per recipe, ~21.5k models, ~5.4 GPU-h; B 8 starts per recipe + Fardal from main_best, ~23.9k models, ~6.0 GPU-h.

## Merged programme (0.9 s per model on an A100)
0. Local fake with bank noise, failures and an edge optimum (free).
1. Noise calibration at main_best under both recipes, CSD3, new inputs: offsets x banks + 2 extra release SEEDs x 8 banks (~100-200 models).
2. Pre-scan, 500 points per recipe (main-run log per-bin bests + Sobol): 1,000 models.
3. Fardal control without main_best: CMA from pre-scan starts; must reach the step-1 reference within 2-3 combined sd, else Chen
   results are upper bounds only.
4. Chen mock with known truth, starts >= 0.2 from the truth: ~4k models.
5. Production: both recipes, same protocol, 6-8 starts x 1,000.
6. Finalists: select on banks 101-104 (with chaos offsets); report on 2-3 SEEDs x offsets x banks 109-112.
Needs new code: spray inputs with other SEEDs (CPU export), a Chen mock data vector, the fake with bank noise, the fixes in item 7.

## Step 0 result (2026-12-04, local, bin/streams/cma_fake_validation.py; cmaes.FakeEdge: bank sd 4, chaos 1.5 sin(1e4 u.k), release-seed
term 3 sin(..), ~3% failed models, curved valley, optimum on the u4 = 1 edge at chi2 122.56, second basin +12)
Pass: P1 noiseless chi2 of the finalist within 2 of the constrained minimum in >= 7/8 seeds; P2 reported mean within 3 sd of its
expectation in >= 7/8.

| setting (500-pt prescan, select 4 banks x 4 offsets, report 3 seeds x 4 offsets x 4 banks) | models/recipe | P1 | P2 |
|---|---|---|---|
| popsize 20, 6 starts x 1000 (first plan) | ~7k | 4/8 | 7/8 |
| popsize 20, 6 x 2000 | ~13k | 4/8 | 8/8 |
| popsize 40, 6 x 2000 | ~13k | 6/8 | 8/8 |
| popsize 20, 10 x 1000 | ~11k | 6/8 | 7/8 |
| popsize 20, 6 x 1000, select 8 banks x 8 offsets | ~8k | 4/8 | 8/8 |
| **popsize 40, 10 x 1000 (adopted defaults)** | **~11.7k** | **7/8** | **8/8** |
| popsize 40, 10 x 2000 | ~22k | 7/8 | 8/8 |
| popsize 40, 6 x 3000 | ~19k | 7/8 | 8/8 |

Adopted: finalist excess over the true minimum 0.7-1.9 (one seed 3.8); the reported chi2 is unbiased; the best bank-7 value seen is
7-11 below the truth (the selection bias the review predicted). Plots: plots/cma_fake_validation.png (adopted),
plots/cma_fake_validation_p20s6.png (first plan). Caveat: the fake's noise amplitudes are assumptions; step 1 measures the real ones.
