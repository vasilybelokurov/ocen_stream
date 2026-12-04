# GPU cross-process non-reproducibility: adversarial review (2 Opus reviewers, 2 rounds, 2026-12-04)

Finding under review: on CSD3 a model's chi2 is bit-identical within one process (any batch / order / threading), but differs between
processes for Fardal (model 0: 865.18 / 846.58 / 855.39, same code; two of them same node); Chen 18/20 bit-identical. Mac CPU exact.
JAX runs on the A100 on CSD3 (jax 0.11.1 + cuda12 plugin).

## Agreed
- Not a code change (git diff c245748 05a82a4 -- src empty), not node libm (same node pair differs), not batching, launch order,
  threads, or table/memory bugs (id-dedupe, padding, cp.zeros checked in the code).
- Large swings on bad models (chi2 500-12000) come from score discontinuities (1e3 penalty per empty knot, jaxscore.py:176-181);
  the question must be answered at good fits (chi2 < 110).
- Chen 18/20 identical -> the varying operation is mostly on the Fardal-only path; prime suspect XLA autotuning choices per process in
  the Fardal release program (_release_ic_jit, static recipe); also shared GPU stages (host_for -> axi) to be checked. Chen's 2
  differences mean some nondeterminism on its path too.
- JAX_PLATFORMS=cpu moves all JAX (incl. scoring): use a jax.default_device(cpu) context around the release instead.
- deterministic_ops alone does not stop timing-based autotune choices: test autotune_level=0 separately.
- Per-stage hashes are needed to name the first diverging stage.
- Bit-reproducibility is not strictly required; the cross-process sd at good fits must be measured and enter the noise budget.
- Main SMC is internally consistent (cache); its best value is one realisation; the step-2 rescore 94.56 +- 0.46 is the honest number.
  environment() check on resume gives false assurance.

## Merged test (one GPU job, pinned commit, both laws)
Models: 20 logged + 10 good fits per law. Per process, per model: sha256 of to_params, axi, orb, orbit_r, rj, ic/t0, y/chi/natt, m/e,
chi2; full arrays for 3 models; wall time per stage. Arms:
- A default, autotune results dumped (several processes, 2 nodes) -> first diverging stage, sd_proc at good fits
- R replay: integrate+score only from A1's ic/t0 -> clears or blames integration/scoring
- L load A1's autotune results -> causal test of autotuning
- Z xla_gpu_autotune_level=0 (+ deterministic ops / scatter expander) -> candidate fix
- C release on CPU via device context -> fallback fix (A only)
Pass: cause localised (same first stage in all differing pairs; L reproduces A1); fix = L or Z identical at every stage across all
processes on both nodes, wall time <= 1.2x default.

## Disagreements (for the user)
1. Number of processes: A 2 nodes x 3 per arm; B 7 in the default arm (5+2) to estimate sd_proc, 3 per fix arm.
2. Noise threshold for accept-without-fix: B fixed sd_proc <= 0.3 (the chaos-offset sd); A 1/3 of the smallest Delta chi2 the results
   rely on (e.g. the Fardal-Chen gap).
3. Arm C (release on CPU): A includes it as fallback; B drops it.
4. Old-commit control: B round 1 wanted it; conceded in round 2 (irrelevant to this bug).
