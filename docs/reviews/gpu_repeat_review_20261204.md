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

## Results (jobs 42529964 on gpu-q-5, 42530694 on gpu-q-29; commit 6e5da2b/bf7d73c; 18 processes, ~45 GPU-min)
Sets per process: 20 logged + 10 near-truth mock models per law, 10 best real-data Fardal models (SMC population top 10).
| arm | processes | first stage differing from A1 | identical within arm (all processes, both nodes) | batch time |
|---|---|---|---|---|
| A default | 7 (5 + 2) | axi (host tables, host_for), orb; a few score only (m, e) | no | 33.8 s (fardal_logged) |
| L load A1's autotune results | 3 (2 + 1) | none: = A1 in every model and stage | yes | 33.3 s |
| Z autotune_level=0 + deterministic_ops | 3 (2 + 1) | rj (another fixed kernel choice) | yes | 33.7 s |
| C release on the CPU | 4 (2 + 2) | params (r_cr on the CPU) | yes except chen_logged (scoring on the GPU) | 38.4 s |
| R replay A1's release (first 3 models per set) | 1 | replayed models = A1 | - | - |
- Cause confirmed: XLA GPU autotuning picks different kernels per process (A1-A7 autotune dumps all differ, 12-34 lines); loading one
  set of choices (L) reproduces A1 bit for bit on both nodes. First affected stage: the host tables (host_for), shared by both laws;
  scoring also affected. Chen's 18/20 earlier was not immunity.
- Fix that passes: Z (autotune off + deterministic ops): bit-identical across 3 processes on 2 nodes, no slowdown.
- Cross-process sd of chi2 with default settings (arm A, 7 processes): real-data Fardal best 10 (chi2 93-96): median 0.14, max 0.41;
  Fardal near-truth mock: median 0.45 (max 3.8 at chi2 299); Chen near-truth mock: median 5.9, max 18 (chi2 4-820; e.g. 54 +- 18).
  Z values at the real-data best 10 differ from the arm-A mean by -0.49 .. +0.69 (another kernel choice, within the known noise).
- Finished results: main SMC best and the step-2 rescore (94.56 +- 0.46) stand: process sd 0.1-0.4 there, as the chaos offsets.

## Fix in the code and its GPU check (job 42531948, gpu-q-20; commits 10c3ca2, aebc4f2)
- pilots sets XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true" before JAX starts (refuses if too late or
  overridden; recorded in the provenance). Old logs made without the flags are not reused (provenance differs).
- D1-D3 (no flags exported, set by pilots): identical to each other and to arm Z on gpu-q-5 / gpu-q-29: 70/70 models, every stage.
- GPU ladder: Fardal SMC and CMA-ES all PASS, including (d) re-evaluation of logged models in a new process; Chen CMA-ES all PASS.
  Chen SMC resume failed for an unrelated reason: the kill landed inside Log.write, leaving an empty .tmp.npz that Log.__init__ read
  (glob "*.npz"). Fixed (glob "[0-9]*.npz") with a test that fails before and passes after (aebc4f2). GPU re-run of that check pending.
