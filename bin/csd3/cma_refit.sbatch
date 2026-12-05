#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --job-name=cma
#SBATCH --output=logs/%x-%j.out
# CMA-ES refit (2026-12-04, docs/CHEN_RELEASE_PLAN.md): one release law per job, RECIPE=fardal|chen (sbatch --export=ALL,RECIPE=chen).
# 2026-12-05 (mock recovery + Fable/Codex reviews): no seeding from earlier fits; 500-point Sobol prescan, 10 starts x 1000 models
# (popsize 40), the best 3 continued to 4000 each, 3 finalists on report banks: ~21k models, ~5-7 GPU-h (walltime 12 h); main_best (October SMC best) scored the same way as a reference. Flat box
# (pilots.LIM). Resumes if resubmitted (same OUT). Before 2026-12-05 this script passed neither --starts nor --prescan (no search).
# Optional: EXTRA="--budget 40 --starts main_best --top 1 --rescore-banks 101,102" OUT_SUFFIX=_smoke for a smoke test.
# Code: fixed worktree $HOME/ocen_cma; pycma from its wheel on PYTHONPATH (no install).
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; OUT=$W/runs/cma_${RECIPE}_20261205${OUT_SUFFIX:-}
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)  recipe $RECIPE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$W/inputs/cma-4.6.0-py3-none-any.whl OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=$RECIPE; unset XLA_FLAGS
$HOME/ocen_stream/.venv/bin/python -u -m ocen_stream.cmaes --inputs $W/inputs/gpu-inputs-20261204 --out $OUT \
    --starts-json $W/inputs/cma_starts.json --starts "" --prescan 500 --n-starts 10 \
    --continue-best 3 --continue-budget 4000 --n-final 3 --reference main_best ${EXTRA:-}
echo "done $(date)"
