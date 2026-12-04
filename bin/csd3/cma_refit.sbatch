#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL3-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --job-name=cma
#SBATCH --output=logs/%x-%j.out
# CMA-ES refit (2026-12-04, docs/CHEN_RELEASE_PLAN.md): one release law per job, RECIPE=fardal|chen (sbatch --export=ALL,RECIPE=chen).
# 4 starts (main-run best, low-angle clump of the main run, 2 random), <= 1000 models each, then rescoring of the best points with
# 8 more score banks: ~4,200 models, ~1.1 GPU-h. Flat box (pilots.LIM, as the main run). Resumes if resubmitted (same OUT).
# Optional: EXTRA="--budget 40 --starts main_best --top 1 --rescore-banks 101,102" OUT_SUFFIX=_smoke for a smoke test.
# Code: fixed worktree $HOME/ocen_cma; pycma from its wheel on PYTHONPATH (no install).
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; OUT=$W/runs/cma_${RECIPE}_20261204${OUT_SUFFIX:-}
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)  recipe $RECIPE"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$W/inputs/cma-4.6.0-py3-none-any.whl OCEN_SPRAY_RECIPE=$RECIPE
$HOME/ocen_stream/.venv/bin/python -u -m ocen_stream.cmaes --inputs $W/inputs/gpu-inputs-20261204 --out $OUT \
    --starts-json $W/inputs/cma_starts.json --clump-from $W/runs/smc_main_n1200 ${EXTRA:-}
echo "done $(date)"
