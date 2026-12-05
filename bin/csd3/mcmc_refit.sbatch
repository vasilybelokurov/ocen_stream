#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
#SBATCH --job-name=mcmc
#SBATCH --output=logs/%x-%j.out
# Real-data MCMC from the CMA-ES best fit (2026-12-05): RECIPE=fardal|chen; walkers around final1 of runs/cma_${RECIPE}_20261205
# (submit with --dependency=afterok:<cma job>). 40 walkers x STEPS (default 1500: a curved valley needs ~1500 on the analytic check
# bin/streams/check_mcmc_fake.py) = 60k models, ~15-18 GPU-h. Resumes if resubmitted; tau every 50 steps in the log.
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; MOCK=$W/inputs/gpu-inputs-20261204
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)  recipe $RECIPE  inputs $MOCK"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$W/inputs/cma-4.6.0-py3-none-any.whl OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=$RECIPE; unset XLA_FLAGS
$HOME/ocen_stream/.venv/bin/python -u -m ocen_stream.mcmc --inputs $MOCK --out $W/runs/mcmc_${RECIPE}_20261205 \
    --cma $W/runs/cma_${RECIPE}_20261205 --walkers 40 --steps ${STEPS:-1500}
echo "done $(date)"
