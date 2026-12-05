#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=07:00:00
#SBATCH --job-name=mcmc_mock
#SBATCH --output=logs/%x-%j.out
# Mock recovery, MCMC from the CMA-ES best fit (2026-12-05; replaces the SMC): same mock as cma_mock.sbatch (pop1, distance 5.68),
# RECIPE=fardal|chen. Walkers start around the CMA-ES finalist final1 of runs/cma_mock_mid_$RECIPE, spread by its CMA covariance
# (ocen_stream.mcmc). 40 walkers x STEPS (default 500) = 20k models, ~5 GPU-h. Resumes if resubmitted; more steps: STEPS=1500.
# Check on analytic targets: bin/streams/check_mcmc_fake.py (a curved valley needs ~1500 steps).
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; MOCK=$W/inputs/mocks_20261205/mock_mid_$RECIPE
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)  recipe $RECIPE  mock $MOCK"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$W/inputs/cma-4.6.0-py3-none-any.whl OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=$RECIPE; unset XLA_FLAGS
$HOME/ocen_stream/.venv/bin/python -u -m ocen_stream.mcmc --inputs $MOCK --out $W/runs/mcmc_mock_mid_${RECIPE} \
    --cma $W/runs/cma_mock_mid_${RECIPE} --walkers 40 --steps ${STEPS:-500}
echo "done $(date)"
