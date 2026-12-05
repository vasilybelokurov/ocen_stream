#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=14:00:00
#SBATCH --job-name=smc_mock
#SBATCH --output=logs/%x-%j.out
# Mock recovery, SMC (2026-12-05): Asimov mock at pop1 with distance 5.68 (pop1 itself sits at the 5.78 edge; at 5.53-5.60 far knots go empty), made
# with RECIPE and fitted with RECIPE (sbatch --export=ALL,RECIPE=fardal|chen). Settings as the October mock recovery: N 300 to beta 1,
# max 25 sweeps per stage, seed 1, flat box (pilots.LIM). ~38k models, ~9.5 GPU-h (October: 9.5 h on CSD3). Resumes if resubmitted.
# Deterministic XLA is set by pilots. Code: fixed worktree $HOME/ocen_cma.
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; MOCK=$W/inputs/mocks_20261205/mock_mid_$RECIPE; OUT=$W/runs/smc_mock_mid_${RECIPE}_n300
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)  recipe $RECIPE  mock $MOCK"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=$RECIPE; unset XLA_FLAGS
$HOME/ocen_stream/.venv/bin/python -u -m ocen_stream.smc --inputs $MOCK --out $OUT --n 300 --seed 1 --max-sweeps 25
echo "done $(date)"
