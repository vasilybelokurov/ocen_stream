#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --job-name=gpu_repeat
#SBATCH --output=logs/%x-%j.out
# Why re-evaluated Fardal models change chi2 on the GPU (2026-12-04): bin/streams/check_gpu_repeat.py on the first logged batch of
# the GPU ladder SMC runs (fardal, then chen as control). ~280 models, expected ~10 min on one A100.
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; I=$W/inputs; M=$I/mocks_20261204; L=$W/runs/ladder_gpu_20261204; O=$W/runs/gpu_repeat_20261204
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src OCEN_BACKEND=cuda; PY=$HOME/ocen_stream/.venv/bin/python; mkdir -p $O
for rc in fardal chen; do
  OCEN_SPRAY_RECIPE=$rc $PY -u bin/streams/check_gpu_repeat.py $M/mock_pop1_$rc $L/smc_$rc $O/repeat_$rc.json 2>&1 | grep -v cuda_timer || echo "$rc exit $?"
done
echo "done $(date)"
