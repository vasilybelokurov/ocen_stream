#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --job-name=ladder_gpu
#SBATCH --output=logs/%x-%j.out
# GPU smoke test (2026-12-04): the Mac test ladder (steps 2-5) in miniature with the CUDA backend, both release laws.
# Evaluator at main_best vs the CPU T5 values; chi2 at the mock truths (own law ~0, other law large); tiny SMC and tiny CMA-ES
# on the own-law mock, each killed after its first save and resumed. ~300 models, expected ~15 min on one A100.
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; I=$W/inputs; M=$I/mocks_20261204; O=$W/runs/ladder_gpu_20261204
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$I/cma-4.6.0-py3-none-any.whl OCEN_BACKEND=cuda
PY=$HOME/ocen_stream/.venv/bin/python; mkdir -p $O
for rc in fardal chen; do
  export OCEN_SPRAY_RECIPE=$rc; echo "=== $rc  $(date +%T)"
  $PY -u bin/streams/check_evaluator_cpu.py $O/ev $I/cma_starts.json $I/gpu-inputs-20261204 $I/chen_t5_summary.json || echo "evaluator check exit $?"
  $PY -u bin/streams/check_mock_truth.py $I/truth_pop1_u.json $O/mock $M/mock_pop1_fardal $M/mock_pop1_chen || echo "mock check exit $?"
  $PY -u bin/streams/check_smc_cpu.py $M/mock_pop1_$rc $O/smc_$rc || echo "smc check exit $?"
  $PY -u bin/streams/check_cma_cpu.py $M/mock_pop1_$rc $I/truth_pop1_u.json $O/cma_$rc || echo "cma check exit $?"
done
echo "done $(date)"
