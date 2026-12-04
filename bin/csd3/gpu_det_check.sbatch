#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --job-name=gpu_det
#SBATCH --output=logs/%x-%j.out
# Check of the deterministic-XLA fix in pilots (2026-12-04): XLA_FLAGS NOT set here; pilots must set them.
# (1) check_gpu_stages.py in 3 processes D1-D3: identical to each other and to arm Z of jobs 42529964/42530694 (same flags, other
#     nodes); (2) the GPU ladder SMC and CMA-ES checks for both laws: (d) re-evaluation in a new process must now pass.
set -uo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; I=$W/inputs; M=$I/mocks_20261204; O=$W/runs/gpu_stages_20261204; L=$W/runs/ladder_gpu_det_20261204
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$I/cma-4.6.0-py3-none-any.whl OCEN_BACKEND=cuda; unset XLA_FLAGS JAX_COMPILATION_CACHE_DIR JAX_PLATFORMS
PY=$HOME/ocen_stream/.venv/bin/python; mkdir -p $L
for k in 1 2 3; do echo "--- D$k $(date +%T)"; $PY -u bin/streams/check_gpu_stages.py $I/gpu_stages_config.json $O D$k 2>&1 | grep -v cuda_timer || echo "D$k exit $?"; done
for rc in fardal chen; do
  export OCEN_SPRAY_RECIPE=$rc; echo "=== $rc $(date +%T)"
  $PY -u bin/streams/check_smc_cpu.py $M/mock_pop1_$rc $L/smc_$rc 2>&1 | grep -v cuda_timer || echo "smc exit $?"
  $PY -u bin/streams/check_cma_cpu.py $M/mock_pop1_$rc $I/truth_pop1_u.json $L/cma_$rc 2>&1 | grep -v cuda_timer || echo "cma exit $?"
done
echo "done $(date)"
