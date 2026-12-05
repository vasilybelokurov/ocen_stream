#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --job-name=cma_mock
#SBATCH --output=logs/%x-%j.out
# Mock recovery, CMA-ES (2026-12-05): same mock as smc_mock.sbatch (pop1, distance 5.68), RECIPE=fardal|chen. Starts from a 500-point
# Sobol prescan only (not from the truth or real-data runs): 10 starts x 1000 models, popsize 40; selection and report on banks
# 101-104 / 109-112; the truth is scored the same way as a reference ('truth' in the starts json, not used as a start).
# ~11.7k models, ~3 GPU-h. Resumes if resubmitted. For RECIPE=chen it first re-runs the GPU ladder's Chen SMC kill/resume check
# (failed on 4 Dec from the .tmp bug fixed in aebc4f2; ~5 min; set CHEN_CHECK=1).
# Stage 2 (2026-12-05, after the first submission stopped 3-7 chi2 above the truth): resubmitting in the same OUT reuses the 10 starts
# (cached) and runs the best 3 (by select-bank mean) on from 1000 to 4000 models each (~9k new models, ~2-2.5 GPU-h); 3 finalists.
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; I=$W/inputs; MOCK=$I/mocks_20261205/mock_mid_$RECIPE; OUT=$W/runs/cma_mock_mid_${RECIPE}
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)  recipe $RECIPE  mock $MOCK"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$I/cma-4.6.0-py3-none-any.whl OCEN_BACKEND=cuda OCEN_SPRAY_RECIPE=$RECIPE; unset XLA_FLAGS
PY=$HOME/ocen_stream/.venv/bin/python
if [ "$RECIPE" = chen ] && [ -n "${CHEN_CHECK:-}" ]; then
  echo "=== ladder Chen SMC kill/resume re-check $(date +%T)"
  $PY -u bin/streams/check_smc_cpu.py $I/mocks_20261204/mock_pop1_chen $W/runs/ladder_gpu_resume_20261205/smc_chen 2>&1 | grep -v cuda_timer || echo "check exit $?"
fi
$PY -u -m ocen_stream.cmaes --inputs $MOCK --out $OUT --starts "" --prescan 500 --n-starts 10 \
    --starts-json $I/mocks_20261205/truth_mid_starts.json --reference truth \
    --continue-best 3 --continue-budget 4000 --n-final 3
echo "done $(date)"
