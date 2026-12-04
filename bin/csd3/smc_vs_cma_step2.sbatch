#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=step2
#SBATCH --output=logs/%x-%j.out
# Step 2 of the SMC-vs-CMA check (2026-12-04): main SMC final population (Fardal) rescored on the 24-number inputs, top 10 + main_best
# with the CMA-ES report procedure (3 release seeds x 4 offsets x 4 banks); then Chen at main_best with the same procedure
# (noise calibration). ~1.8k models, ~30 min on an A100.
set -euo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; I=$W/inputs; ALT=$I/gpu-inputs-20261204-s3150003,$I/gpu-inputs-20261204-s3150004
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src:$I/cma-4.6.0-py3-none-any.whl
PY=$HOME/ocen_stream/.venv/bin/python
OCEN_SPRAY_RECIPE=fardal $PY -u bin/streams/smc_population_rescore.py --run $W/runs/smc_main_n1200 --inputs $I/gpu-inputs-20261204 \
    --alt-inputs $ALT --out $W/runs/smc_pop_rescore_fardal_20261204 --starts-json $I/cma_starts.json --reference main_best
OCEN_SPRAY_RECIPE=chen $PY -u -m ocen_stream.cmaes --inputs $I/gpu-inputs-20261204 --alt-inputs $ALT --out $W/runs/calib_chen_20261204 \
    --starts-json $I/cma_starts.json --starts "" --reference main_best
echo "done $(date)"
