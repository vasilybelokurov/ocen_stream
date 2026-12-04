#!/usr/bin/env bash
#SBATCH --account=CRANMER-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --job-name=gpu_stages
#SBATCH --output=logs/%x-%j.out
# GPU cross-process reproducibility test (docs/reviews/gpu_repeat_review_20261204.md, 2026-12-04): separate processes of
# bin/streams/check_gpu_stages.py on fixed model sets (both laws: 20 logged bad + 10 near-truth mock models; Fardal: 10 best real-data
# models), stage hashes per model. PART=1 (first node): A1-A5 default (autotune results dumped), R1 replay of A1's release,
# L1-L2 load A1's autotune results, Z1-Z2 autotune off + deterministic ops, C1-C2 release on the CPU.
# PART=2 (another node): A6-A7, L3, Z3, C3-C4 (TIME=01:00:00). ~7 min per process (start-up + compile ~5 min).
set -uo pipefail
module purge
W=/rds/user/$USER/hpc-work/ocen; CODE=$HOME/ocen_cma; I=$W/inputs; O=$W/runs/gpu_stages_20261204; CFG=$I/gpu_stages_config.json
cd $CODE; echo "code $(git log --oneline -1)  node $(hostname)  $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
export PYTHONPATH=$CODE/src OCEN_BACKEND=cuda; unset JAX_COMPILATION_CACHE_DIR JAX_PLATFORMS; PY=$HOME/ocen_stream/.venv/bin/python; mkdir -p $O
Z="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"
run() { n=$1; shift; fl=$1; shift; echo "--- $n  XLA_FLAGS='$fl'  $(date +%T)"
        XLA_FLAGS="$fl" $PY -u bin/streams/check_gpu_stages.py $CFG $O $n "$@" 2>&1 | grep -v cuda_timer || echo "$n exit $?"; }
if [ "${PART:-1}" = 1 ]; then
  run A1 "--xla_gpu_dump_autotune_results_to=$O/autotune_A1.txt" --save-full 3
  for k in 2 3 4 5; do run A$k "--xla_gpu_dump_autotune_results_to=$O/autotune_A$k.txt"; done
  run R1 "" --replay $O
  for k in 1 2; do run L$k "--xla_gpu_load_autotune_results_from=$O/autotune_A1.txt"; run Z$k "$Z"; run C$k "" --release-cpu; done
else
  for k in 6 7; do run A$k "--xla_gpu_dump_autotune_results_to=$O/autotune_A$k.txt"; done        # part 1 reaches ~Z1 in 1 h (~7 min
  run L3 "--xla_gpu_load_autotune_results_from=$O/autotune_A1.txt"; run Z3 "$Z"                     # per process): the C arm runs here
  run C3 "" --release-cpu; run C4 "" --release-cpu
fi
echo "done $(date)"
