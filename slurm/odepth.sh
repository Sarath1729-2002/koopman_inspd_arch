#!/bin/bash
# Ouro past trained depth, video lessons carried back (rdiag/odepth.py): cache-only depth freeze + depth anchor,
# GSM8k answers on the last 400 test questions. Ouro-1.4B on GPUs 0-1, Ouro-2.6B on GPUs 2-3. Report in the job.
# Submit: sbatch slurm/odepth.sh      Results: cat results_rdiag/ODEPTH.md
#SBATCH --job-name=odepth
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda
source "${VENV:-$HOME/venvs/ouro}/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="${RD_HF_HOME:-$SCRATCH/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p logs/odepth results_rdiag
echo "===== $(date '+%F %T') node $(hostname)"
CUDA_VISIBLE_DEVICES=0 timeout 40m python -m rdiag.odepth --smoke > logs/odepth/smoke.log 2>&1 && echo "SMOKE OK" \
  || { echo "SMOKE FAILED"; grep -v Warning logs/odepth/smoke.log | tail -25; exit 1; }
grep "reproduction error" logs/odepth/smoke.log
run() { CUDA_VISIBLE_DEVICES=$1 python -m rdiag.odepth --model $2 --conds $3 --tag $4 --bs $5 > logs/odepth/$4.log 2>&1 \
          || { echo "[odepth] $4 FAILED"; grep -v Warning logs/odepth/$4.log | tail -10; }; }
run 0 ByteDance/Ouro-1.4B T4,T6,T6_freeze,T6_anchor 14a 16 &
run 1 ByteDance/Ouro-1.4B T8,T8_freeze,T8_anchor 14b 16 &
run 2 ByteDance/Ouro-2.6B T4,T6,T6_freeze,T6_anchor 26a 8 &
run 3 ByteDance/Ouro-2.6B T8,T8_freeze,T8_anchor 26b 8 &
wait
grep -h "^\[odepth\]" logs/odepth/1*.log logs/odepth/2*.log
python -m rdiag.odepth_report
echo "===== $(date '+%F %T') DONE -> results_rdiag/ODEPTH.md"
