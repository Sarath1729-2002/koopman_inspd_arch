#!/bin/bash
# Ouro replication on FRESH GSM8k test questions 0-918 (the first run used 919-1318): depths 4-7, plain and freeze,
# Ouro-1.4B and Ouro-2.6B. Criteria R1-R3 in rdiag/reason_report.py.
#SBATCH --job-name=rsn_ouro
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=11:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda
source "${VENV:-$HOME/venvs/ouro}/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME="${RD_HF_HOME:-$SCRATCH/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p logs/reason results_rdiag/rep
echo "===== $(date '+%F %T') node $(hostname)"
run() { CUDA_VISIBLE_DEVICES=$1 python -m rdiag.odepth --model $2 --conds $3 --tag $4 --bs $5 --q_start 0 --gen_n 919 \
          --out results_rdiag/rep > logs/reason/ouro_$4.log 2>&1 || { echo "[ouro] $4 FAILED"; grep -v Warning logs/reason/ouro_$4.log | tail -10; }; }
run 0 ByteDance/Ouro-1.4B T4,T5,T6,T6_freeze 14a 16 &
run 1 ByteDance/Ouro-1.4B T5_freeze,T7,T7_freeze 14b 16 &
run 2 ByteDance/Ouro-2.6B T4,T5,T6,T6_freeze 26a 8 &
run 3 ByteDance/Ouro-2.6B T5_freeze,T7,T7_freeze 26b 8 &
wait
grep -h "GSM8k acc" logs/reason/ouro_*.log
python -m rdiag.reason_report
echo "===== $(date '+%F %T') DONE -> results_rdiag/REASON.md"
