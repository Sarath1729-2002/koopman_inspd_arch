#!/bin/bash
# Sequence- vs depth-recurrence, representation side (rdiag/loopin.py): can token-pretrained models read their own
# last-layer state as input, and does that get worse with scale? 8 models, no training. ~1 h.
# Needs: bash slurm/loopin_setup.sh once.   Submit: sbatch slurm/loopin.sh   Results: cat results_rdiag/LOOPIN.md
#SBATCH --job-name=loopin
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda
source "${VENV:-$HOME/venvs/ouro}/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HOME=$SCRATCH/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p logs/loopin results_rdiag/loopin
echo "===== $(date '+%F %T') node $(hostname)"
CUDA_VISIBLE_DEVICES=0 timeout 15m python -m rdiag.loopin --model openai-community/gpt2 --smoke > logs/loopin/smoke.log 2>&1 \
  && echo "SMOKE OK" || { echo "SMOKE FAILED"; grep -v Warning logs/loopin/smoke.log | tail -25; exit 1; }
lane() { g=$1; shift; for m in "$@"; do CUDA_VISIBLE_DEVICES=$g python -m rdiag.loopin --model $m > logs/loopin/${m//\//__}.log 2>&1 \
           && grep "^\[loopin\]" logs/loopin/${m//\//__}.log || { echo "[loopin] $m FAILED"; grep -v Warning logs/loopin/${m//\//__}.log | tail -6; }; done; }
lane 0 openai-community/gpt2 openai-community/gpt2-xl &
lane 1 openai-community/gpt2-medium openai-community/gpt2-large &
lane 2 Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-7B &
lane 3 Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B &
wait
python -m rdiag.loopin_report
echo "===== $(date '+%F %T') DONE -> results_rdiag/LOOPIN.md"
