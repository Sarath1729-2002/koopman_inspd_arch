#!/bin/bash
# W1 kill test (jwm/online.py): is a frozen JEPA world model's error systematic within an episode, so a correction fitted
# online from the errors already seen improves later predictions? DINO-WM + JEPA-WM on Push-T and Wall. ~1-3 h.
# Needs the jepa-wms setup from before (jwm/prep.sh, jwm/fetch.sh).  Submit: sbatch slurm/jwm_online.sh
# Results: cat results_jwm/ONLINE.md
#SBATCH --job-name=jwmon
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda opencv
source "${JWM_VENV:-$HOME/venvs/sf}/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
export JEPAWM_DSET=$SCRATCH/jepa_dset JEPAWM_LOGS=$SCRATCH/jepa_logs JEPAWM_CKPT=$SCRATCH/jepa_ckpt JEPAWM_OSSCKPT=$SCRATCH/jepa_ckpt
export TORCH_HOME=$SCRATCH/torch_jwm HF_HOME=$SCRATCH/hf_jwm HF_HUB_OFFLINE=1
mkdir -p logs/jwm results_jwm
echo "===== $(date '+%F %T') node $(hostname)"
CUDA_VISIBLE_DEVICES=0 timeout 30m python -m jwm.online --model dino_wm_wall --smoke > logs/jwm/online_smoke.log 2>&1 && echo "SMOKE OK" \
  || { echo "SMOKE FAILED"; grep -v Warning logs/jwm/online_smoke.log | tail -30; exit 1; }
run() { CUDA_VISIBLE_DEVICES=$1 python -m jwm.online --model $2 --T $3 --k $4 > logs/jwm/online_$2.log 2>&1 \
          || { echo "[online] $2 FAILED"; grep -v Warning logs/jwm/online_$2.log | tail -10; }; }
run 0 dino_wm_wall 9 3 &
run 1 jepa_wm_wall 9 3 &
run 2 dino_wm_pusht 11 4 &
run 3 jepa_wm_pusht 11 4 &
wait
grep -h "^\[online\]\|^model" logs/jwm/online_*_*.log
python -m jwm.online_report
echo "===== $(date '+%F %T') DONE -> results_jwm/ONLINE.md"
