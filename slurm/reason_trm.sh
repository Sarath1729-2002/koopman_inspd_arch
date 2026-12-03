#!/bin/bash
# TRM through the ICS code: reset the scratch state z_L every P segments (keep the answer state), vs plain TRM and a
# same-size random kick, on Sudoku-Extreme (first 4096 test boards) and Maze-Hard (1000). Plus ICS's own trm and ics
# evaluations on the same Sudoku boards as reference. Criteria T1-T3 in rdiag/trm_reset.py.
#SBATCH --job-name=rsn_trm
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda
source "${VENV:-$HOME/venvs/ouro}/bin/activate"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONWARNINGS=ignore OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
D=$SCRATCH/ics_data; C=$SCRATCH/ics_ckpt/trm
mkdir -p logs/reason results_rdiag/ics_ref
echo "===== $(date '+%F %T') node $(hostname)"
CUDA_VISIBLE_DEVICES=0 timeout 20m python -m rdiag.trm_reset --task sudoku --ckpt $C/sudoku/seed0 --data $D/sudoku --smoke \
  > logs/reason/trm_smoke.log 2>&1 && { echo "SMOKE OK"; grep "hook fired" logs/reason/trm_smoke.log; } \
  || { echo "SMOKE FAILED"; grep -v Warning logs/reason/trm_smoke.log | tail -25; exit 1; }
( CUDA_VISIBLE_DEVICES=0 python -m rdiag.trm_reset --task sudoku --ckpt $C/sudoku/seed0 --data $D/sudoku --limit 4096 --batch 4096 \
    > logs/reason/trm_sudoku.log 2>&1 || { echo "[trm] sudoku FAILED"; tail -10 logs/reason/trm_sudoku.log; } ) &
( CUDA_VISIBLE_DEVICES=1 python -m rdiag.trm_reset --task maze --ckpt $C/maze/seed0 --data $D/maze --limit 1000 --batch 1000 --n_cal 200 \
    > logs/reason/trm_maze.log 2>&1 || { echo "[trm] maze FAILED"; tail -10 logs/reason/trm_maze.log; } ) &
( CUDA_VISIBLE_DEVICES=2 timeout 6h python -m ics eval --method trm --task sudoku --ckpt $C/sudoku/seed0 --data $D/sudoku --out results_rdiag/ics_ref \
    --limit 4096 --overwrite > logs/reason/ics_ref_trm.log 2>&1 || echo "[ref] trm FAILED" ) &
( CUDA_VISIBLE_DEVICES=3 timeout 6h python -m ics eval --method ics --task sudoku --ckpt $C/sudoku/seed0 --data $D/sudoku --out results_rdiag/ics_ref \
    --limit 4096 --overwrite > logs/reason/ics_ref_ics.log 2>&1 || { echo "[ref] ics FAILED"; tail -8 logs/reason/ics_ref_ics.log; } ) &
wait
grep -h "^\[trm\]" logs/reason/trm_sudoku.log logs/reason/trm_maze.log
echo "--- ICS reference (same 4096 Sudoku boards)"; grep -h "raw" logs/reason/ics_ref_*.log
python -m rdiag.reason_report
echo "===== $(date '+%F %T') DONE -> results_rdiag/REASON.md"
