#!/bin/bash
# VBench-Long (official) on the prompt 32-47 videos: Self-Forcing sink3 / ours / Deep Forcing / stack, CausVid sink3 / ours.
# Needs: bash slurm/vbench_setup.sh once on the login node.  Submit: sbatch slurm/vbench.sh
# Results printed at the end + results_vbench/VBENCH.md (criteria VB1-VB3 in sf_cc/vb_summary.py)
#SBATCH --job-name=vbench
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda opencv
VB_ROOT=${VB_ROOT:-${SCRATCH:-/scratch/$USER}/vbench}; W=$VB_ROOT/work   # videos + split clips on scratch (home quota)
source $VB_ROOT/venv/bin/activate
export VBENCH_CACHE_DIR=$VB_ROOT/cache TORCH_HOME=$VB_ROOT/torch VB_HOME=$VB_ROOT/home HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
ARMS=${ARMS:-"sink3 sink3_adp3_cache deepforcing deepforcing_adp3_cache causvid_sink3 causvid_sink3_adp3_cache"}
SRC=${SRC:-results_sf_anchor3}
DIMS="subject_consistency background_consistency motion_smoothness dynamic_degree aesthetic_quality imaging_quality"
mkdir -p logs/vbench results_vbench/out $W
# no internet on compute nodes: any download VBench tries must fail at once, not hang for hours
mkdir -p $VB_ROOT/bin && printf '#!/bin/bash\necho "[offline] VBench tried to download: $*  -> rerun slurm/vbench_setup.sh" >&2\nexit 4\n' > $VB_ROOT/bin/wget && chmod +x $VB_ROOT/bin/wget
export PATH=$VB_ROOT/bin:$PATH VB_OFFLINE=1
[ -s $VBENCH_CACHE_DIR/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth ] || { echo "aesthetic head missing: run bash slurm/vbench_setup.sh"; exit 1; }
for f in ViT-L-14.pt ViT-B-32.pt; do [ -s $VB_HOME/.cache/clip/$f ] || { echo "CLIP $f missing: run bash slurm/vbench_setup.sh"; exit 1; }; done
[ -L $VB_HOME/.cache ] && [ -L $TORCH_HOME/hub ] || { echo "run bash slurm/vbench_setup.sh first (cache links missing)"; exit 1; }
echo "===== $(date '+%F %T') node $(hostname)"
# smoke: one video, all six dimensions (any missing weight fails here, in seconds, with the file named)
rm -rf $W/smoke && mkdir -p $W/smoke/v && cp $SRC/sink3/0032.mp4 $W/smoke/v/
CUDA_VISIBLE_DEVICES=0 timeout 2400 python sf_cc/vb_launch.py --videos_path $W/smoke/v --dimension $DIMS --mode long_custom_input \
    --dev_flag --output_path $W/smoke/out > logs/vbench/smoke.log 2>&1 && ls $W/smoke/out/*_eval_results.json > /dev/null 2>&1 \
    && echo "SMOKE OK" || { echo "SMOKE FAILED"; grep -v Warning logs/vbench/smoke.log | tail -30; exit 1; }
i=0
for a in $ARMS; do
  g=$((i % 4)); i=$((i + 1))
  ( d=$W/videos/$a; rm -rf $d; mkdir -p $d
    for f in $SRC/$a/00{32..47}.mp4; do [ -s $f ] && cp $f $d/; done
    [ "$(ls $d | wc -l)" -gt 0 ] || { echo "[vbench] $a: no videos"; exit 0; }
    CUDA_VISIBLE_DEVICES=$g timeout 5h python sf_cc/vb_launch.py --videos_path $d --dimension $DIMS --mode long_custom_input --dev_flag \
        --output_path $W/out/$a > logs/vbench/$a.log 2>&1 \
        && mkdir -p results_vbench/out/$a && cp $W/out/$a/*_eval_results.json results_vbench/out/$a/ && echo "[vbench] $(date '+%T') $a done" \
        || { echo "[vbench] $a FAILED"; grep -v Warning logs/vbench/$a.log | tail -8; } ) &
  [ $((i % 4)) -eq 0 ] && wait
done
wait
python sf_cc/vb_summary.py
echo "===== $(date '+%F %T') DONE"
