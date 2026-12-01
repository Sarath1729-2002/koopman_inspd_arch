#!/bin/bash
# VBench-Long on the protocol run (slurm/proto.sh): the 6 custom-prompt dims, each arm split into two halves of the prompts
# (10 work units on 4 GPUs). With --dev_flag the consistency dims also store the raw clip-to-clip (long-range) score. Then sf_cc/vb_proto.py -> results_proto_vb/PROTO.md with the pre-registered criteria P1-P6.
#SBATCH --job-name=vbproto
#SBATCH --account=aip-oberman
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --time=11:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda opencv
VB_ROOT=${VB_ROOT:-${SCRATCH:-/scratch/$USER}/vbench}; W=$VB_ROOT/work_proto
source $VB_ROOT/venv/bin/activate
export VBENCH_CACHE_DIR=$VB_ROOT/cache TORCH_HOME=$VB_ROOT/torch VB_HOME=$VB_ROOT/home HF_HUB_OFFLINE=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
mkdir -p $VB_ROOT/bin && printf '#!/bin/bash\necho "[offline] VBench tried to download: $*" >&2\nexit 4\n' > $VB_ROOT/bin/wget && chmod +x $VB_ROOT/bin/wget
export PATH=$VB_ROOT/bin:$PATH VB_OFFLINE=1
ARMS=${ARMS:-"base sink3 sink3_adp3_cache deepforcing deepforcing_adp3_cache"}; SRC=results_proto; P=${PROMPTS:-48-175}
lo=${P%-*}; hi=${P#*-}; mid=$(( (lo + hi + 1) / 2 ))
DIMS="subject_consistency background_consistency motion_smoothness dynamic_degree aesthetic_quality imaging_quality"
mkdir -p logs/vbench results_proto_vb/out $W
echo "===== $(date '+%F %T') node $(hostname)"
for a in $ARMS; do echo "  $a: $(ls $SRC/$a/*.mp4 2>/dev/null | wc -l) videos"; done
# work units: arm x half x pass
UNITS=()
for a in $ARMS; do for h in 0 1; do UNITS+=("$a:$h:in"); done; done
run_unit() {   # $1 = arm:half:pass  $2 = gpu
  IFS=: read a h pass <<< "$1"; local u=${a}__${pass}_h$h d=$W/videos/${a}__${pass}_h$h
  local s=$lo e=$((mid - 1)); [ $h = 1 ] && { s=$mid; e=$hi; }
  rm -rf $d $W/out/$u; mkdir -p $d
  for i in $(seq $s $e); do f=$SRC/$a/$(printf %04d $i).mp4; [ -s $f ] && cp $f $d/; done
  [ "$(ls $d | wc -l)" -gt 0 ] || { echo "[vb] $u: no videos"; return; }
  X="--dimension $DIMS"
  CUDA_VISIBLE_DEVICES=$2 timeout 6h python sf_cc/vb_launch.py --videos_path $d $X --mode long_custom_input --dev_flag \
      --output_path $W/out/$u > logs/vbench/proto_$u.log 2>&1 \
    && mkdir -p results_proto_vb/out/$u && cp $W/out/$u/*_eval_results.json results_proto_vb/out/$u/ && echo "[vb] $(date '+%T') $u done" \
    || { echo "[vb] $u FAILED"; grep -v Warning logs/vbench/proto_$u.log | tail -8; }
}
ORDER=("${UNITS[@]}")
for g in 0 1 2 3; do ( for ((k = g; k < ${#ORDER[@]}; k += 4)); do run_unit "${ORDER[$k]}" $g; done ) & done
wait
python sf_cc/vb_proto.py
echo "===== $(date '+%F %T') DONE -> results_proto_vb/PROTO.md"
