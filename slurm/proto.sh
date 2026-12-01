#!/bin/bash
# Overnight protocol run (Dec 1): the long-video protocol used by Rolling Forcing / FLEX / Disen-Forcing, on 128 fresh
# MovieGen prompts (48-175, never used before), 60 s, Self-Forcing base. Five arms:
#   base (no sink) | sink3 (frame sink) | sink3_adp3_cache (ours) | deepforcing | deepforcing_adp3_cache (stack)
# Jobs: generation (sf.sh), Deep Forcing x2 (deepforcing.sh), then VBench-Long + summary (vbench_proto.sh, starts when
# all three are done). Videos go to scratch (home quota); results_proto is a link to them.
# Submit (login node):  bash slurm/proto.sh        Results:  cat results_proto_vb/PROTO.md
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
P=${PROMPTS:-48-175}; S=/scratch/s/$USER/results_proto
mkdir -p $S && { [ -L results_proto ] || ln -sfn $S results_proto; }
[ -d ext/DeepForcing ] || { echo "MISSING ext/DeepForcing"; exit 1; }
a=$(OUT=results_proto PROMPTS=$P LAT=240 LPG=2 SMOKE_ARM=sink3_adp3_cache ARMS="base sink3 sink3_adp3_cache" \
    sbatch --parsable --job-name=protoG --time=10:00:00 slurm/sf.sh) && echo "generation   -> $a"
b=$(OUT=results_proto PROMPTS=$P LAT=240 ADP=0 sbatch --parsable --job-name=protoDF --time=10:00:00 slurm/deepforcing.sh) && echo "deepforcing  -> $b"
c=$(OUT=results_proto PROMPTS=$P LAT=240 ADP=3 sbatch --parsable --job-name=protoST --time=10:00:00 slurm/deepforcing.sh) && echo "stack        -> $c"
d=$(PROMPTS=$P sbatch --parsable --dependency=afterany:$a:$b:$c slurm/vbench_proto.sh) && echo "vbench       -> $d (waits for the three)"
