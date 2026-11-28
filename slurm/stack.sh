#!/bin/bash
# Complementarity with Deep Forcing (ST1-ST3 in sf_cc/bench.py), prompts 32-47, 120 s. Both jobs score + print verdicts.
#   stackDF   our cache-only anchor re-denoise INSIDE Deep Forcing's pipeline (DF code untouched; sf_cc/df_launch.py)
#   sink10    our pipeline with Deep Forcing's sink size, alone and with our correction
# Submit: bash slurm/stack.sh      Results: bash sf_cc/show.sh "third|Complementarity|stack minus"
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
a=$(OUT=results_sf_anchor3 PROMPTS=32-47 LAT=480 ADP=3 sbatch --parsable --job-name=stackDF --time=8:00:00 slurm/deepforcing.sh) && echo "stackDF -> $a"
b=$(OUT=results_sf_anchor3 PROMPTS=32-47 LAT=480 LPG=1 SMOKE_ARM=sink10_adp3_cache ARMS="sink10 sink10_adp3_cache" \
    sbatch --parsable --job-name=sink10 --time=8:00:00 slurm/sf.sh) && echo "sink10  -> $b"
