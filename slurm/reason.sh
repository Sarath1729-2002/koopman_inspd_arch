#!/bin/bash
# Submit the overnight reasoning runs (login node, after `bash slurm/ics_setup.sh` once):  bash slurm/reason.sh
cd "$(dirname "$0")/.." || exit 1
a=$(sbatch --parsable slurm/reason_ouro.sh) && echo "ouro replication -> $a"
b=$(sbatch --parsable slurm/reason_trm.sh) && echo "trm / ics        -> $b"
