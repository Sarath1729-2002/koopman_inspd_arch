#!/bin/bash
# ONE-TIME, LOGIN node (needs internet): the ICS code (Shi, ..., Bang Liu, arXiv 2610.18547) installed into the Ouro venv,
# the Sudoku-Extreme and Maze-Hard datasets, and the released TRM checkpoints (seed 0). Everything on scratch.
#   bash slurm/ics_setup.sh 2>&1 | tee logs/ics_setup.log ; grep -E "FAILED|OK" logs/ics_setup.log
cd "$(dirname "$0")/.." || exit 1
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 cuda
source ${VENV:-$HOME/venvs/ouro}/bin/activate
export HF_HOME=$SCRATCH/hf PIP_CACHE_DIR=$SCRATCH/pip_cache
I=$SCRATCH/ICS; D=$SCRATCH/ics_data; C=$SCRATCH/ics_ckpt; mkdir -p $D $C logs
[ -d $I/.git ] || git clone -q https://github.com/icsearch/ICS $I
pip install -q --no-deps -e $I && echo "OK ics installed (no deps: torch/numpy from the ouro venv)" || echo "FAILED ics install"
for p in einops pyyaml safetensors huggingface_hub; do python -c "import ${p/pyyaml/yaml}" 2>/dev/null || pip install -q $p; done
python -c "import ics, ics.trm.model, ics.methods.trm; print('OK ics imports')" || echo "FAILED ics imports"
for t in sudoku maze; do
  [ -f $D/$t/test/dataset.json ] && { echo "OK data $t (exists)"; continue; }
  python -m ics data --task $t --out $D/$t > logs/ics_data_$t.log 2>&1 && echo "OK data $t" || { echo "FAILED data $t"; tail -5 logs/ics_data_$t.log; }
done
for t in sudoku maze; do
  [ -f $C/trm/$t/seed0/config.json ] && { echo "OK ckpt $t (exists)"; continue; }
  python -m ics download --model trm --task $t --seed 0 --out $C/trm/$t/seed0 > logs/ics_ckpt_$t.log 2>&1 \
    && echo "OK ckpt $t" || { echo "FAILED ckpt $t"; tail -5 logs/ics_ckpt_$t.log; }
done
du -sh $D $C
echo "----- done"
