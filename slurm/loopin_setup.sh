#!/bin/bash
# LOGIN node, once: download GPT-2 small/medium/large/xl and Qwen2.5 0.5B/1.5B/3B/7B (base) into $SCRATCH/hf (~35 GB).
#   bash slurm/loopin_setup.sh
module load gcc arrow python/3.11 cuda
source ${VENV:-$HOME/venvs/ouro}/bin/activate
export HF_HOME=$SCRATCH/hf
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE      # an inherited offline flag blocks every download
mkdir -p logs/loopin_dl
echo "HF_HOME=$HF_HOME  free on scratch: $(df -h $SCRATCH | awk 'NR==2{print $4}')"
for m in openai-community/gpt2 openai-community/gpt2-medium openai-community/gpt2-large openai-community/gpt2-xl \
         Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B; do
  log=logs/loopin_dl/${m//\//__}.log
  for try in 1 2; do
    python - "$m" > $log 2>&1 <<'PY' && break
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'merges.txt', 'vocab.json'])
PY
  done
  if [ $? -eq 0 ] && ! grep -q -E "Error|Traceback" $log; then echo "OK $m"; else echo "FAILED $m:"; grep -v Warning $log | tail -3; fi
done
