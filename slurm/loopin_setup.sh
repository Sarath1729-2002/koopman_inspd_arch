#!/bin/bash
# LOGIN node, once: download GPT-2 small/medium/large/xl and Qwen2.5 0.5B/1.5B/3B/7B (base) into $SCRATCH/hf (~35 GB).
#   bash slurm/loopin_setup.sh 2>&1 | tail -12
module load gcc arrow python/3.11 cuda
source ${VENV:-$HOME/venvs/ouro}/bin/activate
export HF_HOME=$SCRATCH/hf
for m in openai-community/gpt2 openai-community/gpt2-medium openai-community/gpt2-large openai-community/gpt2-xl \
         Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B; do
  python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','merges.txt','vocab.json'])" \
    > /dev/null 2>&1 && echo "OK $m" || echo "FAILED $m"
done
