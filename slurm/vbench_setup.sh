#!/bin/bash
# ONE-TIME, on the LOGIN node (needs internet): VBench-Long in its own venv + all model weights for the six
# custom-input dimensions. Re-runnable; each step reports OK / FAILED.   bash slurm/vbench_setup.sh
cd "$(dirname "$0")/.." || exit 1
set -u
unset VIRTUAL_ENV PYTHONHOME; PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/venvs/' | paste -sd: -)
module load gcc arrow python/3.11 opencv
step() { echo "----- $1"; }
step "clone VBench"
[ -d ext/VBench ] || git clone -q https://github.com/Vchitect/VBench.git ext/VBench && echo OK
step "venv ~/venvs/vbench"
[ -d $HOME/venvs/vbench ] || python -m venv $HOME/venvs/vbench
source $HOME/venvs/vbench/bin/activate
pip install -q --upgrade pip
step "torch + torchvision (cluster wheelhouse)"
pip install -q torch torchvision && echo OK || echo FAILED
step "VBench-Long dependencies"
for p in "numpy<2" decord openai-clip pyiqa "scenedetect[opencv]" "moviepy<2" dreamsim easydict "timm>=0.9,<=1.0.12" scipy pyyaml omegaconf av tqdm; do
  pip install -q "$p" && echo "  OK $p" || echo "  FAILED $p"
done
pip install -q --no-deps -e ext/VBench && echo "  OK vbench (editable, no deps)" || echo "  FAILED vbench"
step "import check"
python - <<'PY'
import importlib
for m in ('torch', 'decord', 'clip', 'pyiqa', 'scenedetect', 'moviepy.editor', 'dreamsim', 'easydict', 'timm', 'vbench'):
    try:
        importlib.import_module(m); print('  OK', m)
    except Exception as e:
        print('  FAILED', m, '->', repr(e)[:150])
PY
step "model weights (to ~/.cache/vbench, DreamSim, DINOv2)"
export VBENCH_CACHE_DIR=$HOME/.cache/vbench TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}
python - <<'PY'
import torch; torch.cuda.current_device = lambda: 0
from vbench.utils import init_submodules, CACHE_DIR
dims = ['subject_consistency', 'background_consistency', 'motion_smoothness', 'dynamic_degree', 'aesthetic_quality', 'imaging_quality']
try:
    init_submodules(dims); print('  OK vbench weights in', CACHE_DIR)
except Exception as e:
    print('  FAILED vbench weights ->', repr(e)[:200])
try:
    from dreamsim import dreamsim
    dreamsim(pretrained=True, cache_dir=CACHE_DIR + '/dreamsim', device='cpu'); print('  OK dreamsim')
except Exception as e:
    print('  FAILED dreamsim ->', repr(e)[:200])
try:
    torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14'); print('  OK dinov2 (torch hub)')
except Exception as e:
    print('  FAILED dinov2 ->', repr(e)[:200])
PY
echo "----- done: paste any FAILED lines"
