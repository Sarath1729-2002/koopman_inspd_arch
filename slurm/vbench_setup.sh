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
# home quota is too small for a second torch: venv, pip cache and weights all live on scratch
VB_ROOT=${VB_ROOT:-${SCRATCH:-/scratch/$USER}/vbench}
step "clean the broken home venv + pip cache, then venv in $VB_ROOT"
rm -rf $HOME/venvs/vbench $HOME/.cache/pip
mkdir -p $VB_ROOT || { echo "FAILED cannot create $VB_ROOT (set VB_ROOT=<dir with space>)"; exit 1; }
export PIP_CACHE_DIR=$VB_ROOT/pipcache TMPDIR=$VB_ROOT/tmp; mkdir -p $TMPDIR
[ -d $VB_ROOT/venv ] || python -m venv $VB_ROOT/venv
source $VB_ROOT/venv/bin/activate
pip install -q --upgrade pip
step "torch + torchvision (cluster wheelhouse)"
pip install -q torch torchvision && echo OK || echo FAILED
step "VBench-Long dependencies"
for p in "setuptools<81" "numpy<2" decord openai-clip pyiqa scenedetect "moviepy<2" dreamsim easydict "timm>=0.9,<=1.0.12" scipy pyyaml omegaconf av tqdm; do
  pip install -q "$p" && echo "  OK $p" || echo "  FAILED $p"
done
# vbench is NOT pip-installed: its setup.py demands a visible GPU (login node has none). The code is used from
# ext/VBench via sys.path (vb_launch.py does the same in the job).
pip uninstall -q -y vbench 2>/dev/null
python -c "import open_clip" 2>/dev/null || { pip install -q "open_clip_torch<2.30" && echo "  OK open_clip_torch<2.30 (fits timm 1.0.12)"; }
export PYTHONPATH=$PWD/ext/VBench${PYTHONPATH:+:$PYTHONPATH}
step "import check"
python - <<'PY'
import importlib, torchvision.io as tio
tio.write_video = getattr(tio, 'write_video', lambda *a, **k: None)   # the job installs a real writer (vb_launch.py)
for m in ('torch', 'decord', 'clip', 'pyiqa', 'scenedetect', 'moviepy.editor', 'dreamsim', 'easydict', 'timm', 'open_clip', 'vbench', 'vbench2_beta_long'):
    try:
        importlib.import_module(m); print('  OK', m)
    except Exception as e:
        print('  FAILED', m, '->', repr(e)[:150])
PY
step "model weights (to $VB_ROOT/cache, DreamSim, DINOv2)"
export VBENCH_CACHE_DIR=$VB_ROOT/cache TORCH_HOME=$VB_ROOT/torch
# VBench-Long loads DreamSim from ~/.cache: vb_launch.py points HOME at $VB_ROOT/home, so prefetch there too
export VB_HOME=$VB_ROOT/home
# DreamSim calls torch.hub.set_dir(~/.cache), while subject_consistency loads DINOv2 from $TORCH_HOME/hub: point both at
# one folder (the one the first setup already filled) so whichever runs first, the weights are found offline
mkdir -p $VB_ROOT/cache/dreamsim $VB_HOME $TORCH_HOME
[ -L $VB_HOME/.cache ] || { rm -rf $VB_HOME/.cache; ln -s $VB_ROOT/cache/dreamsim $VB_HOME/.cache; }
[ -L $TORCH_HOME/hub ] || { rm -rf $TORCH_HOME/hub; ln -s $VB_ROOT/cache/dreamsim $TORCH_HOME/hub; }
HOME=$VB_HOME python - <<'PY'
import torch; torch.cuda.current_device = lambda: 0
from vbench.utils import init_submodules, CACHE_DIR
dims = ['subject_consistency', 'background_consistency', 'motion_smoothness', 'dynamic_degree', 'aesthetic_quality', 'imaging_quality']
try:
    init_submodules(dims); print('  OK vbench weights in', CACHE_DIR)
    # aesthetic_quality downloads its LAION linear head lazily, at evaluation time (no internet there): fetch it now
    import os, urllib.request
    p = os.path.join(CACHE_DIR, 'aesthetic_model', 'emb_reader', 'sa_0_4_vit_l_14_linear.pth')
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve('https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth', p)
    print('  OK aesthetic head', os.path.getsize(p), 'bytes')
    # in this mode VBench calls clip.load('ViT-L/14') (aesthetic) and clip.load('ViT-B/32') (background, in-clip part),
    # which download to ~/.cache/clip at evaluation time; HOME is $VB_HOME here and in the job, so fetch them now
    import clip
    for name in ('ViT-L/14', 'ViT-B/32'):
        f = clip.clip._download(clip.clip._MODELS[name], os.path.expanduser('~/.cache/clip'))
        print('  OK clip', name, f)
except Exception as e:
    print('  FAILED vbench weights ->', repr(e)[:200])
try:
    from dreamsim import dreamsim
    import os
    dreamsim(pretrained=True, cache_dir=os.path.expanduser('~/.cache'), device='cpu'); print('  OK dreamsim')
except Exception as e:
    print('  FAILED dreamsim ->', repr(e)[:200])
try:
    torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14'); print('  OK dinov2 (torch hub)')
except Exception as e:
    print('  FAILED dinov2 ->', repr(e)[:200])
PY
rm -rf $TMPDIR $PIP_CACHE_DIR
du -sh $VB_ROOT 2>/dev/null
echo "----- done: paste any FAILED lines"
