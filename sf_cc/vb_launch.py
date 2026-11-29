"""Runs VBench-Long's eval_long.py with the torchvision write_video shim (removed in torchvision >= 0.24; VBench-Long
uses it to write the split clips). VBench's code is not modified.  Usage: python sf_cc/vb_launch.py <eval_long args>"""
import os, runpy, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VB = os.path.join(REPO, 'ext', 'VBench')
sys.path.insert(0, VB)
import torchvision.io as tio
if not hasattr(tio, 'write_video'):
    sys.path.insert(1, REPO)
    import importlib.util
    spec = importlib.util.spec_from_file_location('dfl', os.path.join(REPO, 'sf_cc', 'df_launch.py'))
    src = open(spec.origin).read().split('if not hasattr(tio')[0]       # reuse the av writer defined there
    g = {'__file__': spec.origin}; exec(compile(src.replace('sys.path.insert(0, os.getcwd()); sys.path.insert(1, REPO)', ''), spec.origin, 'exec'), g)
    tio.write_video = g['write_video']
sys.argv = ['eval_long.py'] + sys.argv[1:]
runpy.run_path(os.path.join(VB, 'vbench2_beta_long', 'eval_long.py'), run_name='__main__')
