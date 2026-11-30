"""Runs VBench-Long's eval_long.py with a torchvision write_video shim (removed in torchvision >= 0.24; VBench-Long
uses it to write the split clips). VBench's own code is not modified.  Usage: python sf_cc/vb_launch.py <eval_long args>"""
import os, runpy, sys
if os.environ.get('VB_HOME'):   # VBench-Long hard-codes DreamSim's cache to ~/.cache: same dir the setup prefetched into
    os.environ['HOME'] = os.environ['VB_HOME']
if os.environ.get('VB_OFFLINE'):   # compute nodes have no internet: a download attempt fails in seconds, not hours
    import socket; socket.setdefaulttimeout(15)
from fractions import Fraction
import numpy as np, torch
import torchvision.io as tio

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VB = os.path.join(REPO, 'ext', 'VBench')
sys.path.insert(0, VB)


def write_video(path, video, fps=16, **kw):
    import av
    x = video.detach().cpu() if torch.is_tensor(video) else torch.as_tensor(np.asarray(video))
    x = x.clamp(0, 255).to(torch.uint8).numpy()   # [T, H, W, C]
    with av.open(path, 'w') as c:
        st = c.add_stream('libx264', rate=Fraction(fps).limit_denominator(1000))
        st.width, st.height, st.pix_fmt = x.shape[2] // 2 * 2, x.shape[1] // 2 * 2, 'yuv420p'
        st.options = {'crf': '18'}
        for f in x:
            f = np.ascontiguousarray(f[:st.height, :st.width])
            for pk in st.encode(av.VideoFrame.from_ndarray(f, format='rgb24')):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


if not hasattr(tio, 'write_video'):
    tio.write_video = write_video
sys.argv = ['eval_long.py'] + sys.argv[1:]
os.chdir(VB) if os.environ.get('VB_CHDIR') else None
runpy.run_path(os.path.join(VB, 'vbench2_beta_long', 'eval_long.py'), run_name='__main__')
