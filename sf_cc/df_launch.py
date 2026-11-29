"""Runs Deep Forcing's inference.py (cwd = ext/DeepForcing) with two compatibility shims for our cluster env, the
same ones run_sf.py uses for Self-Forcing, plus (0) a stub for lmdb, which only the training datasets use: (1) torchvision >= 0.24 has no torchvision.io.write_video -> an av/libx264
writer (crf 18, like run_sf.write_mp4); (2) flash-attn wheels do not match this torch -> PyTorch SDPA.
Deep Forcing's own code is not modified. Usage: python /path/sf_cc/df_launch.py <inference.py args>"""
import os, runpy, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd()); sys.path.insert(1, REPO)
import numpy as np, torch, torchvision.io as tio


def write_video(path, video, fps=16, **kw):
    import av
    x = video.detach().cpu() if torch.is_tensor(video) else torch.as_tensor(video)
    x = x.clamp(0, 255).to(torch.uint8).numpy()   # [T, H, W, C]
    with av.open(path, 'w') as c:
        st = c.add_stream('libx264', rate=int(fps)); st.width, st.height, st.pix_fmt = x.shape[2], x.shape[1], 'yuv420p'
        st.options = {'crf': '18'}
        for f in x:
            for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format='rgb24')):
                c.mux(pk)
        for pk in st.encode():
            c.mux(pk)


import importlib, types
for opt in ('lmdb',):   # only used by Deep Forcing's training datasets; inference never calls it
    try:
        importlib.import_module(opt)
    except ImportError:
        sys.modules[opt] = types.ModuleType(opt)
if not hasattr(tio, 'write_video'):
    tio.write_video = write_video
import pipeline  # noqa: F401  Deep Forcing's pipeline -> loads its wan modules
from sf_cc.run_sf import patch_flash_attention
patch_flash_attention()
ADP = int(os.environ.get('DF_ADP', '0'))   # >0: stack our cache-only anchor re-denoise on top of Deep Forcing


class AnchorWrap:
    """Wraps Deep Forcing's generator during inference. Deep Forcing's own cache logic (deep sink, participative
    compression) is untouched; we only (a) keep a second cache of the same layout holding the opening chunk at every
    position and (b) every 4 chunks, before the clean-context write, re-noise the finished chunk to the ADP-th smallest
    timestep and denoise it once against that anchor cache, and write THAT into Deep Forcing's cache (the viewer keeps
    the uncorrected chunk) -- the same operation as run_sf.py's adpN_cache."""
    def __init__(s, gen, pipe):
        s.g, s.p, s.anchor, s.z0, s.blk = gen, pipe, None, None, 0

    def __getattr__(s, k):
        return getattr(s.g, k)

    def __call__(s, **kw):
        t = kw['timestep']; p = s.p
        if int(t.flatten()[0]) != int(p.args.context_noise):
            return s.g(**kw)                                   # a denoising step: unchanged
        z, cs = kw['noisy_image_or_video'], kw['current_start']
        if cs == 0:                                            # new video: fresh anchor cache
            main = p.kv_cache1; p._initialize_kv_cache(batch_size=z.shape[0], dtype=z.dtype, device=z.device)
            s.anchor, p.kv_cache1 = p.kv_cache1, main
            s.z0, s.blk = z.clone(), 0
        elif s.blk % 4 == 0:
            nz = sorted({float(v) for v in p.denoising_step_list if float(v) > 0})
            tp = nz[min(ADP, len(nz)) - 1]
            B, F_ = z.shape[:2]
            zn = p.scheduler.add_noise(z.flatten(0, 1), torch.randn_like(z.flatten(0, 1)),
                                       tp * torch.ones([B * F_], device=z.device, dtype=torch.long)).unflatten(0, z.shape[:2])
            _, z = s.g(noisy_image_or_video=zn, conditional_dict=kw['conditional_dict'],
                       timestep=torch.ones([B, F_], device=z.device, dtype=torch.int64) * tp, kv_cache=s.anchor,
                       crossattn_cache=kw['crossattn_cache'], current_start=cs)
            kw = dict(kw, noisy_image_or_video=z)
        out = s.g(**kw)                                        # Deep Forcing's own clean-context write
        s.g(**dict(kw, noisy_image_or_video=s.z0, kv_cache=s.anchor))   # the anchor cache sees the opening chunk
        s.blk += 1
        return out


if ADP > 0:
    import pipeline as _pl
    _orig = _pl.CausalInferencePipeline.inference

    def _inference(self, *a, **k):
        # the pipeline is an nn.Module, which refuses non-Module attributes; swap the entry in _modules directly
        g = self._modules['generator']; self._modules['generator'] = AnchorWrap(g, self)
        try:
            return _orig(self, *a, **k)
        finally:
            self._modules['generator'] = g
    _pl.CausalInferencePipeline.inference = _inference
    print(f'[df_launch] stacking anchor re-denoise (adp{ADP}, cache-only) on Deep Forcing', flush=True)
sys.argv = ['inference.py'] + sys.argv[1:]
runpy.run_path('inference.py', run_name='__main__')
