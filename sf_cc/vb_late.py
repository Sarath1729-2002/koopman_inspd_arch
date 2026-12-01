"""Late-window and over-time re-read of the finished VBench-Long run (no GPU, no new scoring).
VBench-Long cuts each 120 s video into 2 s clips, scores every clip on its own, and averages the clips
(w_clip2clip = 0, so the consistency dims never compare late clips with early ones). Our own metrics measure drift
from the opening and quality late in the video. This script reads the per-clip scores VBench already saved and asks
the same late-video questions with VBench's own scorers.
Criteria (fixed before running; Self-Forcing, prompts 32-47, paired by prompt, 95% bootstrap CI):
  VL1: sink3_adp3_cache - sink3, aesthetic_quality averaged over the last 5 clips (last 10 s), CI > 0
  VL2: same comparison, slope of aesthetic_quality over clip index (per prompt, least squares), CI > 0
  VL3: deepforcing_adp3_cache - deepforcing, aesthetic_quality over the last 5 clips, CI > 0
  Reported, no criterion: imaging_quality late window and slope; CausVid; first-5-clip window as a check.
Usage: python sf_cc/vb_late.py   ->  results_vbench/VBENCH_LATE.md"""
import glob, json, os, re, numpy as np
rng = np.random.default_rng(0)
DIMS = ['aesthetic_quality', 'imaging_quality', 'dynamic_degree']
PAIRS = [('sink3_adp3_cache', 'sink3'), ('deepforcing_adp3_cache', 'deepforcing'), ('deepforcing', 'sink3'),
         ('causvid_sink3_adp3_cache', 'causvid_sink3')]


def clips(arm):
    """{prompt: {dim: [(clip_idx, score), ...]}} from the detailed (per-clip) part of VBench's json."""
    out = {}
    for f in glob.glob(f'results_vbench/out/{arm}/*_eval_results.json'):
        for d, v in json.load(open(f)).items():
            if d not in DIMS or not isinstance(v, list):
                continue
            for part in v:
                if not isinstance(part, list):
                    continue
                for e in part:
                    if not isinstance(e, dict) or 'video_path' not in e or not isinstance(e.get('video_results'), (int, float)):
                        continue
                    m = re.search(r'(\d{4})_(\d{3})\.mp4$', str(e['video_path']))
                    if m:
                        y = float(e['video_results']) / (100. if d == 'imaging_quality' and e['video_results'] > 1.5 else 1.)
                        out.setdefault(m.group(1), {}).setdefault(d, {})[int(m.group(2))] = y
    return out


def boot(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan,) * 3
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return (x.mean(), *np.percentile(b, [2.5, 97.5]))


def stats(c):
    idx = np.array(sorted(c)); y = np.array([c[i] for i in idx])
    return {'first5': y[:5].mean(), 'last5': y[-5:].mean(), 'all': y.mean(),
            'slope_per_10s': np.polyfit(idx, y, 1)[0] * 5 if len(idx) > 2 else np.nan, 'n_clips': len(idx)}


if __name__ == '__main__':
    A = {a: clips(a) for a in {x for p in PAIRS for x in p}}
    L = ['# VBench-Long scorers, late window and trend (per-clip scores from the finished run)', '',
         f"clips per video: {sorted({len(v.get('aesthetic_quality', {})) for a in A.values() for v in a.values()})}", '']
    res = {}
    for d in DIMS:
        L += [f'## {d}', '', '| comparison | n | first 10 s | whole video | last 10 s | slope per 10 s |', '|---|---|---|---|---|---|']
        for a, r in PAIRS:
            ids = sorted(k for k in set(A[a]) & set(A[r]) if d in A[a][k] and d in A[r][k])
            if not ids:
                continue
            S = {k: [stats(A[a][i][d])[k] - stats(A[r][i][d])[k] for i in ids] for k in ('first5', 'all', 'last5', 'slope_per_10s')}
            B = {k: boot(v) for k, v in S.items()}; res[(d, a, r)] = B
            f = lambda t: f'{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]'
            L.append(f'| {a} − {r} | {len(ids)} | {f(B["first5"])} | {f(B["all"])} | {f(B["last5"])} | {f(B["slope_per_10s"])} |')
        L.append('')
    g = lambda d, a, r, k: res.get((d, a, r), {}).get(k, (np.nan,) * 3)[1]
    crit = {'VL1': g('aesthetic_quality', 'sink3_adp3_cache', 'sink3', 'last5') > 0,
            'VL2': g('aesthetic_quality', 'sink3_adp3_cache', 'sink3', 'slope_per_10s') > 0,
            'VL3': g('aesthetic_quality', 'deepforcing_adp3_cache', 'deepforcing', 'last5') > 0}
    L += ['## Pre-registered', ''] + [f'- {k}: {"PASS" if v else "FAIL"}' for k, v in crit.items()]
    open('results_vbench/VBENCH_LATE.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
