"""Summary of a VBench-Long run in the long-video protocol used by Rolling Forcing / FLEX / Disen-Forcing.
Reads VBench's saved json (one folder per work unit: <arm>__in_h0, <arm>__in_h1, or plain <arm>) and reports per arm:
  - the 6 custom-prompt dims as VBench-Long scores them (2 s clips; with --dev_flag the two consistency dims are
    0.5 x in-clip + 0.5 x mapped clip-to-clip, VBench's own fusion)
  - quality6: VBench's Quality-Score recipe (min-max normalisation + weights, dynamic degree x0.5) over these 6 dims, x100
    (the leaderboard Quality Score also has temporal flickering, so this is not identical to it)
  - drift_q: |imaging quality, first 3 clips (0-6 s) - last 3 clips| x100, the Delta-Quality-Drift of Rolling Forcing
    (they use 5 s windows; VBench clips are 2 s, so 6 s here). drift_q_signed = last - first (negative = degrades)
  - c2c_subject / c2c_background: VBench's raw clip-to-clip consistency (first frame of every 2 s clip, across the video)
    = long-range consistency, read from the fused results
  - 30 s window (clips 0-14) for the per-clip dims
Pre-registered for the protocol run (results_proto_vb; Self-Forcing, prompts 48-175, 60 s, paired by prompt, 95% CI):
  P1 drift_q: ours (sink3_adp3_cache) - sink3, CI upper < 0
  P2 quality6: ours - sink3, CI lower > 0
  P3 c2c_subject: ours - sink3, CI lower > 0
  P4 c2c_subject: ours - deepforcing, CI lower > 0
  P5 quality6: stack (deepforcing_adp3_cache) - deepforcing, CI lower > 0
  P6 (sanity, replicates the published frame-sink effect) drift_q: sink3 - base, CI upper < 0
Usage: python sf_cc/vb_proto.py [--root results_proto_vb]"""
import argparse, glob, json, os, re, numpy as np
rng = np.random.default_rng(0)
DIMS = ['subject_consistency', 'background_consistency', 'motion_smoothness', 'dynamic_degree', 'aesthetic_quality', 'imaging_quality']
NORM = {'subject_consistency': (0.1462, 1.0), 'background_consistency': (0.2615, 1.0), 'motion_smoothness': (0.706, 0.9975),
        'dynamic_degree': (0, 1), 'aesthetic_quality': (0, 1), 'imaging_quality': (0, 1)}
WT = {d: (0.5 if d == 'dynamic_degree' else 1.0) for d in DIMS}
CLIPDIMS = ['aesthetic_quality', 'imaging_quality', 'dynamic_degree', 'motion_smoothness']


def scale(d, y):
    return y / 100. if d == 'imaging_quality' and y > 1.5 else y


def load(root):
    """{arm: {prompt: {'long': {dim: v}, 'clips': {dim: {i: v}}, 'c2c': {dim: v}}}}"""
    A = {}
    for f in glob.glob(f'{root}/out/*/*_eval_results.json'):
        arm = os.path.basename(os.path.dirname(f)).split('__')[0]
        for d, v in json.load(open(f)).items():
            if d not in DIMS or not isinstance(v, list):
                continue
            for part in v:
                if not isinstance(part, list):
                    continue
                for e in part:
                    if not isinstance(e, dict) or 'video_path' not in e:
                        continue
                    b = os.path.basename(str(e['video_path']))
                    m = re.match(r'(\d{4})(?:_(\d{3}))?\.mp4$', b)
                    if not m or not isinstance(e.get('video_results'), (int, float)):
                        continue
                    P = A.setdefault(arm, {}).setdefault(m.group(1), {'long': {}, 'clips': {}, 'c2c': {}})
                    y = scale(d, float(e['video_results']))
                    if m.group(2):
                        P['clips'].setdefault(d, {})[int(m.group(2))] = y
                    else:   # VBench-Long's per-video list: one entry per clip in custom mode (its path parsing), so average
                        P['long'].setdefault(d, []).append(y)
                        if isinstance(e.get('clip2clip_score'), (int, float)):
                            P['c2c'][d] = float(e['clip2clip_score'])
    return A


def per_video(P):
    o = {}
    for d in DIMS:
        if d in P['clips']:                 # per-clip dims: mean over the video's clips (= VBench-Long's per-video score)
            o[d] = float(np.mean(list(P['clips'][d].values())))
        elif d in P['long']:                # consistency dims: VBench's fused score, averaged over its per-video entries
            o[d] = float(np.mean(P['long'][d]))
    if all(d in o for d in DIMS):
        o['quality6'] = 100 * sum(WT[d] * (o[d] - NORM[d][0]) / (NORM[d][1] - NORM[d][0]) for d in DIMS) / sum(WT.values())
    im = P['clips'].get('imaging_quality')
    if im and len(im) >= 6:
        k = sorted(im); first = np.mean([im[i] for i in k[:3]]); last = np.mean([im[i] for i in k[-3:]])
        o['drift_q'], o['drift_q_signed'] = 100 * abs(last - first), 100 * (last - first)
    for d in CLIPDIMS:
        c = P['clips'].get(d)
        if c:
            w = [c[i] for i in sorted(c) if i < 15]
            if w:
                o[f'{d}_30s'] = float(np.mean(w))
    for d, short in (('subject_consistency', 'c2c_subject'), ('background_consistency', 'c2c_background')):
        if d in P['c2c']:
            o[short] = P['c2c'][d]
    return o


def boot(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan,) * 3
    return (x.mean(), *np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)], [2.5, 97.5]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default='results_proto_vb'); a = ap.parse_args()
    R = {arm: {p: per_video(P) for p, P in v.items()} for arm, v in load(a.root).items()}
    order = [x for x in ['base', 'sink3', 'sink3_adp3_cache', 'deepforcing', 'deepforcing_adp3_cache',
                         'causvid_sink3', 'causvid_sink3_adp3_cache'] if x in R] + sorted(set(R) - {'base', 'sink3', 'sink3_adp3_cache', 'deepforcing', 'deepforcing_adp3_cache', 'causvid_sink3', 'causvid_sink3_adp3_cache'})
    K = ['quality6'] + DIMS + ['drift_q', 'drift_q_signed', 'c2c_subject', 'c2c_background', 'aesthetic_quality_30s', 'imaging_quality_30s', 'dynamic_degree_30s']
    K = [k for k in K if any(k in o for arm in R for o in R[arm].values())]
    L = [f'# VBench-Long, protocol summary ({a.root})', '', 'Scale: dims 0-1; quality6 / drift_q x100. drift_q lower is better.', '',
         '| arm | n | ' + ' | '.join(K) + ' |', '|---|---|' + '---|' * len(K)]
    for arm in order:
        L.append(f'| {arm} | {len(R[arm])} | ' + ' | '.join(f"{np.nanmean([o.get(k, np.nan) for o in R[arm].values()]):.4f}" for k in K) + ' |')
    COMP = [('sink3_adp3_cache', 'sink3'), ('sink3', 'base'), ('deepforcing', 'sink3'), ('sink3_adp3_cache', 'deepforcing'),
            ('deepforcing_adp3_cache', 'deepforcing'), ('deepforcing_adp3_cache', 'sink3_adp3_cache'), ('causvid_sink3_adp3_cache', 'causvid_sink3')]
    L += ['', '## Paired differences (by prompt, 95% bootstrap CI)', '', '| comparison | n | ' + ' | '.join(K) + ' |', '|---|---|' + '---|' * len(K)]
    D = {}
    for x, r in COMP:
        if x not in R or r not in R:
            continue
        ids = sorted(set(R[x]) & set(R[r]))
        D[(x, r)] = {k: boot([R[x][i][k] - R[r][i][k] for i in ids if k in R[x][i] and k in R[r][i]]) for k in K}
        L.append(f'| {x} − {r} | {len(ids)} | ' + ' | '.join(f'{D[(x, r)][k][0]:+.4f} [{D[(x, r)][k][1]:+.4f}, {D[(x, r)][k][2]:+.4f}]' for k in K) + ' |')
    g = lambda x, r, k, j: D.get((x, r), {}).get(k, (np.nan,) * 3)[j]
    C = {'P1 drift_q ours<sink3': g('sink3_adp3_cache', 'sink3', 'drift_q', 2) < 0,
         'P2 quality6 ours>sink3': g('sink3_adp3_cache', 'sink3', 'quality6', 1) > 0,
         'P3 c2c_subject ours>sink3': g('sink3_adp3_cache', 'sink3', 'c2c_subject', 1) > 0,
         'P4 c2c_subject ours>deepforcing': g('sink3_adp3_cache', 'deepforcing', 'c2c_subject', 1) > 0,
         'P5 quality6 stack>deepforcing': g('deepforcing_adp3_cache', 'deepforcing', 'quality6', 1) > 0,
         'P6 drift_q sink3<base (sanity)': g('sink3', 'base', 'drift_q', 2) < 0}
    L += ['', '## Pre-registered (protocol run)', ''] + [f'- {k}: {"PASS" if v else "FAIL"}' for k, v in C.items()]
    out = os.path.join(a.root, 'PROTO.md'); os.makedirs(a.root, exist_ok=True)
    open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
