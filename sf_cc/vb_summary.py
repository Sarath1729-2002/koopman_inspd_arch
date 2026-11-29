"""VBench-Long (official code, the six dimensions it supports for custom prompts) -> results_vbench/VBENCH.md.
Per long video, VBench-Long averages over its split clips (and fuses slow/fast branches for the two consistency dims).
Paired by prompt against each arm's reference, bootstrap 95% CIs. 6-dim mean = unweighted mean of the six scores.
Criteria (fixed before the run; prompts 32-47, 120 s):
  VB1 Self-Forcing: sink3_adp3_cache - sink3, 6-dim mean CI > 0 AND aesthetic_quality CI > 0 AND imaging_quality CI lower > -0.01
  VB2 Deep Forcing + ours - Deep Forcing: 6-dim mean CI > 0
  VB3 CausVid: causvid_sink3_adp3_cache - causvid_sink3, 6-dim mean CI > 0
  Reported: every dimension, ours vs Deep Forcing, dynamic_degree (VBench rewards motion)."""
import glob, json, os, re, numpy as np

DIMS = ['subject_consistency', 'background_consistency', 'motion_smoothness', 'dynamic_degree', 'aesthetic_quality', 'imaging_quality']
rng = np.random.default_rng(0)
COMP = [('sink3_adp3_cache', 'sink3'), ('deepforcing', 'sink3'), ('deepforcing_adp3_cache', 'sink3'),
        ('deepforcing_adp3_cache', 'deepforcing'), ('sink3_adp3_cache', 'deepforcing'), ('causvid_sink3_adp3_cache', 'causvid_sink3')]


def load(arm):
    out = {}
    for f in glob.glob(f'results_vbench/out/{arm}/*_eval_results.json'):
        R = json.load(open(f))
        for d, v in R.items():
            if d not in DIMS or not isinstance(v, (list, tuple)) or len(v) < 2:
                continue
            for e in v[1]:
                if not isinstance(e, dict) or 'video_path' not in e:
                    continue
                m = re.search(r'(\d{4})', os.path.basename(str(e['video_path'])))
                if m and isinstance(e.get('video_results'), (int, float)):
                    y = float(e['video_results']) / (100. if d == 'imaging_quality' and e['video_results'] > 1.5 else 1.)
                    lvl = 'clip' if 'filtered_clips' in str(e['video_path']) or 'split_clip' in str(e['video_path']) else 'long'
                    out.setdefault(m.group(1), {}).setdefault(d, {}).setdefault(lvl, []).append(y)
    # per long video: VBench-Long's own per-video score when present, else the mean over its clips
    return {k: {d: float(np.mean(x.get('long') or x['clip'])) for d, x in v.items()} for k, v in out.items()}


def boot(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float('nan')] * 3
    return [float(x.mean())] + [float(v) for v in np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)], [2.5, 97.5])]


if __name__ == '__main__':
    arms = sorted({a for c in COMP for a in c})
    A = {a: load(a) for a in arms}
    for a in A.values():
        for v in a.values():
            if all(d in v for d in DIMS):
                v['mean6'] = float(np.mean([v[d] for d in DIMS]))
    K = DIMS + ['mean6']
    L = ['# VBench-Long (official code; 6 custom-prompt dimensions; prompts 32-47, 120 s)', '',
         '| arm | n | ' + ' | '.join(K) + ' |', '|---|---|' + '---|' * len(K)]
    for a in arms:
        if A[a]:
            L.append(f'| {a} | {len(A[a])} | ' + ' | '.join(f"{np.nanmean([v.get(k, np.nan) for v in A[a].values()]):.4f}" for k in K) + ' |')
    L += ['', '## Paired differences (by prompt)', '', '| comparison | n | ' + ' | '.join(K) + ' |', '|---|---|' + '---|' * len(K)]
    res = {}
    for a, r in COMP:
        ids = sorted(set(A[a]) & set(A[r]))
        if not ids:
            continue
        d = {k: boot([A[a][i][k] - A[r][i][k] for i in ids if k in A[a][i] and k in A[r][i]]) for k in K}
        res[f'{a}-{r}'] = d
        L.append(f'| {a} − {r} | {len(ids)} | ' + ' | '.join(f'{d[k][0]:+.4f} [{d[k][1]:+.4f}, {d[k][2]:+.4f}]' for k in K) + ' |')
    crit = {}
    if 'sink3_adp3_cache-sink3' in res:
        d = res['sink3_adp3_cache-sink3']
        crit['VB1'] = bool(d['mean6'][1] > 0 and d['aesthetic_quality'][1] > 0 and d['imaging_quality'][1] > -0.01)
    if 'deepforcing_adp3_cache-deepforcing' in res:
        crit['VB2'] = bool(res['deepforcing_adp3_cache-deepforcing']['mean6'][1] > 0)
    if 'causvid_sink3_adp3_cache-causvid_sink3' in res:
        crit['VB3'] = bool(res['causvid_sink3_adp3_cache-causvid_sink3']['mean6'][1] > 0)
    L += ['', '## Pre-registered', ''] + [f'- {k}: {"PASS" if v else "FAIL"}' for k, v in crit.items()]
    os.makedirs('results_vbench', exist_ok=True)
    json.dump({'arms': A, 'diffs': res, 'criteria': crit}, open('results_vbench/vbench.json', 'w'), indent=1)
    open('results_vbench/VBENCH.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
