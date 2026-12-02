"""results_jwm/online_*.json -> results_jwm/ONLINE.md (criteria W1 / W1g in jwm/online.py)."""
import glob, json, os, numpy as np
rng = np.random.default_rng(0)
L = ['# W1: online correction of a frozen JEPA world model from errors seen earlier in the same episode', '',
     'Error = relative latent error vs the true encoded frames, transitions after the first k (never used for fitting).',
     'Ratios < 1 = the correction helps. Paired bootstrap over evaluation episodes.', '']


def ratio(a, b):
    bs = [a[i].mean() / b[i].mean() for i in (rng.integers(0, len(a), len(a)) for _ in range(4000))]
    return a.mean() / b.mean(), *np.percentile(bs, [2.5, 97.5])


def diff(a, b):
    d = a - b; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return d.mean(), *np.percentile(bs, [2.5, 97.5])


f3 = lambda t: f'{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]'
for f in sorted(glob.glob('results_jwm/online_*.json')):
    r = json.load(open(f)); p = r['picked']
    O = {k: np.array(v) for k, v in r['onestep'].items()}; R = {k: np.array(v) for k, v in r['rollout'].items()}
    L += [f"## {r['model']}  (T {r['T']}, fitted on the first k = {r['k']} transitions, {r['n_eval']} evaluation episodes; "
          f"picked on calibration: {p}, ridge {r['lam']})", '',
          '| correction | one-step error / none | rollout error / none |', '|---|---|---|']
    for k in ('bias', 'lin', 'shuf', 'glob'):
        L.append(f'| {k} | {f3(ratio(O[k], O["none"]))} | {f3(ratio(R[k], R["none"]))} |')
    rr = ratio(R[p], R['none']); ds = diff(R[p], R['shuf']); dg = diff(R[p], R['glob'])
    w1 = rr[2] < 0.80 and ds[2] < 0
    L += ['', f'- rollout error, {p} − shuf (other episode): {f3(ds)}', f'- rollout error, {p} − glob (fixed offline): {f3(dg)}',
          f'- **W1: {"PASS" if w1 else "FAIL"}**  (ratio CI upper {rr[2]:.3f} < 0.80 and beats shuf)',
          f'- W1g online beats a fixed offline correction: {"yes" if dg[2] < 0 else "no"}', '']
os.makedirs('results_jwm', exist_ok=True)
open('results_jwm/ONLINE.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
