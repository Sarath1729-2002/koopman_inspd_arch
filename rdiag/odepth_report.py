"""Merge results_rdiag/odepth_*.json per model -> results_rdiag/ODEPTH.md (criteria D1-D4 in rdiag/odepth.py)."""
import glob, json, numpy as np
rng = np.random.default_rng(0)
by = {}
for f in sorted(glob.glob('results_rdiag/odepth_*.json')):
    r = json.load(open(f)); m = r['model'].split('/')[-1]; M = by.setdefault(m, {'conds': {}, 'beta': {}, 'err': {}})
    M['conds'].update(r['conds']); M['beta'].update(r['beta']); M['err'].update(r['freeze_repro_err'])
bd = lambda x: (x.mean(), *np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)], [2.5, 97.5]))
L = ['# Ouro past trained depth: cache-only depth freeze and depth anchor (GSM8k answers, greedy, 3-shot)', '']
crit = {}
for m, M in by.items():
    C = {k: np.array(v) for k, v in M['conds'].items()}
    L += [f'## {m}', '', '| condition | accuracy | n |', '|---|---|---|'] + [f'| {k} | {v.mean():.3f} | {len(v)} |' for k, v in sorted(C.items())]
    L += ['', '| difference | mean [95% CI] |', '|---|---|']
    for x, y in (('T6_freeze', 'T6'), ('T6_freeze', 'T4'), ('T6_anchor', 'T4'), ('T6_anchor', 'T6'), ('T8_freeze', 'T8'),
                 ('T8_freeze', 'T4'), ('T8_anchor', 'T4'), ('T8_anchor', 'T8'), ('T6', 'T4'), ('T8', 'T4')):
        if x in C and y in C and len(C[x]) == len(C[y]):
            d = bd(C[x] - C[y]); L.append(f'| {x} − {y} | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] |')
            crit.setdefault(m, {})[(x, y)] = d[1] > 0
    L += ['', f"betas: {json.dumps({k: v['chosen'] for k, v in M['beta'].items()})}  freeze reproduction error: {M['err']}", '']
    c = crit.get(m, {})
    L += [f'- D1 T6_freeze > T6: {"PASS" if c.get(("T6_freeze", "T6")) else "FAIL"}',
          f'- D2 T6_freeze > T4: {"PASS" if c.get(("T6_freeze", "T4")) else "FAIL"}',
          f'- D3 T6_anchor > T4: {"PASS" if c.get(("T6_anchor", "T4")) else "FAIL"}',
          f'- D4 T8_freeze > T8: {"PASS" if c.get(("T8_freeze", "T8")) else "FAIL"}', '']
open('results_rdiag/ODEPTH.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
