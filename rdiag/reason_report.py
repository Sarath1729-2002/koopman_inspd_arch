"""Overnight reasoning report -> results_rdiag/REASON.md
(1) Ouro replication on FRESH GSM8k test questions (results_rdiag/rep/odepth_*.json), criteria fixed before the run:
    R1 Ouro-2.6B  T6_freeze - T4 > 0          (the D2 pass replicates)
    R2 Ouro-2.6B  T6_freeze - T6 > 0
    R3 Ouro-1.4B  T6_freeze - T6 > 0 and T7_freeze - T7 > 0   (the repair of over-looping replicates)
    reported: the depth sweep T4..T7 plain / freeze for both models
(2) TRM scratch reset (results_rdiag/trm_*.json): T1-T3 as in rdiag/trm_reset.py."""
import glob, json, os, numpy as np
rng = np.random.default_rng(0)
bd = lambda x: (x.mean(), *np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)], [2.5, 97.5]))
f3 = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
L = ['# Overnight reasoning runs', '', '## 1. Ouro past trained depth, fresh GSM8k test questions (greedy, 3-shot)', '']
by = {}
for f in sorted(glob.glob('results_rdiag/rep/odepth_*.json')):
    r = json.load(open(f)); by.setdefault(r['model'].split('/')[-1], {}).update(r['conds'])
crit = {}
for m, C in by.items():
    C = {k: np.array(v) for k, v in C.items()}
    Ts = sorted({int(k.split('_')[0][1:]) for k in C})
    L += [f'### {m} (n = {len(next(iter(C.values())))})', '', '| loops | plain | freeze | freeze − plain | freeze − T4 |', '|---|---|---|---|---|']
    for T in Ts:
        p, fz = C.get(f'T{T}'), C.get(f'T{T}_freeze')
        L.append(f'| {T} | {p.mean():.3f} |' if p is not None else f'| {T} | — |')
        if fz is not None:
            L[-1] += f' {fz.mean():.3f} | {f3(bd(fz - p)) if p is not None else "—"} | {f3(bd(fz - C["T4"])) if "T4" in C else "—"} |'
        else:
            L[-1] += ' — | — | — |'
    g = lambda x, y: bd(C[x] - C[y])[1] > 0 if x in C and y in C else None
    crit[m] = {'T6f>T4': g('T6_freeze', 'T4'), 'T6f>T6': g('T6_freeze', 'T6'), 'T7f>T7': g('T7_freeze', 'T7')}
    L.append('')
P = lambda b: 'PASS' if b else 'FAIL'
c26, c14 = crit.get('Ouro-2.6B', {}), crit.get('Ouro-1.4B', {})
L += [f'- R1 (2.6B, 6-loop freeze > 4 loops): {P(c26.get("T6f>T4"))}', f'- R2 (2.6B, 6-loop freeze > plain 6): {P(c26.get("T6f>T6"))}',
      f'- R3 (1.4B, freeze repairs 6 and 7 loops): {P(c14.get("T6f>T6") and c14.get("T7f>T7"))}', '']
L += ['## 2. TRM (ICS code): reset the scratch state z_L every P segments, keep the answer state', '']
for f in sorted(glob.glob('results_rdiag/trm_*.json')):
    r = json.load(open(f)); A = {k: {m: np.array(v) for m, v in d.items()} for k, d in r['arms'].items()}
    ev = slice(r['n_cal'], r['N']); P_ = r['picked']
    L += [f"### {r['task']} ({r['N']} test boards, T {r['T']} segments; P picked on the first {r['n_cal']}: {P_}; scored on the rest)", '',
          '| arm | standard (seg 16) | greedy depth | depth scaling | certificate, first correct |', '|---|---|---|---|---|']
    for k, d in A.items():
        L.append(f'| {k} | ' + ' | '.join(f'{d[m][ev].mean():.4f}' for m in ('standard', 'greedy_depth', 'depth_scaling', 'cert_first')) + ' |')
    rv = A[f'reset{P_}']; d1 = bd(rv['greedy_depth'][ev] - A['none']['greedy_depth'][ev]); d2 = bd(rv['greedy_depth'][ev] - A[f'noise{P_}']['greedy_depth'][ev])
    L += ['', f'- reset{P_} − none, greedy depth: {f3(d1)}', f'- reset{P_} − noise{P_} (same-size kick): {f3(d2)}',
          f"- {'T1' if r['task'] == 'sudoku' else 'T3'}: {P(d1[1] > 0)}" + (f'   T2: {P(d2[1] > 0)}' if r['task'] == 'sudoku' else ''), '']
os.makedirs('results_rdiag', exist_ok=True); open('results_rdiag/REASON.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
