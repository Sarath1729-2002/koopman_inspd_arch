"""results_rdiag/loopin/*.json -> results_rdiag/LOOPIN.md (criteria S1-S3 in rdiag/loopin.py)."""
import glob, json, os, numpy as np
from scipy.stats import spearmanr
rng = np.random.default_rng(0)
R = [json.load(open(f)) for f in glob.glob('results_rdiag/loopin/*.json')]
fam = lambda m: 'GPT-2' if 'gpt2' in m.lower() else ('Qwen2.5' if 'qwen2.5' in m.lower() else 'other')


def tol_ci(r, k):
    A = {x: np.array(r['per_text'][x]) for x in ('orig', 'rand', k)}; n = len(A['orig']); bs = []
    for _ in range(2000):
        i = rng.integers(0, n, n); bs.append((A['rand'][i].mean() - A[k][i].mean()) / (A['rand'][i].mean() - A['orig'][i].mean()))
    return np.percentile(bs, [2.5, 97.5])


L = ['# Can a token-pretrained model read its own last-layer state as an input? (sequence vs depth recurrence)', '',
     'T = tolerance: 1 = read as well as the true token, 0 = no better than a random token. Off-dist = layer-1 state at the',
     'replaced position vs real-token states (real ~ 1). Norm ratio = ||h_L|| / ||token embedding||.', '',
     '| model | params | T thought (Coconut input) | T norm-matched | T soft (in-vocab) | T depth (same position) | off-dist L1, thought | norm ratio |',
     '|---|---|---|---|---|---|---|---|']
by = {}
for r in sorted(R, key=lambda r: (fam(r['model']), r['params'])):
    t = r['tolerance']; lo, hi = tol_ci(r, 'thought'); l1 = min(r['offdist']['thought'], key=int)
    L.append(f"| {r['model']} | {r['params'] / 1e6:.0f}M | {t['thought']:.3f} [{lo:.3f}, {hi:.3f}] | {t['thought_n']:.3f} | {t['soft']:.3f} | "
             f"{t['depth']:.3f} | {r['offdist']['thought'][l1]:.1f} | {r['norm_ratio']:.1f} |")
    by.setdefault(fam(r['model']), []).append(r)
L.append('')
s1, s2, s3 = [], [], []
for f, rs in by.items():
    if f == 'other' or len(rs) < 3:
        continue
    p = [r['params'] for r in rs]
    r1 = spearmanr(p, [r['tolerance']['thought'] for r in rs])[0]
    r2 = spearmanr(p, [r['offdist']['thought'][min(r['offdist']['thought'], key=int)] for r in rs])[0]
    big = max(rs, key=lambda r: r['params'])['tolerance']; g = big['thought_n'] - big['thought'] >= 0.5 * (1 - big['thought'])
    s1.append(r1 <= -0.8); s2.append(r2 >= 0.8); s3.append(g)
    L.append(f'- {f}: Spearman(size, T thought) = {r1:+.2f};  Spearman(size, off-dist L1) = {r2:+.2f};  largest model: norm matching recovers half the gap: {g}')
P = lambda x: 'PASS' if x and all(x) else 'FAIL'
L += ['', f'- S1 tolerance falls with size in both families: {P(s1)}', f'- S2 off-distribution rises with size in both: {P(s2)}',
      f'- S3 norm matching recovers >= half the gap in both largest models: {P(s3)}']
os.makedirs('results_rdiag', exist_ok=True); open('results_rdiag/LOOPIN.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
