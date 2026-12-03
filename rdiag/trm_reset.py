"""Course correction in a recursive reasoner (TRM, run through the ICS code of Shi, ..., Bang Liu, arXiv 2610.18547).
TRM iterates (z_H answer state, z_L scratch state); ICS shows trajectories get trapped in incorrect attracting fixed
points and escapes them by changing the INPUT. The test here is the video lesson "correct the memory, keep the answer":
every P segments the scratch state z_L is re-initialised to the model's own L_init while the answer state z_H is kept,
so reasoning restarts from the current answer with a clean scratchpad (the periodic re-encoding of the scratch).
Control: a random kick of z_L of the same size at the same segments (is it the reset, or any perturbation?).

Arms: none | reset{P} for P in --periods | noise{P} (size-matched to reset{P}) for the period picked on calibration.
Every arm is one deep roll of T segments with ICS's own TRM protocol (ics/methods/trm.py): standard (segment 16),
greedy_depth (first q_halt > 0) and depth_scaling (largest q_halt) without a certificate; with a certificate, the first
decode the task certificate accepts. Raw scoring. Paired by board.
Criteria (fixed before the run; first --n_cal boards pick P by greedy_depth accuracy; scored on the rest):
  T1 reset{P*} greedy_depth (model regime) - none > 0, paired 95% CI, Sudoku
  T2 reset{P*} - noise{P*} > 0 (same metric), Sudoku
  T3 = T1 on Maze
  Reported: certificate regime, depth_scaling, standard, every P.
Usage: python -m rdiag.trm_reset --task sudoku --ckpt CKPT --data DATA [--limit 4096]  -> results_rdiag/trm_<task>.json"""
import argparse, json, os, time, numpy as np, torch

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--T', type=int, default=6400); ap.add_argument('--limit', type=int, default=4096)
    ap.add_argument('--n_cal', type=int, default=512); ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--periods', default='16,64,256,1024'); ap.add_argument('--out', default='results_rdiag')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    import ics.methods.trm as M
    from ics.data import load_pool
    from ics.tasks import make_task
    from ics.trm.model import load_trm
    from ics.trm.roll import segments as seg0
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0)
    if a.smoke:
        a.T, a.limit, a.n_cal, a.periods, a.batch = 64, 64, 16, '16', 64
    model = load_trm(a.ckpt, dev)
    pool = load_pool(a.data, 'test', 0, a.limit); task = make_task(a.task, pool)
    N = len(pool); print(f'[trm] {a.task}: {N} test boards, T {a.T}, H_cycles {model.config.H_cycles} L_cycles {model.config.L_cycles}', flush=True)
    L0 = model.inner.L_init
    HOOK = [None]; FIRED = [0]

    def segments(model_, xb, T, noise=None, *, state=None):        # ICS's roll with our hook in the noise slot
        return seg0(model_, xb, T, HOOK[0], state=state)
    M.segments = segments

    def make_hook(kind, P):
        g = torch.Generator(device=dev).manual_seed(1)

        def hook(t, z_L):
            if t == 1 or (t - 1) % P:
                return z_L
            FIRED[0] += 1
            fresh = L0.expand_as(z_L).to(z_L.dtype)
            if kind == 'reset':
                return fresh.clone()
            d = (fresh.float() - z_L.float()).flatten(1).norm(dim=1)           # same size as the reset, random direction
            e = torch.randn(z_L.shape, generator=g, device=z_L.device, dtype=torch.float32)
            e = e / e.flatten(1).norm(dim=1).view(-1, *[1] * (e.dim() - 1)) * d.view(-1, *[1] * (e.dim() - 1))
            return (z_L.float() + e).to(z_L.dtype)
        return hook
    KEYS = {'standard': 'standard/model/raw', 'greedy_depth': 'greedy_depth/model/raw', 'depth_scaling': 'depth_scaling/model/raw',
            'cert_first': 'greedy_depth/cert/raw'}

    def run(kind, P):
        HOOK[0] = None if kind == 'none' else make_hook(kind, P)
        t0 = time.time(); ans = M.run_trm(model, task, T=a.T, batch=a.batch, standard_at=16)
        ok = {k: task.check('raw', np.arange(N), ans[v]).astype(float) for k, v in KEYS.items()}
        print(f'[trm] {a.task} {kind}{P or ""}: ' + '  '.join(f'{k} {v.mean():.4f}' for k, v in ok.items())
              + f'  ({time.time() - t0:.0f}s)', flush=True)
        return ok
    res = {'task': a.task, 'N': N, 'T': a.T, 'n_cal': a.n_cal, 'arms': {}}
    res['arms']['none'] = run('none', 0)
    cal = slice(0, a.n_cal)
    best, best_acc = None, -1
    for P in [int(p) for p in a.periods.split(',')]:
        r = run('reset', P); res['arms'][f'reset{P}'] = r
        acc = r['greedy_depth'][cal].mean()
        if acc > best_acc:
            best, best_acc = P, acc
    res['picked'] = best; print(f'[trm] picked P = {best} on the first {a.n_cal} boards', flush=True)
    res['arms'][f'noise{best}'] = run('noise', best)
    res['arms'] = {k: {m: v.tolist() for m, v in d.items()} for k, d in res['arms'].items()}
    if a.smoke:
        print(f'hook fired {FIRED[0]} times (expected > 0)'); assert FIRED[0] > 0
        print('SMOKE OK'); raise SystemExit
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(f'{a.out}/trm_{a.task}.json', 'w'))
