"""W1 kill test: is a JEPA world model's error SYSTEMATIC WITHIN AN EPISODE, so that a correction fitted online from the
errors already observed (predicted vs real encoded frame, available for free during closed-loop control) improves the
model's later predictions? World model frozen, nothing trained in advance. Validation trajectories, logged actions.

Per episode (frames 0..T, frameskip as trained):
  1. one-step residuals on the first k transitions (teacher-forced: real encoded context, logged action):
     r_t = z_{t+1} - zhat_{t+1}   (DINOv2 patch features; each patch a sample, D = 384 features)
  2. fit a correction from those k x (h*w) patch samples:
       bias  per-patch-position mean residual                         c(z) = b_pos
       lin   ridge affine map shared over patches                     c(z) = W z + b  (D x D)
  3. evaluate on the transitions the correction never saw (k..T-1):
       one-step error of zhat + c(zhat)  vs  zhat
       open-loop rollout from real frame k to T (corrected frames re-enter the predictor's context)
Controls: shuf = the same correction fitted on a DIFFERENT episode (is it episode-specific?);
          glob = fitted on residuals pooled from the calibration episodes (is it just a static bias you could bake in?).
Ridge strength chosen on the calibration episodes (first --n_cal), never on the evaluation episodes.
Criteria (fixed before the run; per model; evaluation episodes; paired bootstrap over episodes):
  W1  the better of bias/lin (picked on calibration) gives rollout error ratio vs none with CI upper < 0.80
      AND beats shuf (paired CI of the error difference < 0)
  W1g (reported) the same correction vs glob: does online fitting add anything over a fixed offline correction?
Writes results_jwm/online_<model>.json; report: python -m jwm.online_report"""
import argparse, json, os, time, numpy as np, torch
from jwm.drift import load, episodes, rel


def flat(z):          # [B,1,...,D] -> [B, P, D]
    return z.reshape(z.shape[0], -1, z.shape[-1])


def fit(Zh, R, kind, lam):
    """Zh, R: [N, P, D] (k frames of one episode or pooled) -> correction params"""
    if kind == 'bias':
        return {'b': R.mean(0)}                                        # [P, D]
    X = Zh.reshape(-1, Zh.shape[-1]).float(); Y = R.reshape(-1, R.shape[-1]).float()
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    G = Xc.T @ Xc; s = lam * G.diagonal().mean()
    W = torch.linalg.solve(G + s * torch.eye(G.shape[0], device=G.device), Xc.T @ Yc)   # [D, D]
    return {'W': W, 'mx': mx, 'my': my}


def apply(z, c):      # z [..., D] (any leading frame / patch dims) -> same shape
    if c is None:
        return z
    D = z.shape[-1]
    if 'b' in c:
        f = z.reshape(-1, c['b'].shape[0], D).float() + c['b'][None]
    else:
        f = z.reshape(-1, D).float(); f = f + (f - c['mx']) @ c['W'] + c['my']
    return f.reshape(z.shape).to(z.dtype)


@torch.no_grad()
def onestep(wm, zv, zp, af, t, cw):
    """prediction of frame t+1 from real frames <= t"""
    lo = max(0, t - cw + 1)
    pv, _, pp = wm.model.forward_pred(zv[:, lo:t + 1], af[:, lo:t + 1], zp[:, lo:t + 1])
    return pv[:, -1:], pp[:, -1:]


@torch.no_grad()
def rollout_from(wm, zv, zp, af, k, T, cw, corr):
    """open loop from real frame k; returns per-step rel error vs true frames k+1..T, [B, T-k]"""
    vid, prop = zv[:, :k + 1], zp[:, :k + 1]; err = []
    for t in range(k, T):
        lo = max(0, vid.shape[1] - cw)
        pv, _, pp = wm.model.forward_pred(vid[:, lo:], af[:, lo:t + 1], prop[:, lo:])   # frames lo..t with actions lo..t
        z, p = pv[:, -1:], pp[:, -1:]
        z = torch.stack([apply(z[b], corr[b]) for b in range(z.shape[0])]) if corr is not None else z
        err.append(rel(z, zv[:, t + 1:t + 2]))
        vid = torch.cat([vid, z], 1); prop = torch.cat([prop, p], 1)
    return torch.stack(err, 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--T', type=int, default=15)
    ap.add_argument('--k', type=int, default=5, help='transitions observed before the correction is fitted')
    ap.add_argument('--n', type=int, default=96); ap.add_argument('--n_cal', type=int, default=16)
    ap.add_argument('--bs', type=int, default=8); ap.add_argument('--out', default='results_jwm')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.manual_seed(0); rng = np.random.default_rng(0)
    wm, dset, pre, fs, _ = load(a.model, dev); cw = wm.ctxt_window
    T = 4 if a.smoke else a.T
    while True:
        try:
            V, Pr, A = episodes(dset, pre, fs, T, 6 if a.smoke else a.n, rng); break
        except Exception as e:
            if T <= 5: raise
            print('shrinking T:', e); T -= 2
    if len(V) < 24 and not a.smoke and T > 7:        # too few long episodes: trade length for count
        T = max(7, T - 4); V, Pr, A = episodes(dset, pre, fs, T, a.n, rng)
    k = 2 if a.smoke else min(a.k, T // 2)
    n_cal = 2 if a.smoke else min(a.n_cal, len(V) // 3)
    print(f'model {a.model}: T {T}, k {k}, episodes {len(V)} (calibration {n_cal}), ctxt {cw}', flush=True)
    from tensordict import TensorDict
    # ---- encode + one-step predictions for every transition (teacher forced)
    ZV, ZP, AF, ZH, RS = [], [], [], [], []
    t0 = time.time()
    for i in range(0, len(V), a.bs):
        v, p, ac = V[i:i + a.bs].to(dev), Pr[i:i + a.bs].to(dev), A[i:i + a.bs].to(dev).float()
        zt = wm.encode(TensorDict({'visual': v, 'proprio': p}, batch_size=[v.shape[0]]))
        zv, zp, af = zt['visual'], zt['proprio'], wm.model.encode_act(ac)
        zh = torch.cat([onestep(wm, zv, zp, af, t, cw)[0] for t in range(T)], 1)     # predictions of frames 1..T
        ZV.append(zv); ZP.append(zp); AF.append(af); ZH.append(zh); RS.append(zv[:, 1:] - zh)
        print(f'  encoded batch {i // a.bs + 1}: {time.time() - t0:.0f}s', flush=True)
    ZV, ZP, AF, ZH, RS = map(lambda L: torch.cat(L), (ZV, ZP, AF, ZH, RS))
    N = len(ZV)

    def fr(X, i, sl):    # frames sl of episode i -> [n_frames, patches, D]
        x = X[i, sl]
        return x.reshape(x.shape[0], -1, x.shape[-1])

    def per_episode(kind, lam, src=None):
        """correction for each episode, fitted on its own first k transitions (or on episode src[i] for controls)"""
        out = []
        for i in range(N):
            j = i if src is None else src[i]
            out.append(fit(fr(ZH, j, slice(0, k)), fr(RS, j, slice(0, k)), kind, lam))
        return out

    def onestep_err(corrs, idx):
        e = []
        for i in idx:
            zh = ZH[i, k:]; zt = ZV[i, k + 1:]
            zc = apply(zh, corrs[i]) if corrs is not None else zh
            e.append(float(rel(zc, zt).mean()))
        return np.array(e)

    def roll_err(corrs, idx):
        e = []
        for s in range(0, len(idx), a.bs):
            ix = idx[s:s + a.bs]
            cc = None if corrs is None else [corrs[i] for i in ix]
            e.append(rollout_from(wm, ZV[ix], ZP[ix], AF[ix], k, T, cw, cc).mean(1).cpu())
        return torch.cat(e).numpy()

    cal, ev = list(range(n_cal)), list(range(n_cal, N))
    lams = (1e-2,) if a.smoke else (1e-3, 1e-2, 1e-1, 1.0)
    base_cal = onestep_err(None, cal)
    sel = {}
    for kind in ('bias', 'lin'):
        cand = [0.0] if kind == 'bias' else lams
        sc = {lam: float(onestep_err(per_episode(kind, lam), cal).mean() / base_cal.mean()) for lam in cand}
        sel[kind] = min(sc, key=sc.get); print(f'[online] calibration one-step ratio {kind}: {sc}', flush=True)
    best = min(('bias', 'lin'), key=lambda kd: onestep_err(per_episode(kd, sel[kd]), cal).mean())
    print(f'[online] picked on calibration: {best} (lam {sel[best]})', flush=True)
    # controls
    shuf_src = [ev[(ev.index(i) + 1) % len(ev)] if i in ev else i for i in range(N)]
    pool = fit(torch.cat([fr(ZH, j, slice(0, k)) for j in cal]), torch.cat([fr(RS, j, slice(0, k)) for j in cal]), best, sel[best])
    arms = {'none': None, 'bias': per_episode('bias', 0.0), 'lin': per_episode('lin', sel['lin']),
            'shuf': per_episode(best, sel[best], shuf_src), 'glob': [pool] * N}
    res = {'model': a.model, 'T': T, 'k': k, 'n_eval': len(ev), 'picked': best, 'lam': sel, 'onestep': {}, 'rollout': {}}
    for name, c in arms.items():
        res['onestep'][name] = onestep_err(c, ev).tolist(); res['rollout'][name] = roll_err(c, ev).tolist()
        print(f'[online] {a.model} {name:5s} one-step {np.mean(res["onestep"][name]):.4f}  rollout {np.mean(res["rollout"][name]):.4f}', flush=True)
    if a.smoke:
        print('SMOKE OK'); raise SystemExit
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(f'{a.out}/online_{a.model}.json', 'w'))
