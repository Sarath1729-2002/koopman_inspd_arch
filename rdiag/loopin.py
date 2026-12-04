"""Why does depth-recurrence scale and sequence-recurrence (Coconut) not? A representation-side kill test, no training.

Coconut grafts recurrence onto a model pretrained on tokens: the last-layer state h_L(t) is fed back as the input
embedding of position t+1. Looped / recurrent-depth models (Ouro, Huginn) are pretrained WITH their loop, so the loop's
inputs are in distribution from the start. Hypothesis: a token-pretrained model's ability to read its own last-layer
state as an input is what limits grafted latent reasoning, and it gets WORSE with scale (consistent with latent CoT
falling behind explicit CoT beyond ~1B parameters, Fan et al. 2026).

Per model, on GSM8k-Aug test solutions: at ~25% of positions p, replace the input embedding e_p by
  thought   h_L(p-1)                       (exactly what Coconut feeds: the state that predicts token p)
  thought_n h_L(p-1) rescaled to ||e_p||   (is it only the norm?)
  soft      softmax(lm_head h_L(p-1)) @ W_emb   (the in-vocabulary version of the same prediction)
  depth     h_L(p)                         (same position, one more pass: grafted depth-recurrence at that token)
  rand      the embedding of a random token (floor)
and measure the next-token loss at p. Tolerance T(x) = (loss_rand - loss_x) / (loss_rand - loss_orig): 1 = the model
reads x as well as the true token, 0 = no better than a random token. Also the off-distribution score of the layer-l
state at p (mean squared per-dimension z-score against real-token states at layer l; real tokens ~ 1) and the norm
ratio ||h_L|| / ||e||.
Criteria (fixed before the run; GPT-2 small/medium/large/xl and Qwen2.5 0.5B/1.5B/3B/7B):
  S1 T(thought) falls with size in BOTH families: Spearman rho <= -0.8 in each
  S2 the layer-1 off-distribution score of the thought rises with size in BOTH families: rho >= 0.8 in each
  S3 in the largest model of each family, norm matching recovers >= half the gap: T(thought_n) - T(thought) >= 0.5 (1 - T(thought))
Usage: python -m rdiag.loopin --model gpt2 [--n 256]  -> results_rdiag/loopin/<model>.json ; report: python -m rdiag.loopin_report"""
import argparse, json, os, numpy as np, torch, torch.nn.functional as F

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--n', type=int, default=256)
    ap.add_argument('--maxlen', type=int, default=192); ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--frac', type=float, default=0.25); ap.add_argument('--data', default='data_lcot/test.jsonl')
    ap.add_argument('--out', default='results_rdiag/loopin'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(0); rng = np.random.default_rng(0)
    if a.smoke:
        a.n, a.bs = 8, 4
    tok = AutoTokenizer.from_pretrained(a.model)
    dt = torch.bfloat16 if dev == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt).to(dev).eval()
    W = model.get_input_embeddings().weight
    nl = model.config.num_hidden_layers; LAY = sorted({1, max(1, nl // 4), nl // 2})
    rows = [json.loads(l) for l in open(a.data)][:a.n]
    texts = [r['question'] + '\n' + '\n'.join(r['steps']) + '\n### ' + r['answer'] for r in rows]
    ARMS = ('orig', 'thought', 'thought_n', 'soft', 'depth', 'rand')
    per = {k: [] for k in ARMS}; od = {k: {l: [] for l in LAY} for k in ('thought', 'thought_n', 'soft', 'depth')}
    od_real = {l: [] for l in LAY}; normr = []

    @torch.no_grad()
    def fwd(E, m):
        # base model's last_hidden_state is after the final norm in every HF family (what Coconut feeds back);
        # intermediate hidden_states are only used at layers <= n/2
        o = model.base_model(inputs_embeds=E, attention_mask=m, output_hidden_states=True)
        return model.lm_head(o.last_hidden_state).float(), o.hidden_states, o.last_hidden_state

    for i in range(0, len(texts), a.bs):
        ids = [tok(t, truncation=True, max_length=a.maxlen)['input_ids'] for t in texts[i:i + a.bs]]
        L = min(map(len, ids)); ids = torch.tensor([x[:L] for x in ids], device=dev)      # equal length, no padding
        m = torch.ones_like(ids)
        E = model.get_input_embeddings()(ids)
        lg, hs, hL = fwd(E, m)                                          # hL: last layer after the final norm (what Coconut feeds)
        P = np.sort(rng.choice(np.arange(8, L - 1), size=max(1, int(a.frac * (L - 9))), replace=False))
        Pt = torch.tensor(P, device=dev)
        tgt = ids[:, Pt + 1]                                            # the token the state at p predicts
        # real-token statistics at each probed layer (positions not replaced)
        mu, sd = {}, {}
        for l in LAY:
            x = hs[l].float().reshape(-1, hs[l].shape[-1]); mu[l], sd[l] = x.mean(0), x.std(0) + 1e-4
            od_real[l].append(float((((hs[l][:, Pt].float() - mu[l]) / sd[l]) ** 2).mean()))
        e_p = E[:, Pt]; th = hL[:, Pt - 1]
        normr.append(float(th.float().norm(dim=-1).mean() / e_p.float().norm(dim=-1).mean()))
        rnd = model.get_input_embeddings()(torch.randint(0, W.shape[0], tgt.shape, device=dev))
        soft = (F.softmax(model.lm_head(th).float(), -1).to(W.dtype) @ W) if hasattr(model, 'lm_head') else None
        subs = {'thought': th, 'thought_n': th * (e_p.float().norm(dim=-1, keepdim=True) / th.float().norm(dim=-1, keepdim=True)).to(th.dtype),
                'soft': soft, 'depth': hL[:, Pt], 'rand': rnd}

        def loss_at(lg_):
            lp = torch.log_softmax(lg_[:, Pt], -1)
            return (-lp.gather(-1, tgt[..., None])[..., 0]).mean(1)       # per text
        per['orig'] += loss_at(lg).tolist()
        for k, s in subs.items():
            E2 = E.clone(); E2[:, Pt] = s.to(E.dtype)
            lg2, hs2, _ = fwd(E2, m)
            per[k] += loss_at(lg2).tolist()
            if k in od:
                for l in LAY:
                    od[k][l].append(float((((hs2[l][:, Pt].float() - mu[l]) / sd[l]) ** 2).mean()))
        print(f'  batch {i // a.bs + 1}: L {L}, positions {len(P)}', flush=True)
    A = {k: np.array(v) for k, v in per.items()}
    res = {'model': a.model, 'params': sum(p.numel() for p in model.parameters()), 'layers': nl, 'n': len(A['orig']),
           'loss': {k: float(v.mean()) for k, v in A.items()}, 'per_text': {k: v.tolist() for k, v in A.items()},
           'offdist': {k: {str(l): float(np.mean(v) / np.mean(od_real[l])) for l, v in d.items()} for k, d in od.items()},
           'norm_ratio': float(np.mean(normr))}
    gap = A['rand'].mean() - A['orig'].mean()
    res['tolerance'] = {k: float((A['rand'].mean() - A[k].mean()) / gap) for k in ('thought', 'thought_n', 'soft', 'depth')}
    print(f"[loopin] {a.model}: params {res['params'] / 1e6:.0f}M  loss orig {A['orig'].mean():.3f} rand {A['rand'].mean():.3f}  "
          + '  '.join(f'T({k}) {v:.3f}' for k, v in res['tolerance'].items())
          + f"  offdist L1 thought {res['offdist']['thought'][str(LAY[0])]:.2f}  norm ratio {res['norm_ratio']:.2f}", flush=True)
    if a.smoke:
        print('SMOKE OK'); raise SystemExit
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(f"{a.out}/{a.model.replace('/', '__')}.json", 'w'))
