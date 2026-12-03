"""Carrying the video lessons back to looped LMs (Ouro). Two training-free interventions for running Ouro past its trained
depth (T_train = 4 loops), scored on GSM8k ANSWERS (greedy, 3-shot), not on teacher-forced loss.

  freeze  "cache-only depth correction" (the video method's cache-only write, in depth): during decoding, every
          previous token stays at its trained-depth state; only the token being generated gets the extra loops.
          Implemented in the no-cache greedy loop: after loop t >= T_train, previous positions are reset to their
          loop-(T_train-1) output, so the next loop recomputes exactly their loop-T_train states (causal attention:
          they only see each other) and the current token attends to trained-depth keys/values at every extra loop.
          Smoke checks this reproduction numerically.
  anchor  "depth anchor" (the video anchor, in depth): after every loop past T_train, pull all states toward the
          trained-depth state: h <- h + beta (h_Ttrain - h). beta in {0.25, 0.5, 0.75} chosen on a fit split by
          teacher-forced NLL (GSM8k-Aug solutions) at the same depth; never on test answers.

Criteria (fixed before the run; per model, last --gen_n GSM8k test questions, paired over questions, 95% bootstrap CI):
  D1 T6_freeze - T6 > 0          (keeping the past at trained depth repairs over-looped decoding)
  D2 T6_freeze - T4 > 0          (extra loops become useful, the real goal)
  D3 T6_anchor - T4 > 0
  D4 T8_freeze - T8 > 0
Reported: T8_anchor, every pairwise difference, chosen betas, freeze reproduction error.
Usage: python -m rdiag.odepth --conds T4,T6,T6_freeze,T6_anchor [--model ...] [--tag 14a]  -> results_rdiag/odepth_<tag>.json"""
import argparse, json, os, numpy as np, torch
from rdiag.ouro import find_parts

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='ByteDance/Ouro-1.4B'); ap.add_argument('--t_train', type=int, default=4)
    ap.add_argument('--conds', default='T4,T6,T6_freeze,T6_anchor')
    ap.add_argument('--n_fit', type=int, default=256); ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--data', default='data_lcot/test.jsonl'); ap.add_argument('--train', default='data_lcot/train.jsonl')
    ap.add_argument('--gen_n', type=int, default=400); ap.add_argument('--q_start', type=int, default=-1, help='first test question (default: the last gen_n)'); ap.add_argument('--max_new', type=int, default=160)
    ap.add_argument('--out', default='results_rdiag'); ap.add_argument('--tag', default='')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from rdiag.lcot.train import parse, correct
    dev = 'cuda'; torch.manual_seed(0)
    if a.smoke:
        a.n_fit, a.gen_n, a.max_new, a.conds = 16, 4, 6, 'T4,T6,T6_freeze,T6_anchor'
    TT = a.t_train
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (getattr(tok, 'eos_token_id', None) or 0)
    MODE = {'kind': None, 'beta': 0.0, 'cur': None, 'T': TT, 'check': None}
    states = []

    def load_model(T):
        cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True); cfg.total_ut_steps = T
        if hasattr(cfg, 'early_exit_threshold'):
            cfg.early_exit_threshold = 1.0
        m = AutoModelForCausalLM.from_pretrained(a.model, config=cfg, trust_remote_code=True, torch_dtype=torch.bfloat16).to(dev).eval()
        inner, layers, norm, head = find_parts(m)

        def post(mod, i, o):
            h = o[0] if isinstance(o, tuple) else o
            states.append(h.detach())          # unmodified output of this loop
            d = len(states)                    # loops done so far (1-based)
            k, T = MODE['kind'], MODE['T']
            if k == 'freeze' and TT <= d < T:  # not after the final loop (that one feeds the head)
                if MODE['check'] is not None and d == TT + 1:   # loop TT+1 recomputed the past from h_{TT-1}: equals h_TT?
                    past = MODE['mask']
                    MODE['check'].append(float(((h.float() - states[TT - 1].float())[past].norm() / states[TT - 1].float()[past].norm())))
                past = MODE['mask']
                h = torch.where(past[..., None], states[TT - 2], h)
            elif k == 'anchor' and d > TT:
                hf = h.float(); h = (hf + MODE['beta'] * (states[TT - 1].float() - hf)).to(h.dtype)
            else:
                return o
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        inner.register_forward_pre_hook(lambda *x, **kw: states.clear())
        layers[-1].register_forward_hook(post)
        return m

    # ---- beta for the anchor, on a fit split (teacher-forced NLL of GSM8k-Aug test solutions, first n_fit; answers
    #      scored on the LAST gen_n test questions, so the two never overlap for gen_n + n_fit <= 1319)
    rows = [json.loads(l) for l in open(a.data)][:a.n_fit]
    texts = [(r['question'] + '\n', '\n'.join(r['steps']) + '\n### ' + r['answer']) for r in rows]

    @torch.no_grad()
    def fit_nll(model, T, beta):
        MODE.update(kind='anchor' if beta > 0 else None, beta=beta, T=T); tot, cnt = 0.0, 0
        for i in range(0, len(texts), a.bs):
            B = texts[i:i + a.bs]
            q = tok([x for x, _ in B], add_special_tokens=False)['input_ids']
            s = tok([y for _, y in B], add_special_tokens=False)['input_ids']
            seqs = [(qq + ss)[:320] for qq, ss in zip(q, s)]
            L = max(map(len, seqs))
            ids = torch.full((len(seqs), L), pad, dtype=torch.long); msk = torch.zeros_like(ids)
            for j, sq in enumerate(seqs):
                ids[j, :len(sq)] = torch.tensor(sq); msk[j, :len(sq)] = 1
            lg = model(input_ids=ids.to(dev), attention_mask=msk.to(dev), use_cache=False).logits.float()
            for j, sq in enumerate(seqs):
                lo, hi = len(q[j]), len(sq)
                if hi - lo < 2:
                    continue
                lp = torch.log_softmax(lg[j, lo - 1:hi - 1], -1)
                tot += float(-lp.gather(-1, ids[j, lo:hi].to(dev)[:, None]).sum()); cnt += hi - lo
        MODE.update(kind=None)
        return tot / max(cnt, 1)

    tr = [json.loads(l) for l in open(a.train)][:3]
    shot = ''.join(f"Question: {r['question']}\nAnswer: {' '.join(r['steps'])}\n### {r['answer']}\n\n" for r in tr)
    allq = [json.loads(l) for l in open(a.data)]
    qs = allq[-a.gen_n:] if a.q_start < 0 else allq[a.q_start:a.q_start + a.gen_n]
    print(f'[odepth] {len(qs)} questions ({"last" if a.q_start < 0 else "from " + str(a.q_start)})', flush=True)

    @torch.no_grad()
    def greedy(model, prompts, kind, beta, T):
        """right-padded batch, no KV cache: full recompute each step. For 'freeze' the generating position is cur-1."""
        P = [tok(p, add_special_tokens=False)['input_ids'] for p in prompts]
        Lm = max(map(len, P)) + a.max_new
        buf = torch.full((len(P), Lm), pad, dtype=torch.long, device=dev); msk = torch.zeros_like(buf)
        for j, p in enumerate(P):
            buf[j, :len(p)] = torch.tensor(p); msk[j, :len(p)] = 1
        cur = torch.tensor([len(p) for p in P], device=dev); start = cur.clone(); live = torch.ones(len(P), dtype=torch.bool, device=dev)
        for step in range(a.max_new):
            L = int(cur.max())
            MODE.update(kind=kind, beta=beta, T=T, mask=(torch.arange(L, device=dev)[None, :] < (cur - 1)[:, None]))
            lg = model(input_ids=buf[:, :L], attention_mask=msk[:, :L], use_cache=False).logits
            MODE.update(kind=None)
            nx = lg[torch.arange(len(P), device=dev), cur - 1].argmax(-1)
            ix = torch.nonzero(live)[:, 0]
            buf[ix, cur[ix]] = nx[ix]; msk[ix, cur[ix]] = 1; cur[ix] += 1
            if getattr(tok, 'eos_token_id', None) is not None:
                live &= nx != tok.eos_token_id
            if step % 8 == 7:
                for j in ix.tolist():
                    if 'Question:' in tok.decode(buf[j, start[j]:cur[j]]):
                        live[j] = False
            if not live.any():
                break
        return [tok.decode(buf[j, start[j]:cur[j]], skip_special_tokens=True).split('Question:')[0] for j in range(len(P))]

    res = {'model': a.model, 'conds': {}, 'beta': {}, 'freeze_repro_err': {}}
    for c in a.conds.split(','):
        T = int(c.split('_')[0][1:]); kind = c.split('_')[1] if '_' in c else None
        model = load_model(T); beta = 0.0
        if kind == 'anchor':
            cand = (0.5,) if a.smoke else (0.25, 0.5, 0.75)
            nl = {b: fit_nll(model, T, b) for b in cand}; nl[0.0] = fit_nll(model, T, 0.0)
            beta = min(cand, key=lambda b: nl[b]); res['beta'][c] = {'chosen': beta, 'fit_nll': {str(k): v for k, v in nl.items()}}
            print(f'[odepth] {c}: fit NLL ' + '  '.join(f'b={k}: {v:.4f}' for k, v in sorted(nl.items())) + f'  -> beta {beta}', flush=True)
        if kind == 'freeze':
            MODE['check'] = []
        oks = []
        for i in range(0, len(qs), a.bs):
            B = qs[i:i + a.bs]
            outs = greedy(model, [shot + f"Question: {r['question']}\nAnswer:" for r in B], kind, beta, T)
            oks += [float(correct(parse(o), r['answer'])) for o, r in zip(outs, B)]
        if kind == 'freeze':
            e = MODE['check']; res['freeze_repro_err'][c] = float(np.max(e)) if e else None; MODE['check'] = None
            print(f'[odepth] {c}: freeze reproduction error (past states at loop {TT + 1} vs loop {TT}) max {res["freeze_repro_err"][c]}', flush=True)
        res['conds'][c] = oks
        print(f'[odepth] {a.model.split("/")[-1]} {c}: GSM8k acc {np.mean(oks):.3f} (n={len(oks)})', flush=True)
        del model; torch.cuda.empty_cache()
    if a.smoke:
        print('SMOKE OK'); raise SystemExit
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f'{a.out}/odepth_{a.tag or "run"}.json', 'w'))
