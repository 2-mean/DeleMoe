# -*- coding: utf-8 -*-
"""A sequence model on the expert-ID trace: does a GRU beat the hand-feature logistic (predictor_probe, logit1)?
Tests the 2026-10-10 audit point that '0.50 is the ceiling of IDs' was only shown for one model class.

Input per decode token: the 94 x 128 multi-hot of its routing; the request's prefill usage sets the initial state.
Heads j = 1..J predict the token j steps after the history end (per-layer log-softmax over 128 experts, the 8 used
experts as targets). Train on cal[64:256] (cal[0:64] stays for the engine calibration), early stop on hold, report
recall@8 on val[0:128:2] (the flowsim requests) and val2[0:64]. With --names, writes data/ext_<name>.npz in the
engine's 'ext' layout (row r = history end + 1, row 0 = prefill only) and the calibration into out/p3cal.json.

Runs on CPU with torch.

  python -m diagnostics.flowsim.predictor_seq train <out_dir> [--epochs 30] [--hidden 384]
  python -m diagnostics.flowsim.predictor_seq names <out_dir> <name>
  python -m diagnostics.flowsim.predictor_seq trainlc <out_dir> --init_dir <seq dir> --lam 1 --wc 3 --ws 1
      (2026-10-12: layer-wise model trained on the eviction spec, SPEC_20261012.md; then namesl as for grul1)
  python -m diagnostics.flowsim.predictor_seq namesl_split <model_dir> grul1 --split val3 --idx 0-127
      (2026-10-17: namesl's names for val3, no calibration written; --verify_dir D remakes stored files and compares)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

L, E, K = 94, 128, 8
J = 6
SRC = Path(__file__).resolve().parent / 'data/routes_v2.npz'
# 2026-10-17 (stage 2): FLOWSIM_MODEL=qwen30b -> Qwen3-30B-A3B (48 layers, data/m30). Unset:
# the lines above stand (235B). The 30B commands are train / trainl / namesl, which dispatch to the *_m30 functions
# at the end of this file (training = cal 32-159, early stop = hold 0-31, recall reports on cal 0-31; the evaluation
# set val 0-63 is never read here except to write its names in namesl).
try:
    from diagnostics.flowsim import model_cfg as _MC
except ImportError:                         # imported as a top-level module
    import model_cfg as _MC
if not _MC.IS_DEFAULT:
    L, E, K = _MC.SPEC['L'], _MC.SPEC['X'], _MC.SPEC['K']
    SRC = _MC.PATHS['routes']


def multihot(routes):
    """(T, L, 8) -> (T, L*E) float32"""
    T = routes.shape[0]
    u = np.zeros((T, L, E), np.float32)
    t_i, l_i = np.meshgrid(np.arange(T), np.arange(L), indexing='ij')
    for k in range(K):
        u[t_i, l_i, routes[:, :, k]] = 1.
    return u.reshape(T, L * E)


def prompt_vec(pc, plen):
    return (pc / max(int(plen), 1)).astype(np.float32).reshape(L * E)


class Seq(nn.Module):
    def __init__(self, hidden=384, emb=384, skip=False):
        super().__init__()
        self.skip = skip
        if skip:      # the logistic's basic signals added straight to the logits (per-staleness weights)
            self.sw = nn.Parameter(torch.zeros(J, 6))
        self.inp = nn.Linear(L * E, emb)
        self.p0 = nn.Linear(L * E, hidden)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, L * E)
        self.jemb = nn.Parameter(torch.zeros(J, hidden))          # staleness-specific shift of the state

    def forward(self, x, p):
        """x (B, T, L*E) tokens 0..T-1, p (B, L*E) prompt -> logits (B, T+1, J, L, E): row r = history end r-1"""
        h0 = torch.tanh(self.p0(p))[None]
        y, _ = self.gru(torch.relu(self.inp(x)), h0)
        st = torch.cat([h0.transpose(0, 1), y], 1)                 # (B, T+1, H): row 0 = prompt only
        z = st[:, :, None, :] + self.jemb[None, None]               # (B, T+1, J, H)
        lg = self.out(torch.relu(z)).view(*z.shape[:3], L, E)
        if self.skip:
            lg = lg + torch.einsum('jf,brfle->brjle', self.sw, self.feats(x, p))
        return lg

    @staticmethod
    def feats(x, p):
        """(B, T+1, 6, L, E): lag1, lag2, EWMA .5/.8/.95 of tokens before row r, prompt share"""
        B, T, _ = x.shape
        xs = x.view(B, T, L, E)
        z0 = torch.zeros(B, 1, L, E)
        up = torch.cat([z0, xs], 1)
        lag2 = torch.cat([z0, up[:, :-1]], 1)
        ews = []
        for a in (.5, .8, .95):
            acc = torch.zeros(B, L, E)
            arr = [acc]
            for t in range(T):
                acc = a * acc + (1 - a) * xs[:, t]
                arr.append(acc)
            ews.append(torch.stack(arr, 1))
        pr = p.view(B, 1, L, E).expand(B, T + 1, L, E)
        return torch.stack([up, lag2] + ews + [pr], 2)


def batch(reqs, prompts, plens):
    x = torch.tensor(np.stack([multihot(r) for r in reqs]))
    p = torch.tensor(np.stack([prompt_vec(pc, pl) for pc, pl in zip(prompts, plens)]))
    return x, p


def loss_fn(logits, x):
    """mean over (b, r, j, layer) of -sum log-softmax at the 8 used experts of token r-1+j"""
    B, R, Jn = logits.shape[:3]
    T = x.shape[1]
    tot, n = 0., 0
    lsm = torch.log_softmax(logits, -1)
    xt = x.view(B, T, L, E)
    for j in range(1, Jn + 1):
        rows = torch.arange(0, T - j + 1)                           # row r predicts token r - 1 + j
        tgt = xt[:, rows - 1 + j]                                   # (B, nr, L, E)
        tot = tot - (lsm[:, rows, j - 1] * tgt).sum()
        n += B * len(rows) * L
    return tot / n


@torch.no_grad()
def recall(model, reqs, prompts, plens, bs=8):
    hit = np.zeros(J)
    cnt = np.zeros(J)
    for i in range(0, len(reqs), bs):
        x, p = batch(reqs[i:i + bs], prompts[i:i + bs], plens[i:i + bs])
        lg = model(x, p)
        T = x.shape[1]
        xt = x.view(x.shape[0], T, L, E)
        top = lg.topk(K, -1).indices                                # (B, T+1, J, L, K)
        for j in range(1, J + 1):
            rows = torch.arange(1, T - j + 1)                       # history >= 1 token (the probe's axis)
            t = xt[:, rows - 1 + j]
            hit[j - 1] += t.gather(-1, top[:, rows, j - 1]).sum().item()
            cnt[j - 1] += t.sum().item()
    return (hit / cnt).round(4).tolist()


def load():
    z = np.load(SRC)
    return {k: z[k] for k in z.files if k != 'meta'}


def train(a):
    if not _MC.IS_DEFAULT:                  # 2026-10-17 (M30 stage 2)
        return train_m30(a)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    z = load()
    tr = [(z['cal'][i], z['cal_prompt'][i], z['cal_plen'][i]) for i in range(64, 64 + min(a.ntrain, 192))]
    if a.ntrain > 192:            # beyond the calibration requests: val2 (already used for the headline replication)
        tr += [(z['val2'][i], z['val2_prompt'][i], z['val2_plen'][i]) for i in range(min(a.ntrain, 320) - 192)]
    if a.ntrain > 320:            # the odd val requests (the flowsim evaluation uses the even ones)
        tr += [(z['val'][i], z['val_prompt'][i], z['val_plen'][i]) for i in range(1, 1 + 2 * (a.ntrain - 320), 2)]
    ho = [(z['hold'][i], z['hold_prompt'][i], z['hold_plen'][i]) for i in range(z['hold'].shape[0])]
    model = Seq(a.hidden, a.hidden, a.skip)
    if a.skip:
        with torch.no_grad():
            model.sw[:] = torch.tensor([1., .5, 1., 2., 2., 3.])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    best, best_ep, t0 = -1, -1, time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr))
        tl = 0.
        for s in range(0, len(order), a.bs):
            ids = order[s:s + a.bs]
            x, p = batch([tr[i][0] for i in ids], [tr[i][1] for i in ids], [tr[i][2] for i in ids])
            x_in = nn.functional.dropout(x, a.drop) if a.drop else x
            loss = loss_fn(model(x_in, p), x)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += loss.item() * len(ids)
        model.eval()
        rh = recall(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho])
        print(f'ep {ep} loss {tl / len(tr):.4f} hold recall {rh} {time.time() - t0:.0f}s', flush=True)
        if np.mean(rh[:4]) > best:
            best, best_ep = float(np.mean(rh[:4])), ep
            torch.save(model.state_dict(), out / 'seq.pt')
        elif ep - best_ep >= a.patience:
            break
    model.load_state_dict(torch.load(out / 'seq.pt'))
    model.eval()
    res = dict(best_epoch=best_ep, args=vars(a))
    res['val64'] = recall(model, [z['val'][i] for i in range(0, 128, 2)], [z['val_prompt'][i] for i in range(0, 128, 2)],
                          [z['val_plen'][i] for i in range(0, 128, 2)])
    res['val2_64'] = recall(model, [z['val2'][i] for i in range(64)], [z['val2_prompt'][i] for i in range(64)],
                            [z['val2_plen'][i] for i in range(64)])
    print('val64', res['val64'], 'val2_64', res['val2_64'], flush=True)
    (out / 'seq_result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


@torch.no_grad()
def names(a):
    """ext npz (val all 128, cal 0..63) + calibration entry written to <out_dir>/p3cal_<name>.json"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from diagnostics.flowsim import p3cal
    torch.set_num_threads(a.threads)
    z = load()
    args = json.loads((Path(a.out_dir) / 'seq_result.json').read_text(encoding='utf-8'))['args']
    model = Seq(args['hidden'], args['hidden'], args.get('skip', False))
    model.load_state_dict(torch.load(Path(a.out_dir) / 'seq.pt'))
    model.eval()

    def gen(split, idx):
        out = []
        for i in idx:
            x, p = batch([z[split][i]], [z[split + '_prompt'][i]], [z[split + '_plen'][i]])
            lg = model(x, p)[0]                                     # (T+1, J, L, E)
            out.append(lg.topk(K, -1).indices[:-1].numpy().astype(np.uint8))   # rows 0..T-1 = engine steps 1..T
        return np.stack(out)
    val = gen('val', range(z['val'].shape[0]))
    cal = gen('cal', range(64))
    np.savez_compressed(Path(__file__).resolve().parent / f'data/ext_{a.name}.npz', val=val, cal=cal)
    q = dict(h=34, k=8, src='ext', ext=a.name, kappa=1.)
    res = p3cal.calibrate_ext(cal, z['cal'][:64], 34)
    entry = {p3cal.signature(q, 'v2'): dict(p3=q, **res)}
    (Path(a.out_dir) / f'p3cal_{a.name}.json').write_text(json.dumps(entry), encoding='utf-8')
    print('names', val.shape, cal.shape, 'rho_j', res['rho_j'][:6], 'rhoN', res['rho_n'], flush=True)


# ───────────── layer-wise version: names made every G layers, using the current token's known layers ─────────────
G_DEF = 8


class SeqL(Seq):
    """Seq + the current token's routing of its first k = g*G layers (zeros elsewhere) and a group embedding.
    Row u: history through token u-1 (the Seq state) + token u's first k layers -> targets token u + w (w = 0..J-1;
    at w = 0 only layers >= k are targets). The new parts start at zero, so a model loaded from a token-wise Seq
    starts from exactly its predictions."""

    def __init__(self, hidden=384, emb=384, G=G_DEF):
        super().__init__(hidden, emb, True)
        self.G, self.NG = G, (L - 1) // G + 1
        self.pin = nn.Linear(L * E, hidden)
        nn.init.zeros_(self.pin.weight)
        nn.init.zeros_(self.pin.bias)
        self.gemb = nn.Parameter(torch.zeros(self.NG, hidden))
        self.pw = nn.Parameter(torch.zeros(J))                     # skip: the known layers of token u, per w

    def forward_l(self, x, p, g):
        """x (B, T, L*E), p (B, L*E), g (B, T) group per row -> logits (B, T, J, L, E)"""
        B, T, _ = x.shape
        h0 = torch.tanh(self.p0(p))[None]
        y, _ = self.gru(torch.relu(self.inp(x)), h0)
        st = torch.cat([h0.transpose(0, 1), y], 1)[:, :T]           # row u: history through u-1
        k = g * self.G                                              # known layers of token u
        known = (torch.arange(L)[None, None, :] < k[..., None]).float()   # (B, T, L)
        part = x.view(B, T, L, E) * known[..., None]                # (B, T, L, E)
        z = st + torch.tanh(self.pin(part.reshape(B, T, L * E))) + self.gemb[g]
        zw = z[:, :, None, :] + self.jemb[None, None]
        lg = self.out(torch.relu(zw)).view(B, T, J, L, E)
        lg = lg + torch.einsum('jf,btfle->btjle', self.sw, self.feats(x, p)[:, :T])
        return lg + self.pw[None, None, :, None, None] * part[:, :, None]

    def forward_k(self, x, p, ks):
        """forward_l for every known-layer count k in ks with the GRU run once (group embedding k // G):
        yields (k, logits (B, T, J, L, E)). At k = g*G it equals forward_l with g."""
        B, T, _ = x.shape
        h0 = torch.tanh(self.p0(p))[None]
        y, _ = self.gru(torch.relu(self.inp(x)), h0)
        st = torch.cat([h0.transpose(0, 1), y], 1)[:, :T]
        fe = torch.einsum('jf,btfle->btjle', self.sw, self.feats(x, p)[:, :T])
        xv = x.view(B, T, L, E)
        for k in ks:
            part = xv * (torch.arange(L) < k).float()[None, None, :, None]
            z = st + torch.tanh(self.pin(part.reshape(B, T, L * E))) + self.gemb[min(k // self.G, self.NG - 1)]
            lg = self.out(torch.relu(z[:, :, None, :] + self.jemb[None, None])).view(B, T, J, L, E) + fe
            yield k, lg + self.pw[None, None, :, None, None] * part[:, :, None]


def loss_l(lg, x, g, G):
    """targets token u + w; at w = 0 only layers >= g*G (the rest of the current token)"""
    B, T = x.shape[:2]
    xt = x.view(B, T, L, E)
    lsm = torch.log_softmax(lg, -1)
    k = g * G
    tot, n = 0., 0.
    for w in range(J):
        u = torch.arange(0, T - w)
        tgt = xt[:, u + w]                                          # (B, nu, L, E)
        lw = lsm[:, u, w]
        if w == 0:
            lm = (torch.arange(L)[None, None, :] >= k[:, u][..., None]).float()   # (B, nu, L)
        else:
            lm = torch.ones(B, len(u), L)
        tot = tot - ((lw * tgt).sum(-1) * lm).sum()
        n = n + lm.sum()
    return tot / n


@torch.no_grad()
def recall_l(model, reqs, prompts, plens, gs, bs=8):
    """recall@8 per (g, w): rows u >= 1, w = 0 counts layers >= g*G only"""
    res = {}
    for g in gs:
        hit, cnt = np.zeros(J), np.zeros(J)
        for i in range(0, len(reqs), bs):
            x, p = batch(reqs[i:i + bs], prompts[i:i + bs], plens[i:i + bs])
            B, T = x.shape[:2]
            lg = model.forward_l(x, p, torch.full((B, T), g, dtype=torch.long))
            top = lg.topk(K, -1).indices
            xt = x.view(B, T, L, E)
            for w in range(J):
                u = torch.arange(1, T - w)
                t = xt[:, u + w]
                h = t.gather(-1, top[:, u, w])                      # (B, nu, L, K)
                if w == 0:
                    h, t = h[:, :, g * model.G:], t[:, :, g * model.G:]
                hit[w] += h.sum().item()
                cnt[w] += t.sum().item()
        res[int(g)] = (hit / np.maximum(cnt, 1)).round(4).tolist()
    return res


def trainl(a):
    if not _MC.IS_DEFAULT:                  # 2026-10-17 (M30 stage 2)
        return trainl_m30(a)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    z = load()
    tr = [(z['cal'][i], z['cal_prompt'][i], z['cal_plen'][i]) for i in range(64, 256)]
    tr += [(z['val2'][i], z['val2_prompt'][i], z['val2_plen'][i]) for i in range(128)]
    tr += [(z['val'][i], z['val_prompt'][i], z['val_plen'][i]) for i in range(1, 128, 2)]
    ho = [(z['hold'][i], z['hold_prompt'][i], z['hold_plen'][i]) for i in range(z['hold'].shape[0])]
    base = json.loads((Path(a.init_dir) / 'seq_result.json').read_text(encoding='utf-8'))['args']
    model = SeqL(base['hidden'], base['hidden'], a.G)
    sd = torch.load(Path(a.init_dir) / 'seq.pt')
    miss = model.load_state_dict(sd, strict=False)
    print('init from', a.init_dir, 'missing', miss.missing_keys, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    gs_eval = (0, model.NG // 2, model.NG - 1)
    model.eval()
    r0 = recall_l(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho], gs_eval)
    print('init hold', r0, flush=True)

    def score(r):
        return float(np.mean([np.mean(r[g][:4]) for g in r]))
    best, best_ep, t0 = score(r0), -1, time.time()
    torch.save(model.state_dict(), out / 'seql.pt')
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr))
        tl = 0.
        for s in range(0, len(order), a.bs):
            ids = order[s:s + a.bs]
            x, p = batch([tr[i][0] for i in ids], [tr[i][1] for i in ids], [tr[i][2] for i in ids])
            g = torch.tensor(rng.integers(0, model.NG, size=(len(ids), x.shape[1])))
            x_in = nn.functional.dropout(x, a.drop) if a.drop else x
            loss = loss_l(model.forward_l(x_in, p, g), x, g, model.G)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += loss.item() * len(ids)
        model.eval()
        rh = recall_l(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho], gs_eval)
        print(f'ep {ep} loss {tl / len(tr):.4f} hold {rh} {time.time() - t0:.0f}s', flush=True)
        if score(rh) > best:
            best, best_ep = score(rh), ep
            torch.save(model.state_dict(), out / 'seql.pt')
        elif ep - best_ep >= a.patience:
            break
    model.load_state_dict(torch.load(out / 'seql.pt'))
    model.eval()
    res = dict(best_epoch=best_ep, args=vars(a), base=base)
    res['val64'] = recall_l(model, [z['val'][i] for i in range(0, 128, 2)], [z['val_prompt'][i] for i in range(0, 128, 2)],
                            [z['val_plen'][i] for i in range(0, 128, 2)], range(model.NG))
    print('val64 by group', res['val64'], flush=True)
    (out / 'seql_result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


def loss_cache(lg, x, g, G, cb, wc, ws, k2=False):
    """binary loss on the experts a cache holds, judged on their next opportunity (SPEC_20261012.md):
    C  = used by token u at its known layers (< g*G)        -> used by token u+1 (row w = 1), weight wc
    SR = used by token u-1 at layers >= g*G                  -> used by token u   (row w = 0), weight ws
    SL = used by token u-1 at known layers, not by token u   -> used by token u+1 (row w = 1), weight ws
    logit of 'reused' = the expert's logit - cb[w] (a learned threshold per row)"""
    B, T = x.shape[:2]
    xt = x.view(B, T, L, E)
    u = torch.arange(1, T - (2 if k2 else 1))
    known = (torch.arange(L)[None, None, :] < (g[:, u] * G)[..., None]).float()[..., None]   # (B, nu, L, 1)
    cur, prv, nxt = xt[:, u], xt[:, u - 1], xt[:, u + 1]
    ycur = cur                       # 2026-10-14 --k2: label = reused within the next 2 opportunities
    if k2:
        ycur = torch.maximum(cur, nxt)
        nxt = torch.maximum(nxt, xt[:, u + 2])
    l0 = lg[:, u, 0] - cb[0]
    l1 = lg[:, u, 1] - cb[1]
    bce = nn.functional.binary_cross_entropy_with_logits
    parts = ((cur * known, l1, nxt, wc), (prv * (1 - known), l0, ycur, ws), (prv * (1 - cur) * known, l1, nxt, ws))
    tot, n = 0., 0.
    for mem, lo, y, w in parts:
        tot = tot + w * (bce(lo, y, reduction='none') * mem).sum()
        n = n + w * mem.sum()
    return tot / n


@torch.no_grad()
def spec_score(model, reqs, prompts, plens, wcur=2.9):
    """the eviction spec on held-out requests: wcur x MI(current-token experts) + MI(previous-token experts), bits per
    position (spec_metric.counts; 2.9 = the mean value ratio of a current-token bit, SPEC_20261012.md)"""
    from diagnostics.flowsim.spec_metric import counts, summarize
    from diagnostics.flowsim.synth_names import masks
    rs = []
    for r, pc, pl in zip(reqs, prompts, plens):
        x, p = batch([r], [pc], [pl])
        T = x.shape[1]
        N = np.zeros((T, model.NG, 2, L, K), np.int64)
        for k, lg in model.forward_k(x, p, [g * model.G for g in range(model.NG)]):
            N[:, k // model.G] = lg[0, :, :2].topk(K, -1).indices.numpy()
        rs.append(counts(masks(r), N))
    s = summarize(rs)
    return wcur * s['mi_cur'] + s['mi_stale'], s


def trainlc(a):
    """trainl with loss = top-8 loss + lam x loss_cache, model selection by spec_score on the hold requests"""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    z = load()
    tr = [(z['cal'][i], z['cal_prompt'][i], z['cal_plen'][i]) for i in range(64, 256)]
    tr += [(z['val2'][i], z['val2_prompt'][i], z['val2_plen'][i]) for i in range(128)]
    tr += [(z['val'][i], z['val_prompt'][i], z['val_plen'][i]) for i in range(1, 128, 2)]
    ho = [(z['hold'][i], z['hold_prompt'][i], z['hold_plen'][i]) for i in range(0, z['hold'].shape[0], a.hold_stride)]
    base = json.loads((Path(a.init_dir) / 'seq_result.json').read_text(encoding='utf-8'))['args']
    model = SeqL(base['hidden'], base['hidden'], a.G)
    model.cb = nn.Parameter(torch.zeros(J))
    miss = model.load_state_dict(torch.load(Path(a.init_dir) / 'seq.pt'), strict=False)
    print('init from', a.init_dir, 'missing', miss.missing_keys, 'lam', a.lam, 'wc', a.wc, 'ws', a.ws, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    model.eval()
    best, s0 = spec_score(model, *zip(*ho))
    print('init hold spec', round(best, 2), 'mi_cur', round(s0['mi_cur'], 1), 'mi_stale', round(s0['mi_stale'], 1), flush=True)
    best_ep, t0 = -1, time.time()
    torch.save(model.state_dict(), out / 'seql.pt')
    hist = []
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr))
        tl, tc = 0., 0.
        for st in range(0, len(order), a.bs):
            ids = order[st:st + a.bs]
            x, p = batch([tr[i][0] for i in ids], [tr[i][1] for i in ids], [tr[i][2] for i in ids])
            g = torch.tensor(rng.integers(0, model.NG, size=(len(ids), x.shape[1])))
            x_in = nn.functional.dropout(x, a.drop) if a.drop else x
            lg = model.forward_l(x_in, p, g)
            l1 = loss_l(lg, x, g, model.G)
            lc = loss_cache(lg, x, g, model.G, model.cb, a.wc, a.ws, getattr(a, 'k2', False)) if a.lam else torch.zeros(())
            loss = l1 + a.lam * lc
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += l1.item() * len(ids)
            tc += lc.item() * len(ids)
        model.eval()
        sc, s = spec_score(model, *zip(*ho))
        hist.append(dict(ep=ep, loss=tl / len(tr), loss_cache=tc / len(tr), spec=sc, mi_cur=s['mi_cur'], mi_stale=s['mi_stale'],
                         recall8=s['recall8']))
        print(f"ep {ep} loss {tl / len(tr):.4f} cache {tc / len(tr):.4f} hold spec {sc:.2f} (cur {s['mi_cur']:.1f} "
              f"stale {s['mi_stale']:.1f} recall {s['recall8']:.3f}) {time.time() - t0:.0f}s", flush=True)
        if sc > best:
            best, best_ep = sc, ep
            torch.save(model.state_dict(), out / 'seql.pt')
        elif ep - best_ep >= a.patience:
            break
    res = dict(best_epoch=best_ep, best_spec=best, args=vars(a), base=base, hist=hist)
    (out / 'seql_result.json').write_text(json.dumps(res, indent=1), encoding='utf-8')


@torch.no_grad()
def namesl(a):
    """data/extl_<name>/{val,cal}_<i>.npy (uint8 [T, NG, J, L, 8]) for val even + cal 0..63, and the per-distance-class
    calibration (p3cal.calibrate_ext_layer) written to <out_dir>/p3cal_<name>.json"""
    if not _MC.IS_DEFAULT:                  # 2026-10-17 (M30 stage 2)
        return namesl_m30(a)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from diagnostics.flowsim import p3cal
    torch.set_num_threads(a.threads)
    z = load()
    res = json.loads((Path(a.out_dir) / 'seql_result.json').read_text(encoding='utf-8'))
    model = SeqL(res['base']['hidden'], res['base']['hidden'], res['args']['G'])
    sd = torch.load(Path(a.out_dir) / 'seql.pt')
    sd.pop('cb', None)                          # trainlc's loss threshold: not part of the names
    model.load_state_dict(sd)
    model.eval()
    dst = Path(__file__).resolve().parent / f'data/extl_{a.name}'
    dst.mkdir(parents=True, exist_ok=True)

    def gen(split, i):
        x, p = batch([z[split][i]], [z[split + '_prompt'][i]], [z[split + '_plen'][i]])
        T = x.shape[1]
        arr = np.zeros((T, model.NG, J, L, K), np.uint8)
        for g in range(model.NG):
            lg = model.forward_l(x, p, torch.full((1, T), g, dtype=torch.long))[0]
            arr[:, g] = lg.topk(K, -1).indices.numpy().astype(np.uint8)
        return arr
    for i in range(0, 128, 2):
        np.save(dst / f'val_{i}.npy', gen('val', i))
    cal = []
    for i in range(64):
        c = gen('cal', i)
        np.save(dst / f'cal_{i}.npy', c)
        cal.append(c)
    edges = [int(e) for e in a.edges.split(',')]
    tabs = p3cal.calibrate_ext_layer(cal, z['cal'][:64], 34, model.G, a.D, edges)
    entry = {}
    for c, t in tabs.items():
        q = dict(h=34, k=8, src='ext', ext=f'{a.name}#c{c}', kappa=float(c))
        entry[p3cal.signature(q, 'v2')] = dict(p3=q, **t)
        print('class', c, 'rho_j', t['rho_j'][:6], flush=True)
    (Path(a.out_dir) / f'p3cal_{a.name}.json').write_text(json.dumps(entry), encoding='utf-8')


# ───── 2026-10-17 (additive): namesl's names for one more split, val3 (data/routes_v3.npz); namesl above unchanged ─────
SPLIT_SRC = {'val3': Path(__file__).resolve().parent / 'data/routes_v3.npz'}     # any other split: SRC (as load())


def load_split(split):
    """(routes, prompts, plens) of one split"""
    z = np.load(SPLIT_SRC.get(split, SRC))
    return z[split], z[split + '_prompt'], z[split + '_plen']


def load_seql(model_dir):
    """namesl's model load (same calls in the same order)"""
    res = json.loads((Path(model_dir) / 'seql_result.json').read_text(encoding='utf-8'))
    model = SeqL(res['base']['hidden'], res['base']['hidden'], res['args']['G'])
    sd = torch.load(Path(model_dir) / 'seql.pt')
    sd.pop('cb', None)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def names_one(model, r, pc, pl):
    """namesl's gen() for one request: uint8 [T, NG, J, L, 8]"""
    x, p = batch([r], [pc], [pl])
    T = x.shape[1]
    arr = np.zeros((T, model.NG, J, L, K), np.uint8)
    for g in range(model.NG):
        lg = model.forward_l(x, p, torch.full((1, T), g, dtype=torch.long))[0]
        arr[:, g] = lg.topk(K, -1).indices.numpy().astype(np.uint8)
    return arr


def parse_idx(spec):
    """'a-b[:s]' (inclusive) or 'a' -> list"""
    rng, _, st = spec.partition(':')
    lo, _, hi = rng.partition('-')
    return list(range(int(lo), int(hi or lo) + 1, int(st or 1)))


def names_agree(a, b):
    """byte-identical?, share of (row, group, w, layer) cells naming the same 8 experts, share of names in common"""
    a8, b8 = a.reshape(-1, K).astype(np.int64), b.reshape(-1, K).astype(np.int64)
    same = np.all(np.sort(a8, 1) == np.sort(b8, 1), 1)
    ma = np.zeros((len(a8), E), bool)
    mb = np.zeros((len(b8), E), bool)
    np.put_along_axis(ma, a8, True, 1)
    np.put_along_axis(mb, b8, True, 1)
    return dict(identical=bool(a.shape == b.shape and np.array_equal(a, b)), cell_same=float(same.mean()),
                name_overlap=float((ma & mb).sum() / (K * len(a8))))


@torch.no_grad()
def namesl_split(a):
    """data/extl_<name>/<split>_<i>.npy (namesl's layout and computation) for --split / --idx. No calibration: the
    engine reads the table namesl made from cal 0..63 (out/p3cal.json, keyed without the split), and nothing here
    writes p3cal. An existing file is never overwritten (skipped). --verify_dir D: every file is made in D instead and
    compared with the stored data/extl_<name>/<split>_<i>.npy. Files go through a temporary name and os.replace.
    Returns the process exit code."""
    import hashlib
    import os
    torch.set_num_threads(a.threads)
    mdir = Path(a.out_dir)
    sha = hashlib.sha1((mdir / 'seql.pt').read_bytes()).hexdigest()
    if a.seql_sha1 and sha != a.seql_sha1:
        print(f'{mdir}/seql.pt sha1 {sha} != {a.seql_sha1}', flush=True)
        return 2
    rr, pp, pl = load_split(a.split)
    idx = parse_idx(a.idx)
    model = load_seql(mdir)
    dst = Path(__file__).resolve().parent / f'data/extl_{a.name}'
    ver = Path(a.verify_dir) if a.verify_dir else None
    out = ver or dst
    out.mkdir(parents=True, exist_ok=True)
    rep = dict(cmd='namesl_split', model_dir=str(mdir), seql_sha1=sha, name=a.name, split=a.split, idx=a.idx,
               threads=a.threads, torch=torch.__version__, numpy=np.__version__, out=str(out), made=0, skipped=0,
               compare={})
    t0 = time.time()
    for n, i in enumerate(idx):
        f = out / f'{a.split}_{i}.npy'
        if ver is None and f.exists():
            rep['skipped'] += 1
            continue
        arr = names_one(model, rr[i], pp[i], pl[i])
        if arr.shape != (rr.shape[1], model.NG, J, L, K):
            print(f'{a.split} {i}: shape {arr.shape}', flush=True)
            return 3
        tmp = out / f'.{a.split}_{i}.tmp.npy'
        np.save(tmp, arr)
        os.replace(tmp, f)
        rep['made'] += 1
        if ver is not None:
            ref = dst / f'{a.split}_{i}.npy'
            rep['compare'][f'{a.split}_{i}'] = names_agree(arr, np.load(ref)) if ref.exists() else 'no stored file'
            print(f'{a.split}_{i}', rep['compare'][f'{a.split}_{i}'], flush=True)
        if (n + 1) % 16 == 0 or n + 1 == len(idx):
            print(f'{n + 1}/{len(idx)} {time.time() - t0:.0f}s made {rep["made"]} skipped {rep["skipped"]}', flush=True)
    rep['sec'] = round(time.time() - t0, 1)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in rep.items() if k != 'compare'}), flush=True)
    return 0


def reptok(a):
    """plumbing check: the token-wise names <a.name> (data/ext_<name>.npz) replicated over NG groups ->
    data/extl_<name>rep/ (the engine's layer-wise path must then reproduce the token-wise rows exactly)"""
    zz = np.load(Path(__file__).resolve().parent / f'data/ext_{a.name}.npz')
    dst = Path(__file__).resolve().parent / f'data/extl_{a.name}rep'
    dst.mkdir(parents=True, exist_ok=True)
    NG = (L - 1) // a.G + 1
    for split, idx in (('val', range(0, 128, 2)), ('cal', range(64))):
        for i in idx:
            t = zz[split][i]                                          # (T, J, L, K)
            np.save(dst / f'{split}_{i}.npy', np.repeat(t[:, None], NG, axis=1))
    print('wrote', dst)


@torch.no_grad()
def gsweep(a):
    """How often to rename: recall@8 by layer distance (engine convention d = w*L + m - l + 1) when the layer-wise
    model renames every Gp layers (names at layer l from k = (l // Gp) * Gp known layers), Gp in 1, 2, 4, 8, on the
    first a.n even validation requests. The model is the one trained with G (its group embedding is read at k // G)."""
    torch.set_num_threads(a.threads)
    z = load()
    res = json.loads((Path(a.out_dir) / 'seql_result.json').read_text(encoding='utf-8'))
    model = SeqL(res['base']['hidden'], res['base']['hidden'], res['args']['G'])
    model.load_state_dict(torch.load(Path(a.out_dir) / 'seql.pt'))
    model.eval()
    edges = (8, 32, 93, 188, 282, 376)
    gps = (1, 2, 4, 8)
    hit, tot = np.zeros((len(gps), len(edges))), np.zeros((len(gps), len(edges)))
    t0 = time.time()
    for i in range(0, 2 * a.n, 2):
        x, p = batch([z['val'][i]], [z['val_prompt'][i]], [z['val_plen'][i]])
        T = x.shape[1]
        nk = np.zeros((T, L, J, L, K), np.int64)
        for k, lg in model.forward_k(x, p, range(L)):
            nk[:, k] = lg[0].topk(K, -1).indices.numpy()
        used = x.view(T, L, E).numpy() > 0
        for u in range(1, T):
            nw = min(J, T - u)
            h = np.stack([np.take_along_axis(used[u + w][None].repeat(L, 0), nk[u, :, w], axis=2).sum(-1)
                          for w in range(nw)], 1)                       # (k, nw, L)
            for gi, gp in enumerate(gps):
                for l in range(L):
                    d = np.arange(nw)[:, None] * L + np.arange(L)[None] - l + 1
                    ok = (d >= 1) & (d <= edges[-1])
                    b = np.searchsorted(edges, d[ok], side='left')
                    hit[gi] += np.bincount(b, weights=h[(l // gp) * gp][ok], minlength=len(edges))
                    tot[gi] += np.bincount(b, minlength=len(edges)) * K
        print(i, f'{time.time() - t0:.0f}s', flush=True)
    out = {gp: (hit[gi] / tot[gi]).round(4).tolist() for gi, gp in enumerate(gps)}
    for gp, v in out.items():
        print('rename every', gp, 'layers:', v, flush=True)
    (Path(a.out_dir) / 'gsweep.json').write_text(json.dumps(dict(edges=edges, n=a.n, recall=out), indent=1),
                                                 encoding='utf-8')


# ───── 2026-10-17 (M30 stage 2): Qwen3-30B-A3B (FLOWSIM_MODEL=qwen30b) ─────
# The 235B recipe (grul1 = token-wise Seq hidden 768 --skip, then the layer-wise SeqL from it) on the 30B sets:
# training cal 32-159 (128), early stopping on hold 0-31 (the fusion set, as 235B stopped on hold), recall reported on
# cal 0-31 (calibration / analysis); names for val 0-63 (evaluation) + cal 0-31 and the per-distance calibration from
# cal 0-31 (D = 4 x 48 = 192, edges model_cfg.EDGES). Every result file carries model 'qwen30b'; seql.pt's sha1 goes to
# <out_dir>/seql.sha1 (m30_gru.py and the chain check it). --ntrain / --nhold / --idx shrink a smoke run.

def _m30_sets(z, ntrain=128, nhold=32):
    tr = [(z['cal'][i], z['cal_prompt'][i], z['cal_plen'][i]) for i in range(32, 32 + min(ntrain, 128))]
    ho = [(z['hold'][i], z['hold_prompt'][i], z['hold_plen'][i]) for i in range(min(nhold, z['hold'].shape[0]))]
    ca = [(z['cal'][i], z['cal_prompt'][i], z['cal_plen'][i]) for i in range(32)]
    return tr, ho, ca


def _m30_info(z):
    import hashlib
    return dict(model=_MC.MODEL, L=L, routes=str(SRC), routes_md5=hashlib.md5(Path(SRC).read_bytes()).hexdigest(),
                train='cal 32-159', stop='hold 0-31', report='cal 0-31')


def _atomic_json(path, obj):
    import os
    tmp = Path(path).with_name(Path(path).name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def _lag1_recall(reqs):
    """baseline: name the previous token's 8 experts of the same layer (recall@8 of the next token, rows u >= 1)"""
    hit = cnt = 0
    for r in reqs:
        m = np.zeros((r.shape[0], L, E), bool)
        np.put_along_axis(m, r.astype(np.int64), True, axis=2)
        hit += int((m[1:] & m[:-1]).sum())
        cnt += int(m[1:].sum())
    return round(hit / max(cnt, 1), 4)


def train_m30(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    z = load()
    tr, ho, ca = _m30_sets(z, a.ntrain if a.ntrain != 192 else 128, a.nhold)
    model = Seq(a.hidden, a.hidden, a.skip)
    if a.skip:
        with torch.no_grad():
            model.sw[:] = torch.tensor([1., .5, 1., 2., 2., 3.])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    model.eval()
    r0 = recall(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho])
    print('init hold recall', r0, flush=True)
    best, best_ep, t0 = -1, -1, time.time()
    hist = []
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr))
        tl = 0.
        for s in range(0, len(order), a.bs):
            ids = order[s:s + a.bs]
            x, p = batch([tr[i][0] for i in ids], [tr[i][1] for i in ids], [tr[i][2] for i in ids])
            x_in = nn.functional.dropout(x, a.drop) if a.drop else x
            loss = loss_fn(model(x_in, p), x)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += loss.item() * len(ids)
        model.eval()
        rh = recall(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho])
        hist.append(dict(ep=ep, loss=tl / len(tr), hold=rh, sec=round(time.time() - t0, 1)))
        print(f'ep {ep} loss {tl / len(tr):.4f} hold recall {rh} {time.time() - t0:.0f}s', flush=True)
        if np.mean(rh[:4]) > best:
            best, best_ep = float(np.mean(rh[:4])), ep
            torch.save(model.state_dict(), out / 'seq.pt')
        elif ep - best_ep >= a.patience:
            break
    model.load_state_dict(torch.load(out / 'seq.pt'))
    model.eval()
    res = dict(best_epoch=best_ep, args=vars(a), m30=_m30_info(z), n_train=len(tr), n_hold=len(ho),
               init_hold=r0, best_hold=best, hist=hist)
    res['hold'] = recall(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho])
    res['cal_a32'] = recall(model, [c[0] for c in ca], [c[1] for c in ca], [c[2] for c in ca])
    res['lag1_hold'] = _lag1_recall([h[0] for h in ho])
    res['lag1_cal_a32'] = _lag1_recall([c[0] for c in ca])
    print('hold', res['hold'], 'cal_a32', res['cal_a32'], 'lag1 hold', res['lag1_hold'], flush=True)
    _atomic_json(out / 'seq_result.json', res)


def trainl_m30(a):
    import hashlib
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    z = load()
    tr, ho, ca = _m30_sets(z, a.ntrain if a.ntrain != 192 else 128, a.nhold)
    base_res = json.loads((Path(a.init_dir) / 'seq_result.json').read_text(encoding='utf-8'))
    if base_res.get('m30', {}).get('model') != _MC.MODEL:
        raise SystemExit(f'{a.init_dir}: the token-wise model is not a {_MC.MODEL} model')
    base = base_res['args']
    model = SeqL(base['hidden'], base['hidden'], a.G)
    sd = torch.load(Path(a.init_dir) / 'seq.pt')
    miss = model.load_state_dict(sd, strict=False)
    print('init from', a.init_dir, 'missing', miss.missing_keys, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    gs_eval = (0, model.NG // 2, model.NG - 1)
    model.eval()
    r0 = recall_l(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho], gs_eval)
    print('init hold', r0, flush=True)

    def score(r):
        return float(np.mean([np.mean(r[g][:4]) for g in r]))
    best, best_ep, t0 = score(r0), -1, time.time()
    init_score = best
    torch.save(model.state_dict(), out / 'seql.pt')
    hist = []
    for ep in range(a.epochs):
        model.train()
        order = rng.permutation(len(tr))
        tl = 0.
        for s in range(0, len(order), a.bs):
            ids = order[s:s + a.bs]
            x, p = batch([tr[i][0] for i in ids], [tr[i][1] for i in ids], [tr[i][2] for i in ids])
            g = torch.tensor(rng.integers(0, model.NG, size=(len(ids), x.shape[1])))
            x_in = nn.functional.dropout(x, a.drop) if a.drop else x
            loss = loss_l(model.forward_l(x_in, p, g), x, g, model.G)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += loss.item() * len(ids)
        model.eval()
        rh = recall_l(model, [h[0] for h in ho], [h[1] for h in ho], [h[2] for h in ho], gs_eval)
        hist.append(dict(ep=ep, loss=tl / len(tr), hold=rh, score=score(rh), sec=round(time.time() - t0, 1)))
        print(f'ep {ep} loss {tl / len(tr):.4f} hold {rh} {time.time() - t0:.0f}s', flush=True)
        if score(rh) > best:
            best, best_ep = score(rh), ep
            torch.save(model.state_dict(), out / 'seql.pt')
        elif ep - best_ep >= a.patience:
            break
    model.load_state_dict(torch.load(out / 'seql.pt'))
    model.eval()
    res = dict(best_epoch=best_ep, args=vars(a), base=base, m30=_m30_info(z), n_train=len(tr), n_hold=len(ho),
               init_hold=r0, init_score=init_score, best_score=best, hist=hist)
    res['cal_a32'] = recall_l(model, [c[0] for c in ca], [c[1] for c in ca], [c[2] for c in ca], range(model.NG))
    print('cal_a32 by group', res['cal_a32'], flush=True)
    _atomic_json(out / 'seql_result.json', res)
    sha = hashlib.sha1((out / 'seql.pt').read_bytes()).hexdigest()
    (out / 'seql.sha1').write_text(sha + '\n', encoding='utf-8')
    print('seql.pt sha1', sha, flush=True)


@torch.no_grad()
def namesl_m30(a):
    """namesl for 30B: data/m30/extl_<name>/{val,cal}_<i>.npy (uint8 [T, NG, J, L, 8]) for val 0-63 (--idx limits
    both) + cal 0-31, and the per-distance-class calibration from cal 0-31 -> <out_dir>/p3cal_<name>.json (entries keyed
    by p3cal.signature, which carries the model in a 30B process). Files go through a temporary name and os.replace."""
    import hashlib
    import os
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from diagnostics.flowsim import p3cal
    torch.set_num_threads(a.threads)
    z = load()
    mdir = Path(a.out_dir)
    sha = hashlib.sha1((mdir / 'seql.pt').read_bytes()).hexdigest()
    want = (mdir / 'seql.sha1').read_text(encoding='utf-8').strip() if (mdir / 'seql.sha1').exists() else None
    if want != sha or (a.seql_sha1 and a.seql_sha1 != sha):
        raise SystemExit(f'{mdir}/seql.pt sha1 {sha} != seql.sha1 {want} / --seql_sha1 {a.seql_sha1}')
    res = json.loads((mdir / 'seql_result.json').read_text(encoding='utf-8'))
    if res.get('m30', {}).get('model') != _MC.MODEL:
        raise SystemExit(f'{mdir}: not a {_MC.MODEL} model')
    model = load_seql(mdir)
    dst = _MC.PATHS['ext_root'] / f'extl_{a.name}'
    dst.mkdir(parents=True, exist_ok=True)
    nv = len(parse_idx(a.idx)) if a.idx != '0-127' else 64
    t0 = time.time()

    def put(split, i):
        arr = names_one(model, z[split][i], z[split + '_prompt'][i], z[split + '_plen'][i])
        assert arr.shape == (z[split].shape[1], model.NG, J, L, K) and arr.dtype == np.uint8, arr.shape
        tmp = dst / f'.{split}_{i}.tmp.npy'
        np.save(tmp, arr)
        os.replace(tmp, dst / f'{split}_{i}.npy')
        return arr
    for i in range(min(nv, 64)):
        put('val', i)
    ncal = min(nv, 32) if a.idx != '0-127' else 32
    cal = [put('cal', i) for i in range(ncal)]
    print(f'names: val {min(nv, 64)} + cal {ncal} -> {dst} {time.time() - t0:.0f}s', flush=True)
    edges = [int(e) for e in a.edges.split(',')]
    assert a.D == _MC.D_NAMES and tuple(edges) == _MC.EDGES, (a.D, edges, 'want', _MC.D_NAMES, _MC.EDGES)
    tabs = p3cal.calibrate_ext_layer(cal, z['cal'][:ncal], 34, model.G, a.D, edges)
    entry = {}
    for c, t in tabs.items():
        q = dict(h=34, k=8, src='ext', ext=f'{a.name}#c{c}', kappa=float(c))
        entry[p3cal.signature(q, 'v2')] = dict(p3=q, model=_MC.MODEL, seql_sha1=sha, **t)
        print('class', c, 'rho_j', t['rho_j'][:6], flush=True)
    _atomic_json(mdir / f'p3cal_{a.name}.json', entry)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('out_dir')
    ap.add_argument('name', nargs='?')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--hidden', type=int, default=384)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--skip', action='store_true')
    ap.add_argument('--ntrain', type=int, default=192)
    ap.add_argument('--G', type=int, default=G_DEF)
    ap.add_argument('--init_dir', default=None)
    ap.add_argument('--D', type=int, default=376)
    ap.add_argument('--edges', default='8,32,93,188,282')
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--lam', type=float, default=1.)
    ap.add_argument('--wc', type=float, default=3.)
    ap.add_argument('--ws', type=float, default=1.)
    ap.add_argument('--hold_stride', type=int, default=2)
    ap.add_argument('--k2', action='store_true')   # trainlc: cache loss on 'reused within 2 opportunities'
    # 2026-10-17 namesl_split: python -m diagnostics.flowsim.predictor_seq namesl_split <model_dir> grul1 --split val3
    #   --idx 0-127 [--seql_sha1 S] [--verify_dir D] [--report R]
    ap.add_argument('--split', default='val3')
    ap.add_argument('--idx', default='0-127')
    ap.add_argument('--verify_dir', default=None)
    ap.add_argument('--seql_sha1', default=None)
    ap.add_argument('--report', default=None)
    ap.add_argument('--nhold', type=int, default=32)        # 2026-10-17 (M30): hold requests for early stopping (smoke)
    a = ap.parse_args()
    if a.cmd == 'namesl_split':
        raise SystemExit(namesl_split(a))
    {'train': train, 'names': names, 'trainl': trainl, 'namesl': namesl, 'reptok': reptok, 'gsweep': gsweep,
     'trainlc': trainlc}[a.cmd](a)
