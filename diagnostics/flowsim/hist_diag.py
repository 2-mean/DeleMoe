# -*- coding: utf-8 -*-
"""hist_diag - is the routing-history predictor limited by its INPUT or by its MODEL / DATA? (2026-11-23). Qwen3-235B (FLOWSIM_MODEL unset). New file; nothing else is edited.

One layer-wise model family (HistL, grul1's variant-c structure without its hand-made skip features): state of a GRU over
the history (prompt -> h0), + the current token's layers 0..m (cumulative linear, as gru_prep.scores) + group embedding,
-> per-layer log-softmax over experts of token u + w (w = 1, 2). Row u of request: history = tokens < u (or the last k
of them), current token u known through layer m for layer m's output (variant c). Only these change between arms:
  data N in (384, 1500, 6000, 16000)  N384 = grul1's own training requests (cal 64-255, val2, val odd); larger N add
                                      requests of the corpus 'train' split, not in cal / hold (canonical hash)
  history window k in (1, 2, 4, 16) or full;  shuffle = TRAINING token order permuted within each request (input and target),
                                      evaluated on the real order (an order-free learner on real sequences)
Metrics on val3 (128, never trained on), rows = anchors 1..T-5 x pages of buckets 0-2 (pbc_stats), label y1 = used at
token a + 1 (exactly m30_fuse / pbcg rows):
  auc_g  within-anchor AUC of the model's g1 alone
  auc_f  within-anchor AUC of the per-bucket logistic [z_pbcE, g1, g2] fitted on hold (48) with this model's scores
  ce1    next-token per-layer cross entropy (w = 1, all layers)
REF = the stored grul1 score files (data/gruc_grul1) through the same metric code.
Stages (out/histdiag):
  cache    hold / val3: pbc-E logits + buckets (numpy; run once)        python -m diagnostics.flowsim.hist_diag cache
  pool     corpus rows -> pool.npz (numpy)                               python -m diagnostics.flowsim.hist_diag pool
  ref      REF metrics                                                    ... hist_diag ref
  arm      train + evaluate one arm (venv-torch)                         ... hist_diag arm --name N6000_full
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from diagnostics.flowsim.engine import L, X as E, P  # noqa: E402

OUT = Path(os.environ.get('HISTDIAG_OUT', HERE / 'out/histdiag'))
CORPUS = Path('data/corpus')
G = 8
NG = (L - 1) // G + 1
T = 128
ARMS = {f'N{n}_full': dict(n=n, k=None, shuffle=False) for n in (384, 1500, 6000, 16000)}
ARMS.update({f'N6000_k{k}': dict(n=6000, k=k, shuffle=False) for k in (1, 2, 4, 16)})
ARMS['N6000_shuf'] = dict(n=6000, k=None, shuffle=True)
ARMS['N384_k1'] = dict(n=384, k=1, shuffle=False)
MAXEP = {384: 40, 1500: 20, 6000: 8, 16000: 5}


def routes():
    z2 = np.load(HERE / 'data/routes_v2.npz')
    z3 = np.load(HERE / 'data/routes_v3.npz')
    return z2, z3


# ---------------------------------------------------------------- cache (numpy)
def cmd_cache(a):
    from diagnostics.flowsim import pbc_stats as PS
    from diagnostics.flowsim import pbc_erd as PE
    PE.setup()
    z2, z3 = routes()
    (OUT / 'cache').mkdir(parents=True, exist_ok=True)
    for s, z in (('hold', z2), ('val3', z3)):
        for i in range(z[s].shape[0]):
            f = OUT / 'cache' / f'{s}_{i}.npz'
            if f.exists():
                continue
            r, pc, plen = z[s][i][:T], z[s + '_prompt'][i].astype(np.int64), int(z[s + '_plen'][i])
            _, zt = PE.pi_table('erd-pbce', r, pc, plen, logit=True)
            M = PS.masks(r)
            bk = PS.buckets_all(M)
            np.savez(f, zt=zt.astype(np.float32), bk=bk.astype(np.int8), y=M.reshape(M.shape[0], P).astype(np.bool_))
        print(s, 'cached', flush=True)


def load_cache(s, i):
    c = np.load(OUT / 'cache' / f'{s}_{i}.npz')
    return c['zt'], c['bk'], c['y']


# ---------------------------------------------------------------- pool (numpy)
def prompt_counts(pf):
    from diagnostics.flowsim.build_routes import prompt_counts as pcf
    return pcf(pf)


def cmd_pool(a):
    sp = json.loads((CORPUS / 'splits.json').read_text(encoding='utf-8'))
    z2, _ = routes()
    meta = json.loads(str(z2['meta']))
    ex = {r['canonical_hash'] for k in ('cal', 'hold') for r in meta[k]}
    rows = [r for r in sp['splits']['train'] if r['decode_length'] == T and r['canonical_hash'] not in ex]
    rng = np.random.default_rng(20261123)
    rows = [rows[j] for j in rng.permutation(len(rows))][:a.n]
    ids = np.zeros((len(rows), T, L, 8), np.uint8)
    pv = np.zeros((len(rows), P), np.float16)
    by = {}
    for j, r in enumerate(rows):
        by.setdefault(r['shard'], []).append(j)
    for sh, js in by.items():
        s = np.load(CORPUS / 'compact' / sh)
        off, dt, vm, pf, md = s['token_offsets'], s['decode_topk'], s['valid_event_mask'], s['prefill_frequency'], s['metadata']
        for j in js:
            r = rows[j]
            q = r['shard_index']
            b0, b1 = off[q], off[q + 1]
            assert b1 - b0 == T and vm[b0:b1].all(), r['request_id']
            assert json.loads(str(md[q]))['canonical_hash'] == r['canonical_hash']
            ids[j] = dt[b0:b1].astype(np.uint8)
            pc, n = prompt_counts(pf[q])
            pv[j] = (pc / max(n, 1)).reshape(P)
    np.savez(OUT / 'pool.npz', ids=ids, pv=pv, hashes=np.array([r['canonical_hash'] for r in rows]))
    print('pool', len(rows), 'from', len(sp['splits']['train']), 'train rows, excluded cal/hold', len(ex), flush=True)


# ---------------------------------------------------------------- metrics (numpy)
def fit_logit(X_, y, l2=1e-3, it=30):
    mu, sd = X_.mean(0), X_.std(0) + 1e-6
    Z = np.concatenate([(X_ - mu) / sd, np.ones((len(X_), 1))], 1)
    w = np.zeros(Z.shape[1])
    for _ in range(it):
        q = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (q - y) + l2 * w
        H = (Z * (q * (1 - q))[:, None]).T @ Z + l2 * np.eye(len(w))
        st = np.linalg.solve(H, g)
        w -= st
        if np.abs(st).max() < 1e-8:
            break
    return mu, sd, w


def auc(z, y):
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    _, inv, cnt = np.unique(np.asarray(z, np.float64), return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rows_of(s, i, g):
    """g [T, P, 2] scores -> per anchor: (bucket, X [n, 3], y) for buckets 0-2"""
    zt, bk, y = load_cache(s, i)
    out = []
    for an in range(1, T - 5 + 1):
        sel = np.flatnonzero(bk[an] <= 2)
        out.append((bk[an, sel], np.column_stack([zt[an + 1, sel], g[an, sel, 0], g[an, sel, 1]]).astype(np.float64),
                    y[an + 1, sel]))
    return out


def evaluate(score_fn, nhold, nval):
    """score_fn(split, i) -> g [T, P, 2] float; returns metrics dict"""
    H = [rows_of('hold', i, score_fn('hold', i)) for i in range(nhold)]
    par = {}
    for b in range(3):
        Xb = np.concatenate([x[1][x[0] == b] for req in H for x in req])
        yb = np.concatenate([x[2][x[0] == b] for req in H for x in req]).astype(np.float64)
        par[b] = fit_logit(Xb, yb)
    ag, af, a0, per = [], [], [], []
    for i in range(nval):
        rq = rows_of('val3', i, score_fn('val3', i))
        g_i, f_i, z_i = [], [], []
        for bkk, Xa, ya in rq:
            zf = np.empty(len(ya))
            for b in range(3):
                m = bkk == b
                if m.any():
                    mu, sd, w = par[b]
                    zf[m] = ((Xa[m] - mu) / sd) @ w[:-1] + w[-1]
            for lst, z in ((g_i, Xa[:, 1]), (f_i, zf), (z_i, Xa[:, 0])):
                v = auc(z, ya)
                if v is not None:
                    lst.append(v)
        ag.append(np.mean(g_i))
        af.append(np.mean(f_i))
        a0.append(np.mean(z_i))
        per.append(dict(i=i, auc_g=ag[-1], auc_f=af[-1], auc_pbce=a0[-1]))
    return dict(auc_g=float(np.mean(ag)), auc_f=float(np.mean(af)), auc_pbce=float(np.mean(a0)),
                fuse={b: [p.tolist() for p in par[b]] for b in par}, per=per)


def cmd_ref(a):
    from diagnostics.flowsim import pbc_erd as PE

    def sf(s, i):
        g = np.load(HERE / 'data/gruc_grul1' / f'{s}_{i}.npy')
        return g.reshape(g.shape[0], P, 2).astype(np.float64)
    res = evaluate(sf, 48, 128)
    (OUT / 'arm_REF_grul1.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('REF grul1', {k: res[k] for k in ('auc_g', 'auc_f', 'auc_pbce')}, flush=True)


# ---------------------------------------------------------------- model + training (torch)
def build_model(H=384):
    import torch
    import torch.nn as nn

    class HistL(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(P, H)
            self.p0 = nn.Linear(P, H)
            self.gru = nn.GRU(H, H, batch_first=True)
            self.pin = nn.Linear(P, H)
            self.gemb = nn.Parameter(torch.zeros(NG, H))
            self.jemb = nn.Parameter(torch.zeros(3, H))
            self.wo = nn.Parameter(torch.randn(L, E, H) * (1 / H ** .5))
            self.bo = nn.Parameter(torch.zeros(L, E))
            self.pw = nn.Parameter(torch.zeros(3))
            ks = torch.arange(L) + 1
            self.register_buffer('ks', ks)
            self.register_buffer('gi', torch.clamp(ks // G, max=NG - 1))

        def states(self, x, p, k):
            """x [B, T, P], p [B, P] -> state of row u = history tokens < u (last k if k) [B, T, H]"""
            B, Tn, _ = x.shape
            h0 = torch.tanh(self.p0(p))                                        # [B, H]
            emb = torch.relu(self.inp(x))
            if k is None:
                y, _ = self.gru(emb, h0[None])
                return torch.cat([h0[:, None], y], 1)[:, :Tn]
            pad = torch.zeros(B, k, emb.shape[2])
            ep = torch.cat([pad, emb], 1)                                      # row u window = ep[u : u + k]
            win = ep.unfold(1, k, 1)[:, :Tn]                                   # [B, T, H, k]
            win = win.permute(0, 1, 3, 2).reshape(B * Tn, k, -1)
            _, hN = self.gru(win, h0.repeat_interleave(Tn, 0)[None])
            return hN[0].view(B, Tn, -1)

        def logits(self, x, p, k, ws=(1, 2)):
            """-> {w: [B, T, L, E]} logits for token u + w at row u (variant c: layer m knows layers 0..m of token u)"""
            B, Tn, _ = x.shape
            st = self.states(x, p, k)
            xv = x.view(B, Tn, L, E)
            Wp = self.pin.weight.view(-1, L, E)
            Cl = torch.einsum('btle,hle->btlh', xv, Wp)
            pinc = Cl.cumsum(2) + self.pin.bias                                # [B, T, L, H]: layers 0..m known
            Z = st[:, :, None, :] + torch.tanh(pinc) + self.gemb[self.gi][None, None]
            out = {}
            for w in ws:
                h = torch.relu(Z + self.jemb[w])
                out[w] = torch.einsum('btlh,leh->btle', h, self.wo) + self.bo + self.pw[w] * xv
            return out
    return HistL()


def multihot_u8(ids):
    """[B, T, L, 8] uint8 -> [B, T, P] float32"""
    B = ids.shape[0]
    u = np.zeros((B, T, L, E), np.float32)
    b, t, l, _ = np.indices(ids.shape)
    u[b, t, l, ids.astype(np.int64)] = 1.
    return u.reshape(B, T, P)


def train_set(n):
    z2, _ = routes()
    ids = [z2['cal'][i] for i in range(64, 256)] + [z2['val2'][i] for i in range(128)] + \
          [z2['val'][i] for i in range(1, 128, 2)]
    pv = [(z2[s + '_prompt'][i] / max(int(z2[s + '_plen'][i]), 1)).reshape(P)
          for s, rng_ in (('cal', range(64, 256)), ('val2', range(128)), ('val', range(1, 128, 2))) for i in rng_]
    ids = np.stack([np.asarray(r[:T], np.uint8) for r in ids])
    pv = np.stack(pv).astype(np.float16)
    if n > len(ids):
        pool = np.load(OUT / 'pool.npz')
        m = n - len(ids)
        assert pool['ids'].shape[0] >= m, 'pool too small'
        ids = np.concatenate([ids, pool['ids'][:m]])
        pv = np.concatenate([pv, pool['pv'][:m]])
    return ids, pv


def split_inputs(s, i):
    z2, z3 = routes()
    z = z3 if s == 'val3' else z2
    r = np.asarray(z[s][i][:T], np.uint8)
    p = (z[s + '_prompt'][i] / max(int(z[s + '_plen'][i]), 1)).reshape(P).astype(np.float32)
    return r, p


def cmd_arm(a):
    import torch
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    cfg = ARMS[a.name]
    rng = np.random.default_rng(0)
    ids, pv = train_set(cfg['n'])
    n = ids.shape[0]
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    k, shuf = cfg['k'], cfg['shuffle']
    perms = {}

    def prep(r_u8, p, key):
        """held-out requests are always in their own order: a shuffle-trained model is judged on real sequences"""
        return multihot_u8(r_u8[None]), p[None].astype(np.float32)

    def ce_loss(lg, x):
        tot, cnt = 0., 0
        xt = x.view(x.shape[0], T, L, E)
        for w, l_ in lg.items():
            lsm = torch.log_softmax(l_[:, :T - w], -1)
            tot = tot - (lsm * xt[:, w:]).sum()
            cnt += x.shape[0] * (T - w) * L
        return tot / cnt

    hold = [split_inputs('hold', i) for i in range(48)]

    @torch.no_grad()
    def hold_ce():
        model.eval()
        tot = 0.
        for i, (r, p) in enumerate(hold):
            x, pp = prep(r, p, ('hold', i))
            x, pp = torch.tensor(x), torch.tensor(pp)
            lg = model.logits(x, pp, k, ws=(1,))
            tot += float(-(torch.log_softmax(lg[1][:, :T - 1], -1) * x.view(1, T, L, E)[:, 1:]).sum() / ((T - 1) * L))
        return tot / len(hold)
    OUT.mkdir(parents=True, exist_ok=True)
    wpath = OUT / f'arm_{a.name}.pt'
    best, best_ep, t0, log = hold_ce(), -1, time.time(), []
    torch.save(model.state_dict(), wpath)
    print(a.name, 'n', n, 'init hold ce', round(best, 5), flush=True)
    for ep in range(MAXEP[cfg['n']]):
        model.train()
        order = rng.permutation(n)
        tl = 0.
        for s0 in range(0, n, a.bs):
            js = order[s0:s0 + a.bs]
            xs = multihot_u8(ids[js])
            if shuf:
                for q, j in enumerate(js):
                    key = ('tr', int(j))
                    if key not in perms:
                        perms[key] = np.random.default_rng(int(j) + 7).permutation(T)
                    xs[q] = xs[q][perms[key]]
            x = torch.tensor(xs)
            p = torch.tensor(pv[js].astype(np.float32))
            loss = ce_loss(model.logits(x, p, k), x)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += float(loss) * len(js)
        hc = hold_ce()
        log.append(dict(ep=ep, train=tl / n, hold_ce=hc, sec=round(time.time() - t0)))
        print(a.name, log[-1], flush=True)
        if hc < best:
            best, best_ep = hc, ep
            torch.save(model.state_dict(), wpath)
        elif ep - best_ep >= 2:
            break
    model.load_state_dict(torch.load(wpath))
    model.eval()

    @torch.no_grad()
    def sf(s, i):
        r, p = split_inputs(s, i)
        x, pp = prep(r, p, (s, i))
        lg = model.logits(torch.tensor(x), torch.tensor(pp), k)
        g = np.stack([torch.log_softmax(lg[w][0], -1).numpy().reshape(T, P) for w in (1, 2)], -1)
        return g.astype(np.float64)
    res = evaluate(sf, 48, 128)
    res.update(arm=a.name, cfg=cfg, n=n, best_epoch=best_ep, best_hold_ce=best, log=log, sec=round(time.time() - t0))
    (OUT / f'arm_{a.name}.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('RESULT', a.name, {kk: res[kk] for kk in ('auc_g', 'auc_f', 'auc_pbce', 'best_hold_ce', 'best_epoch')}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('cache', 'pool', 'ref', 'arm'))
    ap.add_argument('--name')
    ap.add_argument('--n', type=int, default=16000)
    ap.add_argument('--threads', type=int, default=28)
    ap.add_argument('--bs', type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dict(cache=cmd_cache, pool=cmd_pool, ref=cmd_ref, arm=cmd_arm)[a.cmd](a)
