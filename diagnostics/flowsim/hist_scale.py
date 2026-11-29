# -*- coding: utf-8 -*-
"""hist_scale - 12-hour scale-up of the routing-history model (2026-11-24).
235B, venv-torch. New file; hist_diag.py is only imported.
Arms (data = hist_diag N384 base + pool.npz (train split, 15,700) + pool2.npz (corpus 'test' split, all 128-token rows)):
  S1  warm start from hist_diag arm N16000_full (hidden 384), heads w = 1..4 (new heads start from w = 2's shift), all data
  S2  hidden 768 from scratch, heads 1..4, all data
Both stop at --hours (best hold next-token CE kept). Evaluation: hscale_eval.py.
  python -m diagnostics.flowsim.hist_scale pool2
  venv-torch/bin/python -m diagnostics.flowsim.hist_scale train --arm S1 --hours 9.5 --threads 28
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
from diagnostics.flowsim import hist_diag as H          # noqa: E402
from diagnostics.flowsim.engine import L, X as E, P    # noqa: E402

OUT = Path(os.environ.get('HSCALE_OUT', H.OUT / 'scale'))
T, G, NG = H.T, H.G, H.NG
WS = (1, 2, 3, 4)
ARMS = {'S1': dict(hidden=384, warm='N16000_full'), 'S2': dict(hidden=768, warm=None)}


def cmd_pool2(a):
    sp = json.loads((H.CORPUS / 'splits.json').read_text(encoding='utf-8'))
    rows = [r for r in sp['splits']['test'] if r['decode_length'] == T]
    ids = np.zeros((len(rows), T, L, 8), np.uint8)
    pv = np.zeros((len(rows), P), np.float16)
    by = {}
    for j, r in enumerate(rows):
        by.setdefault(r['shard'], []).append(j)
    for sh, js in by.items():
        s = np.load(H.CORPUS / 'compact' / sh)
        off, dt, vm, pf, md = s['token_offsets'], s['decode_topk'], s['valid_event_mask'], s['prefill_frequency'], s['metadata']
        for j in js:
            r = rows[j]
            q = r['shard_index']
            b0, b1 = off[q], off[q + 1]
            assert b1 - b0 == T and vm[b0:b1].all(), r['request_id']
            assert json.loads(str(md[q]))['canonical_hash'] == r['canonical_hash']
            ids[j] = dt[b0:b1].astype(np.uint8)
            pc, n = H.prompt_counts(pf[q])
            pv[j] = (pc / max(n, 1)).reshape(P)
    z2, z3 = H.routes()
    ev = {r['canonical_hash'] for k in ('val', 'val2', 'hold', 'cal') for r in json.loads(str(z2['meta']))[k]}
    ev |= {r['canonical_hash'] for r in json.loads(str(z3['meta']))['val3']}
    bad = sum(r['canonical_hash'] in ev for r in rows)
    assert bad == 0, f'{bad} test-split rows are in an evaluation set'
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'pool2.npz', ids=ids, pv=pv, hashes=np.array([r['canonical_hash'] for r in rows]))
    print('pool2', len(rows), 'rows from the test split; overlap with evaluation sets 0', flush=True)


def build_model(Hd):
    import torch
    import torch.nn as nn

    class HistL(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(P, Hd)
            self.p0 = nn.Linear(P, Hd)
            self.gru = nn.GRU(Hd, Hd, batch_first=True)
            self.pin = nn.Linear(P, Hd)
            self.gemb = nn.Parameter(torch.zeros(NG, Hd))
            self.jemb = nn.Parameter(torch.zeros(max(WS) + 1, Hd))
            self.wo = nn.Parameter(torch.randn(L, E, Hd) * (1 / Hd ** .5))
            self.bo = nn.Parameter(torch.zeros(L, E))
            self.pw = nn.Parameter(torch.zeros(max(WS) + 1))
            ks = torch.arange(L) + 1
            self.register_buffer('ks', ks)
            self.register_buffer('gi', torch.clamp(ks // G, max=NG - 1))

        def logits(self, x, p, ws=WS):
            B, Tn, _ = x.shape
            h0 = torch.tanh(self.p0(p))
            y, _ = self.gru(torch.relu(self.inp(x)), h0[None])
            st = torch.cat([h0[:, None], y], 1)[:, :Tn]
            xv = x.view(B, Tn, L, E)
            Cl = torch.einsum('btle,hle->btlh', xv, self.pin.weight.view(-1, L, E))
            Z = st[:, :, None, :] + torch.tanh(Cl.cumsum(2) + self.pin.bias) + self.gemb[self.gi][None, None]
            return {w: torch.einsum('btlh,leh->btle', torch.relu(Z + self.jemb[w]), self.wo) + self.bo + self.pw[w] * xv
                    for w in ws}
    return HistL()


def warm_load(model, name):
    import torch
    sd = torch.load(H.OUT / f'arm_{name}.pt')
    own = model.state_dict()
    for k, v in sd.items():
        if k in ('jemb', 'pw'):
            n = v.shape[0]
            own[k][:n] = v
            own[k][n:] = v[n - 1]                          # heads 3, 4 start from head 2's shift
        else:
            own[k] = v
    model.load_state_dict(own)


def data_all():
    ids, pv = H.train_set(384)                          # the 384 base requests (grul1's training set)
    p1, p2 = np.load(H.OUT / 'pool.npz'), np.load(OUT / 'pool2.npz')
    return np.concatenate([ids, p1['ids'], p2['ids']]), np.concatenate([pv, p1['pv'], p2['pv']])


def cmd_train(a):
    import torch
    torch.set_num_threads(a.threads)
    torch.manual_seed(1)
    cfg = ARMS[a.arm]
    ids, pv = data_all()
    n = ids.shape[0]
    model = build_model(cfg['hidden'])
    if cfg['warm']:
        warm_load(model, cfg['warm'])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    hold = [H.split_inputs('hold', i) for i in range(48)]

    @torch.no_grad()
    def hold_ce():
        model.eval()
        tot = 0.
        for r, p in hold:
            x = torch.tensor(H.multihot_u8(r[None]))
            lg = model.logits(x, torch.tensor(p[None]), ws=(1,))[1]
            tot += float(-(torch.log_softmax(lg[:, :T - 1], -1) * x.view(1, T, L, E)[:, 1:]).sum() / ((T - 1) * L))
        return tot / len(hold)

    def loss_fn(lg, x):
        xt = x.view(x.shape[0], T, L, E)
        tot, cnt = 0., 0
        for w, l_ in lg.items():
            tot = tot - (torch.log_softmax(l_[:, :T - w], -1) * xt[:, w:]).sum()
            cnt += x.shape[0] * (T - w) * L
        return tot / cnt
    OUT.mkdir(parents=True, exist_ok=True)
    wpath = OUT / f'{a.arm}.pt'
    t0 = time.time()
    best, best_ep, log = hold_ce(), -1, []
    torch.save(model.state_dict(), wpath)
    print(a.arm, 'n', n, 'init hold ce', round(best, 5), flush=True)
    rng = np.random.default_rng(1)
    stop = False
    for ep in range(100):
        model.train()
        order = rng.permutation(n)
        tl, seen = 0., 0
        for s0 in range(0, n, a.bs):
            js = order[s0:s0 + a.bs]
            x = torch.tensor(H.multihot_u8(ids[js]))
            loss = loss_fn(model.logits(x, torch.tensor(pv[js].astype(np.float32))), x)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            tl += float(loss) * len(js)
            seen += len(js)
            if time.time() - t0 > a.hours * 3600:
                stop = True
                break
        hc = hold_ce()
        log.append(dict(ep=ep, frac=seen / n, train=tl / max(seen, 1), hold_ce=hc, sec=round(time.time() - t0)))
        print(a.arm, log[-1], flush=True)
        if hc < best:
            best, best_ep = hc, ep
            torch.save(model.state_dict(), wpath)
        if stop or ep - best_ep >= 2:
            break
    (OUT / f'{a.arm}_train.json').write_text(json.dumps(dict(arm=a.arm, cfg=cfg, n=n, best_hold_ce=best, best_ep=best_ep,
                                                             log=log), indent=1), encoding='utf-8')
    print('DONE', a.arm, 'best hold ce', best, 'epoch', best_ep, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('pool2', 'train'))
    ap.add_argument('--arm')
    ap.add_argument('--hours', type=float, default=9.5)
    ap.add_argument('--threads', type=int, default=28)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    a = ap.parse_args()
    dict(pool2=cmd_pool2, train=cmd_train)[a.cmd](a)
