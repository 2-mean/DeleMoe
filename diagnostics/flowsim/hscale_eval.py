# -*- coding: utf-8 -*-
"""hscale_eval - evaluation of the hist_scale models (2026-11-24). venv-torch
(the simulator runs in venv-torch for these rows: the swap computes the table from the model; nothing is written per
request).
Models: N16 = hist_diag N16000_full (baseline), S1, S2 (hist_scale). Per model, on hold 48 (anchors 1..T-5, buckets 0-2):
  q1 = logistic [z_pbcE, g1, g2] -> used at a + 1  (exactly hist_diag's fusion; N16 lam 0 must equal the stored HD3 rows)
  q2 = logistic [z_pbcE, g1, g2] -> used at a + 2
pi(lam) = 1 - (1 - pi_fused)(1 - lam q2) on buckets 0-2 rows a + 1 (a >= 0); lam 0 = the fusion table (pbc_erd FUSE path).
  venv-torch/bin/python -m diagnostics.flowsim.hscale_eval fit          -> OUT/fuse_<m>.json, OUT/q2_<m>.json
  venv-torch/bin/python -m diagnostics.flowsim.hscale_eval latency
  venv-torch/bin/python -m diagnostics.flowsim.hscale_eval grid --grid hsc_hold|hsc_val3|hsc_vale --out F ... (run.main)
"""
import argparse
import copy
import hashlib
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
T = H.T
MODELS = ('N16', 'S1', 'S2')
LAMS = (0.0, 0.25, 0.5, 1.0)
SPEC_KEYS = ('model', 'lam', 'fit_sha')
_M = {}


def model(m):
    if m not in _M:
        import torch
        from diagnostics.flowsim import hist_scale as HS
        if m == 'N16':
            net = H.build_model()
            net.load_state_dict(torch.load(H.OUT / 'arm_N16000_full.pt'))
        else:
            net = HS.build_model(HS.ARMS[m]['hidden'])
            net.load_state_dict(torch.load(OUT / f'{m}.pt'))
        net.eval()
        _M[m] = net
    return _M[m]


def scores(m, r_u8, pv):
    """g [T, P, 2] float64: log-softmax for tokens u + 1, u + 2"""
    import torch
    with torch.no_grad():
        x = torch.tensor(H.multihot_u8(r_u8[None]))
        p = torch.tensor(pv[None].astype(np.float32))
        lg = model(m).logits(x, p, None, ws=(1, 2)) if m == 'N16' else model(m).logits(x, p, ws=(1, 2))
        return np.stack([torch.log_softmax(lg[w][0], -1).numpy().reshape(T, P) for w in (1, 2)], -1).astype(np.float64)


def req_inputs(k, i):
    z2, z3 = H.routes()
    z = z3 if k == 'val3' else z2
    r = np.asarray(z[k][i][:T])
    return r, z[k + '_prompt'][i].astype(np.int64), int(z[k + '_plen'][i])


def fit_one(m):
    import torch
    torch.set_num_threads(9)
    Xs, Y1, Y2, Bs = [], [], [], []
    for i in range(48):
        r, pc, plen = req_inputs('hold', i)
        g = scores(m, r.astype(np.uint8), (pc / max(plen, 1)).reshape(P))
        zt, bk, y = H.load_cache('hold', i)
        for an in range(1, T - 5 + 1):
            sel = np.flatnonzero(bk[an] <= 2)
            Xs.append(np.column_stack([zt[an + 1, sel], g[an, sel, 0], g[an, sel, 1]]))
            Y1.append(y[an + 1, sel])
            Y2.append(y[an + 2, sel])
            Bs.append(bk[an, sel])
    X_, y1, y2, B_ = (np.concatenate(v) for v in (Xs, Y1, Y2, Bs))
    f1 = dict(name='erd-pbchs', model=m, fit_on='hold', gru=dict(seql_sha1=f'hscale-{m}'), buckets={})
    f2 = dict(model=m, buckets={})
    for b in range(3):
        k = B_ == b
        mu, sd, w = H.fit_logit(X_[k], y1[k].astype(np.float64))
        f1['buckets'][str(b)] = dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist())
        mu, sd, w = H.fit_logit(X_[k], y2[k].astype(np.float64))
        f2['buckets'][str(b)] = dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist())
    (OUT / f'fuse_{m}.json').write_text(json.dumps(f1, indent=1), encoding='utf-8')
    (OUT / f'q2_{m}.json').write_text(json.dumps(f2, indent=1), encoding='utf-8')
    return m


def cmd_fit(a):
    from multiprocessing import get_context
    with get_context('forkserver').Pool(3) as pool:
        print(pool.map(fit_one, MODELS), flush=True)
    print('fit sha', fit_sha(), flush=True)


def fit_sha():
    h = hashlib.sha256()
    for m in MODELS:
        for f in (f'fuse_{m}.json', f'q2_{m}.json'):
            h.update((OUT / f).read_bytes())
    return h.hexdigest()


def table(m, lam, k, i):
    from diagnostics.flowsim import pbc_erd as PE
    from diagnostics.flowsim import pbc_stats as PS
    PE.setup()
    r, pc, plen = req_inputs(k, i)
    PE.FUSE_OF['erd-pbchs'] = 'pbcE'
    PE.FUSE_FILE['erd-pbchs'] = ('HSCALE_NOT_AN_ENV_VAR', str(OUT / f'fuse_{m}.json'))
    PE._FU.pop('erd-pbchs', None)
    g = scores(m, r.astype(np.uint8), (pc / max(plen, 1)).reshape(P))
    tab = PE.pi_table('erd-pbchs', r, pc, plen, gru=g).astype(np.float32)
    if lam > 0:
        _, zt = PE.pi_table('erd-pbce', r, pc, plen, logit=True)
        bk = PS.buckets_all(PS.masks(r))
        q2p = json.loads((OUT / f'q2_{m}.json').read_text(encoding='utf-8'))['buckets']
        t64 = tab.astype(np.float64)
        for an in range(T):
            for b in range(3):
                sel = np.flatnonzero(bk[an] == b)
                if sel.size == 0:
                    continue
                mu, sd, w = (np.asarray(q2p[str(b)][kk]) for kk in ('mu', 'sd', 'w'))
                Xa = np.column_stack([zt[an + 1, sel], g[an, sel, 0], g[an, sel, 1]])
                q2 = 1 / (1 + np.exp(-np.clip(((Xa - mu) / sd) @ w[:-1] + w[-1], -30, 30)))
                t64[an + 1, sel] = 1 - (1 - t64[an + 1, sel]) * (1 - lam * q2)
        tab = t64.astype(np.float32)
    return tab


def swap(stats, spec, cfg, i):
    import torch
    torch.set_num_threads(1)
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim import run as R
    if [k for k in spec if k not in SPEC_KEYS] or spec.get('model') not in MODELS or spec.get('lam') not in LAMS:
        raise ValueError(f'hscale spec: {spec}')
    if not isinstance(stats, PassStats) or stats.mode != 'erd-pbce' or cfg.get('stats') != 'erd-pbce':
        raise ValueError('hscale: BASE (stats erd-pbce PassStats) only')
    if spec['fit_sha'] != fit_sha():
        raise RuntimeError('hscale: fit files changed')
    k = R.SPLITS[cfg.get('split', 'validation')]
    assert k in ('hold', 'val3', 'val') and cfg.get('tokens', T) == T
    from diagnostics.flowsim import pbc_erd as PE
    r, pc, plen = req_inputs(k, i)
    if not np.array_equal(stats.routes, r) or \
            hashlib.sha1(PE.pi_table('erd-pbce', r, pc, plen).astype(np.float32).tobytes()).hexdigest() != \
            hashlib.sha1(np.asarray(stats.tab, np.float32).tobytes()).hexdigest():
        raise RuntimeError(f'hscale: request {k} {i} inputs are not BASE\'s')
    new = table(spec['model'], spec['lam'], k, i)
    stats.tab = np.ascontiguousarray(new)
    stats.hscale_prov = dict(model=spec['model'], lam=spec['lam'], req=int(i),
                             sha1=hashlib.sha1(new.tobytes()).hexdigest())
    return stats


def provenance(stats):
    p = dict(getattr(stats, 'hscale_prov', None) or {})
    p['reached'] = bool(p) and hashlib.sha1(np.asarray(stats.tab, np.float32).tobytes()).hexdigest() == p.get('sha1')
    return p


def rows(grid):
    from diagnostics.flowsim import hzn_grids as HG
    split = {'hsc_hold': 'hold', 'hsc_val3': 'validation3', 'hsc_vale': 'validation'}[grid]
    pre = {'hsc_hold': 'HSH', 'hsc_val3': 'HS3', 'hsc_vale': 'HSE'}[grid]
    fs = fit_sha()
    out = []
    for cap in HG.CAPS:
        b = HG.base(cap, split)
        out.append(dict(copy.deepcopy(b), name=f'{pre} 4090 C{cap} BASE'))
        if grid == 'hsc_hold':
            out.append(dict(copy.deepcopy(b), name=f'{pre} 4090 C{cap} FULL', xact=dict(HG.FULL_SPEC)))
        for m in MODELS:
            for lam in LAMS:
                out.append(dict(copy.deepcopy(b), name=f'{pre} 4090 C{cap} {m} lam{lam}',
                                hscale=dict(model=m, lam=lam, fit_sha=fs)))
    return out


def cmd_latency(a):
    """per-token predictor cost: one full 128-token request forward (both heads) / 128, threads 1 and 8"""
    import torch
    res = {}
    r, pc, plen = req_inputs('val3', 0)
    for m in MODELS:
        for th in (1, 8):
            torch.set_num_threads(th)
            scores(m, r.astype(np.uint8), (pc / max(plen, 1)).reshape(P))
            t0 = time.perf_counter()
            for _ in range(3):
                scores(m, r.astype(np.uint8), (pc / max(plen, 1)).reshape(P))
            res[f'{m} threads{th}'] = round((time.perf_counter() - t0) / 3 / T * 1000, 2)
    (OUT / 'latency.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print('ms per token', res, flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['fit']:
        cmd_fit(None)
    elif sys.argv[1:2] == ['latency']:
        cmd_latency(None)
    elif sys.argv[1:2] == ['grid']:
        from diagnostics.flowsim import run as R
        _g0 = R.grid
        R.grid = lambda name: rows(name) if name.startswith('hsc_') else _g0(name)
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        R.main()
