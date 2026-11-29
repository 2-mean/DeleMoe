# -*- coding: utf-8 -*-
"""Fusion weights of erd-pbceg built from the hook's own rows (2026-10-17; numpy).

The 235B weights (out/pbc_fuse_eg.json) were refitted from the Q2 study's hold rows (pbcg_report fusefit). 30B has no
such rows, so this file makes them with the hook's code: for request i of the fusion set (hold), every decode anchor
a = 1 .. min(T_DEC - 5, T - 5) and every page of bucket 0-2 at a (pbc_stats.test_rows' range):
  X = [z_pbcE, g1, g2]   z_pbcE = pbc_erd.pi_table('erd-pbce', logit=True) row a + 1 (pbc-E's bagged within-1 logit,
                         exactly what erd-pbce keys on), g1 / g2 = the GRU score file's row a (log p of token a + 1, a + 2)
  y = 1[page used at token a + 1]   (y1, the next opportunity of the page's layer)
and per bucket the q2_fuse.fit_logit fit (standardised X, IRLS, L2 1e-3, 30 iterations; pbcg_report.fit_logit
verbatim). Stored in the 235B layout (buckets: mu, sd, w; gru.seql_sha1; fit_on 'hold') + flowsim_model.

  FLOWSIM_MODEL=qwen30b python -m diagnostics.flowsim.m30_fuse fit [--workers 8] [--force]
      -> out/m30/pbc_fuse_eg.json (hold 0-31, data/m30/gruc_grul1, models/m30_grul1/seql.sha1)
  FLOWSIM_MODEL=qwen30b python -m diagnostics.flowsim.m30_fuse auc [--n 32] --json out/m30/m30_fuse_auc.json
      (reported: within-(request, anchor) AUC of the fused vs pbc-E logits on cal 0-31, buckets 0-2, y1)
  python -m diagnostics.flowsim.m30_fuse repro235 [--workers 8] --report R.json
      (235B, no FLOWSIM_MODEL: hold 0-47 with data/gruc_grul1 and the 235B tables; the refit must equal the stored
      out/pbc_fuse_eg.json weights to 4 decimals and its row counts exactly - the check of this row builder)
"""
import argparse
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
from diagnostics.flowsim import model_cfg as MC      # noqa: E402
from diagnostics.flowsim import pbc_stats as PS      # noqa: E402
from diagnostics.flowsim import pbc_erd as PE        # noqa: E402
from diagnostics.flowsim.engine import L, X, P       # noqa: E402

SEQL_235 = '49c19eb7d1cba6209f193933bff5ebaf28b028dd'   # grul1 (gru_prep.SEQL_SHA1)
_D = {}


def fit_logit(X_, y, l2=1e-3, it=30):
    """pbcg_report.fit_logit (q2_fuse.fit_logit) verbatim, + the number of iterations and whether it stopped early"""
    mu, sd = X_.mean(0), X_.std(0) + 1e-6
    Z = np.concatenate([(X_ - mu) / sd, np.ones((len(X_), 1))], 1)
    w = np.zeros(Z.shape[1])
    n, conv = 0, False
    for _ in range(it):
        q = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
        g = Z.T @ (q - y) + l2 * w
        H = (Z * (q * (1 - q))[:, None]).T @ Z + l2 * np.eye(len(w))
        st = np.linalg.solve(H, g)
        w -= st
        n += 1
        if np.abs(st).max() < 1e-8:
            conv = True
            break
    return mu, sd, w, n, conv


def gru_dir():
    """235B: data/gruc_grul1; 30B: pbc_erd.gru_dir() (data/m30/gruc_grul1, env PBC_GRU as for the hook)"""
    return HERE / 'data/gruc_grul1' if MC.IS_DEFAULT else PE.gru_dir()


def want_seql():
    """235B: grul1's sha1; 30B: the sha1 trainl wrote next to the weights (env M30_GRU_MODEL as m30_gru.model_dir)"""
    if MC.IS_DEFAULT:
        return SEQL_235
    f = Path(os.environ.get('M30_GRU_MODEL', HERE / 'models/m30_grul1')) / 'seql.sha1'
    return f.read_text(encoding='utf-8').strip() if f.exists() else None


def load_scores(split, i, r, pc, plen):
    """the GRU score file of one request, checked as pbc_erd.load_gru checks it (route_sig, sha256, seql, variant,
    code) - without a fusion file (which this step makes)"""
    gd = gru_dir()
    f, sf = gd / f'{split}_{i}.npy', gd / f'{split}_{i}.json'
    meta = json.loads(sf.read_text(encoding='utf-8'))
    raw = f.read_bytes()
    bad = PE.gru_meta_problems(meta, PE.route_sig(r, pc, plen), hashlib.sha256(raw).hexdigest(), want_seql())
    if not MC.IS_DEFAULT and meta.get('model') != MC.MODEL:
        bad.append(f'model {meta.get("model")}')
    if bad:
        raise RuntimeError(f'{f}: ' + '; '.join(bad))
    g = np.load(f)
    T = np.asarray(r).shape[0]
    if g.dtype != np.float16 or g.shape != (T, L, X, 2) or not np.isfinite(g).all():
        raise RuntimeError(f'{f}: {g.dtype} {g.shape}')
    return g.reshape(T, P, 2), hashlib.sha256(raw).hexdigest()


def rows_job(key):
    """(bucket [n], X [n, 3] float64, y [n] bool, anchor [n], gru sha256) of one request"""
    if 'D' not in _D:
        _D['D'] = PS.Data()
        PE.setup()
    split, i = key
    r, pc, plen = _D['D'].req(key)
    r = r[:PS.T_DEC]
    g, gsha = load_scores(split, i, r, pc, plen)
    _, zt = PE.pi_table('erd-pbce', r, pc, plen, logit=True)            # [T + 1, P]: row a + 1 = anchor a
    M = PS.masks(r)
    T = M.shape[0]
    bk = PS.buckets_all(M)
    Mf = M.reshape(T, P)
    B, Xs, Y, A = [], [], [], []
    for a in range(1, min(PS.T_DEC - 5, T - 5) + 1):
        sel = np.flatnonzero(bk[a] <= 2)
        B.append(bk[a, sel].astype(np.int8))
        Xs.append(np.column_stack([zt[a + 1, sel], g[a, sel, 0].astype(np.float64), g[a, sel, 1].astype(np.float64)]))
        Y.append(Mf[a + 1, sel])
        A.append(np.full(len(sel), a, np.int16))
    return key, np.concatenate(B), np.concatenate(Xs), np.concatenate(Y), np.concatenate(A), gsha


def build(keys, workers):
    from multiprocessing import get_context
    if workers > 1:
        ctx = get_context('forkserver') if sys.platform.startswith('linux') else get_context()
        with ctx.Pool(min(workers, len(keys))) as pool:
            res = pool.map(rows_job, keys, chunksize=1)
    else:
        res = [rows_job(k) for k in keys]
    res.sort(key=lambda x: (x[0][0], x[0][1]))
    return res


def fit_all(res):
    out, info = {}, {}
    for b in range(3):
        Xb = np.concatenate([x[2][x[1] == b] for x in res])
        yb = np.concatenate([x[3][x[1] == b] for x in res]).astype(np.float64)
        mu, sd, w, n, conv = fit_logit(Xb, yb)
        out[b] = (mu, sd, w)
        info[b] = dict(n=int(len(yb)), base_rate=float(yb.mean()), iters=n, converged=bool(conv),
                       finite=bool(np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(sd).all()))
    return out, info


def cmd_fit(a):
    assert not MC.IS_DEFAULT, 'fit: FLOWSIM_MODEL=qwen30b (235B: repro235)'
    MC.check_env()
    t0 = time.time()
    keys = list(MC.KEYS30['hold'])[:a.n]
    seql = want_seql()
    if not seql:
        raise SystemExit('models/m30_grul1/seql.sha1 missing (the GRU stage writes it)')
    res = build(keys, a.workers)
    par, info = fit_all(res)
    dig = hashlib.sha1(''.join(f'{x[0][0]}_{x[0][1]}:{x[5]};' for x in res).encode()).hexdigest()
    prov = PE.provenance()
    out = dict(name='erd-pbceg', model='pbcE+gru_c', label='y1', fit_on='hold', n_requests=len(res),
               flowsim_model=MC.MODEL, requests=[f'{k[0]}:{k[1]}' for k in keys],
               feats=['z_pbcE (pbc-E bagged within-1 logit, pbc_erd.pi_table erd-pbce)',
                      'g1 = m30_grul1 log p(token a+1)', 'g2 = m30_grul1 log p(token a+2)'],
               rows='anchors 1..min(T_DEC - 5, T - 5), pages of buckets 0-2 (pbc_stats.test_rows range), y = used at '
                    'token a + 1',
               fit='q2_fuse.fit_logit: IRLS on standardized X (sd + 1e-6), L2 1e-3 on all 4 weights, 30 iterations; '
                   'z = ((X - mu) / sd) @ w[:3] + w[3]',
               gru=dict(model='m30_grul1', seql_sha1=seql, variant='c', k='m+1 (layers 0..m of the current token)'),
               inputs=dict(gru=str(gru_dir()), gru_files_sha1=dig, pbc_models_sha1=prov['models_sha1'],
                           tabsig=prov['tabsig'], code_sig=prov['code_sig']),
               buckets={}, fit_info={})
    for b in range(3):
        mu, sd, w = par[b]
        out['buckets'][str(b)] = dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), n=info[b]['n'],
                                      base_rate=info[b]['base_rate'], raw_slope_pbcE=float(w[0] / sd[0]))
        out['fit_info'][str(b)] = info[b]
        print('bucket', b, info[b], 'w', np.round(w, 6).tolist(), flush=True)
    ok = all(v['finite'] and v['converged'] for v in info.values())
    dest = Path(a.dest) if a.dest else PE.fuse_path('erd-pbceg')
    if dest.exists() and not a.force:
        raise SystemExit(f'{dest} exists (--force to make it again)')
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.tmp')
    tmp.write_text(json.dumps(out, indent=1), encoding='utf-8', newline='\n')
    os.replace(tmp, dest)
    print('fuse ->', dest, 'sha1', hashlib.sha1(dest.read_bytes()).hexdigest()[:16], 'converged / finite', ok,
          f'{time.time() - t0:.0f}s', flush=True)
    if not ok:
        raise SystemExit(2)


def cmd_auc(a):
    """within-(request, anchor) AUC (pbc_stats.within_auc, pair-weighted) of the fused logits vs pbc-E's on cal 0-31,
    per bucket and pooled over buckets 0-2 (reported; the hook's fusion file and GRU scores)"""
    assert not MC.IS_DEFAULT
    keys = list(MC.KEYS30['cal_a'])[:a.n]
    res = build(keys, a.workers)
    par = PE.fuse_setup()['par']
    U = np.zeros((2, 4))
    PR = np.zeros((2, 4))
    for _, bk, Xs, y, an, _ in res:
        zf = PE.fuse_logit(Xs[:, 0], bk.astype(np.int64), Xs[:, 1:], par)
        for j, s in enumerate((Xs[:, 0], zf)):
            for b in range(3):
                sel = bk == b
                if sel.any():
                    _, u, pr = PS.within_auc(an[sel].astype(np.int64), s[sel], y[sel])
                    U[j, b] += u.sum()
                    PR[j, b] += pr.sum()
            _, u, pr = PS.within_auc(an.astype(np.int64), s, y)          # buckets 0-2 together, per anchor
            U[j, 3] += u.sum()
            PR[j, 3] += pr.sum()
    auc = U / np.maximum(PR, 1)
    out = dict(model=MC.MODEL, set='cal 0-31', n=len(res), fuse=PE.fuse_provenance(),
               auc_pbcE={str(b) if b < 3 else 'all': float(auc[0, b]) for b in range(4)},
               auc_fused={str(b) if b < 3 else 'all': float(auc[1, b]) for b in range(4)},
               delta={str(b) if b < 3 else 'all': float(auc[1, b] - auc[0, b]) for b in range(4)})
    out['ok'] = bool(np.isfinite(auc).all() and (auc[1] > .5).all())
    print(json.dumps(out, indent=1), flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding='utf-8')
    if not out['ok']:
        raise SystemExit(2)


def cmd_repro235(a):
    assert MC.IS_DEFAULT, 'repro235 runs in a 235B process (no FLOWSIM_MODEL)'
    t0 = time.time()
    keys = [('hold', i) for i in range(a.n or 48)]
    D = PS.Data()
    if 'hold' not in D.r:                                   # 235B Data keeps cal / val / val2; hold from the same file
        z = np.load(HERE / 'data/routes_v2.npz')
        D.r['hold'], D.pc['hold'], D.plen['hold'] = z['hold'], z['hold_prompt'], z['hold_plen']
    _D['D'] = D
    PE.setup()
    res = [rows_job(k) for k in keys] if a.workers <= 1 else _pool_235(keys, a.workers)
    par, info = fit_all(res)
    ref = json.loads((HERE / 'out/pbc_fuse_eg.json').read_text(encoding='utf-8'))
    rep = dict(requests=len(keys), sec=None, buckets={})
    ok = True
    for b in range(3):
        mine = np.round(par[b][2], 4).tolist()
        theirs = np.round(np.asarray(ref['buckets'][str(b)]['w']), 4).tolist()
        dn = info[b]['n'] - ref['buckets'][str(b)]['n']
        dw = float(np.abs(par[b][2] - np.asarray(ref['buckets'][str(b)]['w'])).max())
        same = mine == theirs and dn == 0
        ok &= same
        rep['buckets'][str(b)] = dict(mine=mine, stored=theirs, n_mine=info[b]['n'], n_stored=ref['buckets'][str(b)]['n'],
                                      max_abs_w=dw, identical_4dp=same, iters=info[b]['iters'])
        print('bucket', b, rep['buckets'][str(b)], flush=True)
    rep['ok'] = bool(ok)
    rep['sec'] = round(time.time() - t0, 1)
    print('REPRO235', 'MATCH' if ok else 'DIFFER', json.dumps(rep), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1), encoding='utf-8')
    if not ok:
        raise SystemExit(2)


def _init235():
    D = PS.Data()
    z = np.load(HERE / 'data/routes_v2.npz')
    D.r['hold'], D.pc['hold'], D.plen['hold'] = z['hold'], z['hold_prompt'], z['hold_plen']
    _D['D'] = D
    PE.setup()


def _pool_235(keys, workers):
    from multiprocessing import get_context
    ctx = get_context('forkserver') if sys.platform.startswith('linux') else get_context()
    with ctx.Pool(min(workers, len(keys)), initializer=_init235) as pool:
        res = pool.map(rows_job, keys, chunksize=1)
    res.sort(key=lambda x: (x[0][0], x[0][1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('fit', 'auc', 'repro235'))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--dest', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--json', default=None)
    ap.add_argument('--report', default=None)
    a = ap.parse_args()
    if a.n is None:
        a.n = 32 if a.cmd != 'repro235' else 48
    {'fit': cmd_fit, 'auc': cmd_auc, 'repro235': cmd_repro235}[a.cmd](a)


if __name__ == '__main__':
    main()
