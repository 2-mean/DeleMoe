# -*- coding: utf-8 -*-
"""tokx - text-oracle ceiling on Qwen3-30B-A3B (2026-11-23). New file, numpy.

Question: if the system knew the TRUE next 1 / 2 / 4 generated token IDs (a perfect draft), how much of the eviction gap
closes when those IDs are turned into per-layer expert priors through a token-ID -> expert table and fused into pbc-E's
pi exactly as erd-pbceg fuses the GRU (same 3-feature per-bucket logistic on hold, same buckets 0-2, same label y1)?

Alignment (trace30b.py): record t of decode_topk is the forward that processes input token gen_ids[t]. pbc_erd's table
row a + 1 = anchor a (routing of tokens <= a known); the GRU score row a = log p(page used at token a + 1, a + 2). The
oracle row a uses gen_ids[a + 1] (and a + 2 .. a + 4): the output of forward a, i.e. NOT known while token a is routed.

Token table (fit on F = cal 32..159 decode tokens only; prompt tokens have no per-token routing):
  p(e | v, m) = (c[v, m, e] + alpha q[m, e]) / (n[v] + alpha),  q[m, e] = P(e used at layer m) over F
  alpha from (1, 4, 16, 64) by hold token log loss of the table alone (ALL table). LSO = leave-subject-out: the counts of
  F requests of the target request's MMLU subject removed (both for the hold fit and for val).
Variants (scores g [T, P, 2] in the GRU layout; tokens past the request end take q):
  R0   g = 0 (pbc-E's per-bucket refit only; the control: what the fusion step alone does)
  T1   g1 = log p(. | gen[a+1]), g2 = 0                    T1s  same, LSO table
  T2   g1 = log p(. | gen[a+1]), g2 = log p(. | gen[a+2])   T2s
  T4   g1 as T1, g2 = log(1 - prod_{k=2..4} (1 - p_k))      T4s
  GRU  the stored m30 GRU scores with the stored out/m30/pbc_fuse_eg.json (reproduction: must equal erd-pbceg)
Stages (FLOWSIM_MODEL=qwen30b):
  python -m diagnostics.flowsim.tokx prep     map + routing check + table + alpha  -> out/m30/tokx/table.npz, prep.json
  python -m diagnostics.flowsim.tokx fit      per variant fusion on hold           -> out/m30/tokx/fuse_<V>.json
  python -m diagnostics.flowsim.tokx tables   val pi tables + offline AUC          -> out/m30/tokx/tabs/, manifest.json,
                                                                                       offline.json
run.py: a row with cfg 'tokx' = {'variant', 'manifest', 'manifest_sha256'} swaps BASE's (erd-pbce) table for the stored one.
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
from diagnostics.flowsim.engine import L, X, P       # noqa: E402

SRC = Path(os.environ.get('TOKX_SRC', 'data/trace30b/mmlu'))
OUT = Path(os.environ.get('TOKX_OUT', HERE / 'out/m30/tokx'))
ALPHAS = (1, 4, 16, 64)
VARIANTS = ('R0', 'T1', 'T2', 'T4', 'T1s', 'T2s', 'T4s', 'GRU')
# 2026-11-23 (follow-up): GT1 / GT1s = X [z_pbcE, GRU g1 (token a+1), table log p(. | gen[a+1])] (ALL / LSO table)
VARIANTS = VARIANTS + ('GT1', 'GT1s')
TOK = 128
LOGMIN = np.log(1e-6)
SPEC_KEYS = ('variant', 'manifest', 'manifest_sha256')
_C = {}


def sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------- data
def trace_of(split, i):
    sets = json.loads((HERE / 'data/m30/sets_m30.json').read_text(encoding='utf-8'))
    idx = int(sets['file_sets'][split][i])
    z = np.load(SRC / f'req_{idx}.npz', allow_pickle=True)
    return idx, np.asarray(z['gen_ids'], np.int64), str(z['subject']), np.asarray(z['decode_topk'])


def data():
    if 'D' not in _C:
        from diagnostics.flowsim import pbc_stats as PS
        _C['D'] = PS.Data()
    return _C['D']


def keys(split):
    return [(split, i) for i in range(data().r[split].shape[0])]


def load_req(key):
    """(routing [TOK, L, 8], prompt counts, plen, gen_ids [TOK], subject); stops unless the trace's top-8 = the routes"""
    r, pc, plen = data().req(key)
    r = np.asarray(r)[:TOK]
    idx, gen, subj, dt = trace_of(*key)
    if gen.shape[0] < TOK or not np.array_equal(np.asarray(dt[:TOK], np.int64), r.astype(np.int64)):
        raise RuntimeError(f'tokx: trace req_{idx} does not match routes {key}')
    return r, pc, plen, gen[:TOK], subj


# ---------------------------------------------------------------- token table
def build_counts():
    """per token id: n [V], c [V, L, X] (sparse rows: dict), per subject the same, from F decode tokens"""
    tot, ntot = np.zeros((L, X), np.int64), 0
    C, N, CS, NS = {}, {}, {}, {}
    for key in [('cal', i) for i in range(32, 160)]:
        r, _, _, gen, subj = load_req(key)
        for t in range(TOK):
            v = int(gen[t])
            row = np.zeros((L, X), np.int64)
            row[np.arange(L)[:, None], r[t].astype(np.int64)] = 1
            C[v] = C.get(v, 0) + row
            N[v] = N.get(v, 0) + 1
            cs, ns = CS.setdefault(subj, {}), NS.setdefault(subj, {})
            cs[v] = cs.get(v, 0) + row
            ns[v] = ns.get(v, 0) + 1
            tot += row
            ntot += 1
    q = tot / ntot
    return dict(C=C, N=N, CS=CS, NS=NS, q=q, ntok=ntot)


def prob_fn(cnt, alpha, subj=None):
    """v -> p [L, X] (LSO when subj is given)"""
    q = cnt['q']

    def p(v):
        c = cnt['C'].get(v)
        n = cnt['N'].get(v, 0)
        if subj is not None and subj in cnt['NS'] and v in cnt['NS'][subj]:
            c = c - cnt['CS'][subj][v]
            n = n - cnt['NS'][subj][v]
        if c is None or n == 0:
            return q
        return (c + alpha * q) / (n + alpha)
    return p


def scores(variant, gen, subj, cnt, alpha):
    """g float64 [TOK, P, 2] for one request (GRU layout: row a -> tokens a + 1, a + 2)"""
    g = np.zeros((TOK, P, 2))
    if variant == 'R0':
        return g
    lso = variant.endswith('s')
    pf = prob_fn(cnt, alpha, subj if lso else None)
    cache = {}

    def pk(t):
        if t >= TOK:
            return np.clip(cnt['q'], 1e-6, 1 - 1e-6)
        v = int(gen[t])
        if v not in cache:
            cache[v] = np.clip(pf(v), 1e-6, 1 - 1e-6)
        return cache[v]
    base = variant.rstrip('s')
    for a in range(TOK):
        p1 = pk(a + 1)
        g[a, :, 0] = np.log(p1).reshape(P)
        if base == 'T2':
            g[a, :, 1] = np.log(pk(a + 2)).reshape(P)
        elif base == 'T4':
            s = np.ones((L, X))
            for k in (2, 3, 4):
                s *= 1 - pk(a + k)
            g[a, :, 1] = np.log(np.clip(1 - s, 1e-6, 1)).reshape(P)
    return g


def cmd_prep(a):
    MC.check_env()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cnt = build_counts()
    # alpha: hold token log loss of the ALL table
    ll = {}
    hold = [load_req(k) for k in keys('hold')]
    for al in ALPHAS:
        pf = prob_fn(cnt, al)
        s, n = 0., 0
        for r, _, _, gen, _ in hold:
            for t in range(TOK):
                p = np.clip(pf(int(gen[t])), 1e-6, 1 - 1e-6)
                y = np.zeros((L, X), bool)
                y[np.arange(L)[:, None], r[t].astype(np.int64)] = True
                s += -(np.log(p[y]).sum() + np.log(1 - p[~y]).sum())
                n += L * X
        ll[al] = s / n
    best = min(ll, key=ll.get)
    # marginal-only loss (q) for reference
    s, n = 0., 0
    q = np.clip(cnt['q'], 1e-6, 1 - 1e-6)
    for r, _, _, gen, _ in hold:
        for t in range(TOK):
            y = np.zeros((L, X), bool)
            y[np.arange(L)[:, None], r[t].astype(np.int64)] = True
            s += -(np.log(q[y]).sum() + np.log(1 - q[~y]).sum())
            n += L * X
    # coverage of val tokens by the table
    vt = [load_req(k) for k in keys('val')]
    seen = np.mean([int(gen[t]) in cnt['N'] for _, _, _, gen, _ in vt for t in range(TOK)])
    doc = dict(alpha=best, hold_logloss=ll, hold_logloss_marginal=s / n, ntok_F=cnt['ntok'], vocab_F=len(cnt['N']),
               val_token_coverage=float(seen), sec=round(time.time() - t0, 1), model=MC.MODEL, src=str(SRC))
    (OUT / 'prep.json').write_text(json.dumps(doc, indent=1), encoding='utf-8')
    print(json.dumps(doc, indent=1), flush=True)


def counts_alpha():
    if 'cnt' not in _C:
        _C['cnt'] = build_counts()
        _C['alpha'] = json.loads((OUT / 'prep.json').read_text(encoding='utf-8'))['alpha']
    return _C['cnt'], _C['alpha']


def get_scores(variant, key, r, pc, plen, gen, subj):
    if variant in ('GT1', 'GT1s'):
        from diagnostics.flowsim import m30_fuse as MF
        gg, _ = MF.load_scores(key[0], key[1], r, pc, plen)
        cnt, al = counts_alpha()
        tt = scores('T1s' if variant == 'GT1s' else 'T1', gen, subj, cnt, al)
        g = np.zeros((TOK, P, 2))
        g[:, :, 0] = gg[:, :, 0].astype(np.float64)
        g[:, :, 1] = tt[:, :, 0]
        return g
    if variant == 'GRU':
        from diagnostics.flowsim import m30_fuse as MF
        g, _ = MF.load_scores(key[0], key[1], r, pc, plen)
        return g
    cnt, al = counts_alpha()
    return scores(variant, gen, subj, cnt, al)


# ---------------------------------------------------------------- fusion fit (m30_fuse.rows_job with these scores)
def rows_job(arg):
    variant, key = arg
    from diagnostics.flowsim import pbc_stats as PS
    from diagnostics.flowsim import pbc_erd as PE
    PE.setup()
    r, pc, plen, gen, subj = load_req(key)
    g = get_scores(variant, key, r, pc, plen, gen, subj)
    _, zt = PE.pi_table('erd-pbce', r, pc, plen, logit=True)
    M = PS.masks(r)
    T = M.shape[0]
    bk = PS.buckets_all(M)
    Mf = M.reshape(T, P)
    B, Xs, Y = [], [], []
    for an in range(1, min(PS.T_DEC - 5, T - 5) + 1):
        sel = np.flatnonzero(bk[an] <= 2)
        B.append(bk[an, sel].astype(np.int8))
        Xs.append(np.column_stack([zt[an + 1, sel], np.asarray(g[an, sel, 0], np.float64),
                                   np.asarray(g[an, sel, 1], np.float64)]))
        Y.append(Mf[an + 1, sel])
    return key, np.concatenate(B), np.concatenate(Xs), np.concatenate(Y)


def pool_map(fn, args, workers):
    if workers > 1:
        from multiprocessing import get_context
        ctx = get_context('forkserver') if sys.platform.startswith('linux') else get_context()
        with ctx.Pool(min(workers, len(args))) as pool:
            return pool.map(fn, args, chunksize=1)
    return [fn(x) for x in args]


def cmd_fit(a):
    MC.check_env()
    from diagnostics.flowsim import m30_fuse as MF
    for v in a.variants:
        if v == 'GRU':
            continue
        t0 = time.time()
        res = pool_map(rows_job, [(v, k) for k in keys('hold')], a.workers)
        res.sort(key=lambda x: x[0][1])
        res = [(x[0], x[1], x[2], x[3]) for x in res]
        par, info = MF.fit_all(res)
        out = dict(name='erd-pbcet', variant=v, model='pbcE+tok', label='y1', fit_on='hold', flowsim_model=MC.MODEL,
                   n_requests=len(res), gru=dict(seql_sha1=f'tokx-{v}'), buckets={}, fit_info={})
        for b in range(3):
            mu, sd, w = par[b]
            out['buckets'][str(b)] = dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist())
            out['fit_info'][str(b)] = info[b]
        (OUT / f'fuse_{v}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
        print(v, {b: (info[b]['n'], info[b]['converged'], np.round(par[b][2], 4).tolist()) for b in range(3)},
              f'{time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------- val tables + offline check
def register(variant):
    from diagnostics.flowsim import pbc_erd as PE
    path = (HERE / 'out/m30/pbc_fuse_eg.json') if variant == 'GRU' else (OUT / f'fuse_{variant}.json')
    PE.FUSE_OF['erd-pbcet'] = 'pbcE'
    PE.FUSE_FILE['erd-pbcet'] = ('TOKX_FUSE_NOT_AN_ENV_VAR', str(path))
    PE._FU.pop('erd-pbcet', None)
    return path


def repeated(gen):
    """bool [TOK]: token t completes a 4-gram (t-3..t) that occurred earlier in the generated text"""
    seen, out = set(), np.zeros(TOK, bool)
    for t in range(TOK):
        if t >= 3:
            ng = tuple(int(x) for x in gen[t - 3:t + 1])
            out[t] = ng in seen
            seen.add(ng)
    return out


def _auc(z, y):
    """AUC of z for boolean y (average ranks for ties); None if one class is empty"""
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    _, inv, cnt = np.unique(np.asarray(z, np.float64), return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2
    rk = avg[inv]
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def table_job(arg):
    key, variants = arg
    from diagnostics.flowsim import pbc_stats as PS
    from diagnostics.flowsim import pbc_erd as PE
    PE.setup()
    r, pc, plen, gen, subj = load_req(key)
    base, zb = PE.pi_table('erd-pbce', r, pc, plen, logit=True)
    M = PS.masks(r)
    T = M.shape[0]
    bk = PS.buckets_all(M)
    Mf = M.reshape(T, P)
    rep = repeated(gen)
    tdir = OUT / 'tabs'
    ent = dict(i=key[1], subject=subj, base_sha1=sha1(base), rep_frac=float(rep.mean()), tables={}, auc={})
    anchors = list(range(1, min(PS.T_DEC - 5, T - 5) + 1))

    def aucs(zz):
        al, rp, nr = [], [], []
        for an in anchors:
            sel = np.flatnonzero(bk[an] <= 2)
            v = _auc(zz[an + 1, sel], Mf[an + 1, sel])
            if v is None:
                continue
            al.append(v)
            (rp if rep[an + 1] else nr).append(v)
        f = lambda x: float(np.mean(x)) if x else None
        return dict(all=f(al), rep=f(rp), nonrep=f(nr), n_rep=len(rp), n_nonrep=len(nr))
    ent['auc']['BASE'] = aucs(zb)
    for v in variants:
        register(v)
        g = get_scores(v, key, r, pc, plen, gen, subj)
        tab, zt = PE.pi_table('erd-pbcet', r, pc, plen, gru=g, logit=True)
        if v == 'GRU':
            ref = PE.pi_table('erd-pbceg', r, pc, plen, gru=g)
            ent['gru_repro'] = bool(np.array_equal(ref, tab))
        f = tdir / f'val_{key[1]}_{v}.npy'
        np.save(f, tab.astype(np.float32))
        ent['tables'][v] = dict(file=f.name, sha1=sha1(tab.astype(np.float32)))
        ent['auc'][v] = aucs(zt[1])
    return ent


def cmd_tables(a):
    MC.check_env()
    (OUT / 'tabs').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ks = keys('val')
    res = pool_map(table_job, [(k, tuple(a.variants)) for k in ks], a.workers)
    res.sort(key=lambda e: e['i'])
    man = dict(model=MC.MODEL, split='val', tokens=TOK, variants=list(a.variants),
               fuse={v: hashlib.sha256(Path(register(v)).read_bytes()).hexdigest() for v in a.variants},
               reqs={str(e['i']): {k: e[k] for k in ('i', 'subject', 'base_sha1', 'rep_frac', 'tables')} for e in res})
    p = OUT / a.manifest_name
    p.write_text(json.dumps(man, indent=1), encoding='utf-8')
    off = {}
    for v in ('BASE',) + tuple(a.variants):
        al = [e['auc'][v]['all'] for e in res if e['auc'][v]['all'] is not None]
        rp = [e['auc'][v]['rep'] for e in res if e['auc'][v]['rep'] is not None]
        nr = [e['auc'][v]['nonrep'] for e in res if e['auc'][v]['nonrep'] is not None]
        off[v] = dict(auc_all=float(np.mean(al)), auc_rep=float(np.mean(rp)) if rp else None,
                      auc_nonrep=float(np.mean(nr)) if nr else None)
    off['gru_repro_all'] = all(e.get('gru_repro', True) for e in res)
    off['rep_frac_mean'] = float(np.mean([e['rep_frac'] for e in res]))
    off['per_req_auc'] = {str(e['i']): {v: e['auc'][v]['all'] for v in e['auc']} for e in res}
    (OUT / a.manifest_name.replace('manifest', 'offline')).write_text(json.dumps(off, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in off.items() if k != 'per_req_auc'}, indent=1))
    print('manifest', p, hashlib.sha256(p.read_bytes()).hexdigest(), f'{time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------- run.py hook
def swap(stats, spec, cfg, i):
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim import run as R
    bad = [k for k in spec if k not in SPEC_KEYS]
    if bad or spec.get('variant') not in VARIANTS:
        raise ValueError(f'tokx spec: {spec}')
    if not isinstance(stats, PassStats) or stats.mode != 'erd-pbce' or cfg.get('stats') != 'erd-pbce':
        raise ValueError('tokx: BASE (stats erd-pbce PassStats) only')
    if any(k in cfg for k in ('pi_affine', 'jsel', 'xact', 'hzn', 'jmh', 'tsim', 'ctxs', 'ctxr', 'batch', 'warm_prev')):
        raise ValueError('tokx: BASE + tokx only')
    if R.SPLITS[cfg.get('split', 'validation')] != 'val' or cfg.get('tokens', TOK) != TOK:
        raise ValueError('tokx: val, 128 tokens')
    mp = Path(spec['manifest'])
    raw = mp.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec['manifest_sha256']:
        raise RuntimeError('tokx: manifest changed')
    doc = json.loads(raw.decode('utf-8'))
    ent = doc['reqs'][str(i)]
    if sha1(stats.tab) != ent['base_sha1']:
        raise RuntimeError(f'tokx: BASE table of request {i} is not the offline one')
    t = ent['tables'][spec['variant']]
    new = np.load(mp.parent / 'tabs' / t['file'])
    if new.dtype != np.float32 or new.shape != stats.tab.shape or sha1(new) != t['sha1']:
        raise RuntimeError(f'tokx: stored table {t["file"]} is not the offline one')
    stats.tab = np.ascontiguousarray(new)
    stats.tokx_prov = dict(variant=spec['variant'], req=int(i), sha1=t['sha1'], base_sha1=ent['base_sha1'])
    return stats


def provenance(stats):
    p = dict(getattr(stats, 'tokx_prov', None) or {})
    p['reached'] = bool(p) and sha1(stats.tab) == p.get('sha1')
    return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('prep', 'fit', 'tables'))
    ap.add_argument('--variants', nargs='+', default=list(VARIANTS))
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--manifest-name', default='manifest.json')
    a = ap.parse_args()
    dict(prep=cmd_prep, fit=cmd_fit, tables=cmd_tables)[a.cmd](a)
