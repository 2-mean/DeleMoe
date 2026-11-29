# -*- coding: utf-8 -*-
"""tsim (2026-11-11). Does token-to-token transition (S1), or every routing-
decision feature (S2), added to BASE's pi make decoding faster in the simulator?

BASE = 'LF 4090 C{cap} erd-pbce pv +P1' (lsfix): erd key E = d0 + L (1 - pi) / pi, pi = pbc-E's per-layer-pass table
(pbc_erd.pi_table -> stats.PassStats; row a + 1 of layer m = P(page used at token a + 1 | routing through layer m of
token a)). A tsim row is BASE + cfg key 'tsim' = dict(model, sha): right after run.py builds BASE's PassStats, swap()
replaces its table by
    pi'[a + 1, page] = sigmoid( ((x - mu_b) / sd_b) @ w_b[:-1] + w_b[-1] ),   x = [logit pi, features...]
for every page of bucket b in {0, 1, 2} (Delta = a - last use = 0, 1, 2-3; pbc_stats.LUT) at every decode anchor
a >= 0; buckets 3-4 and the prefill-only row 0 keep BASE's value (erd-pbcer's scope). Nothing else of the row changes.
Models (per bucket, logistic, fitted on hold 0..47 where BASE's pi is out of sample, label = page used at a + 1):
  G0 identity (mu 0, sd 1, w = (1, 0)): must reproduce BASE bit for bit (the table reaches the key unchanged)
  S0 [logit pi]                     re-calibration control (what the per-bucket re-fit alone does)
  S1 S0 + trans_mean, trans_max     token-to-token transition lift of the page given layer m of token a
  S2 S1 + pop, pfx, type, coact     every routing-decision feature (rfx_quick definitions)
Features (routing decisions only: set membership, no router order, no router score), page (m, b) at anchor a,
S = experts used at layer m of token a:
  trans_mean = log mean_{e in S, e != b} T_m[e, b],  trans_max = log max_{e in S, e != b} T_m[e, b],
      T_m[e, b] = (N_m[e, b] + 20 p'_b) / (n_m[e] + 20) / p'_b  (next-token lift, shrinkage alpha = 20)
  pop = logit p_m[b];  pfx = log(prefill share of b at layer m x 128 + 1e-3);  type = logit of the prompt-inferred
  soft-type popularity (softmax(20 cos(prompt counts, type centroid)));  coact = log mean_{e in S_{a, m-1}} C_m[e, b]
  (co-activation lift with layer m - 1 of token a; 0 at m = 0).
Tables (p, T, C, type popularity, centroids) from calibration 64..255 only; fit on hold only; never val / val3.
Causality: row a + 1 of layer m reads layer m and m - 1 of token a and earlier tokens only; the engine reads it once
layer m of token a has been gated (PassStats.layer_pass), when layers <= m of token a are known.

  python -m diagnostics.flowsim.tsim tables --out DIR          (cal 64..255; dry: 64..71)
  python -m diagnostics.flowsim.tsim fit    --out DIR --workers W   (hold rows -> tsim_models.json)
  python -m diagnostics.flowsim.tsim pitab  --out DIR --workers W   (val3 / val even / hold tables: sha1, G0 identity,
                                                                      offline log loss; the report checks the sim's sha1)
Env: TSIM_DRY=1 (tokens 16, tables cal 64..71, hold 0..1, val3 16..17, val even 16 / 18), TSIM_OUT (artifact dir).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from diagnostics.flowsim.engine import L, X, K, P  # noqa: E402

HERE = Path(__file__).resolve().parent
ALPHA = 20.
TYPES = ('mmlu', 'mmlu_ZH_CN', 'Chinese-SimpleQA', 'livecodebench')
LUT = np.array([0, 1, 2, 2, 3, 3, 3, 3, 4], np.int8)        # = pbc_stats.LUT
FB = (0, 1, 2)
FEATS = ('tmean', 'tmax', 'pop', 'pfx', 'type', 'coact')
MODELS = {'S0': ('z',), 'S1': ('z', 'tmean', 'tmax'), 'S2': ('z',) + FEATS}
ALL_MODELS = ('G0',) + tuple(MODELS)
L2 = 1e-3
MAXROWS = 3_000_000                       # per bucket: uniform subsample (unbiased for logistic regression)
SEED = 20261111
DRY_TOKENS = 16
LAY = np.arange(L)
# request sets (split key of run.G, indices)
SETS_REAL = dict(tables=('cal', list(range(64, 256))), hold=('hold', list(range(48))),
                 val3=('val3', list(range(128))), vale=('val', list(range(0, 128, 2))))
SETS_DRY = dict(tables=('cal', list(range(64, 72))), hold=('hold', [0, 1]),
                val3=('val3', [16, 17]), vale=('val', [16, 18]))
FORBIDDEN_FOR_FIT = ('val', 'val2', 'val3')


def dry():
    return os.environ.get('TSIM_DRY', '0') == '1'


def sets():
    return SETS_DRY if dry() else SETS_REAL


def tokens():
    return DRY_TOKENS if dry() else 128


def odir():
    return Path(os.environ.get('TSIM_OUT', HERE / 'out'))


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jdump(o, p):
    p = Path(p)
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(o, indent=1), encoding='utf-8')
    os.replace(tmp, p)


def masks(r):
    """[T, L, 8] expert ids -> [T, L, X] bool"""
    r = np.asarray(r, np.int64)
    M = np.zeros((r.shape[0], L, X), bool)
    np.put_along_axis(M, r, True, axis=2)
    return M


def logit(p):
    """float64 logit clipped to [-30, 30] (BASE's own clip: pi = 1.0 in float32 -> 30 -> 1.0 again, so G0 stays exact)"""
    p = np.asarray(p, np.float64)
    with np.errstate(divide='ignore'):
        return np.clip(np.log(p) - np.log1p(-p), -30., 30.)


def sigmoid(z):
    return 1. / (1. + np.exp(-z))


# ───────────────────────── tables (calibration 64..255 only) ─────────────────────────
def build_tables(R_list, P_list, B_list):
    """R_list: decode routing [T, L, 8] per request; P_list: prompt counts [L, X]; B_list: benchmark names.
    Returns dict of float64 arrays (rfx_quick.tables, but on whole requests; no cross-fit halves: hold / val are
    disjoint from these requests)."""
    nt = 0
    cnt = np.zeros((L, X))
    joint = np.zeros((L, X, X)); na = np.zeros((L, X)); nb = np.zeros((L, X)); npair = 0
    jc = np.zeros((L - 1, X, X)); nc = np.zeros((L - 1, X)); ne = np.zeros((L - 1, X)); nco = 0
    tp = {t: np.ones((L, X)) for t in TYPES}
    tn = {t: 2. for t in TYPES}
    cent = {t: np.zeros(L * X) for t in TYPES}
    ncent = {t: 0 for t in TYPES}
    for r, pc, b in zip(R_list, P_list, B_list):
        U = masks(r).astype(np.float64)
        T = U.shape[0]
        nt += T
        cnt += U.sum(0)
        A, B = U[:-1], U[1:]
        for m in range(L):
            joint[m] += A[:, m].T @ B[:, m]
        na += A.sum(0); nb += B.sum(0); npair += A.shape[0]
        for m in range(L - 1):
            jc[m] += U[:, m].T @ U[:, m + 1]
        nc += U[:, :-1].sum(0); ne += U[:, 1:].sum(0); nco += T
        if b in tp:
            tp[b] += U.sum(0); tn[b] += T
            v = np.asarray(pc, np.float64).ravel()
            cent[b] += v / (np.linalg.norm(v) + 1e-12); ncent[b] += 1
    p = (cnt + 1) / (nt + 2)
    pb = (nb + 1) / (npair + 2)
    pe = (ne + 1) / (nco + 2)
    tr = (joint + ALPHA * pb[:, None, :]) / (na[:, :, None] + ALPHA) / pb[:, None, :]
    co = np.ones((L, X, X))
    co[1:] = (jc + ALPHA * pe[:, None, :]) / (nc[:, :, None] + ALPHA) / pe[:, None, :]
    types = [t for t in TYPES if ncent[t] > 0]
    tpop = np.stack([tp[t] / (tn[t] + 2) for t in types])
    C = np.stack([cent[t] / ncent[t] for t in types])
    C /= np.linalg.norm(C, axis=1, keepdims=True) + 1e-12
    return dict(p=p, tr=tr, co=co, tpop=tpop, C=C, types=np.array(types))


_TAB = {}


def load_tables(path, sha=None):
    path = Path(path)
    e = _TAB.get(str(path))
    if e is None:
        raw_sha = sha256_file(path)
        z = np.load(path)
        e = {k: z[k] for k in z.files}
        e['logtr'] = None
        e['sha256'] = raw_sha
        e['pop_l'] = logit(e['p']).ravel()
        _TAB.clear()
        _TAB[str(path)] = e
    if sha is not None and e['sha256'] != sha:
        raise RuntimeError(f'{path}: sha256 {e["sha256"][:16]} != the row\'s {sha[:16]}')
    return e


# ───────────────────────── features ─────────────────────────
def static_feats(tab, pc):
    """per-request features [3, P]: pop, pfx, type (prompt counts only)"""
    pc = np.asarray(pc, np.float64)
    pfn = pc / (pc.sum(1, keepdims=True) + 1e-12)
    v = pc.ravel()
    v = v / (np.linalg.norm(v) + 1e-12)
    s = tab['C'] @ v
    w = np.exp(20 * (s - s.max()))
    w /= w.sum()
    tinf = np.tensordot(w, tab['tpop'], axes=1)
    return np.stack([tab['pop_l'], np.log(pfn * X + 1e-3).ravel(), logit(np.clip(tinf, 1e-6, 1 - 1e-6)).ravel()])


def anchor_feats(tab, sa, sp=None):
    """dynamic features [3, P] at an anchor: trans_mean, trans_max (layer m of token a), coact (layer m - 1 of token a).
    sa [L, 8] = S_{a, m} for every m."""
    sa = np.asarray(sa, np.int64)
    blk = tab['tr'][LAY[:, None], sa, :]                                 # [L, 8, X]
    eq = sa[:, :, None] == np.arange(X)[None, None, :]
    keep = ~eq
    n = keep.sum(1)                                                       # [L, X] 7 or 8
    tmean = np.log(np.clip(np.where(keep, blk, 0.).sum(1) / n, 1e-9, None))
    tmax = np.log(np.clip(np.where(keep, blk, 1e-9).max(1), 1e-9, None))
    co = np.zeros((L, X))
    cb = tab['co'][LAY[1:, None], sa[:-1], :]                             # [L - 1, 8, X]: layer m - 1 experts -> m
    co[1:] = np.log(np.clip(cb.mean(1), 1e-9, None))
    return np.stack([tmean.ravel(), tmax.ravel(), co.ravel()])


def walk(r):
    """yields (a, sa [L, 8], bucket [P]) for a = 0 .. T - 1; bucket of every page with history through token a"""
    r = np.asarray(r, np.int64)
    M = masks(r)
    last = np.full(P, -1, np.int64)
    for a in range(r.shape[0]):
        last[M[a].reshape(P)] = a
        used = last >= 0
        bk = np.where(used, LUT[np.minimum(a - last, 8)], 4).astype(np.int8)
        yield a, r[a], bk


def feat_matrix(stat, dyn, z, cols):
    """columns of one anchor's rows: z [n], stat [3, n], dyn [3, n] -> [n, len(cols)]"""
    get = dict(z=lambda: z, tmean=lambda: dyn[0], tmax=lambda: dyn[1], coact=lambda: dyn[2], pop=lambda: stat[0],
               pfx=lambda: stat[1], type=lambda: stat[2])
    return np.column_stack([get[c]() for c in cols])


def identity_model():
    return {str(b): dict(cols=['z'], mu=[0.], sd=[1.], w=[1., 0.]) for b in FB}


def apply(model, base_tab, r, pc, tab):
    """pi' table float32 [T + 1, P] (see the module doc); model = {bucket: dict(cols, mu, sd, w)}"""
    base_tab = np.asarray(base_tab, np.float32)
    T = np.asarray(r).shape[0]
    assert base_tab.shape == (T + 1, P), (base_tab.shape, T)
    out = base_tab.copy()
    need_dyn = any(c in ('tmean', 'tmax', 'coact') for e in model.values() for c in e['cols'])
    need_stat = any(c in ('pop', 'pfx', 'type') for e in model.values() for c in e['cols'])
    stat = static_feats(tab, pc) if need_stat else np.zeros((3, P))
    par = {int(b): (np.asarray(e['mu'], np.float64), np.asarray(e['sd'], np.float64), np.asarray(e['w'], np.float64),
                    tuple(e['cols'])) for b, e in model.items()}
    for a, sa, bk in walk(r):
        dyn = anchor_feats(tab, sa) if need_dyn else None
        row = out[a + 1]
        for b, (mu, sd, w, cols) in par.items():
            sel = np.flatnonzero(bk == b)
            if sel.size == 0:
                continue
            z = logit(base_tab[a + 1, sel].astype(np.float64))
            F = feat_matrix(stat[:, sel], None if dyn is None else dyn[:, sel], z, cols)
            row[sel] = sigmoid(((F - mu) / sd) @ w[:-1] + w[-1]).astype(np.float32)
    return out


def table_sha1(t):
    return hashlib.sha1(np.ascontiguousarray(t, np.float32).tobytes()).hexdigest()[:16]


# ───────────────────────── data access (run.G; BASE's table exactly as run.pass_stats builds it) ─────────────────────────
_RI = {}


def rinit():
    from diagnostics.flowsim import run as R
    if not _RI:
        R.init()
        _RI['ok'] = True
    return R


def request(k, i, T=None):
    R = rinit()
    T = T or tokens()
    r = R.G[k][i, :T]
    pc = np.asarray(R.G[k + '_prompt'][i]).astype(np.int64)
    return r, pc, int(pc[0].sum() // K)


def base_table(k, i, T=None):
    from diagnostics.flowsim import pbc_erd
    r, pc, plen = request(k, i, T)
    return pbc_erd.pi_table('erd-pbce', r, pc, plen), r, pc


def benchmarks(k):
    R = rinit()
    import numpy as _np
    z = _np.load(R.SRC2 if k != 'val3' else R.SRC3)
    return [m.get('benchmark') for m in json.loads(str(z['meta']))[k]]


# ───────────────────────── stage: tables ─────────────────────────
def cmd_tables(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    k, idx = sets()['tables']
    assert k == 'cal' and min(idx) >= 64 and max(idx) <= 255, 'tables: calibration 64..255 only'
    R = rinit()
    bm = benchmarks('cal')
    t0 = time.time()
    tabs = build_tables([R.G['cal'][i] for i in idx], [R.G['cal_prompt'][i] for i in idx], [bm[i] for i in idx])
    f = out / 'tsim_tables.npz'
    tmp = out / f'tsim_tables.tmp{os.getpid()}.npz'
    np.savez(tmp, **tabs)
    os.replace(tmp, f)
    meta = dict(split=k, reqs=idx, n=len(idx), types=[str(t) for t in tabs['types']], alpha=ALPHA, tokens=128,
                sha256=sha256_file(f), sec=round(time.time() - t0, 1), dry=dry())
    jdump(meta, out / 'tsim_tables.json')
    print(f'tables: {len(idx)} cal requests {idx[0]}..{idx[-1]}, types {meta["types"]}, sha {meta["sha256"][:16]}')


# ───────────────────────── stage: fit (hold) ─────────────────────────
def _rows_job(args):
    k, i, tpath = args
    tab = load_tables(tpath)
    bt, r, pc = base_table(k, i)
    stat = static_feats(tab, pc)
    M = masks(r)
    T = r.shape[0]
    out = {b: [] for b in FB}
    for a, sa, bk in walk(r):
        if a >= T - 1:
            break
        dyn = anchor_feats(tab, sa)
        y = M[a + 1].reshape(P)
        for b in FB:
            sel = np.flatnonzero(bk == b)
            z = logit(bt[a + 1, sel].astype(np.float64))
            F = feat_matrix(stat[:, sel], dyn[:, sel], z, ('z',) + FEATS)
            out[b].append(np.column_stack([F, y[sel], np.full(sel.size, i)]).astype(np.float32))
    return {b: np.concatenate(v) for b, v in out.items()}


def pool(workers):
    from concurrent.futures import ProcessPoolExecutor
    from diagnostics.flowsim import run as R
    return ProcessPoolExecutor(workers, mp_context=R.MP)


def fit_logit(Xm, y, l2=L2, it=30):
    """rfx_quick.fit: standardized IRLS logistic, L2 on the slopes; returns mu, sd, w (last = intercept), converged"""
    Xm = Xm.astype(np.float64); y = y.astype(np.float64)
    mu, sd = Xm.mean(0), Xm.std(0) + 1e-9
    Z = np.c_[(Xm - mu) / sd, np.ones(len(y))]
    w = np.zeros(Z.shape[1])
    conv = False
    for _ in range(it):
        pz = sigmoid(Z @ w)
        g = Z.T @ (pz - y) + l2 * np.r_[w[:-1], 0]
        Hs = (Z * (pz * (1 - pz))[:, None]).T @ Z + l2 * np.eye(len(w))
        st = np.linalg.solve(Hs, g)
        w -= st
        if np.abs(st).max() < 1e-7:
            conv = True
            break
    return mu, sd, w, conv


def nll(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cmd_fit(a):
    out = Path(a.out)
    k, idx = sets()['hold']
    assert k == 'hold' and k not in FORBIDDEN_FOR_FIT, 'fit: hold only'
    tpath = out / 'tsim_tables.npz'
    tmeta = json.loads((out / 'tsim_tables.json').read_text(encoding='utf-8'))
    assert tmeta['sha256'] == sha256_file(tpath), 'tables changed since the tables stage'
    t0 = time.time()
    with pool(a.workers) as ex:
        res = list(ex.map(_rows_job, [(k, i, str(tpath)) for i in idx], chunksize=1))
    cols_all = ('z',) + FEATS
    models = {m: {} for m in MODELS}
    diag = {}
    rng = np.random.default_rng(SEED)
    for b in FB:
        D = np.concatenate([r[b] for r in res])
        n_all = len(D)
        if n_all > MAXROWS:
            D = D[np.sort(rng.choice(n_all, MAXROWS, replace=False))]
        y = D[:, len(cols_all)]
        diag[b] = dict(rows=int(n_all), used=int(len(D)), rate=float(y.mean()))
        p0 = sigmoid(D[:, 0].astype(np.float64))
        diag[b]['nll_BASE'] = float(nll(p0, y).mean())
        for m, cols in MODELS.items():
            ci = [cols_all.index(c) for c in cols]
            mu, sd, w, conv = fit_logit(D[:, ci], y)
            models[m][str(b)] = dict(cols=list(cols), mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), converged=conv)
            pz = sigmoid(((D[:, ci].astype(np.float64) - mu) / sd) @ w[:-1] + w[-1])
            diag[b][f'nll_{m}'] = float(nll(pz, y).mean())
            print(f'fit bucket {b} {m}: rows {len(D)} conv {conv} w {np.round(w, 4).tolist()} '
                  f'nll {diag[b][f"nll_{m}"]:.5f} (BASE {diag[b]["nll_BASE"]:.5f})', flush=True)
    models['G0'] = identity_model()
    doc = dict(models=models, fit_on=dict(split=k, reqs=idx), tables_sha256=tmeta['sha256'], diag=diag,
               maxrows=MAXROWS, l2=L2, seed=SEED, tokens=tokens(), dry=dry(), sec=round(time.time() - t0, 1),
               note='per-bucket logistic on hold (in-sample log loss in diag); buckets 3-4 and row 0 keep BASE')
    jdump(doc, out / 'tsim_models.json')
    print(f'fit: {len(idx)} hold requests, {sum(d["rows"] for d in diag.values())} rows, {time.time() - t0:.0f} s')


_MOD = {}


def load_models(path, sha=None):
    path = Path(path)
    e = _MOD.get(str(path))
    if e is None:
        e = dict(sha256=sha256_file(path), doc=json.loads(Path(path).read_text(encoding='utf-8')))
        _MOD.clear()
        _MOD[str(path)] = e
    if sha is not None and e['sha256'] != sha:
        raise RuntimeError(f'{path}: sha256 {e["sha256"][:16]} != the row\'s {sha[:16]}')
    return e


# ───────────────────────── stage: pitab (offline tables of the decision sets) ─────────────────────────
def _pitab_job(args):
    k, i, tpath, mpath = args
    tab = load_tables(tpath)
    md = load_models(mpath)['doc']['models']
    bt, r, pc = base_table(k, i)
    M = masks(r)
    T = r.shape[0]
    res = dict(split=k, req=i, sha1={'BASE': table_sha1(bt)}, nll={}, n=0)
    # offline next-token log loss on buckets 0-2, anchors 0 .. T - 2 (descriptive)
    lab = np.zeros((T + 1, P), bool)
    lab[1:T] = M[1:].reshape(T - 1, P)
    keep = np.zeros((T + 1, P), bool)
    for a, sa, bk in walk(r):
        if a < T - 1:
            keep[a + 1] = bk <= 2
    y = lab[keep].astype(np.float64)
    res['n'] = int(keep.sum())
    res['nll']['BASE'] = float(nll(bt[keep].astype(np.float64), y).sum())
    for m in ALL_MODELS:
        t = apply(md[m], bt, r, pc, tab)
        res['sha1'][m] = table_sha1(t)
        res['nll'][m] = float(nll(t[keep].astype(np.float64), y).sum())
        if m == 'G0':
            res['g0_ndiff'] = int((t.view(np.uint32) != np.asarray(bt, np.float32).view(np.uint32)).sum())
        else:
            res[f'nchanged_{m}'] = int((t != bt).sum())
    return res


def cmd_pitab(a):
    out = Path(a.out)
    tpath, mpath = out / 'tsim_tables.npz', out / 'tsim_models.json'
    jobs = [(sets()[s][0], i, str(tpath), str(mpath)) for s in ('hold', 'val3', 'vale') for i in sets()[s][1]]
    t0 = time.time()
    with pool(a.workers) as ex:
        res = list(ex.map(_pitab_job, jobs, chunksize=1))
    bad = [(r['split'], r['req'], r['g0_ndiff']) for r in res if r['g0_ndiff']]
    summ = {}
    for s in ('hold', 'val3', 'vale'):
        k = sets()[s][0]
        rr = [r for r in res if r['split'] == k]
        n = sum(r['n'] for r in rr)
        summ[s] = {m: sum(r['nll'][m] for r in rr) / max(n, 1) for m in ('BASE',) + ALL_MODELS}
        summ[s]['rel_pct_vs_BASE'] = {m: 100 * (summ[s][m] / summ[s]['BASE'] - 1) for m in ALL_MODELS}
        summ[s]['rows'] = n
    doc = dict(tables_sha256=sha256_file(tpath), models_sha256=sha256_file(mpath), tokens=tokens(), dry=dry(),
               g0_bad=bad, reqs=res, offline_nll=summ, sec=round(time.time() - t0, 1))
    jdump(doc, out / 'tsim_pitab.json')
    for s, d in summ.items():
        print(f'pitab {s}: rows {d["rows"]}, log loss vs BASE (%): ' +
              ', '.join(f'{m} {v:+.3f}' for m, v in d['rel_pct_vs_BASE'].items()))
    print(f'pitab: {len(res)} tables, G0 bit mismatches in {len(bad)} requests, {time.time() - t0:.0f} s')
    if bad:
        raise SystemExit(f'G0 identity FAILED offline: {bad[:5]}')


# ───────────────────────── simulator hook (run.py: cfg key 'tsim') ─────────────────────────
SPEC_KEYS = ('model', 'tables', 'models', 'tables_sha256', 'models_sha256')


def swap(stats, spec, cfg, i):
    """replace BASE's PassStats table by the model's pi' table (in place; returns stats)"""
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim import run as R
    bad = [k for k in spec if k not in SPEC_KEYS]
    if bad or spec.get('model') not in ALL_MODELS:
        raise ValueError(f'tsim spec: {spec}')
    if not isinstance(stats, PassStats) or stats.mode != 'erd-pbce' or cfg.get('stats') != 'erd-pbce':
        raise ValueError(f'tsim: BASE (stats erd-pbce PassStats) only, got {type(stats).__name__} {getattr(stats, "mode", None)}')
    if any(k in cfg for k in ('pi_affine', 'jsel', 'xact', 'hzn', 'jmh', 'p3', 'pi', 'batch', 'warm_prev', 'pfseed')):
        raise ValueError('tsim: BASE + tsim only')
    tab = load_tables(spec['tables'], spec['tables_sha256'])
    md = load_models(spec['models'], spec['models_sha256'])['doc']['models'][spec['model']]
    k = R.SPLITS[cfg.get('split', 'validation')]
    pc = np.asarray(R.G[k + '_prompt'][i]).astype(np.int64)
    r = stats.routes
    assert r is not None and np.array_equal(r, R.G[k][i, :cfg.get('tokens', 128)]), 'tsim: routing of this request'
    base = stats.tab.copy()
    t0 = time.perf_counter()
    new = apply(md, base, r, pc, tab)
    stats.tab = new
    stats.tsim_prov = dict(model=spec['model'], split=k, req=int(i), sha1=table_sha1(new), base_sha1=table_sha1(base),
                           nchanged=int((new != base).sum()), sec=round(time.perf_counter() - t0, 3),
                           tables=spec['tables_sha256'][:16], models=spec['models_sha256'][:16])
    return stats


def provenance(stats):
    p = dict(getattr(stats, 'tsim_prov', None) or {})
    p['reached'] = bool(p) and table_sha1(stats.tab) == p.get('sha1')    # the table the engine read at the end
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['tables', 'fit', 'pitab'])
    ap.add_argument('--out', default=str(odir()))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    dict(tables=cmd_tables, fit=cmd_fit, pitab=cmd_pitab)[a.cmd](a)


if __name__ == '__main__':
    main()
