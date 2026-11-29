# -*- coding: utf-8 -*-
"""ctxr (2026-11-14, job 71). "Find a similar past context by its routing
decisions and use its statistic" (fMoE-like retrieval), with similarity from expert-SELECTION COUNTS only (no router
scores / logits / hidden states / embeddings, no 8-slot rank: counts are order-free), and whether it generalizes to
request types never seen. Builds on job 68 (pbct: pbc-E sources T0..T3, P, X, data-size subsets) and job 70 (ctxs: the
own-type oracle, OWN / POOL / EXIST rows of the same 256 requests).

Routing vector of a request = prompt (prefill) expert-selection counts [94, 128] normalized per layer, flattened;
variant '+8' adds the selections of decode tokens 0..7 (table row a + 1 uses only completed tokens 0..min(a - 1, 7):
row a + 1 is read while token a is still being routed).
pi tables are pbc-E tables (= pbc_erd.pi_table('erd-pbce') computed with another source's count tables + weights,
ctxs.src_table); a mixture combines the per-source LOGITS z = (1 - lam) sum_s w_s z_Ts + lam z_P, w = softmax(tau cos).
Sets (pbct routes file, test role = disjoint from every fit; HuggingFaceH4 = test-only type):
  FIT = pbct fit role of the 4 types (960)    centroids, kNN, k-means, new fits only
  EVAL = test positions 0..63 per type (= job 70's 256, same split order)    every decision
  TUNE = test positions 64..127 per type    every hyperparameter (tau, lam, K)
  UNSEEN = HuggingFaceH4 test requests (all 25)
Stages (outputs under CTXR_OUT, default out/ctxr, dry out/ctxr_dry; each resumable by the chain's markers):
  split    sets, vectors, centroids, sim split file (ctxs format, EVAL then UNSEEN), leak checks
  ident    E3 type identification (nearest centroid, kNN 1/5/15; prompt and +8) on EVAL / TUNE, UNSEEN assignment
  cluster  E5 spherical k-means of FIT (K 2, 4, 8), purity, assignment; the fit plan (clusters, pooled-of-3 Q<h>)
  fit      --only NAMES: pbct.fit_source with the window-0 cells (the only cells the table reads; cells are
           independent IRLS fits, so these models are the full plan's window-0 models bit for bit - tested)
  fitcheck every planned source fitted; source registry ctxr_sources.json
  tune     offline TUNE: per-source next-token log loss and the mixture grids (tau x lam)
  select   hyperparameters from TUNE only (prereg rule) -> ctxr_select.json
  eval     offline EVAL + UNSEEN: E1, E2, E4, E5, E6 losses, gate GX, sim tables tabs/<i>_<ROLE>.npy + ctxr_tables.json
  probe    timing (positions 150.., random FIT subsets; not in the chain)
A1: MIX3 per held-out type uses (tau3_h, lam3_h) tuned on the TUNE
requests of the other types (unseen mode), sim role HARD3 (forced nearest seen type), UNSEEN role SOFTU (unseen-mode
tuning), per-k '+8' centroids, decode-only identification variant d8, gated pick GATE / GATE3 (offline), cluster
sources capped at 240 members, leave-family-out Q01 / MIX2 and pooled re-draws PD<d> (offline), E1 second path,
UNSEEN decisions on positions >= unseen_skip (positions 0, 1 were exposed by the build).
Env: CTXR_DRY=1, CTXR_OUT, CTXR_PBCT (pbct out, default out/pbct), CTXR_CTXS (job 70 out, default out/ctxs or
out/ctxs_dry), CTXS_ROUTES (run.py's 'ctxs' split; the chain sets it to <out>/ctxr_routes.npz for the sim).
"""
import argparse
import contextlib
import hashlib
import json
import math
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
from diagnostics.flowsim import pbc_stats as PS  # noqa: E402
from diagnostics.flowsim import ctxs as CX  # noqa: E402

HERE = Path(__file__).resolve().parent
TYPES = CX.TYPES                                   # T0 mmlu, T1 mmlu_ZH_CN, T2 Chinese-SimpleQA, T3 livecodebench
UTYPE = 'HuggingFaceH4'
SEED = 2026111471
WI, MN = 0, 'pbcE'
N8 = 8                                             # '+8' variant: decode tokens 0..7
TAUS = (0., 1., 3., 10., 30., 100., 300., 1000., 3000., 10000., math.inf)
LAMS = tuple(round(j / 10, 1) for j in range(11))
KS = (2, 4, 8)
KNN = (1, 5, 15)
E2_SUBS = ((16, 3), (32, 3), (64, 3), (128, 1))    # pbct data-size subsets T<t>_n<N>_d<d>
EVAL_ROLES = ('OWN', 'POOL', 'EXIST', 'SOFT', 'HARD', 'SOFT8', 'CLU', 'LOO', 'MIX3', 'HARD3')   # A1: + HARD3
UNSEEN_ROLES = ('POOL', 'EXIST', 'SOFT', 'HARD', 'CLU', 'SOFTU')                               # A1: + SOFTU
WEIGHTED = ('SOFT', 'HARD', 'SOFT8', 'CLU', 'MIX3', 'HARD3', 'SOFTU')
FAMILY = (0, 1)                                    # A1: leave-family-out (mmlu + its Chinese version) -> Q01, MIX2
FAMILY_SRC = (2, 3)
# A1: selected hyperparameters (select_from keys; SEL gate)
SEL_KEYS = ('tau', 'lam', 'tau8', 'lam8', 'K') + tuple(f'{p}3_{h}' for h in range(4) for p in ('tau', 'lam')) + \
    ('tauU', 'lamU', 'tauF', 'lamF')
PROBE_POS = tuple(range(150, 164))
# A1: unseen_skip = UNSEEN positions already exposed by the build (dry run, tests): decisions on positions >= skip;
# cluster_cap = members per cluster source (seeded subsample; = T sources' 240); n_pd / n_pd_per = pooled re-draws;
# n_fam = requests per type of the leave-family-out source Q01
CFG_REAL = dict(eval_pos=tuple(range(64)), tune_pos=tuple(range(64, 128)), n_unseen=64, tokens=128, cap=4_000_000,
                n_loo=80, min_cluster=16, cluster_fit=240, e2_pos=tuple(range(32)), kmeans_init=10, kmeans_iter=100,
                unseen_skip=2, cluster_cap=240, n_pd=2, n_pd_per=60, n_fam=120)
CFG_DRY = dict(eval_pos=(200, 201), tune_pos=(202, 203), n_unseen=2, tokens=16, cap=200_000, n_loo=4, min_cluster=4,
               cluster_fit=16, e2_pos=(200,), kmeans_init=3, kmeans_iter=50,
               unseen_skip=1, cluster_cap=16, n_pd=2, n_pd_per=3, n_fam=6)
GATE_PCT = 5.                                      # A1: gate threshold = 5th percentile of FIT leave-one-out cosines
LAY = np.arange(L)


def dry():
    return os.environ.get('CTXR_DRY', '0') == '1'


def cfg():
    return dict(CFG_DRY if dry() else CFG_REAL, dry=dry())


def odir():
    return Path(os.environ.get('CTXR_OUT', HERE / ('out/ctxr_dry' if dry() else 'out/ctxr')))


def pbct_dir():
    e = os.environ.get('CTXR_PBCT')
    return Path(os.path.abspath(e)) if e else HERE / 'out/pbct'


def ctxs_dir():
    e = os.environ.get('CTXR_CTXS')
    return Path(os.path.abspath(e)) if e else HERE / ('out/ctxs_dry' if dry() else 'out/ctxs')


sha256_file, jdump, rel, res, table_sha1, route_sig = CX.sha256_file, CX.jdump, CX.rel, CX.res, CX.table_sha1, CX.route_sig


def jload(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def log(*a):
    s = time.strftime('%F %T') + ' ' + ' '.join(str(x) for x in a)
    print(s, flush=True)


# ───────────────────────── routing vectors, similarity, weights ─────────────────────────
def counts(pc, r=None, k=-1):
    """expert-selection counts [L, X] int64: prompt counts pc plus the selections of decode tokens 0..k of r (sets:
    order-free, no rank)"""
    c = np.array(pc, np.int64, copy=True).reshape(L, X)
    for t in range(k + 1):
        c[LAY[:, None], np.asarray(r[t], np.int64)] += 1
    return c


def vec(pc, r=None, k=-1):
    """routing vector [L * X] float64: counts normalized per layer"""
    c = counts(pc, r, k).astype(np.float64)
    return (c / c.sum(1, keepdims=True)).ravel()


def cosines(v, C):
    """cosine of v [D] with every row of C [n, D] (elementwise sums, no BLAS)"""
    C = np.asarray(C, np.float64)
    return (C * v).sum(1) / (np.sqrt((C * C).sum(1)) * np.sqrt((v * v).sum()))


def softw(cs, tau):
    """softmax(tau * cos); tau 0 = uniform, inf = one-hot argmax (lowest index on ties)"""
    cs = np.asarray(cs, np.float64)
    if tau == 0:
        return np.full(len(cs), 1. / len(cs))
    if math.isinf(tau):
        w = np.zeros(len(cs))
        w[int(np.argmax(cs))] = 1.
        return w
    e = np.exp(tau * (cs - cs.max()))
    return e / e.sum()


N8ROWS = N8 + 2                                    # distinct '+8' weight rows (0 .. 9); rows >= 9 repeat row 9


def rows8(T):
    """table row rho -> index k of the '+8' vector it may use (decode tokens 0..k; -1 = prompt only). Row a + 1 (anchor
    a) is read while token a is routed layer by layer (PassStats.layer_pass(a, m)), so token a itself is not complete:
    row a + 1 uses only the completed tokens 0..min(a - 1, 7); rows 0 and 1 use the prompt only"""
    return np.array([-1] + [min(a - 1, N8 - 1) for a in range(T)], np.int64)


def cos8(pc, r, T, C):
    """[T + 1, S] cosines of the '+8' variant: row rho uses the vector of decode tokens 0..rows8[rho]. C [S, D] = one
    centroid set for every row, or (A1) C [N8 + 1, S, D] = per-k centroids (C[k + 1] = FIT vectors of prompt + decode
    tokens 0..k, C[0] = prompt only), so a row is compared with centroids built from the same information"""
    ks = rows8(T)
    C = np.asarray(C)
    cs = {k: cosines(vec(pc, r, k), C[k + 1] if C.ndim == 3 else C) for k in sorted(set(ks.tolist()))}
    return np.stack([cs[k] for k in ks.tolist()])


def w_rows(CR, tau):
    """softw row by row (identical rows computed once)"""
    out = np.empty_like(np.asarray(CR, np.float64))
    memo = {}
    for j, c in enumerate(CR):
        key = np.asarray(c, np.float64).tobytes()
        if key not in memo:
            memo[key] = softw(c, tau)
        out[j] = memo[key]
    return out


def weights8(pc, r, T, C, tau):
    """[T + 1, S] per-row weights of the '+8' variant"""
    return w_rows(cos8(pc, r, T, C), tau)


def mixz(Z, w, zP, lam):
    """mixture logits: (1 - lam) sum_s w_s Z[s] + lam zP; w [S] or per row [T + 1, S]; explicit elementwise loop so a
    one-hot w with lam 0 returns Z[s] bit for bit (and lam 1 returns zP)"""
    w = np.asarray(w, np.float64)
    zm = None
    for s in range(len(Z)):
        ws = w[s] if w.ndim == 1 else w[:, s, None]
        term = ws * Z[s]
        zm = term if zm is None else zm + term
    if zP is None:
        return zm
    return (1. - lam) * zm + lam * zP


def sig32(z):
    """the table of logits z: float32 sigmoid, exactly as ctxs.src_table / pbc_erd.pi_table store it"""
    out = np.empty(z.shape, np.float32)
    out[...] = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    return out


class Loss:
    """= ctxs.losses (next-token log loss of a table, rows a + 1, anchors a = 0 .. T - 2, buckets 0-2 and all) with
    the masks computed once per request"""

    def __init__(self, r):
        M = PS.masks(r)
        T = M.shape[0]
        self.T = T
        self.y = M[1:T].reshape(T - 1, P)
        self.near = PS.buckets_all(M)[:T - 1] <= 2

    def __call__(self, t):
        p = np.clip(np.asarray(t[1:self.T], np.float64), 1e-7, 1 - 1e-7)
        nl = -np.log(np.where(self.y, p, 1 - p))            # = -where(y, log p, log(1 - p)) value for value
        return dict(near=float(nl[self.near].sum()), n_near=int(self.near.sum()), all=float(nl.sum()),
                    n_all=int(nl.size))


# ───────────────────────── sources and logits ─────────────────────────
_MODS = {}


def mods_of(entry):
    """{(fold, bucket): model} window 0 of a registry entry (verified sha256), once per process"""
    key = (entry['models'], entry['models_sha256'], entry['tag'])
    if key not in _MODS:
        mp = res(entry['models'])
        raw = mp.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry['models_sha256']:
            raise RuntimeError(f'{mp}: sha256 differs from the registry')
        d = json.loads(raw.decode('utf-8'))['models']
        m = {}
        for f in 'AB':
            for b in range(5):
                k = PS.wkey(entry['tag'], f, b, WI, MN)
                if k not in d:
                    raise RuntimeError(f'{mp}: model {k} missing')
                v = d[k]
                m[(f, b)] = dict(idx=np.asarray(v['idx'], np.int64), mu=np.asarray(v['mu']), sd=np.asarray(v['sd']),
                                 w=np.asarray(v['w']))
        _MODS[key] = m
    return _MODS[key]


def logits(r, pc, plen, pairs, reg):
    """{entry name: float64 [T + 1, P] bagged window-0 logits}: pairs = [(table source, [weight sources])]; features
    once per table source (the anchor loop of ctxs.src_table / pbc_erd.pi_table); entry name = w if w == tab else
    'w@tab'"""
    pc = np.asarray(pc, np.int64)
    M = PS.masks(r)
    T = M.shape[0]
    tabs, pfs, ms, out = [], [], [], {}
    for tab, ws in pairs:
        e = reg[tab]
        ta, tb = PS.load_tab(str(res(e['tab']['A']))), PS.load_tab(str(res(e['tab']['B'])))
        tabs.append((ta, tb))
        pfs.append((PS.pf0_of(pc, plen, ta), PS.pf0_of(pc, plen, tb)))
        ms.append([(w if w == tab else f'{w}@{tab}', dict(name=w, mods=mods_of(reg[w]))) for w in ws])
        for nm, _ in ms[-1]:
            out[nm] = np.empty((T + 1, P))

    def row(a, H, sa):
        for (ta, tb), (pa, pb), mm in zip(tabs, pfs, ms):
            FA, bk = PS.anchor_feats(a, H, sa, ta, pa, True, False)
            FB, _ = PS.anchor_feats(a, H, sa, tb, pb, True, False)
            for nm, S in mm:
                z = CX.bag(S, FA, FB, bk)
                if np.isnan(z).any():
                    raise RuntimeError(f'{nm}: no model for buckets {np.unique(bk[np.isnan(z)]).tolist()}')
                out[nm][a + 1] = z
    row(-1, PS.Hist(), None)
    for a, H, sa, _, _, _ in PS.walk(M, r, T - 1):
        row(a, H, sa)
    return out


def pbct_entry(name, pdir):
    """registry entry of a pbct source (ctxs.source_entry: tables = the fitted ones, window-0 models present)"""
    e = CX.source_entry(name, pdir)
    return dict(e, origin='pbct')


def new_entry(name, wdir, meta_extra=None):
    mf = wdir / f'models_{name}.json'
    z = jload(mf)
    meta = z['meta']
    tab = {f: wdir / f'tab_{name}{f}' for f in 'AB'}
    sig = {f: PS.tab_sig(tab[f]) for f in 'AB'}
    if sig != meta['tabsig']:
        raise SystemExit(f'{name}: tables {sig} differ from the fit {meta["tabsig"]}')
    miss = [PS.wkey(name, f, b, WI, MN) for f in 'AB' for b in range(5) if PS.wkey(name, f, b, WI, MN) not in z['models']]
    if miss:
        raise SystemExit(f'{name}: window-0 models missing {miss}')
    return dict(tag=name, models=rel(mf), models_sha256=sha256_file(mf), tab={f: rel(tab[f]) for f in 'AB'}, tabsig=sig,
                kind=meta.get('kind'), type=meta.get('type'), n=meta.get('n'), cap=meta.get('cap'), origin='ctxr',
                not_converged=[k for k in meta.get('not_converged', []) if f'|{WI}|' in k], **(meta_extra or {}))


# ───────────────────────── stage: split ─────────────────────────
def test_positions(meta, t, pos):
    idx = [i for i, m in enumerate(meta) if m['type'] == t and m['role'] == 'test']
    if len(idx) <= max(pos):
        raise SystemExit(f'{t}: {len(idx)} test requests, need position {max(pos)}')
    return [idx[p] for p in pos]


def make_sets(meta, c):
    """{FIT, EVAL, TUNE, UNSEEN}: lists of dict(pbct_idx, ti, type, pos); EVAL / TUNE in the ctxs order (type-major)"""
    fit = [dict(pbct_idx=i, ti=ti, type=t, pos=j) for ti, t in enumerate(TYPES)
           for j, i in enumerate([i for i, m in enumerate(meta) if m['type'] == t and m['role'] == 'fit'])]
    ev = [dict(pbct_idx=k, ti=ti, type=t, pos=p) for ti, t in enumerate(TYPES)
          for p, k in zip(c['eval_pos'], test_positions(meta, t, c['eval_pos']))]
    tu = [dict(pbct_idx=k, ti=ti, type=t, pos=p) for ti, t in enumerate(TYPES)
          for p, k in zip(c['tune_pos'], test_positions(meta, t, c['tune_pos']))]
    uidx = [i for i, m in enumerate(meta) if m['type'] == UTYPE and m['role'] == 'test'][:c['n_unseen']]
    un = [dict(pbct_idx=k, ti=None, type=UTYPE, pos=p) for p, k in enumerate(uidx)]
    return dict(FIT=fit, EVAL=ev, TUNE=tu, UNSEEN=un)


def check_sets(sets, meta, pdir, info, dig):
    """leak asserts: the four sets are pairwise disjoint (pbct index and canonical hash); FIT = pbct fit role only;
    EVAL / TUNE / UNSEEN = pbct test role only; no EVAL / TUNE / UNSEEN request is a fit key of any pbct source used
    (T0..T3, P, the E2 subsets) and pbct's recorded overlaps with flowsim sets and the production fit X are 0"""
    if info.get('overlap_flowsim') != {'hash': 0, 'request_id': 0} or info.get('overlap_existing_fit_F') != 0 \
            or info.get('unique_hashes') is not True:
        raise SystemExit(f'pbct_sets.json overlaps: {info.get("overlap_flowsim")} {info.get("overlap_existing_fit_F")}')
    hs = {k: {meta[q['pbct_idx']]['canonical_hash'] for q in v} for k, v in sets.items()}
    ix = {k: {q['pbct_idx'] for q in v} for k, v in sets.items()}
    for k, v in sets.items():
        if len(hs[k]) != len(v) or len(ix[k]) != len(v):
            raise SystemExit(f'{k}: duplicate requests')
        want = 'fit' if k == 'FIT' else 'test'
        if any(meta[q['pbct_idx']]['role'] != want for q in v):
            raise SystemExit(f'{k}: requests outside the pbct {want} role')
    names = list(sets)
    pair = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            x, y = names[a], names[b]
            pair[f'{x}&{y}'] = len(ix[x] & ix[y]) + len(hs[x] & hs[y])
    if any(pair.values()):
        raise SystemExit(f'sets overlap: {pair}')
    pre = f'p{dig[:8]}'
    held = ix['EVAL'] | ix['TUNE'] | ix['UNSEEN']
    held_h = hs['EVAL'] | hs['TUNE'] | hs['UNSEEN']
    hits = {}
    for s in pbct_sources():
        keys = jload(pdir / 'work' / f'models_{s}.json')['meta']['keys']
        if any(not k.startswith(pre + ':') for k in keys):
            raise SystemExit(f'{s}: fit keys not from this routes file')
        ki = {int(k.split(':', 1)[1]) for k in keys}
        hits[s] = len(ki & held) + len({meta[i]['canonical_hash'] for i in ki} & held_h)
    if any(hits.values()):
        raise SystemExit(f'held-out requests among pbct fit keys: {hits}')
    return dict(ok=True, pairwise=pair, pbct_fit_key_hits=hits, overlap_flowsim=info['overlap_flowsim'],
                overlap_existing_fit_F=info['overlap_existing_fit_F'])


def pbct_sources():
    return ['T0', 'T1', 'T2', 'T3', 'P'] + [f'T{t}_n{n}_d{d}' for t in range(4) for n, nd in E2_SUBS for d in range(nd)]


def assert_fit_only(idx, fit_idx, what):
    bad = sorted(set(idx) - set(fit_idx))
    if bad:
        raise SystemExit(f'{what}: requests outside FIT {bad[:5]}')


def make_split(out, c=None):
    from diagnostics.flowsim import pbct
    c = c or cfg()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pdir = pbct_dir()
    rf = pdir / 'pbct_routes.npz'
    info = jload(pdir / 'pbct_sets.json')
    dig = pbct.routes_digest(rf)
    if dig != info['routes_sha256']:
        raise SystemExit(f'{rf}: content {dig[:16]} != pbct_sets.json {info["routes_sha256"][:16]}')
    with np.load(rf) as z:
        meta = json.loads(str(z['meta']))
        sets = make_sets(meta, c)
        leak = check_sets(sets, meta, pdir, info, dig)
        need = sorted({q['pbct_idx'] for v in sets.values() for q in v})
        Ra, PCa, PLa = z['r'], z['pc'], z['plen']                   # each npz key read once (a key read loads the array)
        R8 = {i: np.array(Ra[i, :N8]) for i in need}
        PCs = {i: np.asarray(PCa[i]).astype(np.int64) for i in need}
        PLs = {i: int(PLa[i]) for i in need}
        sim = sets['EVAL'] + sets['UNSEEN']
        sidx = np.array([q['pbct_idx'] for q in sim])
        Rs = np.ascontiguousarray(Ra[sidx])
        del Ra, PCa
    for i in need:
        if PLs[i] != int(PCs[i][0].sum() // K):
            raise SystemExit(f'pbct {i}: plen {PLs[i]} != prompt counts / 8')
    # vectors of FIT (prompt and +8) and centroids per type (FIT only)
    fit = sets['FIT']
    fidx = [q['pbct_idx'] for q in fit]
    if any(meta[i]['role'] != 'fit' or meta[i]['type'] != TYPES[q['ti']] for i, q in zip(fidx, fit)):
        raise SystemExit('centroid requests outside the pbct fit role of their type')
    VP = np.stack([vec(PCs[i]) for i in fidx])
    V8 = np.stack([vec(PCs[i], R8[i], N8 - 1) for i in fidx])
    VD = np.stack([vec(np.zeros((L, X), np.int64), R8[i], N8 - 1) for i in fidx])   # A1: decode tokens 0..7 only
    fti = np.array([q['ti'] for q in fit])
    CP = np.stack([VP[fti == t].mean(0) for t in range(4)])
    C8 = np.stack([V8[fti == t].mean(0) for t in range(4)])
    CD = np.stack([VD[fti == t].mean(0) for t in range(4)])
    # A1: per-k '+8' centroids CK[k + 1] (prompt + decode tokens 0..k), CK[0] = CP, CK[N8] = C8
    CK = np.zeros((N8 + 1, 4, L * X))
    CK[0] = CP
    for k in range(N8):
        Vk = np.stack([vec(PCs[i], R8[i], k) for i in fidx])
        CK[k + 1] = np.stack([Vk[fti == t].mean(0) for t in range(4)])
        del Vk
    if not (np.array_equal(CK[N8], C8) and np.array_equal(CK[0], CP)):
        raise SystemExit('per-k centroids: CK[0] != CP or CK[8] != C8')
    # A1: gate threshold = GATE_PCT percentile of each FIT request's cosine to its own type's leave-one-out centroid;
    # 'all' over the 4 types, 'h<h>' over the 3 types other than h (for the held-out type h)
    loo = np.empty(len(fidx))
    for t in range(4):
        m = np.flatnonzero(fti == t)
        S = VP[m].sum(0)
        for j in m:
            loo[j] = cosines(VP[j], ((S - VP[j]) / (len(m) - 1))[None])[0]
    theta = dict(all=float(np.percentile(loo, GATE_PCT)),
                 **{f'h{h}': float(np.percentile(loo[fti != h], GATE_PCT)) for h in range(4)})
    vf, cf = out / 'ctxr_fitvec.npz', out / 'ctxr_centroids.npz'
    np.savez(vf, VP=VP, V8=V8, VD=VD, ti=fti, pbct_idx=np.array(fidx), loo_cos=loo)
    np.savez(cf, CP=CP, C8=C8, CD=CD, CK=CK)
    # sim split (ctxs format): EVAL (i = ti x npt + position order) then UNSEEN
    reqs = []
    for j, q in enumerate(sim):
        k = q['pbct_idx']
        m = meta[k]
        reqs.append(dict(i=j, ti=q['ti'], type=q['type'], pos=q['pos'], pbct_idx=int(k), plen=PLs[k],
                         part='eval' if j < len(sets['EVAL']) else 'unseen', request_id=m['request_id'],
                         canonical_hash=m['canonical_hash'], route_sig=route_sig(Rs[j], PCs[k], PLs[k])))
    PCsim = np.stack([PCs[q['pbct_idx']] for q in sim])
    PLsim = np.array([PLs[q['pbct_idx']] for q in sim], np.int64)
    f = out / 'ctxr_routes.npz'
    tmp = out / f'ctxr_routes.tmp{os.getpid()}.npz'
    np.savez(tmp, ctxs=Rs, ctxs_prompt=PCsim, ctxs_plen=PLsim, ctxs_meta=json.dumps(reqs, ensure_ascii=False))
    os.replace(tmp, f)
    # job 70's split: the EVAL part must be its split request for request (same index, routing, prompt)
    j70 = dict(dir=rel(ctxs_dir()), same=None)
    cr = ctxs_dir() / 'ctxs_routes.npz'
    if cr.exists():
        with np.load(cr) as z:
            n = len(sets['EVAL'])
            same = z['ctxs'].shape[0] == n and np.array_equal(z['ctxs'], Rs[:n]) \
                and np.array_equal(z['ctxs_prompt'].astype(np.int64), PCsim[:n])
            m70 = json.loads(str(z['ctxs_meta']))
            same = bool(same and [q['route_sig'] for q in m70] == [q['route_sig'] for q in reqs[:n]])
        j70.update(same=same, routes_sha256=sha256_file(cr))
    doc = dict(config={k: list(v) if isinstance(v, tuple) else v for k, v in c.items()}, types=list(TYPES), utype=UTYPE,
               sets={k: v for k, v in sets.items()}, reqs=reqs, n_eval=len(sets['EVAL']), n_unseen=len(sets['UNSEEN']),
               pbct=rel(pdir), pbct_routes_sha256=dig, routes_file=rel(f), routes_file_sha256=sha256_file(f),
               fitvec=rel(vf), fitvec_sha256=sha256_file(vf), centroids=rel(cf), centroids_sha256=sha256_file(cf),
               leak=leak, job70=j70, dry=dry(), tokens=c['tokens'], gate_theta=theta, gate_pct=GATE_PCT,
               plen={str(q['pbct_idx']): PLs[q['pbct_idx']] for k in ('EVAL', 'TUNE', 'UNSEEN') for q in sets[k]})
    jdump(doc, out / 'ctxr_split.json')
    return doc


def cmd_split(a):
    t0 = time.time()
    d = make_split(a.out)
    log(f'split: FIT {len(d["sets"]["FIT"])}, EVAL {d["n_eval"]}, TUNE {len(d["sets"]["TUNE"])}, UNSEEN {d["n_unseen"]}; '
        f'routes {d["routes_file_sha256"][:16]}; job 70 split same: {d["job70"]["same"]}; leak ok; {time.time() - t0:.0f} s')
    if not dry() and d['job70']['same'] is not True:
        raise SystemExit('EVAL split differs from job 70 (or job 70 split missing)')


# ───────────────────────── stage: ident (E3) ─────────────────────────
def req_vectors(sp, part):
    """{pbct_idx: (vp, v8, vd)} of a set's requests from the pbct routes file (A1: vd = decode tokens 0..7 only)"""
    rf = res(sp['pbct']) / 'pbct_routes.npz'
    out = {}
    with np.load(rf) as z:
        Ra, PCa = z['r'], z['pc']                                   # each npz key read once
        for q in sp['sets'][part]:
            i = q['pbct_idx']
            pc = np.asarray(PCa[i]).astype(np.int64)
            r8 = np.array(Ra[i, :N8])
            out[i] = (vec(pc), vec(pc, r8, N8 - 1), vec(np.zeros_like(pc), r8, N8 - 1))
    return out


PLEN_BINS = ((0, 4), (5, 32), (33, 10 ** 9))                     # A1: identification accuracy by prompt length


def knn_vote(cs, fti, k):
    """majority type of the k most similar FIT requests (ties: larger summed cosine, then lower type index)"""
    nn = np.argsort(-cs, kind='stable')[:k]
    cnt = np.bincount(fti[nn], minlength=4)
    sm = np.bincount(fti[nn], weights=cs[nn], minlength=4)
    best = [t for t in range(4) if cnt[t] == cnt.max()]
    return int(max(best, key=lambda t: (sm[t], -t)))


def run_ident(out):
    out = Path(out)
    sp = jload(out / 'ctxr_split.json')
    fv = np.load(res(sp['fitvec']))
    cz = np.load(res(sp['centroids']))
    V = dict(p=fv['VP'], p8=fv['V8'], d8=fv['VD'])
    C = dict(p=cz['CP'], p8=cz['C8'], d8=cz['CD'])
    fti = fv['ti']
    res_ = dict(methods=['centroid'] + [f'knn{k}' for k in KNN], variants=['p', 'p8', 'd8'], sets={},
                plen_bins=[list(b) for b in PLEN_BINS])
    for part in ('EVAL', 'TUNE', 'UNSEEN'):
        vv = req_vectors(sp, part)
        rows = []
        for q in sp['sets'][part]:
            row = dict(pbct_idx=q['pbct_idx'], ti=q['ti'], pos=q['pos'], plen=sp['plen'][str(q['pbct_idx'])], pred={},
                       cos={})
            for vn, j in (('p', 0), ('p8', 1), ('d8', 2)):
                v = vv[q['pbct_idx']][j]
                cc = cosines(v, C[vn])
                row['cos'][vn] = cc.tolist()
                row['pred'][f'centroid_{vn}'] = int(np.argmax(cc))
                cs = cosines(v, V[vn])
                for k in KNN:
                    row['pred'][f'knn{k}_{vn}'] = knn_vote(cs, fti, k)
            rows.append(row)
        summ = {}
        for key in rows[0]['pred'] if rows else []:
            if part == 'UNSEEN':
                summ[key] = dict(assign=np.bincount([r['pred'][key] for r in rows], minlength=4).tolist())
            else:
                conf = np.zeros((4, 4), np.int64)
                for r in rows:
                    conf[r['ti'], r['pred'][key]] += 1
                bins = []
                for lo, hi in PLEN_BINS:
                    rb = [r for r in rows if lo <= r['plen'] <= hi]
                    bins.append(dict(n=len(rb), acc=float(np.mean([r['pred'][key] == r['ti'] for r in rb])) if rb else None))
                with np.errstate(invalid='ignore'):
                    at = (np.diag(conf) / conf.sum(1)).tolist()
                summ[key] = dict(acc=float(np.trace(conf) / conf.sum()), conf=conf.tolist(), acc_type=at, by_plen=bins)
        res_['sets'][part] = dict(rows=rows, summary=summ)
    jdump(res_, out / 'ctxr_ident.json')
    return res_


def cmd_ident(a):
    r = run_ident(a.out)
    log('ident: ' + ', '.join(f'{p} centroid_p {v["summary"]["centroid_p"].get("acc", v["summary"]["centroid_p"].get("assign"))}'
                              for p, v in r['sets'].items() if v['rows']))


# ───────────────────────── stage: cluster (E5) + fit plan ─────────────────────────
def unit(V):
    return V / np.linalg.norm(V, axis=1, keepdims=True)


def kmeans(V, k, n_init, iters, seed_key):
    """spherical k-means (cosine), k-means++ seeding, n_init seeded restarts; best = largest summed cosine.
    Returns (centroids [k, D] unit, assignment [n], objective)"""
    U = unit(np.asarray(V, np.float64))
    n = len(U)
    best = None
    for s in range(n_init):
        rng = np.random.default_rng([SEED, 5, seed_key, k, s])
        ch = [int(rng.integers(n))]
        d = 1 - U @ U[ch[0]]
        for _ in range(1, k):
            p = np.maximum(d, 0)
            j = int(rng.choice(n, p=p / p.sum())) if p.sum() > 0 else int(rng.integers(n))
            ch.append(j)
            d = np.minimum(d, 1 - U @ U[j])
        Cc = U[ch].copy()
        prev = None
        for _ in range(iters):
            S = U @ Cc.T
            asg = S.argmax(1)
            if prev is not None and np.array_equal(asg, prev):
                break
            prev = asg
            new = np.zeros_like(Cc)
            worst = iter(np.argsort(S.max(1), kind='stable'))         # A1: each empty cluster gets a distinct worst-fit point
            for j in range(k):
                m = asg == j
                new[j] = U[m].sum(0) if m.any() else U[int(next(worst))]
            Cc = unit(new)
        S = U @ Cc.T
        asg = S.argmax(1)
        obj = float(S.max(1).sum())
        if best is None or obj > best[2] + 1e-12:
            best = (Cc, asg, obj)
    return best


def run_cluster(out):
    out = Path(out)
    c = cfg()
    sp = jload(out / 'ctxr_split.json')
    fv = np.load(res(sp['fitvec']))
    fidx, fti = fv['pbct_idx'], fv['ti']
    # k-means input: the first cluster_fit FIT requests of each type (all 240 in the real run)
    sel = np.concatenate([np.flatnonzero(fti == t)[:c['cluster_fit']] for t in range(4)])
    sel.sort()
    assert_fit_only(fidx[sel].tolist(), [q['pbct_idx'] for q in sp['sets']['FIT']], 'k-means')
    V = fv['VP'][sel]
    ti = fti[sel]
    res_ = dict(K={}, n=int(len(sel)), min_cluster=c['min_cluster'])
    cents = {}
    vv = {p: req_vectors(sp, p) for p in ('EVAL', 'TUNE', 'UNSEEN')}
    for Kc in KS:
        Cc, asg, obj = kmeans(V, Kc, c['kmeans_init'], c['kmeans_iter'], 1)
        sizes = np.bincount(asg, minlength=Kc)
        by = np.zeros((Kc, 4), np.int64)
        for a_, t in zip(asg, ti):
            by[a_, t] += 1
        keep = [j for j in range(Kc) if sizes[j] >= c['min_cluster']]
        cents[f'K{Kc}'] = Cc[keep]
        purity = float(by.max(1).sum() / by.sum())
        # A1 purity references: a random partition with the same sizes (mean of 1000 seeded permutations) and the
        # purity against the language grouping {mmlu, livecodebench} vs {mmlu_ZH_CN, Chinese-SimpleQA}
        rng = np.random.default_rng([SEED, 9, Kc])
        rp = []
        for _ in range(1000):
            pa = rng.permutation(asg)
            bb = np.zeros((Kc, 4), np.int64)
            np.add.at(bb, (pa, ti), 1)
            rp.append(bb.max(1).sum() / bb.sum())
        lang = np.stack([by[:, [0, 3]].sum(1), by[:, [1, 2]].sum(1)], 1)
        assign = {}
        for part in ('EVAL', 'TUNE', 'UNSEEN'):
            assign[part] = {str(q['pbct_idx']): keep[int(np.argmax(cosines(vv[part][q['pbct_idx']][0], Cc[keep])))]
                            for q in sp['sets'][part]}
        # A1: a cluster source is fitted on a seeded subsample of min(size, cluster_cap) members (= the T sources'
        # 240), so cluster sources are not larger than the type sources
        members, fitm = {}, {}
        for j in keep:
            mj = fidx[sel][asg == j].tolist()
            members[str(j)] = mj
            if len(mj) > c['cluster_cap']:
                pick = np.random.default_rng([SEED, 10, Kc, j]).choice(len(mj), c['cluster_cap'], replace=False)
                mj = [mj[q] for q in sorted(pick)]
            fitm[str(j)] = sorted(mj)
        res_['K'][str(Kc)] = dict(objective=obj, sizes=sizes.tolist(), by_type=by.tolist(), purity=purity, kept=keep,
                                  dropped=[j for j in range(Kc) if j not in keep], purity_random=float(np.mean(rp)),
                                  purity_random_p95=float(np.percentile(rp, 95)),
                                  purity_language=float(lang.max(1).sum() / lang.sum()), by_language=lang.tolist(),
                                  members=members, fit_members=fitm, n_fit={j: len(v) for j, v in fitm.items()},
                                  n_distinct_centroids=int(len(np.unique(np.round(Cc, 12), axis=0))), assign=assign)
    cf = out / 'ctxr_clusters.npz'
    np.savez(cf, **cents)
    # fit plan: pooled-of-3 Q<h> (n_loo per other type, seeded) and one source per kept cluster
    fitl = {t: [q['pbct_idx'] for q in sp['sets']['FIT'] if q['ti'] == t] for t in range(4)}
    plan = {}
    for h in range(4):
        idx = []
        for t in range(4):
            if t == h:
                continue
            pick = np.random.default_rng([SEED, 6, h, t]).choice(len(fitl[t]), c['n_loo'], replace=False)
            idx += [fitl[t][j] for j in sorted(pick)]
        plan[f'Q{h}'] = dict(kind='Q', type=f'pooled without {TYPES[h]}', idx=sorted(idx), held_out=h)
    # A1: leave-family-out Q01 (n_fam each of the two types outside the mmlu family) and pooled re-draws PD<d>
    # (n_pd_per per type; the draw-noise floor of "any other 240 FIT requests")
    idx = []
    for t in FAMILY_SRC:
        pick = np.random.default_rng([SEED, 8, t]).choice(len(fitl[t]), c['n_fam'], replace=False)
        idx += [fitl[t][j] for j in sorted(pick)]
    plan['Q01'] = dict(kind='QF', type='pooled without the mmlu family', idx=sorted(idx), held_out=list(FAMILY))
    for d in range(c['n_pd']):
        idx = []
        for t in range(4):
            pick = np.random.default_rng([SEED, 7, d, t]).choice(len(fitl[t]), c['n_pd_per'], replace=False)
            idx += [fitl[t][j] for j in sorted(pick)]
        plan[f'PD{d}'] = dict(kind='PD', type=f'pooled re-draw {d}', idx=sorted(idx))
    for Kc in KS:
        for j in res_['K'][str(Kc)]['kept']:
            plan[f'K{Kc}c{j}'] = dict(kind='C', type=f'cluster {j} of K={Kc}', idx=res_['K'][str(Kc)]['fit_members'][str(j)],
                                      K=Kc, c=j, members=len(res_['K'][str(Kc)]['members'][str(j)]))
    allfit = [q['pbct_idx'] for q in sp['sets']['FIT']]
    for nm, v in plan.items():
        assert_fit_only(v['idx'], allfit, nm)
    res_.update(clusters=rel(cf), clusters_sha256=sha256_file(cf), plan=plan,
                plan_order=sorted(plan, key=lambda s: (-len(plan[s]['idx']), s)))
    jdump(res_, out / 'ctxr_cluster.json')
    return res_


def cmd_cluster(a):
    r = run_cluster(a.out)
    log('cluster: ' + ', '.join(f'K={k} sizes {v["sizes"]} dropped {v["dropped"]}' for k, v in r['K'].items())
        + f'; plan {len(r["plan"])} sources')


# ───────────────────────── stage: fit (window-0 cells of the pbct procedure) ─────────────────────────
W0_PLAN = [(b, WI, ['pbcE']) for b in range(5)]


@contextlib.contextmanager
def w0_plan(pbct):
    """pbct.fit_source with the window-0 cells only (each (bucket, window) cell is an independent IRLS fit_job)"""
    old = pbct.PLAN, pbct.CELLS, pbct.NC
    pbct.PLAN = list(W0_PLAN)
    pbct.CELLS = [(b, wi) for b, wi, _ in pbct.PLAN]
    pbct.NC = len(pbct.CELLS)
    try:
        yield
    finally:
        pbct.PLAN, pbct.CELLS, pbct.NC = old


def fit_spec(name, v, D):
    return dict(kind=v['kind'], type=v['type'], n=len(v['idx']), draw=0, keys=[(D.tag, int(i)) for i in v['idx']])


def cmd_fit(a):
    from diagnostics.flowsim import pbct
    out = Path(a.out)
    cl = jload(out / 'ctxr_cluster.json')
    D = pbct.PbctData(pbct_dir())
    sp = jload(out / 'ctxr_split.json')
    if D.info['routes_sha256'] != sp['pbct_routes_sha256']:
        raise SystemExit('pbct routes differ from the split')
    wdir = out / 'work'
    wdir.mkdir(parents=True, exist_ok=True)
    PS.Log.path = out / 'ctxr_fit.log'
    c = dict(cap=cfg()['cap'])
    with w0_plan(pbct):
        for nm in a.only.split(','):
            t0 = time.time()
            pbct.fit_source(nm, fit_spec(nm, cl['plan'][nm], D), D, c, wdir, a.workers)
            log(f'fit {nm}: {len(cl["plan"][nm]["idx"])} requests, {time.time() - t0:.0f} s')


def run_fitcheck(out):
    from diagnostics.flowsim import pbct
    out = Path(out)
    cl = jload(out / 'ctxr_cluster.json')
    sp = jload(out / 'ctxr_split.json')
    D = pbct.PbctData(pbct_dir())
    wdir = out / 'work'
    c = dict(cap=cfg()['cap'])
    reg = {}
    with w0_plan(pbct):
        for nm in cl['plan_order']:
            mf = wdir / f'models_{nm}.json'
            if not mf.exists():
                raise SystemExit(f'{nm}: not fitted')
            meta = jload(mf)['meta']
            v = fit_spec(nm, cl['plan'][nm], D)
            if meta['sig'] != pbct.src_sig(v, c, D):
                raise SystemExit(f'{nm}: models_{nm}.json is not this plan\'s fit (signature)')
            reg[nm] = new_entry(nm, wdir, dict(idx_sha=hashlib.sha1(json.dumps(cl['plan'][nm]['idx']).encode()).hexdigest()[:16]))
    pdir = res(sp['pbct'])
    for nm in pbct_sources() + ['X']:
        reg[nm] = pbct_entry(nm, pdir)
    CX.check_x_equals_production(reg['X'])
    doc = dict(sources=reg, split_sha256=sha256_file(out / 'ctxr_split.json'),
               cluster_sha256=sha256_file(out / 'ctxr_cluster.json'),
               not_converged={k: v['not_converged'] for k, v in reg.items() if v.get('not_converged')})
    jdump(doc, out / 'ctxr_sources.json')
    return doc


def cmd_fitcheck(a):
    d = run_fitcheck(a.out)
    log(f'fitcheck: {len(d["sources"])} sources registered; not converged (window 0): {d["not_converged"] or "none"}')


# ───────────────────────── offline request jobs (tune / eval) ─────────────────────────
_MAN = {}


def load_json_cached(path, sha=None):
    path = str(path)
    e = _MAN.get(path)
    if e is None or (sha is not None and e['sha256'] != sha):        # a file rewritten under the same path: re-read
        raw = Path(path).read_bytes()
        e = dict(sha256=hashlib.sha256(raw).hexdigest(), doc=json.loads(raw.decode('utf-8')))
        _MAN[path] = e
    if sha is not None and e['sha256'] != sha:
        raise RuntimeError(f'{path}: sha256 {e["sha256"][:16]} != expected {sha[:16]}')
    return e['doc']


_NPZ = {}


def load_npz_cached(path, sha):
    key = (str(path), sha)
    if key not in _NPZ:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise RuntimeError(f'{path}: sha256 differs')
        with np.load(path) as z:
            _NPZ[key] = {k: np.asarray(z[k]) for k in z.files}
    return _NPZ[key]


def e2_names(t):
    return [f'T{t}_n{n}_d{d}' for n, nd in E2_SUBS for d in range(nd)]


def req_pairs(q, part, clu, c):
    """[(table source, [weight sources])] of one request (see the module docstring); clu = {K: cluster id}"""
    pairs = {}

    def add(tab, w):
        pairs.setdefault(tab, [])
        if w not in pairs[tab]:
            pairs[tab].append(w)
    t = q['ti']
    for s in range(4):
        add(f'T{s}', f'T{s}')
    add('P', 'P')
    if part != 'TUNE':
        add('X', 'X')
    if part == 'EVAL':
        for s in range(4):
            if s != t:
                add(f'T{s}', f'T{t}')                                  # E1: own weights on another type's tables
                add(f'T{t}', f'T{s}')                                  # A1 E1 other path: other weights on own tables
        for d in range(c['n_pd']):
            add(f'PD{d}', f'PD{d}')                                    # A1: pooled re-draws (noise floor)
        if t in FAMILY:
            add('Q01', 'Q01')                                          # A1: leave-family-out
        if q['pos'] in c['e2_pos']:
            for sub in e2_names(t):                                   # E2: own weights on fewer-request tables
                add(sub, f'T{t}')
                add(sub, sub)
    for Kc in KS:
        nm = f'K{Kc}c{clu[str(Kc)]}'
        add(nm, nm)
    if part != 'UNSEEN':
        add(f'Q{t}', f'Q{t}')
    return list(pairs.items())


def _offline_job(args):
    part, q, r, pc, plen, T, paths, shas, sel = args
    t0 = time.perf_counter()
    reg = load_json_cached(paths['sources'], shas['sources'])['sources']
    cl = load_json_cached(paths['cluster'], shas['cluster'])
    sp = load_json_cached(paths['split'], shas['split'])
    cen = load_npz_cached(res(sp['centroids']), sp['centroids_sha256'])
    c = sp['config']
    r = np.asarray(r[:T])
    pc = np.asarray(pc, np.int64)
    clu = {str(Kc): cl['K'][str(Kc)]['assign'][part][str(q['pbct_idx'])] for Kc in KS}
    pairs = req_pairs(q, part, clu, c)
    Z = logits(r, pc, plen, pairs, reg)
    lossf = Loss(r)
    out = dict(part=part, pbct_idx=q['pbct_idx'], ti=q['ti'], type=q['type'], pos=q['pos'], clu=clu, loss={}, sha1={})
    tabs = {}
    t = q['ti']
    keep = {'X', 'P', f'T{t}', f'Q{t}'} | {f'K{Kc}c{clu[str(Kc)]}' for Kc in KS}
    for nm, z in Z.items():
        tb = sig32(z)
        out['loss'][nm] = lossf(tb)
        out['sha1'][nm] = table_sha1(tb)
        if nm in keep:
            tabs[nm] = tb
    for nm in list(Z):
        if not (nm in ('P',) or nm.startswith('Q') or (nm[:1] == 'T' and len(nm) == 2)):
            del Z[nm]                                             # only mixture inputs stay as logits
    vp = vec(pc)
    cp = cosines(vp, cen['CP'])
    out['cos_p'] = cp.tolist()
    ZT = [Z[f'T{s}'] for s in range(4)]
    if part == 'TUNE':
        G = dict(soft_p=np.zeros((len(TAUS), len(LAMS), 2)), soft_8=np.zeros((len(TAUS), len(LAMS), 2)),
                 mix3=np.zeros((len(TAUS), len(LAMS), 2)))
        oth = [s for s in range(4) if s != t]
        cp3 = cosines(vp, cen['CP'][oth])
        c8 = cos8(pc, r, T, cen['CK'])
        for it, tau in enumerate(TAUS):
            wp = softw(cp, tau)
            w8 = w_rows(c8, tau)
            w3 = softw(cp3, tau)
            zp, z8, z3 = mixz(ZT, wp, None, 0), mixz(ZT, w8, None, 0), mixz([ZT[s] for s in oth], w3, None, 0)
            for il, lam in enumerate(LAMS):
                for key, zm, zb in (('soft_p', zp, Z['P']), ('soft_8', z8, Z['P']), ('mix3', z3, Z[f'Q{t}'])):
                    lo = lossf(sig32((1. - lam) * zm + lam * zb))
                    G[key][it, il] = (lo['near'], lo['all'])
        out['grid'] = {k: v.tolist() for k, v in G.items()}
        out['sec'] = round(time.perf_counter() - t0, 2)
        return out
    # EVAL / UNSEEN: the chosen mixtures, GX, sim tables
    from diagnostics.flowsim import pbc_erd
    base = pbc_erd.pi_table('erd-pbce', r, pc, int(plen))
    out['sha1']['BASE'] = table_sha1(base)
    out['loss']['BASE'] = lossf(base)
    out['gx_ndiff'] = int((tabs['X'].view(np.uint32) != base.view(np.uint32)).sum())
    mixw = {}
    wp = softw(cp, sel['tau'])
    w8 = weights8(pc, r, T, cen['CK'], sel['tau8'])
    wh, wh8 = softw(cp, math.inf), weights8(pc, r, T, cen['CK'], math.inf)
    wu = softw(cp, sel['tauU'])
    mixes = dict(SOFT=(ZT, wp, Z['P'], sel['lam']), HARD=(ZT, wh, Z['P'], 0.), SOFT8=(ZT, w8, Z['P'], sel['lam8']),
                 HARD8=(ZT, wh8, Z['P'], 0.), SOFTU=(ZT, wu, Z['P'], sel['lamU']))
    mixw.update(SOFT=wp.tolist(), HARD=int(np.argmax(wh)), SOFT8=w8[:N8ROWS].tolist(), HARD8=np.argmax(wh8[:N8ROWS], 1).tolist(),
                SOFTU=wu.tolist())
    th = load_json_cached(paths['split'], shas['split'])['gate_theta']
    gate = dict(GATE=dict(src='HARD' if cp.max() >= th['all'] else 'P', cos=float(cp.max()), theta=th['all']))
    if part == 'EVAL':
        oth = [s for s in range(4) if s != t]
        c3 = cosines(vp, cen['CP'][oth])
        # A1: MIX3 uses the held-out type's own (tau3, lam3), tuned on TUNE requests of the other types only;
        # MIX3S = the shared SOFT (tau, lam) of the original prereg (offline, descriptive)
        w3 = softw(c3, sel[f'tau3_{t}'])
        w3s = softw(c3, sel['tau'])
        w3h = softw(c3, math.inf)
        mixes.update(MIX3=([ZT[s] for s in oth], w3, Z[f'Q{t}'], sel[f'lam3_{t}']),
                     MIX3S=([ZT[s] for s in oth], w3s, Z[f'Q{t}'], sel['lam']),
                     HARD3=([ZT[s] for s in oth], w3h, Z[f'Q{t}'], 0.))
        mixw.update(MIX3=w3.tolist(), MIX3_types=oth, HARD3=oth[int(np.argmax(w3h))])
        gate['GATE3'] = dict(src='HARD3' if c3.max() >= th[f'h{t}'] else f'Q{t}', cos=float(c3.max()), theta=th[f'h{t}'])
        if t in FAMILY:                                               # A1: leave-family-out mixture of the 2 others
            fs = list(FAMILY_SRC)
            c2 = cosines(vp, cen['CP'][fs])
            mixes.update(MIX2=([ZT[s] for s in fs], softw(c2, sel['tauF']), Z['Q01'], sel['lamF']),
                         HARD2=([ZT[s] for s in fs], softw(c2, math.inf), Z['Q01'], 0.))
            mixw.update(MIX2=softw(c2, sel['tauF']).tolist(), HARD2=fs[int(np.argmax(c2))])
    for nm, (zs, w, zb, lam) in mixes.items():
        tb = sig32(mixz(zs, w, zb, lam))
        out['loss'][nm] = lossf(tb)
        out['sha1'][nm] = table_sha1(tb)
        tabs[nm] = tb
    for g, v in gate.items():                                         # A1: gated pick = one of two tables above
        out['loss'][g] = dict(out['loss'][v['src']])
    out['gate'] = gate
    out['w'] = mixw
    kb = sel['K']
    out['clu_best'] = clu[str(kb)]
    role_src = dict(OWN=f'T{t}' if t is not None else None, POOL='P', EXIST='X', SOFT='SOFT', HARD='HARD', SOFT8='SOFT8',
                    CLU=f'K{kb}c{clu[str(kb)]}', LOO=f'Q{t}' if t is not None else None, MIX3='MIX3', HARD3='HARD3',
                    SOFTU='SOFTU')
    roles = EVAL_ROLES if part == 'EVAL' else UNSEEN_ROLES
    td = Path(paths['tabs'])
    out['tables'] = {}
    for role in roles:
        tb = tabs[role_src[role]]
        f = td / f'{q["i"]}_{role}.npy'
        tmp = td / f'{q["i"]}_{role}.tmp{os.getpid()}.npy'
        np.save(tmp, tb)
        os.replace(tmp, f)
        out['tables'][role] = dict(src=role_src[role], file=rel(f), sha1=table_sha1(tb),
                                   nchanged=int((tb != base).sum()))
    out['i'] = q['i']
    out['sec'] = round(time.perf_counter() - t0, 2)
    return out


def pool(workers):
    from concurrent.futures import ProcessPoolExecutor
    from diagnostics.flowsim import run as R
    return ProcessPoolExecutor(workers, mp_context=R.MP)


def offline(out, part, workers, sel=None):
    """run the per-request offline jobs of one set; returns the result list (in set order)"""
    out = Path(out)
    sp = jload(out / 'ctxr_split.json')
    T = sp['tokens']
    paths = dict(sources=str(out / 'ctxr_sources.json'), cluster=str(out / 'ctxr_cluster.json'),
                 split=str(out / 'ctxr_split.json'), tabs=str(out / 'tabs'))
    shas = {k: sha256_file(v) for k, v in paths.items() if k != 'tabs'}
    src = jload(paths['sources'])
    if src['split_sha256'] != shas['split'] or src['cluster_sha256'] != shas['cluster']:
        raise SystemExit('ctxr_sources.json was made from another split / cluster file')
    (out / 'tabs').mkdir(exist_ok=True)
    rf = res(sp['pbct']) / 'pbct_routes.npz'
    qs = sp['sets'][part]
    if part in ('EVAL', 'UNSEEN'):
        by = {q['pbct_idx']: q['i'] for q in sp['reqs']}
        qs = [dict(q, i=by[q['pbct_idx']]) for q in qs]
    with np.load(rf) as z:
        R_, PC_, PL_ = z['r'], z['pc'], z['plen']                    # each npz key read once
        jobs = [(part, q, np.array(R_[q['pbct_idx']]), np.array(PC_[q['pbct_idx']]).astype(np.int64),
                 int(PL_[q['pbct_idx']]), T, paths, shas, sel) for q in qs]
        del R_, PC_
    order = sorted(range(len(jobs)), key=lambda j: -len(req_pairs(jobs[j][1], part, {str(k): 0 for k in KS}, sp['config'])))
    t0 = time.time()
    res_ = [None] * len(jobs)
    with pool(workers) as ex:
        for j, r in zip(order, ex.map(_offline_job, [jobs[j] for j in order], chunksize=1)):
            res_[j] = r
    log(f'{part}: {len(jobs)} requests, {time.time() - t0:.0f} s, {np.mean([r["sec"] for r in res_]):.1f} s per request '
        f'per worker')
    return res_, round(time.time() - t0, 1), shas


def cmd_tune(a):
    out = Path(a.out)
    rr, sec, shas = offline(out, 'TUNE', a.workers)
    sp = jload(out / 'ctxr_split.json')
    tu = {q['pbct_idx'] for q in sp['sets']['TUNE']}
    ev = {q['pbct_idx'] for q in sp['sets']['EVAL'] + sp['sets']['UNSEEN']}
    if {r['pbct_idx'] for r in rr} != tu or tu & ev:
        raise SystemExit('tune: request set is not TUNE or overlaps EVAL / UNSEEN')
    jdump(dict(reqs=rr, sec=sec, inputs=shas, taus=[str(t) for t in TAUS], lams=list(LAMS), workers=a.workers,
               tokens=sp['tokens']), out / 'ctxr_tune.json')


# ───────────────────────── stage: select (TUNE only) ─────────────────────────
def select_from(tune, sp):
    """prereg rule: (tau, lam) of SOFT = argmin over the grid of the summed buckets-0-2 log loss of the TUNE requests
    (ties: larger lam, then smaller tau); SOFT8 the same on its own grid; K = argmin over K of the summed loss of the
    assigned cluster source (ties: smaller K). A1: MIX3 (E6) of held-out type h uses (tau3_h, lam3_h) = the same rule
    on the mix3 grid (3 other types + Q<t>, i.e. own type absent) of the TUNE requests of types != h; SOFTU (UNSEEN)
    uses (tauU, lamU) from the mix3 grid of every TUNE request; MIX2 (leave-family-out) uses (tauF, lamF) from the
    mix3 grid of the TUNE requests outside the mmlu family."""
    tu = sorted(q['pbct_idx'] for q in sp['sets']['TUNE'])
    if sorted(r['pbct_idx'] for r in tune['reqs']) != tu:
        raise SystemExit('select: tune results are not the TUNE set')
    if set(tu) & {q['pbct_idx'] for q in sp['sets']['EVAL'] + sp['sets']['UNSEEN']}:
        raise SystemExit('select: TUNE overlaps EVAL / UNSEEN')
    out = dict(rule='argmin summed buckets-0-2 log loss on TUNE; ties: larger lam, smaller tau / smaller K; '
                    'A1: tau3_h / lam3_h on the mix3 grid of TUNE requests of types != h, tauU / lamU on the mix3 grid '
                    'of every TUNE request, tauF / lamF on the mix3 grid of TUNE requests outside the mmlu family',
               n_tune=len(tu))
    # (grid key, tau key, lam key, request filter)
    specs = [('soft_p', 'tau', 'lam', None), ('soft_8', 'tau8', 'lam8', None)] + \
        [('mix3', f'tau3_{h}', f'lam3_{h}', (lambda r, h=h: r['ti'] != h)) for h in range(4)] + \
        [('mix3', 'tauU', 'lamU', None), ('mix3', 'tauF', 'lamF', lambda r: r['ti'] not in FAMILY)]
    for key, tk, lk, keep in specs:
        rq = [r for r in tune['reqs'] if keep is None or keep(r)]
        if not rq:
            raise SystemExit(f'select: no TUNE request for {tk}')
        G = np.sum([np.asarray(r['grid'][key])[:, :, 0] for r in rq], 0)
        best = None
        for it in range(len(TAUS)):
            for il in range(len(LAMS)):
                k_ = (G[it, il], -LAMS[il], TAUS[it])
                if best is None or k_ < best[0]:
                    best = (k_, it, il)
        _, it, il = best
        out[tk], out[lk] = TAUS[it], LAMS[il]
        out[f'{tk}_loss'] = float(G[it, il])
        out[f'{tk}_n'] = len(rq)
        if key != 'mix3':
            out[f'{key}_loss'] = float(G[it, il])
            out[f'{key}_grid'] = G.tolist()
    kl = {Kc: sum(r['loss'][f'K{Kc}c{r["clu"][str(Kc)]}']['near'] for r in tune['reqs']) for Kc in KS}
    out['K'] = min(KS, key=lambda Kc: (kl[Kc], Kc))
    out['K_loss'] = {str(k): v for k, v in kl.items()}
    out['tune_sha256'] = None
    return out


def cmd_select(a):
    out = Path(a.out)
    sp = jload(out / 'ctxr_split.json')
    tf = out / 'ctxr_tune.json'
    s = select_from(jload(tf), sp)
    s['tune_sha256'] = sha256_file(tf)
    jdump(s, out / 'ctxr_select.json')
    log(f'select: tau {s["tau"]} lam {s["lam"]}; +8 tau {s["tau8"]} lam {s["lam8"]}; K {s["K"]}; held-out '
        + ', '.join(f'h{h} ({s[f"tau3_{h}"]}, {s[f"lam3_{h}"]})' for h in range(4))
        + f'; unseen ({s["tauU"]}, {s["lamU"]}); family ({s["tauF"]}, {s["lamF"]})')


def sel_json(s):
    return {k: (str(v) if isinstance(v, float) and math.isinf(v) else v) for k, v in s.items()}


def sel_load(d):
    return {k: (math.inf if v == 'inf' else v) for k, v in d.items()}


# ───────────────────────── stage: eval (EVAL + UNSEEN) ─────────────────────────
def cmd_eval(a):
    out = Path(a.out)
    sp = jload(out / 'ctxr_split.json')
    sf = out / 'ctxr_select.json'
    s = jload(sf)
    if s['tune_sha256'] != sha256_file(out / 'ctxr_tune.json'):
        raise SystemExit('ctxr_select.json was not made from the current ctxr_tune.json')
    s = sel_load(s)
    s2 = select_from(jload(out / 'ctxr_tune.json'), sp)
    if any(s2[k] != s[k] for k in SEL_KEYS):
        raise SystemExit('selection does not follow from the tune results')
    sel = {k: s[k] for k in SEL_KEYS}
    allr, secs = [], {}
    for part in ('EVAL', 'UNSEEN'):
        rr, sec, shas = offline(out, part, a.workers, sel)
        allr += rr
        secs[part] = sec
    rr = sorted(allr, key=lambda r: r['i'])
    if [r['i'] for r in rr] != [q['i'] for q in sp['reqs']]:
        raise SystemExit('eval: results do not cover the sim split')
    gx = [(r['i'], r['gx_ndiff']) for r in rr if r['gx_ndiff']]
    doc = dict(reqs=rr, sec=secs, gx_bad=gx, inputs=shas, select=sel_json(sel), select_sha256=sha256_file(sf),
               tokens=sp['tokens'], dry=dry(), workers=a.workers)
    jdump(doc, out / 'ctxr_eval.json')
    # the sim manifest: per request and role the stored table (file, sha1) and the weights the sim recomputes
    cl = jload(out / 'ctxr_cluster.json')
    tab = dict(reqs=sp['reqs'], select=sel_json(sel), split_sha256=sha256_file(out / 'ctxr_split.json'),
               routes_file_sha256=sp['routes_file_sha256'], centroids=sp['centroids'],
               centroids_sha256=sp['centroids_sha256'], clusters=cl['clusters'], clusters_sha256=cl['clusters_sha256'],
               kept={str(Kc): cl['K'][str(Kc)]['kept'] for Kc in KS}, eval_sha256=sha256_file(out / 'ctxr_eval.json'),
               tokens=sp['tokens'], base_sha1={str(r['i']): r['sha1']['BASE'] for r in rr},
               tables={str(r['i']): dict(r['tables']) for r in rr},
               w={str(r['i']): dict(r['w'], clu_best=r['clu_best']) for r in rr})
    jdump(tab, out / 'ctxr_tables.json')
    log(f'eval: {len(rr)} requests, GX mismatches {len(gx)}, {secs}')
    if gx:
        raise SystemExit(f'GX FAILED: {gx[:5]}')


# ───────────────────────── simulator hook (run.py: cfg key 'ctxr') ─────────────────────────
SPEC_KEYS = ('role', 'manifest', 'manifest_sha256')
OTHER_HOOKS = CX.OTHER_HOOKS + ('ctxs',)


def check_weights(role, doc, mm, pc, full, T):
    """recompute the row's retrieval weights from the split's routing (prompt counts, decode tokens 0..7) and the
    manifest's centroids; compare with the offline ones (tolerance 1e-9 on soft weights, exact on picks)"""
    if role not in WEIGHTED:
        return None
    sel = sel_load(doc['select'])
    w = doc['w'][str(mm['i'])]
    cen = load_npz_cached(res(doc['centroids']), doc['centroids_sha256'])
    vp = vec(pc)
    cp = cosines(vp, cen['CP'])
    if role == 'SOFT':
        return bool(np.allclose(softw(cp, sel['tau']), w['SOFT'], rtol=0, atol=1e-9))
    if role == 'HARD':
        return int(np.argmax(cp)) == w['HARD']
    if role == 'SOFT8':
        w8 = weights8(pc, full[:N8], min(T, N8ROWS - 1), cen['CK'], sel['tau8'])
        return bool(np.allclose(w8, np.asarray(w['SOFT8'])[:len(w8)], rtol=0, atol=1e-9))
    if role == 'SOFTU':
        return bool(np.allclose(softw(cp, sel['tauU']), w['SOFTU'], rtol=0, atol=1e-9))
    if role == 'MIX3':
        oth = [s for s in range(4) if s != mm['ti']]
        return oth == w['MIX3_types'] and bool(np.allclose(softw(cosines(vp, cen['CP'][oth]), sel[f'tau3_{mm["ti"]}']),
                                                           w['MIX3'], rtol=0, atol=1e-9))
    if role == 'HARD3':
        oth = [s for s in range(4) if s != mm['ti']]
        return oth[int(np.argmax(cosines(vp, cen['CP'][oth])))] == w['HARD3']
    if role == 'CLU':
        kb = int(sel['K'])
        cc = load_npz_cached(res(doc['clusters']), doc['clusters_sha256'])[f'K{kb}']
        kept = doc['kept'][str(kb)]
        return kept[int(np.argmax(cosines(vp, cc)))] == w['clu_best']
    raise ValueError(role)


def swap(stats, spec, cfg_, i):
    """replace BASE's PassStats table by the stored ctxr table of request i and the row's role (in place)"""
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim import run as R
    bad = [k for k in spec if k not in SPEC_KEYS]
    if bad or spec.get('role') not in EVAL_ROLES + UNSEEN_ROLES:
        raise ValueError(f'ctxr spec: {spec}')
    if not isinstance(stats, PassStats) or stats.mode != 'erd-pbce' or cfg_.get('stats') != 'erd-pbce':
        raise ValueError(f'ctxr: BASE (stats erd-pbce PassStats) only, got {type(stats).__name__}')
    if any(k in cfg_ for k in OTHER_HOOKS) or cfg_.get('prompt', 128) != 128:
        raise ValueError('ctxr: BASE + ctxr only')
    if cfg_.get('split') != 'ctxs':
        raise ValueError(f'ctxr: split ctxs (the ctxr split file) only, got {cfg_.get("split")}')
    doc = load_json_cached(spec['manifest'], spec['manifest_sha256'])
    mm = doc['reqs'][i]
    gm = R.G['ctxs_meta'][i]
    if mm['i'] != i or gm['pbct_idx'] != mm['pbct_idx'] or gm['route_sig'] != mm['route_sig']:
        raise RuntimeError(f'ctxr: request {i} of the loaded split is not the manifest\'s')
    full = np.asarray(R.G['ctxs'][i])
    pc = np.asarray(R.G['ctxs_prompt'][i]).astype(np.int64)
    plen = int(pc[0].sum() // K)
    if plen != mm['plen'] or route_sig(full, pc, plen) != mm['route_sig']:
        raise RuntimeError(f'ctxr: routing / prompt of request {i} is not pbct request {mm["pbct_idx"]}')
    T = cfg_.get('tokens', 128)
    if T != doc['tokens']:
        raise ValueError(f'ctxr: tables were made for {doc["tokens"]} tokens, row has {T}')
    r = stats.routes
    if r is None or not np.array_equal(r, full[:T]):
        raise RuntimeError(f'ctxr: the PassStats routing is not request {i}\'s')
    role = spec['role']
    ent = doc['tables'][str(i)].get(role)
    if ent is None:
        raise RuntimeError(f'ctxr: no {role} table for request {i} ({mm["part"]})')
    t0 = time.perf_counter()
    new = np.load(res(ent['file']))
    if new.dtype != np.float32 or new.shape != stats.tab.shape or table_sha1(new) != ent['sha1']:
        raise RuntimeError(f'ctxr: stored table {ent["file"]} is not the offline one')
    base = stats.tab.copy()
    w_ok = check_weights(role, doc, mm, pc, full, T)
    stats.tab = np.ascontiguousarray(new)
    stats.ctxr_prov = dict(role=role, src=ent['src'], req=int(i), pbct_idx=mm['pbct_idx'], type=mm['type'],
                           part=mm['part'], sha1=table_sha1(stats.tab), base_sha1=table_sha1(base),
                           nchanged=int((stats.tab != base).sum()), w_ok=w_ok, sec=round(time.perf_counter() - t0, 3),
                           manifest=spec['manifest_sha256'][:16])
    return stats


def provenance(stats):
    p = dict(getattr(stats, 'ctxr_prov', None) or {})
    p['reached'] = bool(p) and table_sha1(stats.tab) == p.get('sha1')
    return p


# ───────────────────────── timing probe (manual) ─────────────────────────
def _probe_tab(args):
    r, pc, plen, pairs, reg_path = args
    reg = load_json_cached(reg_path)['sources']
    t0 = time.perf_counter()
    logits(r, pc, plen, pairs, reg)
    return time.perf_counter() - t0


def _probe_base(job):
    from diagnostics.flowsim import run as R
    if not R.G:
        R.init()
    t0 = time.perf_counter()
    R.run_one(job)
    return time.perf_counter() - t0


def cmd_probe(a):
    """(1) table pairs under full concurrency on test positions 150..163 (pbct sources only); (2) BASE sim rows on
    validation (= a ctxr row minus a table load); writes <out>/ctxr_probe.json. Fit timing: probe_fit (shell)."""
    from diagnostics.flowsim import pbct
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pdir = pbct_dir()
    reg = {nm: pbct_entry(nm, pdir) for nm in ['T0', 'T1', 'T2', 'T3', 'P', 'X']}
    rp = out / 'probe_registry.json'
    jdump(dict(sources=reg), rp)
    with np.load(pdir / 'pbct_routes.npz') as z:
        meta = json.loads(str(z['meta']))
        idx = [k for t in TYPES for k in test_positions(meta, t, PROBE_POS)]
        pairs5 = [(f'T{s}', [f'T{s}']) for s in range(4)] + [('P', ['P'])]
        R_, PC_, PL_ = z['r'], z['pc'], z['plen']
        jobs = [(np.array(R_[k]), np.array(PC_[k]).astype(np.int64), int(PL_[k]), pairs5, str(rp))
                for k in idx][:a.workers]
        del R_, PC_
    t0 = time.time()
    with pool(a.workers) as ex:
        tt = list(ex.map(_probe_tab, jobs, chunksize=1))
    wall_tab = time.time() - t0
    # single process: one pair, and the TUNE grid cost of one request
    r, pc, plen = jobs[0][0], jobs[0][1], jobs[0][2]
    t1 = time.perf_counter()
    Z = logits(r, pc, plen, pairs5, reg)
    one5 = time.perf_counter() - t1
    lossf = Loss(r)
    t1 = time.perf_counter()
    for _ in range(10):
        lossf(sig32(mixz([Z[f'T{s}'] for s in range(4)], softw(np.arange(4.), 3.), Z['P'], .3)))
    grid_pt = (time.perf_counter() - t1) / 10
    from diagnostics.flowsim import ctxs_grids as CG
    rows = []
    for k in range(a.workers):
        c_ = CG.base(636 if k % 2 else 821)
        c_.pop('split')
        c_.update(split='validation', name=f'CRPROBE {k}')
        rows.append((k % 64, c_))
    t0 = time.time()
    with pool(a.workers) as ex:
        ts = list(ex.map(_probe_base, rows, chunksize=1))
    wall_sim = time.time() - t0
    doc = dict(pairs_per_job=5, table_job_sec=tt, table_pair_sec_mean=float(np.mean(tt) / 5), wall_tab=wall_tab,
               single_5pairs_sec=one5, grid_point_sec=grid_pt, sim_sec=ts, sim_sec_mean=float(np.mean(ts)),
               sim_sec_max=float(np.max(ts)), wall_sim=wall_sim, workers=a.workers,
               load=os.getloadavg() if hasattr(os, 'getloadavg') else None)
    jdump(doc, out / 'ctxr_probe.json')
    print(json.dumps({k: v for k, v in doc.items() if k not in ('table_job_sec', 'sim_sec')}, indent=1))


def cmd_probe_plan(a):
    """a fit plan of seeded random FIT subsets (sizes 480, 240 x 4, 120) for timing concurrent fits (not clusters:
    no real-data outcome is computed); writes <out>/ctxr_cluster.json + ctxr_split.json in a scratch out"""
    out = Path(a.out)
    sp = make_split(out, dict(CFG_REAL))
    fitl = [q['pbct_idx'] for q in sp['sets']['FIT']]
    rng = np.random.default_rng([SEED, 99])
    plan = {}
    for j, n in enumerate((480, 240, 240, 240, 240, 120)):
        plan[f'Z{j}'] = dict(kind='Z', type='probe', idx=sorted(rng.choice(fitl, n, replace=False).tolist()))
    jdump(dict(plan=plan, plan_order=sorted(plan, key=lambda s: (-len(plan[s]['idx']), s)), K={}), out / 'ctxr_cluster.json')
    print(' '.join(sorted(plan, key=lambda s: (-len(plan[s]['idx']), s))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['split', 'ident', 'cluster', 'fit', 'fitcheck', 'tune', 'select', 'eval', 'probe',
                                    'probe_plan', 'plan_order'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--only', default=None)
    a = ap.parse_args()
    a.out = os.path.abspath(str(a.out or odir()))         # files are recorded relative to HERE when under it
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.cmd == 'plan_order':
        print(' '.join(jload(Path(a.out) / 'ctxr_cluster.json')['plan_order']))
        return
    dict(split=cmd_split, ident=cmd_ident, cluster=cmd_cluster, fit=cmd_fit, fitcheck=cmd_fitcheck, tune=cmd_tune,
         select=cmd_select, eval=cmd_eval, probe=cmd_probe, probe_plan=cmd_probe_plan)[a.cmd](a)


if __name__ == '__main__':
    main()
