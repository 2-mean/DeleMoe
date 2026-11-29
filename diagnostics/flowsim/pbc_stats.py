# -*- coding: utf-8 -*-
"""PbC statistics (Patterns behind Chaos, arXiv 2510.05497v5) as eviction features: validity gates, trace test,
EXL names for the simulator (2026-10-13). The `prereg` command records the configuration for a run.

Sets (routes_v2): F = cal 64-255 + val2 + val odd (384, the grul1/gru3/grulc* training set), two folds interleaved
within each benchmark; cal 0-63 = names for p3cal and the stacking diagnostic; val even = test (descriptive);
val3 (data/routes_v3.npz, if present) = confirmatory replication; hold unused.

Tables per fold (decode only, pooled over requests): popularity p_m[e]; next-token counts N_m (all 8x8 pairs t->t+1)
and T_m = (N + 16 p[j]) / (n + 16); its diagonal; prefill share (same request); pbc-E extensions D^(w) (hazard-shrunk
lag/age diagonal), X^(w), R^(w) for windows w = lag 1..6 and within 2, 4; K26 = top-26 of the raw T rows.
Features of page (m, e) at anchor a (last use t*, gap Delta = a - t*, bucket b in {0, 1, 2-3, 4-7, >=8 or never}) use
S_{t,m} for t <= a only (gate V1 checks this by permuting the future). Models: IRLS logistic per (bucket, target),
natural class rate, bucket >= 2 uniformly subsampled; cross-fit (tables A -> model trained on fold B, and back),
bagged at test/names time: pi = sigmoid((logit M_A(feat_A) + logit M_B(feat_B)) / 2).

  python -m diagnostics.flowsim.pbc_stats prereg --stamp 2026-10-14T09:00+09:00
  python -m diagnostics.flowsim.pbc_stats gates  --workers 56          (V1-V5; computes and caches the tables)
  python -m diagnostics.flowsim.pbc_stats trace  --workers 56          (rows, populations, bootstrap, stacking, curve)
  python -m diagnostics.flowsim.pbc_stats names  --workers 56 [--pbce] [--p3cal] [--val_all]
  python -m diagnostics.flowsim.pbc_stats all    --workers 56          (gates -> trace [-> pbcL if triggered] -> names;
                                                                        refuses to start without a stamped prereg)
  python -m diagnostics.flowsim.pbc_stats pbcl   --workers 56 --corpus data/corpus   (pbcL alone)
  python -m diagnostics.flowsim.pbc_stats all --smoke --workers 4      (tiny run into out/pbc_smoke/)
Outputs: <out>/pbc_trace.json, <out>/pbc_tables.md, <out>/pbc_models.json, <out>/pbc_stats.log,
data/extl_{pbcp,b1lp,b3l[,pbce]}/{val,cal,val3}_<i>.npy (uint8 [128 u, 12 g, 6 w, 94, 8]); with --val_all the
in-sample val odd names go to data/extl_<name>_insample/ only.
numpy only; all heavy steps run per request in a process pool (tables are shared as .npy memmaps in <work>).
"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # one BLAS thread per worker process

import argparse
import datetime
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import L, X, K
from diagnostics.flowsim import predict30b as P30
from diagnostics.flowsim import spec_metric as SM
from diagnostics.flowsim import stats as ST
from diagnostics.flowsim.build_routes import allocate
from diagnostics.flowsim.synth_names import masks
from diagnostics.flowsim import model_cfg as MC       # 2026-10-17 (M30 stage 2): FLOWSIM_MODEL; unset = 235B as before

HERE = Path(__file__).resolve().parent
P = L * X
T_DEC = 128
NG = (L - 1) // 8 + 1                       # 12 EXL groups of 8 layers
J = 6
WARM = ST.WARM
SEED = 20261013
# fixed before the run (prereg): shrinkage, decay, cap
BETA_T, BETA_D, BETA_H, BETA_R, PF_A, DECAY = 16., 20., 200., 16., 8., 16.
TOPN = int(np.ceil(0.2 * X))                # 26, the released code's n
EW_A = .7
L2 = 1e-3
CAP = 20_000_000
NB = 8192                                   # pooled-AUC histogram bins over logit [-16, 16]
PG = (0.051, 0.0218, 1.345)                 # 821 two-branch fit: gain (pt) = a MI_cur + b MI_stale + c
REF_V2 = dict(C=0.7356, ageing=0.6771)
REF_V3 = dict(mi_cache=144.8, mi_cur=54.3, mi_stale=90.5)
# windows: lag k = 1[e in S_{a+k}], within h = 1[e in S_{a+1..a+h}] (within 1 = lag 1)
WINDOWS = [('lag', k) for k in range(1, 7)] + [('win', 2), ('win', 4)]
WN = ['k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'h2', 'h4']
SPAN = [1, 2, 3, 4, 5, 6, 2, 4]
NW = len(WINDOWS)
HS = (1, 2, 4)
H_WI = {1: 0, 2: 6, 4: 7}
POPS = ('CSR', 'SL', 'A23')                 # buckets 0, 1, 2
POPN = {'CSR': 'C∪SR (Δ=0)', 'SL': 'SL (Δ=1)', 'A23': 'A23 (Δ=2–3)'}
LUT = np.array([0, 1, 2, 2, 3, 3, 3, 3, 4], np.int8)
LAY = np.arange(L)
PIDX = np.arange(P)
ABINS = (1, 8, 32)                          # anchor bins [1, 8), [8, 32), [32, T-5]

BASE = ['b1', 'b2', 'cnt8', 'ew', 'p', 'rate', 'ldelta', 'early', 'ddiag', 'x', 'pf0', 'pf0d', 'k26', 'logp']
B3 = [f'f{j}' for j in range(1, 10)]        # stats.feats columns 1..9 (erd's features without the constant)
EXTC = [f'{c}_{w}' for w in WN for c in ('lD', 'xw', 'rx')]
COLS = BASE + B3 + EXTC
GCOLS = ['g1', 'g2', 'g3', 'g4']            # stacking: grul1 named at lags 1..4, earliest group that knows m (spec)
GNCOLS = ['n1', 'n2', 'n3', 'n4']           # bound: group m//8 (no within-token look-ahead, but without S_{a,m})
COLS_ST = COLS + GCOLS + GNCOLS
CI = {c: j for j, c in enumerate(COLS_ST)}
NCOL = len(COLS)
F0 = ['b1', 'b2', 'cnt8', 'ew', 'p']
F0P = F0 + ['rate', 'ldelta', 'early']
PBCP = F0P + ['ddiag', 'x', 'pf0', 'pf0d']
TRACE_MODELS = ['B1L', 'B1L+', 'B3L', 'pbcP', 'pbcE', 'loo_ddiag', 'loo_x', 'loo_pf0', 'tables']
NAME_MODELS = ['B1L+', 'B3L', 'pbcP', 'pbcE']
STACK_MODELS = ['stack', 'stack+', 'stackT', 'stackT+', 'stackN', 'stackN+']
EVAL = ['R', 'B1', 'B1L', 'B1L+', 'B2', 'B3L', 'P0', 'pbcP', 'pbcE', 'loo_ddiag', 'loo_x', 'loo_pf0', 'tables'] + STACK_MODELS
LABEL = {'R': 'R (−Δ)', 'B1': 'B1 (gate)', 'B1L': 'B1L', 'B1L+': 'B1L+', 'B2': 'B2 (erd shipped)', 'B3L': 'B3L',
         'P0': 'P0 (K26)', 'pbcP': 'pbc-P', 'pbcE': 'pbc-E', 'loo_ddiag': 'pbc-P −Ddiag', 'loo_x': 'pbc-P −X',
         'loo_pf0': 'pbc-P −Pf0', 'tables': 'tables only', 'stack': 'F0+grul1', 'stack+': 'F0+grul1+pbc-P cols',
         'stackT': 'F0⁺+grul1', 'stackT+': 'F0⁺+grul1+tables', 'stackN': 'F0+grul1 (γ=m//8)',
         'stackN+': 'F0+grul1 (γ=m//8)+pbc-P cols'}
OURS = {'pbcp': 'pbcP', 'b1lp': 'B1L+', 'b3l': 'B3L', 'pbce': 'pbcE'}       # names dir -> model
EXISTING = ['kappa0', 'logit1', 'gru3', 'grul1', 'grulc4']
NAME_ROWS = EXISTING + ['b1lp', 'b3l', 'pbcp', 'pbce', 'p0']
NLABEL = {'b1lp': 'B1L+', 'b3l': 'B3L', 'pbcp': 'pbc-P', 'pbce': 'pbc-E', 'p0': 'P0 (K26)'}
EDGES = (8, 32, 93, 188, 282)
CODE_VERSION = '2026-10-14a'                # bump when count / derive / feature code changes (cache signatures)
NEED_WORK_GB, NEED_WORK_KEEP_GB, NEED_DATA_GB = 22., 36., 6.   # free-disk floors checked at start (full run)


def code_sig():
    """signature of every constant and column layout the counts, tables and features depend on"""
    return hashlib.sha1(json.dumps([CODE_VERSION, BETA_T, BETA_D, BETA_H, BETA_R, PF_A, DECAY, TOPN, EW_A, COLS_ST,
                                    LUT.tolist(), WN, SPAN]).encode()).hexdigest()[:16]


def model_cols(name, wi):
    if name == 'B1L':
        return F0
    if name == 'B1L+':
        return F0P
    if name == 'B3L':
        return B3
    if name == 'pbcP':
        return PBCP
    if name == 'pbcE':
        return PBCP + [f'lD_{WN[wi]}', f'rx_{WN[wi]}'] + ([f'xw_{WN[wi]}'] if wi != 0 else [])
    if name == 'loo_ddiag':
        return [c for c in PBCP if c != 'ddiag']
    if name == 'loo_x':
        return [c for c in PBCP if c != 'x']
    if name == 'loo_pf0':
        return [c for c in PBCP if c not in ('pf0', 'pf0d')]
    if name == 'tables':
        return ['ddiag', 'x', 'pf0', 'pf0d', 'logp']
    if name == 'stack':
        return F0 + GCOLS
    if name == 'stack+':
        return F0 + GCOLS + ['rate', 'ldelta', 'early', 'ddiag', 'x', 'pf0', 'pf0d']
    if name == 'stackT':
        return F0P + GCOLS
    if name == 'stackT+':
        return F0P + GCOLS + ['ddiag', 'x', 'pf0', 'pf0d']
    if name == 'stackN':
        return F0 + GNCOLS
    if name == 'stackN+':
        return F0 + GNCOLS + ['rate', 'ldelta', 'early', 'ddiag', 'x', 'pf0', 'pf0d']
    raise KeyError(name)


def fit_plan(kind):
    """[(bucket, window index, models)]"""
    plan = []
    if kind == 'main':
        for b in range(5):
            for wi in range(NW):
                ms = set()
                if b <= 2 and wi in H_WI.values():
                    ms |= set(TRACE_MODELS)
                if wi <= 5:
                    ms |= set(NAME_MODELS)
                if ms:
                    plan.append((b, wi, sorted(ms)))
    elif kind == 'lc':
        plan = [(b, 0, ['B1L+', 'pbcP']) for b in (0, 1)]
    elif kind == 'stack':
        plan = [(b, wi, STACK_MODELS) for b in range(3) for wi in H_WI.values()]
    return plan


# ───────────────────────────── logging / io ─────────────────────────────
class Log:
    t0 = time.time()
    path = None


def log(*a):
    s = f'[{time.time() - Log.t0:8.1f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    if Log.path is not None:
        with open(Log.path, 'a', encoding='utf-8') as f:
            f.write(s + '\n')


def jdump(o):
    def conv(v):
        if isinstance(v, (np.floating,)):
            return float(v)
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, (np.bool_,)):
            return bool(v)
        raise TypeError(type(v))
    return json.dumps(o, indent=1, default=conv, ensure_ascii=False)


def ctx():
    # forkserver on Linux (run.py: plain fork after a pool can hand children a held lock), spawn elsewhere
    return multiprocessing.get_context('forkserver') if sys.platform.startswith('linux') else multiprocessing.get_context()


def key_str(k):
    return f'{k[0]}:{k[1]}'


# ───────────────────────────── data and sets ─────────────────────────────
class Data:
    def __init__(self):
        if not MC.IS_DEFAULT:              # 2026-10-17 (M30 stage 2): the model's own file (data/m30/routes_m30.npz)
            self._init_m30()
            return
        z = np.load(HERE / 'data/routes_v2.npz')
        self.r, self.pc, self.plen, self.bench = {}, {}, {}, {}
        meta = json.loads(str(z['meta']))
        if not {'cal', 'val', 'val2', 'hold'} <= set(meta):
            raise SystemExit(f'routes_v2.npz meta has {sorted(meta)}; expected cal, val, val2, hold')
        for k in ('cal', 'val', 'val2'):
            self.r[k], self.pc[k], self.plen[k] = z[k], z[k + '_prompt'], z[k + '_plen']
            for i, m in enumerate(meta[k]):
                self.bench[(k, i)] = m['benchmark']
        self.meta2 = meta
        self.val3 = False
        self.val3_check = None
        self.hash3 = set()
        p3 = HERE / 'data/routes_v3.npz'
        if p3.exists():
            self.load_val3(p3)

    def load_val3(self, p3):
        """val3 must be the build_routes --v3 file: keys val3/_prompt/_plen/meta, one meta row per request, and zero
        shared canonical_hash / request_id with every routes_v2 set (cal, val, val2, hold); anything else stops"""
        z3 = np.load(p3)
        need = {'val3', 'val3_prompt', 'val3_plen', 'meta'}
        if not need <= set(z3.files):
            raise SystemExit(f'{p3}: keys {sorted(z3.files)} lack {sorted(need - set(z3.files))} (not a build_routes '
                             f'--v3 file)')
        m3 = json.loads(str(z3['meta']))
        if 'val3' not in m3:
            raise SystemExit(f'{p3}: meta has no val3 rows')
        m3 = m3['val3']
        r3 = z3['val3']
        if not (len(m3) == r3.shape[0] == z3['val3_prompt'].shape[0] == z3['val3_plen'].shape[0]):
            raise SystemExit(f'{p3}: {len(m3)} meta rows vs arrays {r3.shape[0]}')
        h3 = {m['canonical_hash'] for m in m3}
        i3 = {m['request_id'] for m in m3}
        if len(h3) != len(m3) or len(i3) != len(m3):
            raise SystemExit(f'{p3}: duplicate hashes / request_ids inside val3')
        shared = {}
        for k in ('cal', 'val', 'val2', 'hold'):
            hk = {m['canonical_hash'] for m in self.meta2[k]}
            ik = {m['request_id'] for m in self.meta2[k]}
            shared[k] = dict(hash=len(h3 & hk), request_id=len(i3 & ik))
        if any(v['hash'] or v['request_id'] for v in shared.values()):
            raise SystemExit(f'{p3}: val3 overlaps routes_v2 sets {shared} — not a confirmatory set')
        self.r['val3'], self.pc['val3'], self.plen['val3'] = r3, z3['val3_prompt'], z3['val3_plen']
        for i, m in enumerate(m3):
            self.bench[('val3', i)] = m['benchmark']
        self.val3 = True
        self.hash3 = h3
        self.val3_check = dict(n=len(m3), shared_with_routes_v2=shared,
                               md5=hashlib.md5(p3.read_bytes()).hexdigest())

    def req(self, key):
        s, i = key
        return self.r[s][i], self.pc[s][i], int(self.plen[s][i])

    def _init_m30(self):
        """2026-10-17 (M30 stage 2): Qwen3-30B-A3B (model_cfg PATHS['routes']): keys cal (0-31 calibration / analysis,
        32-159 training), hold, val (evaluation); benchmark = the MMLU subject; no val2 / val3"""
        p = MC.PATHS['routes']
        z = np.load(p)
        self.r, self.pc, self.plen, self.bench = {}, {}, {}, {}
        meta = json.loads(str(z['meta']))
        info = json.loads(str(z['info']))
        if info.get('model') != MC.MODEL or not {'cal', 'val', 'hold'} <= set(meta):
            raise SystemExit(f'{p}: model {info.get("model")} / sets {sorted(meta)} (want {MC.MODEL}, cal / val / hold)')
        for k in ('cal', 'val', 'hold'):
            self.r[k], self.pc[k], self.plen[k] = z[k], z[k + '_prompt'], z[k + '_plen']
            if self.r[k].shape[2] != L:
                raise SystemExit(f'{p}: {k} has {self.r[k].shape[2]} layers, the engine {L}')
            for i, m in enumerate(meta[k]):
                self.bench[(k, i)] = m['benchmark']
        self.meta2 = meta
        self.val3 = False
        self.val3_check = None
        self.hash3 = set()


def strat_sub(keys, bench, n, seed):
    """stratified (by benchmark, largest remainder, >= 1 each) subsample of keys, kept in key order"""
    strata = defaultdict(list)
    for k in keys:
        strata[bench[k]].append(k)
    alloc = allocate(strata, n)
    rng = np.random.default_rng(seed)
    pick = set()
    for b in sorted(strata):
        idx = rng.choice(len(strata[b]), alloc[b], replace=False)
        pick |= {strata[b][j] for j in idx}
    return [k for k in keys if k in pick]


def split_folds(keys, bench):
    """two folds interleaved within each benchmark (in key order); the alternation continues across benchmarks so
    the fold sizes differ by at most 1"""
    by = defaultdict(list)
    for k in keys:
        by[bench[k]].append(k)
    A, B, nxt = [], [], 0
    for b in sorted(by):
        for k in by[b]:
            (A if nxt == 0 else B).append(k)
            nxt ^= 1
    return [k for k in keys if k in set(A)], [k for k in keys if k in set(B)]


def make_sets(D, smoke):
    if not MC.IS_DEFAULT:                  # 2026-10-17 (M30 stage 2)
        return make_sets_m30(D, smoke)
    F = [('cal', i) for i in range(64, 256)] + [('val2', i) for i in range(128)] + [('val', i) for i in range(1, 128, 2)]
    S = dict(F=F)
    if smoke:
        S['F'] = strat_sub(F, D.bench, 12, SEED)
    S['A'], S['B'] = split_folds(S['F'], D.bench)
    S['test'] = [('val', i) for i in range(0, 128, 2)][:4 if smoke else 64]
    S['cal64'] = [('cal', i) for i in range(64)][:4 if smoke else 64]
    S['names_cal'] = S['cal64'][:2] if smoke else S['cal64']
    S['names_val'] = S['test'][:2] if smoke else S['test']
    S['val3'] = [('val3', i) for i in range(D.r['val3'].shape[0])] if D.val3 else []
    if smoke and S['val3']:
        S['val3'] = S['val3'][:2]
    S['lc'] = {}
    for n in ((4, 8) if smoke else (96, 192)):
        sub = strat_sub(S['F'], D.bench, n, SEED + n)
        a, b = split_folds(sub, D.bench)
        S['lc'][n] = dict(keys=sub, A=a, B=b)
    return S


def make_sets_m30(D, smoke):
    """2026-10-17 (M30 stage 2; M30_DESIGN 4): F = training cal 32-159 (two folds interleaved within each subject, as
    235B); test = the calibration / analysis requests cal 0-31 (descriptive AUC and the discrimination gate; the
    evaluation set val is never read before the grid); learning curve 32 / 64 of F. No names, no val3."""
    F = list(MC.KEYS30['F'])
    S = dict(F=strat_sub(F, D.bench, 8, SEED) if smoke else F)
    S['A'], S['B'] = split_folds(S['F'], D.bench)
    S['test'] = list(MC.KEYS30['cal_a'])[:2 if smoke else 32]
    S['cal64'] = []
    S['names_cal'], S['names_val'], S['val3'] = [], [], []
    S['lc'] = {}
    for n in ((4, 6) if smoke else (32, 64)):
        sub = strat_sub(S['F'], D.bench, n, SEED + n)
        a, b = split_folds(sub, D.bench)
        S['lc'][n] = dict(keys=sub, A=a, B=b)
    return S


# ───────────────────────────── tables ─────────────────────────────
def window_y(M, wi, Tv):
    kind, k = WINDOWS[wi]
    if kind == 'lag':
        return M[k:k + Tv]
    y = M[1:1 + Tv].copy()
    for j in range(2, k + 1):
        y |= M[j:j + Tv]
    return y


def buckets_all(M):
    """bucket [T, P] of every page at every anchor t (history through t)"""
    T = M.shape[0]
    last = np.full(P, -1, np.int64)
    bk = np.empty((T, P), np.int8)
    for t in range(T):
        s = M[t].reshape(P)
        last[s] = t
        used = last >= 0
        bk[t] = np.where(used, LUT[np.minimum(t - last, 8)], 4)
    return bk


def count_job(args):
    keys, rs, amax = args
    f4 = np.float32
    acc = dict(N=np.zeros((NW, L, X, X), f4), RN=np.zeros((NW, L, X, X), f4), RC=np.zeros((NW, L, X, X), f4),
               nrow=np.zeros((NW, L, X)), pwn=np.zeros((NW, L, X)), nval=np.zeros(NW), pc=np.zeros((L, X)), ntok=0.,
               Dn=np.zeros((NW, P, 5)), Dd=np.zeros((NW, P, 5)))
    per = []
    for key, r in zip(keys, rs):
        M = masks(r)
        T = M.shape[0]
        Mf = M.astype(f4)
        acc['pc'] += M.sum(0)
        acc['ntok'] += T
        bk = buckets_all(M)
        nb = np.bincount(bk[1:min(amax, T - 2) + 1].ravel(), minlength=5)
        for wi in range(NW):
            Tv = T - SPAN[wi]
            Y = window_y(M, wi, Tv)
            Yf = Y.astype(f4)
            S = Mf[:Tv]
            St = S.transpose(1, 2, 0)                          # [L, X, Tv]
            acc['N'][wi] += St @ Yf.transpose(1, 0, 2)
            acc['RN'][wi] += St @ (S * Yf).transpose(1, 0, 2)
            acc['RC'][wi] += St @ S.transpose(1, 0, 2)
            acc['nrow'][wi] += S.sum(0)
            acc['pwn'][wi] += Yf.sum(0)
            acc['nval'][wi] += Tv
            idx = (PIDX[None, :] * 5 + bk[:Tv]).ravel()
            acc['Dn'][wi] += np.bincount(idx, weights=Y.reshape(Tv, P).ravel(), minlength=P * 5).reshape(P, 5)
            acc['Dd'][wi] += np.bincount(idx, minlength=P * 5).reshape(P, 5)
        per.append((key, M.sum(0).astype(np.int16), nb))
    return acc, per


def corpus_count_job(args):
    """pbcL: counts over corpus requests read straight from the compact shards (routes are never shipped through the
    pool); the partial counts are saved to `part` (not returned through a pipe)"""
    corpus, items, amax, part = args
    cur, s, rs, bad = None, None, [], []
    for shard, j, h in items:
        if shard != cur:                                     # items are sorted by shard: one shard in memory
            with np.load(Path(corpus) / 'compact' / shard) as z:
                s = {k: z[k] for k in ('token_offsets', 'decode_topk', 'valid_event_mask', 'metadata')}
            cur = shard
        a, b = int(s['token_offsets'][j]), int(s['token_offsets'][j + 1])
        if json.loads(str(s['metadata'][j]))['canonical_hash'] != h:
            raise RuntimeError(f'{shard}[{j}]: canonical_hash differs from splits.json')
        if b - a != T_DEC or not s['valid_event_mask'][a:b].all():
            bad.append(h)
            continue
        rs.append(np.array(s['decode_topk'][a:b]))
    s = None
    acc, _ = count_job((list(range(len(rs))), rs, amax))
    # float32 is exact for these integer counts (< 2^24 per part); the main process sums in float64
    np.savez(part, **{k: np.asarray(v, np.float32) for k, v in acc.items()})
    return part, len(rs), bad


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def derive(acc, d):
    """write the derived tables of one table set to directory d"""
    d.mkdir(parents=True, exist_ok=True)
    ntok = acc['ntok']
    p = np.maximum(acc['pc'], .5) / ntok                     # [L, X], sums to 8; floor half a count
    LT = np.zeros((NW, L, X, X), np.float32)
    LTd = np.zeros((NW, L, X), np.float32)
    LR = np.zeros((NW, L, X, X), np.float32)
    lD = np.zeros((NW, P, 5), np.float32)
    for wi in range(NW):
        tgt = p if WINDOWS[wi][0] == 'lag' else np.maximum(acc['pwn'][wi], .5) / acc['nval'][wi]
        Tw = (acc['N'][wi] + BETA_T * tgt[:, None, :]) / (acc['nrow'][wi][:, :, None] + BETA_T)
        LT[wi] = np.log(Tw / tgt[:, None, :])
        LTd[wi] = np.diagonal(LT[wi], axis1=1, axis2=2)
        Dn = acc['Dn'][wi].reshape(L, X, 5)
        Dd = acc['Dd'][wi].reshape(L, X, 5)
        Hg = Dn.sum((0, 1)) / np.maximum(Dd.sum((0, 1)), 1)              # global hazard [5]
        Hm = (Dn.sum(1) + BETA_H * Hg) / (Dd.sum(1) + BETA_H)            # per-layer hazard [L, 5]
        Dw = (Dn + BETA_D * Hm[:, None, :]) / (Dd + BETA_D)              # [L, X, 5]
        lD[wi] = logit(Dw).reshape(P, 5)
        D0 = Dw[:, :, 0]                                                 # [L, X(e)]
        R = (acc['RN'][wi] + BETA_R * D0[:, None, :]) / (acc['RC'][wi] + BETA_R)
        LR[wi] = np.log(np.clip(R, 1e-6, 1) / np.clip(D0[:, None, :], 1e-6, 1))
    T1 = (acc['N'][0] + BETA_T * p[:, None, :]) / (acc['nrow'][0][:, :, None] + BETA_T)
    ddiag = logit(np.diagonal(T1, axis1=1, axis2=2))
    key = acc['N'][0].astype(np.float64) + p[:, None, :] * 1e-3          # raw counts, ties by popularity
    top = np.argpartition(-key, TOPN - 1, axis=2)[:, :, :TOPN]
    top26 = np.zeros((L, X, X), bool)
    np.put_along_axis(top26, top, True, axis=2)
    np.save(d / 'p.npy', p)
    np.save(d / 'LT.npy', LT)
    np.save(d / 'LTd.npy', LTd)
    np.save(d / 'LR.npy', LR)
    np.save(d / 'lD.npy', lD)
    np.save(d / 'ddiag.npy', ddiag)
    np.save(d / 'top26.npy', top26)
    np.save(d / 'N1.npy', acc['N'][0])
    np.save(d / 'nrow1.npy', acc['nrow'][0])
    diag_mean = np.diagonal(T1, axis1=1, axis2=2)
    return dict(ntok=ntok, diag_by_layer=(acc['N'][0][:, PIDX[:X], PIDX[:X]].sum(1) / np.maximum(acc['nrow'][0].sum(1), 1)).round(4).tolist(),
                T_diag_mean=float(diag_mean.mean()))


TABS = {}


def load_tab(d):
    d = str(d)
    if d not in TABS:
        q = Path(d)
        t = {n: np.load(q / f'{n}.npy', mmap_mode='r') for n in ('LT', 'LR', 'top26')}
        for n in ('p', 'LTd', 'lD', 'ddiag'):
            t[n] = np.load(q / f'{n}.npy')
        t['p_f'] = t['p'].ravel()
        t['logp_f'] = np.log(t['p_f'])
        t['ddiag_f'] = t['ddiag'].ravel()
        t['order_p'] = np.argsort(-t['p'], axis=1, kind='stable')
        TABS[d] = t
    return TABS[d]


def acc_add(a, b):
    if a is None:
        return {k: (v.astype(np.float64) if isinstance(v, np.ndarray) else v) for k, v in b.items()}
    for k, v in b.items():
        a[k] += v
    return a


TAB_FILES = ('p', 'LT', 'LTd', 'LR', 'lD', 'ddiag', 'top26')


def tab_sig(d):
    """content hash of the derived tables in d (what every feature row is computed from)"""
    h = hashlib.sha1()
    for n in TAB_FILES:
        with open(Path(d) / f'{n}.npy', 'rb') as f:
            for blk in iter(lambda: f.read(1 << 24), b''):
                h.update(blk)
    return h.hexdigest()[:16]


def run_tables(name, keys, D, workers, wdir, amax):
    """counts over `keys` -> derived tables in wdir/tab_<name>; returns (acc, per-request decode counts, bucket counts).
    A cache hit reuses only the raw counts (acc.npz) and always re-derives the tables with the current constants."""
    d = wdir / f'tab_{name}'
    sig = hashlib.sha1(json.dumps([key_str(k) for k in keys] + [amax, CODE_VERSION]).encode()).hexdigest()[:16]
    mf = d / 'meta.json'
    if mf.exists() and json.loads(mf.read_text())['sig'] == sig and (d / 'acc.npz').exists():
        z = np.load(d / 'acc.npz')
        # float64 as in a fresh run (the integer counts are exact in the float32 file), so derive is bit-identical
        acc = {k: (z[k].astype(np.float64) if z[k].ndim else float(z[k])) for k in z.files if not k.startswith('per_')}
        mk = json.loads(mf.read_text())['keys']
        per = {k: (z['per_dec'][j], z['per_nb'][j]) for j, k in enumerate(mk)}
        per = {tuple(k.split(':')[0:1]) + (int(k.split(':')[1]),): v for k, v in per.items()}
        summary = derive(acc, d)
        TABS.pop(str(d), None)
        mf.write_text(json.dumps(dict(sig=sig, keys=mk, summary=summary, tabsig=tab_sig(d))))
        log(f'tables {name}: counts cached ({len(keys)} requests), tables re-derived')
        return acc, per, summary
    t0 = time.time()
    nch = max(1, min(workers, -(-len(keys) // 8)))           # >= 8 requests per chunk: fewer 150 MB partials in pipes
    chunks = [keys[j::nch] for j in range(nch)]
    jobs = [(ch, [D.req(k)[0] for k in ch], amax) for ch in chunks if ch]
    acc, per = None, {}
    with ctx().Pool(min(workers, len(jobs))) as pool:
        for a, pr in pool.imap_unordered(count_job, jobs):    # integer counts: the float64 sums are order-free
            acc = acc_add(acc, a)
            for k, dec, nb in pr:
                per[k] = (dec, nb)
    summary = derive(acc, d)
    TABS.pop(str(d), None)
    ks = [key_str(k) for k in keys]
    np.savez(d / 'acc.npz', **{k: np.asarray(v, np.float32) for k, v in acc.items()},
             per_dec=np.stack([per[k][0] for k in keys]), per_nb=np.stack([per[k][1] for k in keys]))
    mf.write_text(json.dumps(dict(sig=sig, keys=ks, summary=summary, tabsig=tab_sig(d))))
    log(f'tables {name}: {len(keys)} requests, {time.time() - t0:.0f}s')
    return acc, per, summary


def derive_sum(name, accs, wdir):
    d = wdir / f'tab_{name}'
    acc = None
    for a in accs:
        acc = acc_add(acc, a)
    summary = derive(acc, d)
    TABS.pop(str(d), None)
    return acc, summary


# ───────────────────────────── history and features ─────────────────────────────
class Hist:
    """decode history of every page through anchor a (advance(s) adds token a + 1)"""

    def __init__(self):
        self.a = -1
        self.last = np.full(P, -1, np.int64)
        self.nuse = np.zeros(P, np.int64)
        self.gsum = np.zeros(P)
        self.gn = np.zeros(P, np.int64)
        self.prev1 = np.zeros(P, bool)
        self.prev2 = np.zeros(P, bool)
        self.ew = np.zeros(P)                 # EWMA 0.7 through a - 1
        self.cnt8 = np.zeros(P, np.int64)     # uses in [a - 8, a - 1]
        self.win = []
        self.s1 = np.zeros(P, bool)           # S_a
        self.s2 = np.zeros(P, bool)           # S_{a-1}

    def advance(self, s):
        a = self.a + 1
        if a >= 1:
            self.ew = EW_A * self.ew + self.s1
            self.win.append(self.s1)
            self.cnt8 += self.s1
            if len(self.win) > 8:
                self.cnt8 -= self.win.pop(0)
        self.prev1 = np.where(s, self.s1, self.prev1)      # 1[e in S_{t*-1}], set at the last use t*
        self.prev2 = np.where(s, self.s2, self.prev2)
        had = s & (self.last >= 0)
        self.gsum[had] += a - self.last[had]
        self.gn[had] += 1
        self.last[s] = a
        self.nuse[s] += 1
        self.s2, self.s1 = self.s1, s
        self.a = a


def walk(M, r, upto, erd=None):
    """THE anchor loop (training rows, test rows, V1 and its wiring check all use it): yields
    (a, H, sa, s, pi_now, pi_post) for a = 0..upto, with H = history through a (S_{t<=a}), sa = S_a [L, 8],
    s = S_a as a page mask; erd (optional, stats.Stats) gives the token-start pi of token a, read before it is
    touched with S_a, exactly as the engine does"""
    H = Hist()
    for a in range(upto + 1):
        s = M[a].reshape(P)
        now = post = None
        if erd is not None:
            now, post = erd.pi(a)
            erd.touch(a, s)
        H.advance(s)
        yield a, H, r[a].astype(np.int64), s, now, post


def pf0_of(pc, plen, tab):
    p = tab['p']
    return np.log(((pc + PF_A * p) / (plen + PF_A)) / p).ravel()


def xrow(LTw, LTdw, sa, own):
    tot = np.asarray(LTw[LAY[:, None], sa, :], np.float64).sum(1)          # [L, X]
    return ((tot - own * LTdw) / (8 - own)).ravel()


def rxrow(LRw, sa):
    blk = np.asarray(LRw[LAY[:, None, None], sa[:, :, None], sa[:, None, :]], np.float64)    # [L, i, e]
    s = (blk.sum(1) - blk[:, np.arange(8), np.arange(8)]) / 7
    out = np.zeros((L, X))
    np.put_along_axis(out, sa, s, axis=1)
    return out.ravel()


def anchor_feats(a, H, sa, tab, pf0, ext=True, b3=True):
    """features [P, NCOL] float32 of every page at anchor a (H = history through a; sa [L, 8] = S_a, None for the
    prefill-only anchor a = -1: F0 (incl. p), X, K26 = 0; Pf0, 1[a<8], B3L's columns kept) and the bucket [P]"""
    F = np.zeros((P, NCOL), np.float32)
    used = H.last >= 0
    delta = np.where(used, a - H.last, a + 1)
    bk = np.where(used, LUT[np.minimum(delta, 8)], 4).astype(np.int8)
    F[:, CI['b1']] = H.prev1
    F[:, CI['b2']] = H.prev2
    F[:, CI['cnt8']] = H.cnt8
    F[:, CI['ew']] = H.ew
    F[:, CI['p']] = tab['p_f'] if sa is not None else 0.      # prefill-only anchor: F0 = 0 (spec), ties by p
    F[:, CI['rate']] = H.nuse / max(a + 1, 1)
    F[:, CI['ldelta']] = np.log1p(delta)
    F[:, CI['early']] = a < 8
    F[:, CI['ddiag']] = np.where(bk == 0, tab['ddiag_f'], 0.)
    F[:, CI['pf0']] = pf0
    F[:, CI['pf0d']] = pf0 * np.exp(-max(a, 0) / DECAY)
    F[:, CI['logp']] = tab['logp_f']
    own = None
    if sa is not None:
        own = np.zeros((L, X))
        np.put_along_axis(own, sa, 1., axis=1)
        F[:, CI['x']] = xrow(tab['LT'][0], tab['LTd'][0], sa, own)
        F[:, CI['k26']] = np.asarray(tab['top26'][LAY[:, None], sa, :]).sum(1).ravel()
    if b3:
        lastx = np.where(used, H.last - WARM, -10 ** 6)
        F[:, CI['f1']:CI['f9'] + 1] = ST.feats(a + 1 - WARM, lastx, H.nuse, H.gsum, H.gn, tab['p_f'])[:, 1:]
    if ext:
        for wi, w in enumerate(WN):
            F[:, CI[f'lD_{w}']] = tab['lD'][wi][PIDX, bk]
            if sa is not None:
                F[:, CI[f'xw_{w}']] = xrow(tab['LT'][wi], tab['LTd'][wi], sa, own)
                F[:, CI[f'rx_{w}']] = rxrow(tab['LR'][wi], sa)
    return F, bk


def pack_labels(M, a, T):
    out = np.zeros(P, np.uint8)
    for wi in range(NW):
        if a + SPAN[wi] > T - 1:
            continue
        kind, k = WINDOWS[wi]
        y = M[a + k] if kind == 'lag' else M[a + 1:a + k + 1].any(0)
        out |= y.reshape(P).astype(np.uint8) << wi
    return out


def grul1_named(nm, a):
    """[P, 8] grul1 names of page (m, e) for token a + k (k = 1..4).
    g1..g4 (spec, "earliest group that knows m"): (u = a, group m//8 + 1, w = k), or (u = a + 1, group 0, w = k - 1)
      for m >= 88. Within-token look-ahead: these rows also know S_{a,m'} for m < m' < 8(m//8 + 1) (up to 7 layers;
      every m' > m for m >= 88), which a C-role decision point (u = a, l) with m < l <= m' has not reached.
    n1..n4 (bound, no look-ahead): (u = a, group m//8, w = k), i.e. anchor a - 1 at lag k + 1 with S_{a, <8(m//8)}
      (strictly before m), so it lacks S_{a,m} itself."""
    out = np.zeros((8, L, X), bool)
    g = LAY // 8 + 1
    ok = g <= NG - 1
    for k in range(1, 5):
        idx = np.zeros((L, K), np.int64)
        idx[ok] = nm[a, g[ok], k, LAY[ok]]
        idx[~ok] = nm[a + 1, 0, k - 1, LAY[~ok]]
        np.put_along_axis(out[k - 1], idx, True, axis=1)
        np.put_along_axis(out[4 + k - 1], nm[a, LAY // 8, k, LAY].astype(np.int64), True, axis=1)
    return out.reshape(8, P).T


# ───────────────────────────── models ─────────────────────────────
WT = {}
EXTRA = {}


def wkey(tag, fold, b, wi, model):
    return f'{tag}|{fold}|{b}|{wi}|{model}'


def apply_model(m, F, bk, b):
    """logits of model m (or None) on rows F whose bucket is b"""
    if m is None:
        return None
    Z = (F[:, m['idx']] - m['mu']) / m['sd']
    return Z @ m['w'][:-1] + m['w'][-1]


def bag_logit(tag, model, wi, FA, FB, bk):
    out = np.full(len(bk), np.nan)
    for b in np.unique(bk):
        sel = np.flatnonzero(bk == b)
        la = apply_model(WT.get(wkey(tag, 'A', int(b), wi, model)), FA[sel], None, b)
        lb = apply_model(WT.get(wkey(tag, 'B', int(b), wi, model)), FB[sel], None, b)
        if la is not None and lb is not None:
            out[sel] = .5 * (la + lb)
    return out


def single_logit(tag, model, wi, F, bk):
    out = np.full(len(bk), np.nan)
    for b in np.unique(bk):
        sel = np.flatnonzero(bk == b)
        m = WT.get(wkey(tag, 'F', int(b), wi, model))
        if m is not None:
            out[sel] = apply_model(m, F[sel], None, b)
    return out


def pool_init(wt, extra):
    wt, extra = dict(wt), dict(extra)
    WT.clear()
    for k, m in wt.items():
        WT[k] = dict(idx=np.asarray(m['idx'], np.int64), mu=np.asarray(m['mu']), sd=np.asarray(m['sd']),
                     w=np.asarray(m['w']))
    EXTRA.clear()
    EXTRA.update(extra)


def fit_job(args):
    """chunked IRLS (= predict30b.fit_logit: standardized columns, intercept last, L2 1e-3 on every weight) of all
    models of one (bucket, window) on the memmapped training rows"""
    fdir, nrow, ncol, cols_all, b, wi, models, it_max = args
    if nrow == 0:
        return {}
    Fm = np.memmap(Path(fdir) / 'X.f32', np.float32, 'r', shape=(nrow, ncol))
    lab = np.memmap(Path(fdir) / 'y.u8', np.uint8, 'r', shape=(nrow,))
    anc = np.memmap(Path(fdir) / 'a.i16', np.int16, 'r', shape=(nrow,))
    amax = T_DEC - 1 - SPAN[wi]
    cix = {c: j for j, c in enumerate(cols_all)}
    specs = {mn: [cix[c] for c in model_cols(mn, wi)] for mn in models}
    union = sorted(set(j for v in specs.values() for j in v))
    upos = {j: q for q, j in enumerate(union)}
    CH = 1 << 18

    def chunks():
        for i0 in range(0, nrow, CH):
            i1 = min(nrow, i0 + CH)
            v = np.asarray(anc[i0:i1]) <= amax
            if not v.any():
                continue
            Xc = np.asarray(Fm[i0:i1][:, union], np.float64)[v]
            y = ((np.asarray(lab[i0:i1]) >> wi) & 1)[v].astype(np.float64)
            yield Xc, y
    n, mu, m2, npos = 0, np.zeros(len(union)), np.zeros(len(union)), 0.
    for Xc, y in chunks():                                   # Chan's merge of chunk means / M2
        nc = len(Xc)
        mc = Xc.mean(0)
        m2c = ((Xc - mc) ** 2).sum(0)
        d = mc - mu
        tot = n + nc
        mu = mu + d * nc / tot
        m2 = m2 + m2c + d ** 2 * n * nc / tot
        n = tot
        npos += y.sum()
    if n == 0:
        return {}
    sd_raw = np.sqrt(m2 / n)
    out, W, done, act = {}, {}, {}, {}
    for mn, idx in specs.items():
        a_ = [j for j in idx if sd_raw[upos[j]] > 1e-7]                # constant columns carry no weight
        act[mn] = a_
        W[mn] = np.zeros(len(a_) + 1)
        done[mn] = False
    its = 0
    for it in range(it_max):
        its = it + 1
        G = {mn: np.zeros(len(act[mn]) + 1) for mn in specs if not done[mn]}
        Hh = {mn: np.zeros((len(act[mn]) + 1,) * 2) for mn in G}
        for Xc, y in chunks():
            for mn in G:
                pj = [upos[j] for j in act[mn]]
                Z = (Xc[:, pj] - mu[pj]) / (sd_raw[pj] + 1e-6)
                w = W[mn]
                z = np.clip(Z @ w[:-1] + w[-1], -30, 30)
                q = 1 / (1 + np.exp(-z))
                r = q - y
                h = q * (1 - q)
                d = len(pj)
                G[mn][:d] += Z.T @ r
                G[mn][d] += r.sum()
                Zh = Z * h[:, None]
                Hh[mn][:d, :d] += Zh.T @ Z
                s = Zh.sum(0)
                Hh[mn][:d, d] += s
                Hh[mn][d, :d] += s
                Hh[mn][d, d] += h.sum()
        for mn in G:
            g = G[mn] + L2 * W[mn]
            Hm = Hh[mn] + L2 * np.eye(len(g))
            step = np.linalg.solve(Hm, g)
            W[mn] = W[mn] - step
            if np.abs(step).max() < 1e-7:
                done[mn] = True
        if all(done.values()):
            break
    for mn in specs:
        pj = [upos[j] for j in act[mn]]
        out[mn] = dict(idx=[CI[cols_all[j]] for j in act[mn]], cols=[cols_all[j] for j in act[mn]],
                       mu=mu[pj].tolist(), sd=(sd_raw[pj] + 1e-6).tolist(), w=W[mn].tolist(), n=int(n),
                       pos_rate=float(npos / n), iters=its, converged=bool(done[mn]))
    return out


# ───────────────────────────── training rows ─────────────────────────────
def extract_job(args):
    """training rows of one request: features from table set `tabdir`, anchors [1, amax], buckets kept with rates
    (uniform, seeded by the request), labels packed (bit wi = window wi; 0 beyond the trace end; rows whose window
    passes the trace end are dropped in fit_job)"""
    key, r, pc, plen, tabdir, rates, amax, ext, b3, gpath, keep_b = args
    nm = np.load(gpath) if gpath else None
    return key, extract_rows(key, r, pc, plen, tabdir, rates, amax, ext, b3, nm, keep_b)


def extract_rows(key, r, pc, plen, tabdir, rates, amax, ext, b3, nm, keep_b, with_q=False):
    """{bucket: (features, packed labels, anchor[, page index])}"""
    tab = load_tab(tabdir)
    M = masks(r)
    T = M.shape[0]
    pf0 = pf0_of(pc, plen, tab)
    rng = np.random.default_rng([SEED, zlib.crc32(key_str(key).encode())])
    out = {b: ([], [], [], []) for b in keep_b}
    for a, H, sa, _, _, _ in walk(M, r, min(amax, T - 2)):
        U = rng.random(P)
        if a < 1:
            continue
        F, bk = anchor_feats(a, H, sa, tab, pf0, ext, b3)
        if nm is not None:
            F = np.concatenate([F, grul1_named(nm, a).astype(np.float32)], 1)
        keep = U < rates[bk]
        lab = pack_labels(M, a, T)
        for b in keep_b:
            sel = np.flatnonzero(keep & (bk == b))
            if len(sel):
                out[b][0].append(F[sel])
                out[b][1].append(lab[sel])
                out[b][2].append(np.full(len(sel), a, np.int16))
                if with_q:
                    out[b][3].append(sel)
    res = {}
    ncol = NCOL + (len(GCOLS) + len(GNCOLS) if nm is not None else 0)
    nv = 4 if with_q else 3
    for b in keep_b:
        if out[b][0]:
            res[b] = tuple(np.concatenate(out[b][j]) for j in range(nv))
        else:
            res[b] = (np.zeros((0, ncol), np.float32), np.zeros(0, np.uint8), np.zeros(0, np.int16),
                      np.zeros(0, np.int64))[:nv]
        out[b] = None
    return res


def bounded_imap(pool, fn, jobs, depth):
    """pool.imap with at most `depth` tasks submitted and not yet consumed (pool.imap has no backpressure: a slow
    consumer would buffer every finished result in the main process); results in job order"""
    from collections import deque
    q = deque()
    for job in jobs:
        q.append(pool.apply_async(fn, (job,)))
        if len(q) >= depth:
            yield q.popleft().get()
    while q:
        yield q.popleft().get()


def build_rows(name, keys, D, tabdir, rates, amax, workers, wdir, ext=True, b3=True, gdir=None, keep_b=range(5)):
    d = wdir / f'feat_{name}'
    keep_b = list(keep_b)
    ncol = NCOL + (len(GCOLS) + len(GNCOLS) if gdir else 0)
    mf = d / 'meta.json'
    # keyed on the table CONTENTS and the feature code, not the table path: a rerun after a table / constant change
    # never reuses rows whose features came from other tables
    sig = hashlib.sha1(json.dumps([key_str(k) for k in keys] + [tab_sig(tabdir), code_sig(), list(map(float, rates)),
                                                                 amax, ext, b3, str(gdir), keep_b]).encode()).hexdigest()[:16]
    if mf.exists() and json.loads(mf.read_text()).get('sig') == sig:
        log(f'rows {name}: cached')
        return json.loads(mf.read_text())['n']
    if d.exists():
        shutil.rmtree(d)
    fs = {}
    for b in keep_b:
        (d / f'b{b}').mkdir(parents=True, exist_ok=True)
        fs[b] = [open(d / f'b{b}' / n, 'wb') for n in ('X.f32', 'y.u8', 'a.i16')]
    n = {b: 0 for b in keep_b}
    t0 = time.time()
    jobs = []
    for k in keys:
        rr, pc, pl = D.req(k)
        gp = str(gdir / f'{k[0]}_{k[1]}.npy') if gdir else None
        jobs.append((k, rr, pc, pl, str(tabdir), rates, amax, ext, b3, gp, keep_b))
    nw = max(1, min(workers, len(jobs)))
    with ctx().Pool(nw) as pool:
        for j, (k, res) in enumerate(bounded_imap(pool, extract_job, jobs, nw + 4)):
            for b, (Fb, yb, ab) in res.items():
                np.ascontiguousarray(Fb, np.float32).tofile(fs[b][0])           # no copy (already float32, C order)
                yb.tofile(fs[b][1])
                ab.tofile(fs[b][2])
                n[b] += len(yb)
            res = None
            if (j + 1) % max(1, len(jobs) // 8) == 0:
                log(f'rows {name}: {j + 1}/{len(jobs)} requests, rows by bucket {n}')
    for b in keep_b:
        for f in fs[b]:
            f.close()
    mf.write_text(json.dumps(dict(sig=sig, n={str(b): v for b, v in n.items()}, ncol=ncol)))
    log(f'rows {name}: done {n} in {time.time() - t0:.0f}s')
    return {str(b): v for b, v in n.items()}


def fit_rows(tag, fold, name, plan, nrows, workers, wdir, stack=False):
    d = wdir / f'feat_{name}'
    cols = COLS_ST if stack else COLS
    jobs = [(str(d / f'b{b}'), int(nrows.get(str(b), 0)), len(cols), cols, b, wi, ms, 30) for b, wi, ms in plan]
    jobs.sort(key=lambda j: -j[1])
    out = {}
    t0 = time.time()
    with ctx().Pool(max(1, min(workers, len(jobs)))) as pool:
        for (fd, nr, nc, _, b, wi, ms, _), res in zip(jobs, pool.imap(fit_job, jobs)):
            for mn, m in res.items():
                out[wkey(tag, fold, b, wi, mn)] = m
            bad = [mn for mn, m in res.items() if not m['converged']]
            if bad:
                log(f'fit {tag}/{fold} b{b} {WN[wi]}: NOT converged {bad}')
    log(f'fit {tag}/{fold}: {len(out)} models in {time.time() - t0:.0f}s')
    return out


def rates_for(keys, per, amax_cap):
    nb = np.zeros(5)
    for k in keys:
        nb += per[k][1]
    rates = np.ones(5)
    for b in (2, 3, 4):
        if nb[b] > 0:
            rates[b] = min(1., .999 * amax_cap / nb[b])
    return rates, nb


# ───────────────────────────── test pass ─────────────────────────────
def within_auc(g, s, y):
    """per group: Mann-Whitney U (ties = 1/2) and pairs; g sorted groups are not required"""
    o = np.lexsort((s, g))
    gs, ss, yy = g[o], s[o], y[o].astype(np.float64)
    n = len(gs)
    newg = np.r_[True, gs[1:] != gs[:-1]]
    gid = np.cumsum(newg) - 1
    gstart = np.flatnonzero(newg)
    pos = np.arange(n) - gstart[gid]
    newr = newg | np.r_[True, ss[1:] != ss[:-1]]
    rstart = np.flatnonzero(newr)
    rid = np.cumsum(newr) - 1
    rend = np.r_[rstart[1:], n] - 1
    rank = ((pos[rstart] + pos[rend]) / 2 + 1)[rid]
    ng = np.bincount(gid)
    n1 = np.bincount(gid, weights=yy)
    U = np.bincount(gid, weights=rank * yy) - n1 * (n1 + 1) / 2
    return gs[gstart], U, n1 * (ng - n1)


def abin(a):
    return np.searchsorted(np.asarray(ABINS[1:]), a, side='right')


def to_bin(s):
    return np.clip(((s + 16.) * (NB / 32.)).astype(np.int64), 0, NB - 1)


def test_rows(r, pc, plen, dirs, extras, nm, amax):
    """the test rows of one request (pages of buckets 0-2 at anchors [1, min(amax, T-5)]): features from the A and B
    tables (and F + erd's shipped pi + grul1 names when extras), bucket, anchor, page index, labels y<=1,2,4"""
    tabA, tabB = load_tab(dirs['A']), load_tab(dirs['B'])
    tabF = load_tab(dirs['F']) if extras else None
    M = masks(r)
    T = M.shape[0]
    pfA, pfB = pf0_of(pc, plen, tabA), pf0_of(pc, plen, tabB)
    pfF = pf0_of(pc, plen, tabF) if extras else None
    erd = ST.Stats('learned', EXTRA['qship'], {k: np.asarray(v) for k, v in EXTRA['wm1'].items()}) if extras else None
    rows = defaultdict(list)
    for a, H, sa, s, now, post in walk(M, r, min(amax, T - 5), erd):
        if a < 1:
            continue
        FA, bk = anchor_feats(a, H, sa, tabA, pfA)
        sel = np.flatnonzero(bk <= 2)
        FB, _ = anchor_feats(a, H, sa, tabB, pfB)
        lab = pack_labels(M, a, T)[sel]
        rows['A'].append(FA[sel])
        rows['B'].append(FB[sel])
        rows['bk'].append(bk[sel])
        rows['a'].append(np.full(len(sel), a, np.int16))
        rows['q'].append(sel)
        rows['y'].append(np.stack([(lab >> H_WI[h]) & 1 for h in HS], 1).astype(bool))
        if extras:
            FF, _ = anchor_feats(a, H, sa, tabF, pfF, ext=False, b3=False)
            if nm is not None:
                FF = np.concatenate([FF, grul1_named(nm, a).astype(np.float32)], 1)
            rows['F'].append(FF[sel])
            rows['b2'].append(np.where(s, post, now)[sel])
        del FA, FB
    return {k: np.concatenate(rows.pop(k)) for k in list(rows)}           # pop: the per-anchor lists are freed


def test_job(args):
    key, r, pc, plen, bench, tags, models, extras, gpath, amax, dirs = args
    nm = np.load(gpath) if gpath else None
    R = test_rows(r, pc, plen, dirs, extras, nm, amax)
    bk, an, Y = R['bk'], R['a'].astype(np.int64), R['y']
    S = {}                                                  # model -> [n, 3 h] logits / scores
    for mn in models:
        if mn in TRACE_MODELS:
            S[mn] = np.stack([bag_logit(tags, mn, H_WI[h], R['A'], R['B'], bk) for h in HS], 1)
    if extras:
        S['R'] = np.repeat(-R['A'][:, CI['ldelta']][:, None].astype(np.float64), 3, 1)
        S['P0'] = np.repeat(R['F'][:, CI['k26']][:, None].astype(np.float64), 3, 1)
        S['B2'] = np.repeat(logit(R['b2'])[:, None], 3, 1)
        b1 = np.full(len(bk), np.nan)
        for b, mk in ((0, 'C'), (1, 'ageing')):
            m = EXTRA['b1'][mk]
            sel = bk == b
            Z = np.column_stack([R['A'][sel][:, CI[c]] for c in ('b1', 'b2', 'cnt8', 'ew')] +
                                [EXTRA['pop2'][R['q'][sel]]])
            b1[sel] = ((Z - np.asarray(m['mu'])) / np.asarray(m['sd'])) @ np.asarray(m['w'][:-1]) + m['w'][-1]
        S['B1'] = np.column_stack([b1, np.full(len(bk), np.nan), np.full(len(bk), np.nan)])
        if nm is not None:
            for mn in STACK_MODELS:
                S[mn] = np.stack([single_logit('stack', mn, H_WI[h], R['F'], bk) for h in HS], 1)
    nM = len(models)
    U = np.zeros((nM, 3, 3, 3))
    PR = np.zeros((nM, 3, 3, 3))
    hp = np.zeros((nM, 3, 3, NB), np.int32)
    hn = np.zeros((nM, 3, 3, NB), np.int32)
    br = np.full((nM, 3), np.nan)
    npop = np.zeros((3, 3, 2))
    for pi_ in range(3):
        rp = np.flatnonzero(bk == pi_)
        g = an[rp]
        for hi in range(3):
            y = Y[rp, hi]
            npop[pi_, hi] = (len(y), y.sum())
            for mi, mn in enumerate(models):
                if mn not in S:
                    U[mi, hi, pi_] = np.nan
                    continue
                sc = S[mn][rp, hi]
                if len(sc) == 0 or np.isnan(sc).all():
                    U[mi, hi, pi_] = np.nan
                    continue
                gk, u, pr = within_auc(g, sc, y)
                bb = abin(gk)
                U[mi, hi, pi_] = np.bincount(bb, weights=u, minlength=3)
                PR[mi, hi, pi_] = np.bincount(bb, weights=pr, minlength=3)
                bi = to_bin(sc)
                hp[mi, hi, pi_] = np.bincount(bi[y], minlength=NB)
                hn[mi, hi, pi_] = np.bincount(bi[~y], minlength=NB)
                if hi == 0 and mn not in ('R', 'P0'):
                    pr_ = 1 / (1 + np.exp(-np.clip(sc, -30, 30)))
                    br[mi, pi_] = ((pr_ - y) ** 2).sum()
    out = dict(key=key, plen=plen, bench=bench, U=U, PR=PR, hp=hp, hn=hn, br=br, npop=npop)
    if extras:
        c = bk == 0
        out['p0pass'] = (int((R['F'][c, CI['k26']] >= 1).sum()), int(c.sum()))
    return out


def run_test(name, keys, D, tags, models, extras, dirs, amax, workers, gdir=None):
    jobs = []
    for k in keys:
        rr, pc, pl = D.req(k)
        gp = None
        if gdir is not None and (gdir / f'{k[0]}_{k[1]}.npy').exists():
            gp = str(gdir / f'{k[0]}_{k[1]}.npy')
        jobs.append((k, rr, pc, pl, D.bench.get(k, 'unknown'), tags, models, extras, gp, amax, dirs))
    agg = None
    per = []
    t0 = time.time()
    with ctx().Pool(max(1, min(workers, len(jobs))), initializer=pool_init, initargs=(WT_RAW, EXTRA)) as pool:
        for j, res in enumerate(pool.imap(test_job, jobs)):
            if agg is None:
                agg = dict(hp=res['hp'].astype(np.int64), hn=res['hn'].astype(np.int64), br=np.nan_to_num(res['br']),
                           npop=res['npop'].copy(), p0pass=np.array(res.get('p0pass', (0, 0)), float))
            else:
                agg['hp'] += res['hp']
                agg['hn'] += res['hn']
                agg['br'] += np.nan_to_num(res['br'])
                agg['npop'] += res['npop']
                agg['p0pass'] += np.array(res.get('p0pass', (0, 0)), float)
            agg.setdefault('brnan', np.isnan(res['br']))
            per.append(dict(key=res['key'], plen=res['plen'], bench=res['bench'], U=res['U'], PR=res['PR']))
            if (j + 1) % max(1, len(jobs) // 4) == 0:
                log(f'test {name}: {j + 1}/{len(jobs)} requests')
    log(f'test {name}: {len(jobs)} requests in {time.time() - t0:.0f}s')
    return agg, per


def hist_auc(hp, hn):
    P_, N_ = hp.sum(), hn.sum()
    if P_ == 0 or N_ == 0:
        return np.nan
    below = np.cumsum(hn) - hn
    return float((hp * (below + .5 * hn)).sum() / (P_ * N_))


def hist_ap(hp, hn):
    P_ = hp.sum()
    if P_ == 0:
        return np.nan
    tp = np.cumsum(hp[::-1])
    fp = np.cumsum(hn[::-1])
    prec = tp / np.maximum(tp + fp, 1)
    return float((hp[::-1] / P_ * prec).sum())


def hist_slope(hp, hn):
    """calibration slope: logistic fit y ~ alpha + beta * logit(pi) on the binned logits"""
    c = -16 + (np.arange(NB) + .5) * 32 / NB
    n = (hp + hn).astype(float)
    k = hp.astype(float)
    ok = n > 0
    c, n, k = c[ok], n[ok], k[ok]
    if len(c) < 2:
        return np.nan
    w = np.zeros(2)
    Xd = np.column_stack([np.ones(len(c)), c])
    for _ in range(50):
        q = 1 / (1 + np.exp(-np.clip(Xd @ w, -30, 30)))
        g = Xd.T @ (n * q - k)
        Hm = (Xd * (n * q * (1 - q))[:, None]).T @ Xd + 1e-9 * np.eye(2)
        st = np.linalg.solve(Hm, g)
        w -= st
        if np.abs(st).max() < 1e-9:
            break
    return float(w[1])


def summarize_test(agg, per, models, nboot, ref='B1L+', seed=SEED + 7):
    """within-(request, anchor) AUC (pair-weighted), paired request bootstrap of the difference to `ref`, pooled AUC
    and AP (binned), Brier and calibration slope at h = 1, breakdowns by anchor bin, plen tercile and benchmark"""
    Ur = np.stack([p['U'] for p in per])                    # [nr, nM, 3h, 3pop, 3bins]
    Pr = np.stack([p['PR'] for p in per])
    nr = len(per)
    U1, P1 = Ur.sum(-1), Pr.sum(-1)                          # [nr, nM, 3h, 3pop]
    with np.errstate(invalid='ignore', divide='ignore'):
        auc = U1.sum(0) / P1.sum(0)
    rng = np.random.default_rng(seed)
    C = rng.multinomial(nr, np.full(nr, 1 / nr), size=nboot).astype(float)        # [B, nr]
    with np.errstate(invalid='ignore', divide='ignore'):
        bt = np.einsum('br,rmhp->bmhp', C, np.nan_to_num(U1)) / np.einsum('br,rmhp->bmhp', C, P1)
    ri = models.index(ref) if ref in models else None
    plen = np.array([p['plen'] for p in per])
    terc = np.quantile(plen, [1 / 3, 2 / 3]) if nr >= 3 else np.array([np.inf, np.inf])
    tg = np.searchsorted(terc, plen, side='right')
    benches = sorted(set(p['bench'] for p in per))
    res = {}
    for mi, mn in enumerate(models):
        res[mn] = {}
        for pi_, pop in enumerate(POPS):
            res[mn][pop] = {}
            for hi, h in enumerate(HS):
                e = dict(auc_w=float(auc[mi, hi, pi_]))
                if ri is not None and mn != ref and not np.isnan(auc[mi, hi, pi_]):
                    d = bt[:, mi, hi, pi_] - bt[:, ri, hi, pi_]
                    d = d[~np.isnan(d)]
                    e['d_ref'] = float(auc[mi, hi, pi_] - auc[ri, hi, pi_])
                    e['d_ref_ci'] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))] if len(d) else [np.nan, np.nan]
                with np.errstate(invalid='ignore', divide='ignore'):
                    e['by_anchor'] = (Ur[:, mi, hi, pi_].sum(0) / Pr[:, mi, hi, pi_].sum(0)).tolist()
                    e['by_plen'] = [float(U1[tg == t, mi, hi, pi_].sum() / P1[tg == t, mi, hi, pi_].sum()) if (tg == t).any() else np.nan
                                    for t in range(3)]
                    e['by_bench'] = {b: float(U1[[p['bench'] == b for p in per], mi, hi, pi_].sum() /
                                              P1[[p['bench'] == b for p in per], mi, hi, pi_].sum()) for b in benches}
                hp, hn = agg['hp'][mi, hi, pi_], agg['hn'][mi, hi, pi_]
                e['auc_pooled'] = hist_auc(hp, hn)
                e['ap_pooled'] = hist_ap(hp, hn)
                if hi == 0 and mn not in ('R', 'P0') and hp.sum() + hn.sum() > 0:
                    e['brier'] = float(agg['br'][mi, pi_] / max(agg['npop'][pi_, 0, 0], 1))
                    e['slope'] = hist_slope(hp, hn)
                res[mn][pop][str(h)] = e
    pops = {pop: {str(h): dict(n=int(agg['npop'][pi_, hi, 0]), base=float(agg['npop'][pi_, hi, 1] / max(agg['npop'][pi_, hi, 0], 1)))
                  for hi, h in enumerate(HS)} for pi_, pop in enumerate(POPS)}
    out = dict(models=res, populations=pops, n_requests=nr, plen_terciles=terc.tolist(), benches=benches)
    if 'p0pass' in agg and agg['p0pass'][1] > 0:
        out['p0_pass_rate_C'] = float(agg['p0pass'][0] / agg['p0pass'][1])
    out['_boot'] = (bt, models)
    return out


def boot_delta(summ, a, b, pop, h):
    bt, models = summ['_boot']
    if a not in models or b not in models:
        return None
    hi, pi_ = HS.index(h), POPS.index(pop)
    d = bt[:, models.index(a), hi, pi_] - bt[:, models.index(b), hi, pi_]
    d = d[~np.isnan(d)]
    pa = summ['models'][a][pop][str(h)]['auc_w']
    pb = summ['models'][b][pop][str(h)]['auc_w']
    if not len(d) or np.isnan(pa) or np.isnan(pb):
        return None
    return dict(d=pa - pb, lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


# ───────────────────────────── names ─────────────────────────────
def top8(s, order_p):
    """top-8 of 128 per layer by score s [L, X], ties by popularity (order_p = experts by descending p)"""
    sp = np.take_along_axis(s, order_p, axis=1)
    o = np.argsort(-sp, axis=1, kind='stable')[:, :K]
    return np.take_along_axis(order_p, o, axis=1)


def names_core(r, pc, plen, dirs, outs, upto=None):
    """EXL names [T, 12, 6, L, 8] for every name in outs ('pbcp', 'b1lp', 'b3l', 'pbce', 'p0'): row (u, g, w, m) =
    top-8 by pi; m < 8g: anchor u, lag w (w = 0: S_{u,m}); else anchor u - 1, lag w + 1 (u = 0: prefill only)"""
    tabA, tabB, tabF = load_tab(dirs['A']), load_tab(dirs['B']), load_tab(dirs['F'])
    pfA, pfB = pf0_of(pc, plen, tabA), pf0_of(pc, plen, tabB)
    ordp = tabF['order_p']
    M = masks(r)
    T = M.shape[0] if upto is None else upto + 1
    names = {n: np.zeros((T, NG, J, L, K), np.uint8) for n in outs}
    known = (LAY[None, :] < 8 * np.arange(NG)[:, None])[:, None, :, None]     # [NG, 1, L, 1]
    H = Hist()

    def tops(a, sa):
        FA, bk = anchor_feats(a, H, sa, tabA, pfA, ext='pbce' in outs)
        FB, _ = anchor_feats(a, H, sa, tabB, pfB, ext='pbce' in outs)
        res = {}
        for n in outs:
            if n == 'p0':
                k26 = np.zeros((L, X)) if sa is None else np.asarray(tabF['top26'][LAY[:, None], sa, :]).sum(1).astype(float)
                t = top8(k26, ordp)
                res[n] = np.repeat(t[None], J, 0)
                continue
            mn = OURS[n]
            res[n] = np.stack([top8(np.nan_to_num(bag_logit('main', mn, k - 1, FA, FB, bk), nan=-1e9).reshape(L, X), ordp)
                               for k in range(1, J + 1)])             # [6 lags, L, 8]
        return res
    prev = tops(-1, None)
    for a in range(T):
        sa = r[a].astype(np.int64)
        H.advance(M[a].reshape(P))
        cur = tops(a, sa)
        for n in outs:
            CUR = np.concatenate([sa[None], cur[n][:J - 1]], 0)          # w = 0: S_{u,m}; w >= 1: anchor u, lag w
            names[n][a] = np.where(known, CUR[None], prev[n][None])     # else anchor u - 1, lag w + 1
        prev = cur
    return names


def names_job(args):
    key, r, pc, plen, dirs, outs, write, count = args
    t0 = time.time()
    names = names_core(r, pc, plen, dirs, outs)
    for n, path in write.items():
        np.save(path, names[n])
    cnt = {}
    if count:
        m = masks(r)
        for n in outs:
            cnt[n] = SM.counts(m, names[n].astype(np.int64))
    return key, cnt, time.time() - t0


def existing_job(args):
    name, i = args
    if not SM.G:
        SM.init()
    m = masks(SM.G['val'][i])
    return name, i, SM.counts(m, np.asarray(SM.names_of(name, i)).astype(np.int64))


def existing_available(name):
    if name in SM.KAPPA:
        return True
    if name in SM.EXT:
        return (HERE / f'data/ext_{name}.npz').exists()
    return (HERE / f'data/extl_{name}').is_dir()


def pred_gain(s):
    return PG[0] * s['mi_cur'] + PG[1] * s['mi_stale'] + PG[2]


def cal_job(args):
    name, ndir, ncal = args
    from diagnostics.flowsim import p3cal
    z = np.load(HERE / 'data/routes_v2.npz')
    ex = [np.load(Path(ndir) / f'cal_{i}.npy') for i in range(ncal)]
    tabs = p3cal.calibrate_ext_layer(ex, z['cal'][:ncal], 34, 8, 376, EDGES)
    entry = {}
    for c, t in tabs.items():
        q = dict(h=34, k=8, src='ext', ext=f'{name}#c{c}', kappa=float(c))
        entry[p3cal.signature(q, 'v2')] = dict(p3=q, **t)
    return name, entry, {c: t['rho_j'][:6] for c, t in tabs.items()}


# ───────────────────────────── gates ─────────────────────────────
def rand_route(rng):
    return np.argsort(rng.random((L, X)), axis=1)[:, :K].astype(np.int16)


def perturb(r, u, lb, rng):
    r2 = r.copy()
    for t in range(u + 1, r.shape[0]):
        r2[t] = rand_route(rng)
    r2[u, lb:] = rand_route(rng)[lb:]
    return r2


def feat_points(r, pc, plen, dirs, upto, wm1, qship):
    """every feature set at anchors upto - 1 and upto (A, B, F tables, erd's shipped pi)"""
    tabs = {f: load_tab(dirs[f]) for f in ('A', 'B', 'F')}
    pfs = {f: pf0_of(pc, plen, tabs[f]) for f in tabs}
    M = masks(r)
    erd = ST.Stats('learned', qship, wm1)
    out = {}
    for a, H, sa, s, now, post in walk(M, r, upto, erd):
        if a >= upto - 1:
            fs = [anchor_feats(a, H, sa, tabs[f], pfs[f])[0] for f in ('A', 'B', 'F')]
            out[a] = np.concatenate(fs + [np.where(s, post, now)[:, None].astype(np.float32)], 1)
    return out


def known_rows(a, q, u, lb):
    """rows a decision point (u, l = lb) may depend on: every page at anchors < u, pages of layers < lb at anchor u"""
    return (a < u) | ((a == u) & (q < lb * X))


def wiring_check(r, r2, pc, plen, dirs, u, lb, key):
    """V1 on the code that builds the fitted and scored rows: extract_rows (rates 1, every bucket) and test_rows on
    the true and the perturbed route must give bit-identical features (and bucket, anchor, page, erd pi) on the rows
    the decision point may know; the labels are the future by definition and are not compared"""
    out = {}
    tr = [extract_rows(key, x, pc, plen, dirs['A'], np.ones(5), u, True, True, None, range(5), with_q=True)
          for x in (r, r2)]
    ok = True
    for b in range(5):
        (F1, _, a1, q1), (F2, _, a2, q2) = tr[0][b], tr[1][b]
        k1, k2 = known_rows(a1, q1, u, lb), known_rows(a2, q2, u, lb)
        ok &= bool(np.array_equal(a1[k1], a2[k2]) and np.array_equal(q1[k1], q2[k2]) and np.array_equal(F1[k1], F2[k2]))
    out['extract_rows'] = bool(ok)
    te = [test_rows(x, pc, plen, dirs, True, None, u) for x in (r, r2)]
    k1, k2 = known_rows(te[0]['a'], te[0]['q'], u, lb), known_rows(te[1]['a'], te[1]['q'], u, lb)
    out['test_rows'] = bool(all(np.array_equal(te[0][c][k1], te[1][c][k2]) for c in ('a', 'q', 'bk', 'A', 'B', 'F', 'b2')))
    out['n_rows_compared'] = int(k1.sum())
    return out


def gate_v1(D, S, dirs, names_too, smoke, wiring=True):
    """permute the future (tokens > u, and token u's layers >= the known boundary) and require bit-identical
    features / names at the decision point. Covers the pbc / baseline features (and, with wiring, the rows that
    extract_rows / test_rows actually build); NOT the stacking columns g1-g4 / n1-n4, which are read from the
    precomputed grul1 names (see grul1_named for their boundary)"""
    rng = np.random.default_rng(SEED + 1)
    key = S['test'][0]
    r, pc, plen = D.req(key)
    T = r.shape[0]
    pts = [(1, 0), (1, 50), (9, 37), (40, 93)] + ([] if smoke else [(T - 6, 11), (77, 64)])
    res = dict(points=[], names=[], ok=True, scope='pbc and baseline features, training/test row wiring, names; '
                                                   'not the stacking grul1 columns')
    wm1, qship = EXTRA['wm1_np'], EXTRA['qship']
    for u, lb in pts:
        r2 = perturb(r, u, lb, rng)
        f1 = feat_points(r, pc, plen, dirs, u, wm1, qship)
        f2 = feat_points(r2, pc, plen, dirs, u, wm1, qship)
        lo = slice(0, lb * X)
        same = np.array_equal(f1[u][lo], f2[u][lo]) and np.array_equal(f1[u - 1], f2[u - 1])   # anchor u-1: all known
        # control: the perturbation must reach what is outside the boundary (else the test is vacuous)
        hi = slice(lb * X, P)
        moved = (lb < L and not np.array_equal(f1[u][hi], f2[u][hi])) or lb == L
        pt = dict(u=u, l=lb, identical=bool(same), perturbation_visible=bool(moved))
        if wiring:
            w = wiring_check(r, r2, pc, plen, dirs, u, lb, key)
            pt['wiring'] = w
            same = same and w['extract_rows'] and w['test_rows']
        res['points'].append(pt)
        res['ok'] &= bool(same)
    if names_too:
        outs = ['pbcp', 'b1lp', 'b3l', 'pbce', 'p0']
        for u, g in [(1, 0), (9, 5), (40, 11)]:
            r2 = perturb(r, u, 8 * g, rng)
            n1 = names_core(r, pc, plen, dirs, outs, upto=u)
            n2 = names_core(r2, pc, plen, dirs, outs, upto=u)
            same = all(np.array_equal(n1[n][:u], n2[n][:u]) and np.array_equal(n1[n][u, g], n2[n][u, g]) for n in outs)
            res['names'].append(dict(u=u, g=g, identical=bool(same)))
            res['ok'] &= bool(same)
    return res


def v2_job(args):
    fn, r, pop = args
    m = masks(r)
    f = P30.samples_c if fn == 'C' else P30.samples
    Xs, y1, _ = f(m, None, pop)
    return Xs, y1


def gate_v2(D, workers, smoke):
    odd = list(range(1, 128, 2))[:4 if smoke else 64]
    even = list(range(0, 128, 2))[:4 if smoke else 64]
    va = D.r['val']
    pop2 = sum(masks(va[i]).sum(0) for i in odd).astype(np.float32)
    pop2 /= pop2.sum(1, keepdims=True)
    res = dict(models={}, pop2=None)
    with ctx().Pool(max(1, min(workers, 2 * len(odd)))) as pool:
        for fn in ('C', 'ageing'):
            tr = pool.map(v2_job, [(fn, va[i], pop2) for i in odd])
            te = pool.map(v2_job, [(fn, va[i], pop2) for i in even])
            Xtr = np.concatenate([t[0] for t in tr]).astype(np.float64)
            ytr = np.concatenate([t[1] for t in tr]).astype(np.float64)
            Xte = np.concatenate([t[0] for t in te]).astype(np.float64)
            yte = np.concatenate([t[1] for t in te])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            w = P30.fit_logit((Xtr - mu) / sd, ytr)
            s = np.concatenate([(Xte - mu) / sd, np.ones((len(Xte), 1))], 1) @ w
            auc = P30.auc(s, yte)
            res[fn] = dict(auc=auc, ref=REF_V2[fn], ok=bool(abs(auc - REF_V2[fn]) <= .003), n_test=int(len(yte)))
            res['models'][fn] = dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist())
    res['ok'] = res['C']['ok'] and res['ageing']['ok']
    res['pop2'] = pop2.ravel()
    return res


def v3_job(args):
    i, path = args
    return SM.counts(masks(SM_VAL[i]), np.load(path).astype(np.int64))


SM_VAL = None


def v3_init():
    global SM_VAL
    SM_VAL = np.load(HERE / 'data/routes_v2.npz')['val']


def gate_v3(S, workers):
    reqs = [i for _, i in S['test']]
    d = HERE / 'data/extl_grul1'
    if not d.is_dir():
        return dict(ok=False, missing=True)
    with ctx().Pool(max(1, min(workers, len(reqs))), initializer=v3_init) as pool:
        rs = pool.map(v3_job, [(i, str(d / f'val_{i}.npy')) for i in reqs])
    s = SM.summarize(rs)
    ok = all(abs(s[k] - REF_V3[k]) <= .5 for k in REF_V3)
    return dict(ok=bool(ok), **{k: float(s[k]) for k in ('mi_cache', 'mi_cur', 'mi_stale', 'mi_cache_plus')}, ref=REF_V3,
                summary=s)


def rank_avg(v):
    o = np.argsort(v, kind='stable')
    sv = v[o]
    newr = np.r_[True, sv[1:] != sv[:-1]]
    rs = np.flatnonzero(newr)
    re_ = np.r_[rs[1:], len(v)] - 1
    rid = np.cumsum(newr) - 1
    r = np.empty(len(v))
    r[o] = ((rs + re_) / 2.)[rid]
    return r


def spearman(a, b):
    ra, rb = rank_avg(a.astype(float)), rank_avg(b.astype(float))
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_prob(v, k):
    """P(each element is in the top-k) under uniform random tie-breaking"""
    s = np.sort(v)[::-1]
    thr = s[k - 1]
    above = v > thr
    tied = v == thr
    return above + tied * ((k - above.sum()) / tied.sum())


def fig7(pre, dec):
    """|prefill top-k ∩ decode top-5| / 5 (k = 5, 10, 20) and Spearman, per layer"""
    ov = np.zeros((3, L))
    rho = np.zeros(L)
    for m in range(L):
        d5 = topk_prob(dec[m], 5)
        for j, k in enumerate((5, 10, 20)):
            ov[j, m] = (topk_prob(pre[m], k) * d5).sum() / 5
        rho[m] = spearman(pre[m], dec[m])
    return ov, rho


def gate_v4(accF, per, D, keys):
    N1 = accF['N'][0]
    pc = accF['pc']
    top_e = pc.argmax(1)

    def mass(row):
        s = np.sort(row)[::-1]
        return s[:TOPN].sum() / max(s.sum(), 1e-12)
    a_top1 = float(np.mean([mass(N1[m, top_e[m]]) for m in range(L)]))
    rows = [(mass(N1[m, i]), N1[m, i].sum()) for m in range(L) for i in range(X) if N1[m, i].sum() > 0]
    a_all = float(np.mean([r[0] for r in rows]))
    a_all_w = float(np.sum([r[0] * r[1] for r in rows]) / np.sum([r[1] for r in rows]))
    p = pc / accF['ntok']
    a_marg = float(np.mean([np.sort(p[m])[::-1][:TOPN].sum() / p[m].sum() for m in range(L)]))
    ok_a = bool(.56 <= a_top1 <= .68)
    pre = sum(D.req(k)[1].astype(np.float64) for k in keys)
    dec = sum(per[k][0].astype(np.float64) for k in keys)
    ovp, rhop = fig7(pre, dec)
    ovr, rhor = [], []
    for k in keys:
        o, rr = fig7(D.req(k)[1].astype(np.float64), per[k][0].astype(np.float64))
        ovr.append(o)
        rhor.append(rr)
    ovr = np.mean(ovr, 0)
    rhor = np.array(rhor)

    def match(ov, rho):
        # reproduced = at least the paper's strength: overlap >= paper - 10 pt at every k (the 10 pt is ours), and
        # mean per-layer Spearman >= 0.77, the low end of the paper's 0.77-0.9 (above the range also counts)
        m_ov = [float(ov[j].mean()) for j in range(3)]
        r = float(np.nanmean(rho))
        return dict(overlap=m_ov, spearman_mean=r, spearman_layer_range=[float(np.nanmin(rho)), float(np.nanmax(rho))],
                    match=bool(all(m_ov[j] >= t - .10 for j, t in enumerate((.60, .75, .90))) and r >= .77))
    pooled = match(ovp, rhop)                    # deciding pooled variant: summed token counts over F (token-weighted)
    perreq = match(ovr, np.nanmean(rhor, 0))
    perreq['spearman_mean_over_requests'] = float(np.nanmean(rhor))
    # descriptive only (does not decide the label): pooled with every request's prefill weighted equally
    prew = sum(D.req(k)[1].astype(np.float64) / D.req(k)[2] for k in keys)
    pooled['request_weighted'] = match(*fig7(prew, dec))
    pooled['deciding'] = 'token-weighted (summed counts)'
    label_x = 'PbC' if ok_a else 'our table'
    if perreq['match']:
        label_pf = 'Ob3 reproduced per request'
    elif pooled['match']:
        label_pf = 'Ob3 = population statistic; Pf0 = our adaptation'
    else:
        label_pf = 'Ob3 not reproduced on our data; Pf0 = our adaptation'
    return dict(a=dict(top1_row_top26_mass=a_top1, all_rows_mean=a_all, all_rows_count_weighted=a_all_w,
                       marginal_top26_mass=a_marg, ok=ok_a, paper=.62, range=[.56, .68]),
                b=dict(pooled=pooled, per_request=perreq, paper=dict(overlap=[.60, .75, .90], spearman=[.77, .90])),
                label_X_K26=label_x, label_Pf0=label_pf, ok=True)


def gate_v5(S, D):
    F = S['F']
    tot = defaultdict(int)
    fa, fb = defaultdict(int), defaultdict(int)
    for k in F:
        tot[D.bench[k]] += 1
    for k in S['A']:
        fa[D.bench[k]] += 1
    for k in S['B']:
        fb[D.bench[k]] += 1
    ok = all(abs(fa[b] - tot[b] / 2) <= 1 and abs(fb[b] - tot[b] / 2) <= 1 for b in tot)
    return dict(ok=bool(ok), F=dict(tot), A=dict(fa), B=dict(fb), sizes=[len(S['A']), len(S['B'])])


# ───────────────────────────── prereg ─────────────────────────────
PREREG = r"""# PbC statistics as eviction features — pre-registration (trace stage)

Source: adversarial review, "Corrected sections 2–4" (sections 2 and 3 reproduced here; section 4 is the simulator
plan and is not run by pbc_stats.py). Fixed before any run; nothing below is tuned on val.

## 2. Minimal statistics-only keep score

Notation. Page (m, e) at anchor a. Last use t*, gap Δ = a − t*, bucket b(Δ) ∈ {0, 1, 2–3, 4–7, ≥8 or never}.
EXL group index γ. p_m[e] = P(e ∈ S_{t,m}) per token (sums to 8 over the experts).

Paper-defined statistics (per fold on F, decode only, pooled over requests):
- Popularity p_m[e] (Ob4).
- Next-token table T_m[i,j] = (N_m[i,j] + 16·p_m[j]) / (n_m[i] + 16); N counts i ∈ S_t with j ∈ S_{t+1} (Ob2).
- Diagonal T_m[e,e] (Ob2).
- Prefill share of the same request c^pre_{m,e} / plen (Ob3, Fig 7) — our batch-1 adaptation.

Extensions (ours; pbc-E only):
- D^(k)_m[e,b]: lag/age-extended diagonal, shrunk to the per-layer hazard (β = 20), itself shrunk to the global
  hazard (β = 200).
- X^(k): row features at lags k > 1.
- R^(k)_m[i,e] = P(e ∈ S_{t+k} | e, i ∈ S_t), shrunk to D^(k)[e,0] (β = 16). Pair-conditioned persistence, not Ob5.

Features:
| Group | Features |
|---|---|
| F0, IDs (= predict30b) | 1[e∈S_{t*−1,m}], 1[e∈S_{t*−2,m}], cnt8 = #uses in [a−8, a−1], EWMA_0.7 through a−1, p_m[e]. "never": first two 0 |
| F0+ | F0 + decode rate n^dec(≤a)/(a+1) + log(1+Δ) + 1[a < 8] |
| Ddiag | logit T_m[e,e] when Δ = 0, else 0 |
| X | mean over i ∈ S_{a,m}\{e} of log(T_m[i,e] / p_m[e]) |
| Pf0, Pf0·e^(−a/16) | Pf0 = log(((c^pre + 8p)/(plen + 8)) / p) |
| K26 (P0 only) | #{i ∈ S_{a,m} : e ∈ top-26 of raw T_m[i,·]}, diagonal included |

Models (IRLS logistic, predict30b.fit_logit math, L2 1e-3, one per (bucket, target)):
| Model | Columns |
|---|---|
| B1L | F0 |
| B1L+ | F0+ |
| B3L | stats.feats at anchor a (erd's features) |
| pbc-P | F0+ ∪ {Ddiag, X, Pf0, Pf0·e^(−a/16)} |
| pbc-E | pbc-P ∪ {logit D^(k)[e,b], X^(k), Rx^(k) (b = 0)} |

Targets: lag k = 1..6 for names (pbc-P uses the k = 1 statistics with lag-specific weights); within-h, h ∈ {1,2,4}
for the AUC tests. Training: natural class rate; anchors a ∈ [1, T−1−k]; bucket ≥ 2 subsampled uniformly with a fixed
seed to ≤ 20M rows per model. Cross-fit: F split into folds A and B, interleaved within each benchmark; tables from A
make the features for B and M_A is trained on B; the reverse gives M_B; at test/names time
π = σ(½[logit M_A(features from A's tables) + logit M_B(features from B's tables)]).

Names (EXL): uint8 [128 u, 12 γ, 6 w, 94, 8], top-8 of 128 by π, ties by p. m < 8γ: anchor u, lag w (w = 0 row =
S_{u,m}, unused by the engine). Otherwise anchor u−1, lag w+1; at u = 0 the anchor is prefill only (bucket never,
X = 0, F0 = 0). data/extl_{pbcp,b1lp,b3l[,pbce]}/{val,cal,val3}_<i>.npy.

Causality: S_{t,m} for t < a plus S_{a,m}; S_{u,m} only for m < 8γ (EXL) or m < l (trace); c^pre; tables fitted on F.
Exception, stacking diagnostic only: the grul1 columns read "at the earliest group that knows m" (γ = m//8+1) also
know S_{a,m'} for m < m' < 8γ (up to 7 layers; every m' > m for m ≥ 88), which a C-role decision point (u = a,
m < l ≤ m') has not reached. This favours "grul1 subsumes the tables";
a no-look-ahead bound (γ = m//8, which lacks S_{a,m}) is reported beside it.

## 3. Trace test

Splits: F = cal 64–255 + val2 + val odd (384) — tables and logistic, two stratified folds; cal 0–63 — names for
p3cal and the stacking diagnostic; val even (64) — test, descriptive (its AUC was seen in the audit); val3 (128, new)
— confirmatory replication; hold — not used; learning curve — stratified subsamples of F: 96, 192, 384; pbcL — only
if 192 → 384 adds ≥ 0.005 within-request AUC on C∪SR (reported separately).

Validity gates (all must pass before any result is read):
| Gate | Requirement |
|---|---|
| V1 Causality | Permuting S_{t,m} for t > a, and S_{u,m} beyond the known boundary, leaves every feature bit-identical |
| V2 predict30b | Compare the score and ageing metrics against the reference values in `REF_V2` |
| V3 spec | Compare the cache information metrics against the reference values in `REF_V3` |
| V4 paper statistics on F | (a) Fig 5(d) top-26 mass of each layer's most-selected-expert row of raw T^(1), mean over layers, in [56, 68]% (paper 62%); also all-row mean and marginal top-26 mass. (b) Fig 7(b,c), pooled and per request: \|prefill top-k ∩ decode top-5\|/5, k = 5, 10, 20 (paper ~60/75/90) and per-layer Spearman (paper 0.77–0.9) |
| V5 Domain balance | each fold's benchmark counts within ±1 of half of F's |
V4 decides labels, not whether to run: (a) fails → X and K26 reported as "our table"; (b) matches only pooled → Ob3 is
a population statistic and Pf0 an adaptation.

Populations (val even, anchors a ∈ [1, T−5]): C∪SR (Δ = 0; one sample per page, position-weighted as in spec_metric),
SL (Δ = 1), A23 (reported, not gated). Labels y≤1, y≤2, y≤4. Breakdowns: anchor bins [1,8), [8,32), [32,T−5]; plen
tercile; benchmark.

Metrics: primary within-(request, u) AUC, pair-weighted, Δ by paired request bootstrap (1000); pooled AUC and AP for
continuity; Brier and reliability slope at h = 1; names: spec_metric.counts per class, MI_cache, MI_cur, MI_stale,
MI_cache+; predicted gain from the 821 two-branch fit (coefficients in `PG`), used only as a
difference within the logistic family. Stacking diagnostic: fit on cal 0–63, test on val even: [F0 + grul1 named at
lags 1..4, read at the earliest group that knows m] vs the same plus the pbc-P columns.

Rows: R (−Δ), B1 (gate), B1L, B1L+, B2 (erd as shipped), B3L; P0 (K26 count; binary pass rate on C, predicted
≥ 0.95); pbc-P, pbc-E, pbc-P leave-one-out (−Ddiag, −X, −Pf0), tables only. Names rows: kappa0, logit1, gru3, grul1,
grulc4 (existing), B1L+, B3L, pbc-P, pbc-E, P0.

Pre-registered decision (exhaustive; on val even, then checked on val3):
ΔG = predicted gain(pbc-P names) − predicted gain(B1L+ names); ΔA = within-request AUC(pbc-P) − AUC(B1L+) at h = 1,
on C∪SR and on SL.
| Outcome | Condition | Action |
|---|---|---|
| PORT | ΔG ≥ 0.5 pt, or the lower CI of ΔA > +0.01 on C∪SR or SL | Section 4 |
| NULL | ΔG < 0.25 pt and the upper CI of ΔA < +0.01 on both | Record: "paper-defined statistics add < 0.01 AUC and < 0.25 pt beyond layer-unit IDs at batch 1". No pbc simulation |
| SMALL | Anything else | One cell: C821 D376, pbc-P vs B1L+ |

Attribution: pbc-E is ported only if ΔG(pbc-E − pbc-P) ≥ 0.5 pt. If B3L is within 0.005 of pbc-P, the gain is the
training fix (Plan B runs erdL, not pbc). If the stacking Δ is < 0.005, record "grul1 subsumes the tables".

## Implementation choices fixed before the run (pbc_stats.py)

- Buckets: Δ = a − t* with t* the last decode use ≤ a; never-used pages are bucket 4 with Δ := a + 1 in log(1+Δ).
  C∪SR = bucket 0, SL = bucket 1, A23 = bucket 2 at anchor a. Position weights of a C∪SR page are
  (L−1−m) [C role, u = a] + m [SR role, u = a+1] = L−1 for every page, so the weighting is uniform.
- Within-(request, u) AUC: groups = (request, anchor a); U statistic with ties counted ½; pair-weighted over groups.
  Bootstrap: 1000 multinomial resamples of the test requests (seed 20261020), percentile 95% CI.
- p floored at half a count; T rows, D, R shrunk exactly as above; within-h windows (h = 2, 4) use the window marginal
  as the shrinkage target of T^(≤h) and the window-specific D, X, R in pbc-E; lag windows shrink to p.
- Bucket ≥ 2 subsampling: per (training half, bucket) rate = min(1, 0.999·20M / count), uniform, seeded per request.
- Logistic: columns standardized on the training rows (sd + 1e-6, constant columns dropped), intercept last, L2 1e-3,
  ≤ 30 Newton steps (stop at max |step| < 1e-7).
- B1 = the V2 gate models (C model on C∪SR, ageing model on SL; h = 1 only). B2 = wm_causal.json k = 1 through
  stats.Stats exactly as the engine: a page used at the anchor gets π_post, others the token-start π_now (one token
  stale), never-used pages q (prior over all cal). R = −Δ. P0 = K26 from the raw T of all of F (unfitted score).
- Stacking: fitted on cal 0–63 with tables from all of F (no cross-fit needed, cal 0–63 ∉ F), per (bucket 0–2,
  h ∈ {1,2,4}). Decision columns: [F0 + g1..g4] vs [F0 + g1..g4 + rate, log(1+Δ), 1[a<8], Ddiag, X, Pf0, Pf0·decay];
  also reported: [F0+ + g] vs [F0+ + g + Ddiag, X, Pf0, Pf0·decay]. grul1 named g_k = 1[e ∈ names(u = a, γ = m//8+1,
  w = k)], or (u = a+1, γ = 0, w = k−1) for m ≥ 88 (within-token look-ahead, see Causality). No-look-ahead bound,
  reported beside it: n_k = 1[e ∈ names(u = a, γ = m//8, w = k)] (anchor a−1 at lag k+1, lacks S_{a,m}), same two
  column sets. "Stacking Δ < 0.005" = on both C∪SR and SL at h = 1, on the g columns (the spec's reading); if the n
  bound disagrees, the record says "grul1 subsumes the tables only with within-token look-ahead". The stacking
  columns are outside V1 (precomputed grul1 names).
- "B3L within 0.005 of pbc-P" = AUC(pbc-P) − AUC(B3L) ≤ 0.005 on both C∪SR and SL at h = 1.
- V4(b): the deciding "pooled" variant is token-weighted (prefill and decode counts summed over the requests of F,
  as the paper's dataset-level frequencies); the request-weighted pooled variant is descriptive. "Matches" = mean
  overlap ≥ paper − 10 pt at every k (paper 60/75/90 at k = 5/10/20; the 10 pt tolerance is ours) and mean per-layer
  Spearman ≥ 0.77 (the low end of the paper's 0.77–0.9; a stronger correlation also counts); ties at the top-k
  boundary resolved in expectation (uniform random tie-breaking).
- Prefill-only anchor (names row u = 0, m ≥ 8γ): bucket never; F0 (incl. p), X, K26, rate, log(1+Δ) = 0; Pf0,
  Pf0·decay, 1[a<8] = 1, the "never" pbc-E hazard and B3L's columns (incl. log q) kept; ties by p.
- V1 also reruns the row builders (training rows at rates 1, every bucket; test rows with every extra column) on the
  perturbed route; scope: every pbc and baseline feature, row wiring and names, not the stacking grul1 columns.
- R (−Δ) is constant within C∪SR (Δ = 0) and SL (Δ = 1), so its within AUC there is 0.5 by construction
  (uninformative); it carries information only on A23.
- Names written for val even (the simulator's 64 requests), cal 0–63 and val3; names spec metrics on val even (val3).
  --val_all also writes val odd (∈ F, in-sample) to the separate directories data/extl_<name>_insample/, never to
  data/extl_<name>/.
- pbcL (built when the learning-curve trigger fires, or with --pbcl): tables from the corpus train split, every
  full-128 request whose canonical_hash is not in cal (all 256, so F's rows stay out of sample for the tables and cal
  0–63 stays out for names), hold, val, val2 or val3; benchmark-stratified = the split's own composition (no
  subsampling). B1L+ and pbc-P (buckets 0–1, h = 1) are fitted on all of F with these tables (no cross-fit: the
  tables contain no F request) and tested on val even; reported separately, never in the decision.
- Decision: outcomes only from the table; while ΔG is not computed (names not run) the outcome is PENDING, even
  when ΔA alone already meets the PORT condition.
- Pooled AUC/AP from 8192-bin histograms of the logit on [−16, 16] (|error| ≲ 1e-4); Brier and slope at h = 1.
"""


def prereg_text(stamp):
    return PREREG + f'\nstamp: {stamp}\n'


def write_prereg(out, stamp):
    body = prereg_text(stamp)
    h = hashlib.sha256(body.encode('utf-8')).hexdigest()
    (out / 'pbc_prereg.md').write_text(body + f'\n---\nsha256(body above) = {h}\n', encoding='utf-8')
    (out / 'pbc_prereg.sha256').write_text(h + '\n', encoding='utf-8')
    log('prereg written', out / 'pbc_prereg.md', 'sha256', h)
    return h


def check_prereg(out):
    f = out / 'pbc_prereg.md'
    if not f.exists():
        return dict(status='MISSING', sha256=None)
    txt = f.read_text(encoding='utf-8')
    body, _, tail = txt.rpartition('\n---\nsha256(body above) = ')
    h = hashlib.sha256(body.encode('utf-8')).hexdigest()
    rec = tail.strip()
    previous_body = body.rpartition('\n' + 'stamp: ')[0]
    previous_hash = hashlib.sha256(previous_body.encode('utf-8')).hexdigest()
    same_text = body.startswith(PREREG) or previous_hash == (
        '18f1bb8a9693a70ae0548c64515340302450770aed3f0ab1b5ba65c91051f14f'
    )
    stamp = body.rpartition('stamp: ')[2].strip()
    st = 'ok' if h == rec and same_text else 'MISMATCH'
    if st == 'ok' and stamp.startswith(AUTO_STAMP):
        st = 'AUTO_AT_RUN_START'                         # written by a smoke run itself: not a pre-registration
    return dict(status=st, sha256=h, recorded=rec, matches_code=bool(same_text), stamp=stamp)


AUTO_STAMP = 'AUTO (smoke run start) '


# ───────────────────────────── orchestration ─────────────────────────────
class Run:
    def __init__(self, a):
        self.a = a
        self.smoke = a.smoke
        out = Path(a.out) if a.out else (HERE / ('out/pbc_smoke' if a.smoke else 'out'))
        if not out.is_absolute():
            out = HERE / out
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.work = Path(a.work) if a.work else out / 'pbc_work'
        self.work.mkdir(parents=True, exist_ok=True)
        self.ndata = (out / 'data') if a.smoke else HERE / 'data'
        Log.path = out / 'pbc_stats.log'
        self.workers = a.workers
        self.cap = 200_000 if a.smoke else a.cap
        self.boot = 100 if a.smoke else a.boot
        self.amax_tr = 40 if a.smoke else T_DEC - 2
        self.amax_te = 40 if a.smoke else T_DEC - 5
        self.J = out / 'pbc_trace.json'
        self.res = json.loads(self.J.read_text(encoding='utf-8')) if self.J.exists() and a.cmd != 'all' else {}
        log(f'pbc_stats {a.cmd} smoke={a.smoke} workers={a.workers} out={out} work={self.work}')
        self.disk = self.check_disk()
        self.D = Data()
        self.S = make_sets(self.D, a.smoke)
        if not self.D.val3:
            log('val3: data/routes_v3.npz not found -> val3 replication SKIPPED (draw it with build_routes '
                'stratification, excluding val/val2 hashes, before the real run)')
        self.dirs = {f: str(self.work / f'tab_{f}') for f in ('A', 'B', 'F')}
        self.res['config'] = dict(smoke=a.smoke, cap=self.cap, boot=self.boot, amax_train=self.amax_tr,
                                  amax_test=self.amax_te, F=len(self.S['F']), A=len(self.S['A']), B=len(self.S['B']),
                                  test=len(self.S['test']), val3=len(self.S['val3']), workers=a.workers,
                                  numpy=np.__version__, code_sig=code_sig(), disk=self.disk,
                                  val3_check=self.D.val3_check)
        self.res['prereg'] = check_prereg(out)
        if self.res['prereg']['status'] != 'ok':
            log(f"!!! PREREG {self.res['prereg']['status']}: write it first (pbc_stats prereg --stamp ...) — results "
                f"of this run are not pre-registered")
        wm1 = ST.load_model(Path(os.environ.get('RLMOE_WM', HERE / 'wm_causal.json')), 1)[0]
        EXTRA['wm1'] = {k: v.tolist() for k, v in wm1.items()}
        EXTRA['wm1_np'] = wm1
        EXTRA['qship'] = ST.prior_q(self.D.r['cal'])

    def check_disk(self):
        """free space before anything runs (a full disk would otherwise surface inside build_rows, after the gates):
        work ~15 GB of rows per fold half (removed after each fit unless --keep_work) + ~2 GB of tables (+ pbcL ~10
        GB of rows, removed after its fit); data/ ~5.3 GB of names (+1.8 --pbce, +1.3 --val_all)"""
        cmd = self.a.cmd
        need_w = (NEED_WORK_KEEP_GB if self.a.keep_work else NEED_WORK_GB) if cmd in ('trace', 'all', 'pbcl') else 2.
        need_d = (NEED_DATA_GB + 1.8 * self.a.pbce + 1.3 * self.a.val_all) if cmd in ('names', 'all') else 0.
        fw = shutil.disk_usage(self.work).free / 2 ** 30
        self.ndata.mkdir(parents=True, exist_ok=True)
        fd = shutil.disk_usage(self.ndata).free / 2 ** 30
        same = os.stat(self.work).st_dev == os.stat(self.ndata).st_dev
        tot = need_w + need_d if same else max(need_w, need_d)
        rep = dict(work_free_gb=round(fw, 1), data_free_gb=round(fd, 1), need_work_gb=need_w, need_data_gb=need_d,
                   same_device=same)
        if self.smoke:
            return rep
        short = (same and fw < tot) or (not same and (fw < need_w or fd < need_d))
        if short and not self.a.skip_disk_check:
            raise SystemExit(f'not enough free disk: {rep} — use --work <dir on a larger disk> (or --skip_disk_check)')
        log('disk', rep)
        return rep

    def save(self):
        r = {k: v for k, v in self.res.items()}
        self.J.write_text(jdump(r), encoding='utf-8')
        (self.out / 'pbc_tables.md').write_text(render(self.res), encoding='utf-8')

    # tables -----------------------------------------------------------------------------------------------------
    def tables(self):
        if hasattr(self, 'accF'):
            return
        amax = self.amax_tr
        accA, perA, sA = run_tables('A', self.S['A'], self.D, self.workers, self.work, amax)
        accB, perB, sB = run_tables('B', self.S['B'], self.D, self.workers, self.work, amax)
        self.per = {**perA, **perB}
        fmeta = self.work / 'tab_F' / 'meta.json'
        sig = hashlib.sha1(json.dumps([key_str(k) for k in self.S['F']] + [CODE_VERSION]).encode()).hexdigest()[:16]
        self.accF, sF = derive_sum('F', [accA, accB], self.work)          # always re-derived (cheap): never stale
        fmeta.write_text(json.dumps(dict(sig=sig, summary=sF, tabsig=tab_sig(self.work / 'tab_F'))))
        self.res['tables'] = dict(A=sA, B=sB, F=sF)

    # gates ------------------------------------------------------------------------------------------------------
    def gates(self):
        self.tables()
        G = self.res.setdefault('gates', {})
        log('gate V5 (fold balance)')
        G['V5'] = gate_v5(self.S, self.D)
        log('gate V1 (causality)')
        rng = np.random.default_rng(SEED + 3)
        global WT_RAW
        if not WT_RAW:                                       # structure check with random weights before any fit
            for f in ('A', 'B'):
                for b in range(5):
                    for wi in range(J):
                        for mn in NAME_MODELS:
                            cols = model_cols(mn, wi)
                            WT_RAW[wkey('main', f, b, wi, mn)] = dict(idx=[CI[c] for c in cols], mu=[0.] * len(cols),
                                                                      sd=[1.] * len(cols), w=rng.normal(size=len(cols) + 1).tolist())
            pool_init(WT_RAW, EXTRA)
            v1 = gate_v1(self.D, self.S, self.dirs, True, self.smoke)
            v1['names_weights'] = 'random (structure only; rerun with the fitted models in names)'
            WT_RAW = {}
        else:
            pool_init(WT_RAW, EXTRA)
            v1 = gate_v1(self.D, self.S, self.dirs, True, self.smoke)
        G['V1'] = v1
        log('V1', 'PASS' if v1['ok'] else 'FAIL', v1['points'], v1['names'])
        log('gate V2 (predict30b reproduction)')
        v2 = gate_v2(self.D, self.workers, self.smoke)
        self.v2 = v2
        G['V2'] = {k: v for k, v in v2.items() if k != 'pop2'}
        log('V2', 'C', round(v2['C']['auc'], 4), 'ageing', round(v2['ageing']['auc'], 4), 'PASS' if v2['ok'] else 'FAIL')
        log('gate V3 (spec metric, grul1)')
        G['V3'] = gate_v3(self.S, self.workers)
        log('V3', {k: round(G['V3'].get(k, float('nan')), 2) for k in ('mi_cache', 'mi_cur', 'mi_stale')},
            'PASS' if G['V3']['ok'] else 'FAIL')
        log('gate V4 (paper statistics on F)')
        G['V4'] = gate_v4(self.accF, self.per, self.D, self.S['F'])
        log('V4', G['V4']['a'], G['V4']['label_Pf0'])
        if self.smoke:
            for g in ('V2', 'V3'):
                G[g]['smoke_note'] = 'SMOKE subset: not comparable with the reference'
        G['all_ok'] = bool(G['V1']['ok'] and G['V2']['ok'] and G['V3']['ok'] and G['V5']['ok'])
        if not G['all_ok']:
            log('!!!!!!!! VALIDITY GATE FAILED:', [g for g in ('V1', 'V2', 'V3', 'V5') if not G[g]['ok']],
                '— results must not be read')
        self.save()

    def ensure_v2(self):
        if not hasattr(self, 'v2'):
            log('V2 models for the B1 row')
            self.v2 = gate_v2(self.D, self.workers, self.smoke)
            self.res.setdefault('gates', {})['V2'] = {k: v for k, v in self.v2.items() if k != 'pop2'}
        EXTRA['b1'] = self.v2['models']
        EXTRA['pop2'] = np.asarray(self.v2['pop2'])

    # trace ------------------------------------------------------------------------------------------------------
    def fit_main(self):
        global WT_RAW
        self.tables()
        mp = self.out / 'pbc_models.json'
        allw = {}
        for tag_fold, tabset, half in (('A', 'A', 'B'), ('B', 'B', 'A')):
            rates, nb = rates_for(self.S[half], self.per, self.cap)
            log(f'fold {tag_fold}: tables {tabset} -> rows of {half} ({len(self.S[half])} requests), bucket counts '
                f'{nb.astype(int).tolist()}, rates {np.round(rates, 4).tolist()}')
            self.res.setdefault('training', {})[tag_fold] = dict(bucket_counts=nb.tolist(), rates=rates.tolist())
            n = build_rows(f'main_{tag_fold}', self.S[half], self.D, self.work / f'tab_{tabset}', rates, self.amax_tr,
                           self.workers, self.work)
            self.res['training'][tag_fold]['rows'] = n
            allw.update(fit_rows('main', tag_fold, f'main_{tag_fold}', fit_plan('main'), n, self.workers, self.work))
            if not self.a.keep_work:
                shutil.rmtree(self.work / f'feat_main_{tag_fold}', ignore_errors=True)
        # stacking (cal 0-63, tables of all F, grul1 names)
        gdir = HERE / 'data/extl_grul1'
        miss = [k for k in self.S['cal64'] if not (gdir / f'{k[0]}_{k[1]}.npy').exists()]
        if gdir.is_dir() and not miss:
            n = build_rows('stack', self.S['cal64'], self.D, self.work / 'tab_F', np.ones(5), self.amax_tr, self.workers,
                           self.work, ext=False, b3=False, gdir=gdir, keep_b=range(3))
            allw.update(fit_rows('stack', 'F', 'stack', fit_plan('stack'), n, self.workers, self.work, stack=True))
            self.res.pop('stacking_skipped', None)
            if not self.a.keep_work:
                shutil.rmtree(self.work / 'feat_stack', ignore_errors=True)
        else:
            why = 'data/extl_grul1 missing' if not gdir.is_dir() else f'{len(miss)} of the cal 0-63 grul1 names missing'
            self.res['stacking_skipped'] = why
            log(f'!!! stacking diagnostic SKIPPED: {why} (copy data/extl_grul1/cal_*.npy)')
        WT_RAW = allw
        mp.write_text(json.dumps(allw), encoding='utf-8')
        log(f'models: {len(allw)} -> {mp}')
        self.res['models_summary'] = {k: dict(n=v['n'], pos_rate=v['pos_rate'], iters=v['iters'], conv=v['converged'],
                                              cols=v['cols'], w=v['w']) for k, v in allw.items()
                                      if k.split('|')[3] in ('0', '6', '7') and k.split('|')[2] in ('0', '1', '2')}

    def trace(self):
        global WT_RAW
        self.tables()
        self.ensure_v2()
        self.fit_main()
        tr = self.res.setdefault('trace', {})
        gdir = HERE / 'data/extl_grul1'
        for split in ('val_even', 'val3'):
            keys = self.S['test'] if split == 'val_even' else self.S['val3']
            if not keys:
                tr[split] = dict(skipped='routes_v3.npz missing')
                continue
            agg, per = run_test(split, keys, self.D, 'main', EVAL, True, self.dirs, self.amax_te, self.workers,
                                gdir=gdir if gdir.is_dir() else None)
            summ = summarize_test(agg, per, EVAL, self.boot)
            np.savez_compressed(self.out / f'pbc_trace_perreq_{split}.npz', keys=np.array([key_str(p['key']) for p in per]),
                                plen=np.array([p['plen'] for p in per]), bench=np.array([p['bench'] for p in per]),
                                U=np.stack([p['U'] for p in per]), PR=np.stack([p['PR'] for p in per]),
                                models=np.array(EVAL), axes=np.array(['request', 'model', 'h(1,2,4)', 'pop(CSR,SL,A23)',
                                                                      'anchor bin']))
            stk = {}
            for pop in POPS[:2]:
                for h in HS:
                    stk[f'{pop}_h{h}'] = dict(lit=boot_delta(summ, 'stack+', 'stack', pop, h),
                                              tab=boot_delta(summ, 'stackT+', 'stackT', pop, h),
                                              nolook=boot_delta(summ, 'stackN+', 'stackN', pop, h))
            summ['stacking'] = stk
            summ['attrib'] = {pop: boot_delta(summ, 'pbcP', 'B3L', pop, 1) for pop in POPS}
            tr[split] = {k: v for k, v in summ.items() if k != '_boot'}
            log(f'trace {split}: ' + ', '.join(f"{pop} pbcP {summ['models']['pbcP'][pop]['1']['auc_w']:.4f} vs B1L+ "
                                               f"{summ['models']['B1L+'][pop]['1']['auc_w']:.4f}" for pop in POPS))
            self.save()
        self.learning_curve()
        self.save()

    def learning_curve(self):
        global WT_RAW
        lc = self.res.setdefault('learning_curve', {})
        keep = dict(WT_RAW)
        for n, sub in self.S['lc'].items():
            tag = f'lc{n}'
            accA, perA, _ = run_tables(f'{tag}A', sub['A'], self.D, self.workers, self.work, self.amax_tr)
            accB, perB, _ = run_tables(f'{tag}B', sub['B'], self.D, self.workers, self.work, self.amax_tr)
            per = {**perA, **perB}
            w = {}
            for fold, tabset, half in (('A', 'A', 'B'), ('B', 'B', 'A')):
                rates, _ = rates_for(sub[half], per, self.cap)
                nr = build_rows(f'{tag}_{fold}', sub[half], self.D, self.work / f'tab_{tag}{tabset}', rates,
                                self.amax_tr, self.workers, self.work, ext=False, keep_b=(0, 1))
                w.update(fit_rows(tag, fold, f'{tag}_{fold}', fit_plan('lc'), nr, self.workers, self.work))
                if not self.a.keep_work:
                    shutil.rmtree(self.work / f'feat_{tag}_{fold}', ignore_errors=True)
            WT_RAW = {**keep, **w}
            dirs = {'A': str(self.work / f'tab_{tag}A'), 'B': str(self.work / f'tab_{tag}B')}
            agg, per_ = run_test(f'lc{n}', self.S['test'], self.D, tag, ['B1L+', 'pbcP'], False, dirs, self.amax_te,
                                 self.workers)
            s = summarize_test(agg, per_, ['B1L+', 'pbcP'], self.boot)
            lc[str(n)] = {pop: dict(pbcP=s['models']['pbcP'][pop]['1']['auc_w'], B1Lp=s['models']['B1L+'][pop]['1']['auc_w'],
                                    d=boot_delta(s, 'pbcP', 'B1L+', pop, 1)) for pop in POPS[:2]}
        WT_RAW = keep
        full = self.res['trace']['val_even']['models']
        lc[str(len(self.S['F']))] = {pop: dict(pbcP=full['pbcP'][pop]['1']['auc_w'], B1Lp=full['B1L+'][pop]['1']['auc_w'],
                                               d=dict(d=full['pbcP'][pop]['1'].get('d_ref'),
                                                      lo=full['pbcP'][pop]['1'].get('d_ref_ci', [None, None])[0],
                                                      hi=full['pbcP'][pop]['1'].get('d_ref_ci', [None, None])[1]))
                                     for pop in POPS[:2]}
        sizes = sorted(int(k) for k in lc if k.isdigit())
        if len(sizes) >= 2:
            step = lc[str(sizes[-1])]['CSR']['pbcP'] - lc[str(sizes[-2])]['CSR']['pbcP']
            lc['pbcL_trigger'] = dict(step=step, build=bool(step >= .005), sizes=sizes[-2:])
        log('learning curve', {k: v for k, v in lc.items()})
        trig = lc.get('pbcL_trigger', {}).get('build', False)
        if trig or self.a.pbcl or self.smoke:
            self.pbcl('trigger fired' if trig else ('forced (--pbcl)' if self.a.pbcl else 'smoke: code path only'))

    # pbcL -------------------------------------------------------------------------------------------------------
    def pbcl(self, why):
        """tables from the corpus train split (full-128 requests not in cal / hold / val / val2 / val3), B1L+ and
        pbc-P (buckets 0-1, h1) fitted on all of F with them, tested on val even; reported separately"""
        global WT_RAW
        self.tables()
        lc = self.res.setdefault('learning_curve', {})
        corpus = Path(self.a.corpus)
        if not (corpus / 'splits.json').exists() or not (corpus / 'compact').is_dir():
            lc['pbcL'] = dict(skipped=f'corpus not found at {corpus} (needs splits.json and compact/)', why=why)
            log('pbcL:', lc['pbcL']['skipped'])
            return
        sp = json.loads((corpus / 'splits.json').read_text(encoding='utf-8'))['splits']
        ex = set(self.D.hash3)
        for k in ('cal', 'hold', 'val', 'val2'):
            ex |= {m['canonical_hash'] for m in self.D.meta2[k]}
        rows = [r for r in sp['train'] if r['decode_length'] == T_DEC and r['canonical_hash'] not in ex]
        if self.smoke:
            rows = rows[::max(1, len(rows) // 16)][:16]
        rows.sort(key=lambda r: (r['shard'], r['shard_index']))
        items = [(r['shard'], int(r['shard_index']), r['canonical_hash']) for r in rows]
        bench = defaultdict(int)
        for r in rows:
            bench[r['benchmark']] += 1
        d = self.work / 'tab_L'
        sig = hashlib.sha1(json.dumps([str(corpus.resolve()), [it[2] for it in items], self.amax_tr,
                                       CODE_VERSION]).encode()).hexdigest()[:16]
        mf = d / 'meta.json'
        t0 = time.time()
        if mf.exists() and json.loads(mf.read_text())['sig'] == sig and (d / 'acc.npz').exists():
            with np.load(d / 'acc.npz') as z:
                acc = {k: (z[k].astype(np.float64) if z[k].ndim else float(z[k])) for k in z.files}
            meta = json.loads(mf.read_text())
            log(f'pbcL tables: counts cached ({meta["n_ok"]} requests), tables re-derived')
        else:
            d.mkdir(parents=True, exist_ok=True)
            nch = max(1, min(self.workers, -(-len(items) // 8)))
            per = -(-len(items) // nch)
            jobs = [(str(corpus), items[j:j + per], self.amax_tr, str(d / f'part_{j // per}.npz'))
                    for j in range(0, len(items), per)]
            acc, n_ok, bad = None, 0, []
            with ctx().Pool(max(1, min(self.workers, len(jobs)))) as pool:
                for part, n, b in pool.imap_unordered(corpus_count_job, jobs):
                    with np.load(part) as z:
                        acc = acc_add(acc, {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files})
                    os.remove(part)
                    n_ok += n
                    bad += b
            np.savez(d / 'acc.npz', **{k: np.asarray(v, np.float32) for k, v in acc.items()})
            meta = dict(sig=sig, n_ok=n_ok, n_bad=len(bad), bench=dict(bench), corpus=str(corpus))
            log(f'pbcL tables: {n_ok} corpus requests ({len(bad)} skipped: not 128 valid tokens), '
                f'{time.time() - t0:.0f}s')
        summary = derive(acc, d)
        TABS.pop(str(d), None)
        acc = None
        meta['summary'] = summary
        meta['tabsig'] = tab_sig(d)
        mf.write_text(json.dumps(meta))
        rates, _ = rates_for(self.S['F'], self.per, self.cap)
        nr = build_rows('pbcl', self.S['F'], self.D, d, rates, self.amax_tr, self.workers, self.work, ext=False,
                        keep_b=(0, 1))
        w = fit_rows('pbcl', 'A', 'pbcl', fit_plan('lc'), nr, self.workers, self.work)
        w.update({k.replace('pbcl|A|', 'pbcl|B|', 1): v for k, v in w.items()})     # one model: bag = itself
        if not self.a.keep_work:
            shutil.rmtree(self.work / 'feat_pbcl', ignore_errors=True)
        keep = dict(WT_RAW)
        WT_RAW = {**keep, **w}
        agg, per_ = run_test('pbcl', self.S['test'], self.D, 'pbcl', ['B1L+', 'pbcP'], False,
                             {'A': str(d), 'B': str(d)}, self.amax_te, self.workers)
        WT_RAW = keep
        s = summarize_test(agg, per_, ['B1L+', 'pbcP'], self.boot)
        lc['pbcL'] = dict(why=why, n_tables=meta['n_ok'], n_skipped=meta['n_bad'], bench=meta['bench'],
                          n_fit=len(self.S['F']), corpus=str(corpus),
                          **{pop: dict(pbcP=s['models']['pbcP'][pop]['1']['auc_w'],
                                       B1Lp=s['models']['B1L+'][pop]['1']['auc_w'],
                                       d=boot_delta(s, 'pbcP', 'B1L+', pop, 1)) for pop in POPS[:2]})
        log('pbcL', {k: v for k, v in lc['pbcL'].items() if k != 'bench'})
        self.save()

    # names ------------------------------------------------------------------------------------------------------
    def load_models(self):
        global WT_RAW
        mp = self.out / 'pbc_models.json'
        if not WT_RAW:
            if not mp.exists():
                raise SystemExit(f'{mp} missing: run trace first')
            WT_RAW = json.loads(mp.read_text(encoding='utf-8'))
        pool_init(WT_RAW, EXTRA)

    def names(self):
        self.tables()
        self.load_models()
        outs = ['pbcp', 'b1lp', 'b3l', 'pbce', 'p0']
        wr = ['pbcp', 'b1lp', 'b3l'] + (['pbce'] if self.a.pbce else [])
        for n in wr:
            (self.ndata / f'extl_{n}').mkdir(parents=True, exist_ok=True)
        # V1 again, now with the fitted models (names only: the row features do not depend on the weights)
        v1n = gate_v1(self.D, self.S, self.dirs, True, self.smoke, wiring=False)
        self.res.setdefault('gates', {})['V1_names_fitted'] = v1n
        log('V1 (fitted models)', 'PASS' if v1n['ok'] else 'FAIL', v1n['names'])
        if not v1n['ok']:
            self.res['gates']['all_ok'] = False
        jobs = []
        odd = [('val', i) for i in range(1, 128, 2)][:1 if self.smoke else 64] if self.a.val_all else []
        if odd:
            for n in wr:
                (self.ndata / f'extl_{n}_insample').mkdir(parents=True, exist_ok=True)
        for split, keys in (('val', self.S['names_val']), ('cal', self.S['names_cal']), ('val3', self.S['val3']),
                            ('val', odd)):
            for k in keys:
                r, pc, pl = self.D.req(k)
                ins = k in odd                       # val odd is in F: in-sample names never share a directory
                write = {n: str(self.ndata / (f'extl_{n}_insample' if ins else f'extl_{n}') / f'{split}_{k[1]}.npy')
                         for n in wr}
                jobs.append((k, r, pc, pl, self.dirs, outs, write, split in ('val', 'val3') and not ins))
        cnts = defaultdict(lambda: defaultdict(list))
        t0 = time.time()
        tt = []
        with ctx().Pool(max(1, min(self.workers, len(jobs))), initializer=pool_init, initargs=(WT_RAW, EXTRA)) as pool:
            for j, (k, cnt, dt) in enumerate(pool.imap_unordered(names_job, jobs)):
                tt.append(dt)
                for n, c in cnt.items():
                    cnts[k[0]][n].append(c)
                if (j + 1) % max(1, len(jobs) // 8) == 0:
                    log(f'names: {j + 1}/{len(jobs)} requests ({np.mean(tt):.1f}s per request per worker)')
        log(f'names: {len(jobs)} requests in {time.time() - t0:.0f}s -> {self.ndata}/extl_{{{",".join(wr)}}}')
        self.res['timing_names_per_request_s'] = float(np.mean(tt)) if tt else None
        # existing names on val even
        ex = [n for n in EXISTING if existing_available(n)]
        miss = [n for n in EXISTING if n not in ex]
        if miss:
            log('names rows missing on this machine (skipped):', miss)
        reqs = [i for _, i in self.S['names_val']]
        ejobs = [(n, i) for n in ex for i in reqs if n != 'grul1']
        if ejobs:
            with ctx().Pool(max(1, min(self.workers, len(ejobs)))) as pool:
                for n, i, c in pool.imap_unordered(existing_job, ejobs):
                    cnts['val'][n].append(c)
        spec = {}
        for split in ('val', 'val3'):
            sp = {}
            for n, rs in cnts[split].items():
                sp[n] = SM.summarize(rs)
                sp[n]['pred_gain'] = pred_gain(sp[n])
            if split == 'val' and 'grul1' in ex and not self.smoke and 'V3' in self.res.get('gates', {}) and \
                    'summary' in self.res['gates']['V3']:
                sp['grul1'] = dict(self.res['gates']['V3']['summary'])
                sp['grul1']['pred_gain'] = pred_gain(sp['grul1'])
            elif split == 'val' and 'grul1' in ex:
                rs = [SM.counts(masks(self.D.r['val'][i]), np.load(HERE / f'data/extl_grul1/val_{i}.npy').astype(np.int64))
                      for i in reqs]
                sp['grul1'] = SM.summarize(rs)
                sp['grul1']['pred_gain'] = pred_gain(sp['grul1'])
            spec['val_even' if split == 'val' else 'val3'] = sp
        self.res['names'] = dict(spec=spec, missing=miss, written=wr, dir=str(self.ndata),
                                 requests=dict(val=[i for _, i in self.S['names_val']],
                                               val_odd_insample=[i for _, i in odd],
                                               cal=len(self.S['names_cal']), val3=len(self.S['val3'])),
                                 val_odd_in_sample=bool(odd),
                                 insample_dirs=[str(self.ndata / f'extl_{n}_insample') for n in wr] if odd else [])
        if self.a.p3cal and not self.smoke:
            self.p3cal(wr)
        self.save()

    def p3cal(self, wr):
        from diagnostics.flowsim.synth_names import merge_cal
        ncal = len(self.S['names_cal'])
        with ctx().Pool(max(1, min(self.workers, len(wr)))) as pool:
            cals = pool.map(cal_job, [(n, str(self.ndata / f'extl_{n}'), ncal) for n in wr])
        merge_cal(cals, 'pbc1')
        self.res['names']['p3cal'] = {n: rho for n, _, rho in cals}
        log('p3cal merged into out/p3cal.json for', wr)


WT_RAW = {}


# ───────────────────────────── 2026-10-17 (M30 stage 2): Qwen3-30B-A3B trace fit ─────────────────────────────
# `python -m diagnostics.flowsim.pbc_stats m30trace --out diagnostics/flowsim/out/m30/pbc --workers 54` (FLOWSIM_MODEL=
# qwen30b only). The same tables, rows, IRLS fits and cross-fit bagging as the 235B trace (Run.tables, build_rows,
# fit_rows, run_test, summarize_test); left out because they rest on 235B fits or 235B-only data: gate V2 / B1 (val odd
# of routes_v2), B2 (wm_causal.json, the shipped erd weights), V3 (235B grul1 names), V4 (paper statistics, descriptive),
# stacking (grul1 names on cal), names, pbcL (235B corpus). Discrimination is read on the calibration / analysis
# requests cal 0-31 (the evaluation set val 0-63 is not read before the grid). Gates (stop with exit 2): V5 fold
# balance; sets (F = training only, no overlap with test / hold / val); V1 causality on cal 0 (features and the rows
# extract_rows / test_rows build); every hook model (B3L, B1L+, pbcP, pbcE; 5 buckets; folds A, B; window lag 1) fitted,
# finite and converged; within-(request, anchor) AUC at h = 1 above chance (> 0.55) for B3L, pbcP, pbcE in C∪SR and SL.
# Writes <out>/pbc_models.json (+ pbc_models.meta.json: model, sha1, sets, table signatures), <out>/pbc_work/tab_{A,B,F},
# <out>/pbc_trace.json, <out>/pbc_tables.md, <out>/pbc_stats.log.
M30_HOOK_MODELS = ('B3L', 'B1L+', 'pbcP', 'pbcE')
M30_AUC_MIN = .55


def feat_points_m30(r, pc, plen, dirs, upto):
    """feat_points without erd's shipped pi (235B weights): every feature set (A, B, F tables) at anchors upto - 1, upto"""
    tabs = {f: load_tab(dirs[f]) for f in ('A', 'B', 'F')}
    pfs = {f: pf0_of(pc, plen, tabs[f]) for f in tabs}
    M = masks(r)
    out = {}
    for a, H, sa, s, _, _ in walk(M, r, upto):
        if a >= upto - 1:
            out[a] = np.concatenate([anchor_feats(a, H, sa, tabs[f], pfs[f])[0] for f in ('A', 'B', 'F')], 1)
    return out


def wiring_check_m30(r, r2, pc, plen, dirs, u, lb, key):
    """wiring_check with test_rows(extras=False) (no erd pi / F-table columns)"""
    out = {}
    tr = [extract_rows(key, x, pc, plen, dirs['A'], np.ones(5), u, True, True, None, range(5), with_q=True)
          for x in (r, r2)]
    ok = True
    for b in range(5):
        (F1, _, a1, q1), (F2, _, a2, q2) = tr[0][b], tr[1][b]
        k1, k2 = known_rows(a1, q1, u, lb), known_rows(a2, q2, u, lb)
        ok &= bool(np.array_equal(a1[k1], a2[k2]) and np.array_equal(q1[k1], q2[k2]) and np.array_equal(F1[k1], F2[k2]))
    out['extract_rows'] = bool(ok)
    te = [test_rows(x, pc, plen, dirs, False, None, u) for x in (r, r2)]
    k1, k2 = known_rows(te[0]['a'], te[0]['q'], u, lb), known_rows(te[1]['a'], te[1]['q'], u, lb)
    out['test_rows'] = bool(all(np.array_equal(te[0][c][k1], te[1][c][k2]) for c in ('a', 'q', 'bk', 'A', 'B')))
    out['n_rows_compared'] = int(k1.sum())
    return out


def gate_v1_m30(D, S, dirs, smoke):
    """gate V1 for 30B (48 layers): perturb tokens > u and token u's layers >= lb of cal 0; features at anchor u - 1 and
    layers < lb of anchor u bit-identical (A, B, F tables) and the rows extract_rows / test_rows build; the
    perturbation must show outside the boundary"""
    rng = np.random.default_rng(SEED + 1)
    key = S['test'][0]
    r, pc, plen = D.req(key)
    T = r.shape[0]
    pts = [(1, 0), (1, 25), (9, 19), (40, L - 1)] + ([] if smoke else [(T - 6, 11), (77, 32)])
    res = dict(key=key_str(key), points=[], ok=True, scope='pbc / baseline features and the training / test row '
                                                               'wiring (no erd pi, no names)')
    for u, lb in pts:
        r2 = perturb(r, u, lb, rng)
        f1 = feat_points_m30(r, pc, plen, dirs, u)
        f2 = feat_points_m30(r2, pc, plen, dirs, u)
        same = np.array_equal(f1[u][:lb * X], f2[u][:lb * X]) and np.array_equal(f1[u - 1], f2[u - 1])
        moved = (lb < L and not np.array_equal(f1[u][lb * X:], f2[u][lb * X:])) or lb == L
        w = wiring_check_m30(r, r2, pc, plen, dirs, u, lb, key)
        ok = bool(same and moved and w['extract_rows'] and w['test_rows'])
        res['points'].append(dict(u=u, l=lb, identical=bool(same), perturbation_visible=bool(moved), wiring=w))
        res['ok'] &= ok
    return res


class RunM30(Run):
    """the 30B trace fit (see the block comment above); Run's tables() is reused as is"""

    def __init__(self, a):
        if MC.IS_DEFAULT:
            raise SystemExit('m30trace: set FLOWSIM_MODEL=qwen30b in the shell (this is the Qwen3-30B-A3B fit)')
        MC.check_env()
        self.a = a
        self.smoke = a.smoke
        out = Path(a.out) if a.out else MC.PATHS['out'] / ('pbc_smoke' if a.smoke else 'pbc')
        out = out if out.is_absolute() else HERE / out
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.work = Path(a.work) if a.work else out / 'pbc_work'
        self.work.mkdir(parents=True, exist_ok=True)
        Log.path = out / 'pbc_stats.log'
        self.workers = a.workers
        self.cap = 200_000 if a.smoke else a.cap
        self.boot = 100 if a.smoke else a.boot
        self.amax_tr = 40 if a.smoke else T_DEC - 2
        self.amax_te = 40 if a.smoke else T_DEC - 5
        self.J = out / 'pbc_trace.json'
        self.res = {}
        log(f'pbc_stats m30trace model={MC.MODEL} L={L} smoke={a.smoke} workers={a.workers} out={out} work={self.work}')
        self.D = Data()
        self.S = make_sets(self.D, a.smoke)
        self.dirs = {f: str(self.work / f'tab_{f}') for f in ('A', 'B', 'F')}
        self.res['config'] = dict(model=MC.MODEL, L=L, smoke=a.smoke, cap=self.cap, boot=self.boot,
                                  amax_train=self.amax_tr, amax_test=self.amax_te, F=len(self.S['F']),
                                  A=len(self.S['A']), B=len(self.S['B']), test=len(self.S['test']),
                                  test_set='cal 0-31 (calibration / analysis)', workers=a.workers,
                                  numpy=np.__version__, code_sig=code_sig(), routes=str(MC.PATHS['routes']),
                                  routes_md5=hashlib.md5(MC.PATHS['routes'].read_bytes()).hexdigest())
        EXTRA.clear()

    def save_m30(self):
        tmp = self.J.with_name(self.J.name + '.tmp')
        tmp.write_text(jdump(self.res), encoding='utf-8')
        os.replace(tmp, self.J)
        (self.out / 'pbc_tables.md').write_text(render_m30(self.res), encoding='utf-8')

    def sets_check(self):
        """F = training requests only (cal 32-159); no request of F in test / hold / val (by key and by prompt hash)"""
        F, T_ = set(self.S['F']), set(self.S['test'])
        want = set(MC.KEYS30['F'])
        h = lambda k: self.D.meta2[k[0]][k[1]]['canonical_hash']
        others = {('hold', i) for i in range(self.D.r['hold'].shape[0])} | \
                 {('val', i) for i in range(self.D.r['val'].shape[0])} | T_
        hf = {h(k) for k in F}
        ok = F <= want and not (F & others) and not (hf & {h(k) for k in others}) and \
            set(self.S['A']) | set(self.S['B']) == F and not (set(self.S['A']) & set(self.S['B']))
        for n, v in self.S['lc'].items():
            ok &= set(v['keys']) <= F
        return dict(ok=bool(ok), F=len(F), F_first=key_str(min(F)), F_last=key_str(max(F)),
                    roles=sorted({self.D.meta2[k[0]][k[1]].get('role') for k in F}),
                    test_roles=sorted({self.D.meta2[k[0]][k[1]].get('role') for k in T_}))

    def fit_main_m30(self):
        """fit_main without the stacking diagnostic; the models file is written whole (temp + rename) with a sidecar"""
        global WT_RAW
        self.tables()
        mp = self.out / 'pbc_models.json'
        allw = {}
        for tag_fold, tabset, half in (('A', 'A', 'B'), ('B', 'B', 'A')):
            rates, nb = rates_for(self.S[half], self.per, self.cap)
            log(f'fold {tag_fold}: tables {tabset} -> rows of {half} ({len(self.S[half])} requests), bucket counts '
                f'{nb.astype(int).tolist()}, rates {np.round(rates, 4).tolist()}')
            self.res.setdefault('training', {})[tag_fold] = dict(bucket_counts=nb.tolist(), rates=rates.tolist())
            n = build_rows(f'main_{tag_fold}', self.S[half], self.D, self.work / f'tab_{tabset}', rates, self.amax_tr,
                           self.workers, self.work)
            self.res['training'][tag_fold]['rows'] = n
            allw.update(fit_rows('main', tag_fold, f'main_{tag_fold}', fit_plan('main'), n, self.workers, self.work))
            if not self.a.keep_work:
                shutil.rmtree(self.work / f'feat_main_{tag_fold}', ignore_errors=True)
        WT_RAW = allw
        raw = json.dumps(allw).encode('utf-8')
        tmp = mp.with_name(mp.name + '.tmp')
        tmp.write_bytes(raw)
        os.replace(tmp, mp)
        meta = dict(model=MC.MODEL, L=L, models_sha1=hashlib.sha1(raw).hexdigest()[:16], n_models=len(allw),
                    F=[key_str(k) for k in self.S['F']], A=[key_str(k) for k in self.S['A']],
                    B=[key_str(k) for k in self.S['B']],
                    tabsig={f: tab_sig(self.work / f'tab_{f}') for f in ('A', 'B', 'F')}, code_sig=code_sig(),
                    routes_md5=self.res['config']['routes_md5'], smoke=self.smoke)
        mt = mp.with_name('pbc_models.meta.json')
        tmp = mt.with_name(mt.name + '.tmp')
        tmp.write_text(json.dumps(meta, indent=1), encoding='utf-8')
        os.replace(tmp, mt)
        log(f'models: {len(allw)} -> {mp} (sha1 {meta["models_sha1"]}), meta {mt}')
        self.res['models_meta'] = {k: v for k, v in meta.items() if k not in ('F', 'A', 'B')}
        self.res['models_summary'] = {k: dict(n=v['n'], pos_rate=v['pos_rate'], iters=v['iters'], conv=v['converged'],
                                              cols=v['cols'], w=v['w']) for k, v in allw.items()
                                      if k.split('|')[3] in ('0', '6', '7') and k.split('|')[2] in ('0', '1', '2')}

    def models_gate(self):
        """every hook model (window lag 1, 5 buckets, folds A and B) present, finite, converged"""
        bad = []
        for fold in ('A', 'B'):
            for b in range(5):
                for mn in M30_HOOK_MODELS:
                    m = WT_RAW.get(wkey('main', fold, b, 0, mn))
                    if m is None:
                        bad.append(f'{fold} b{b} {mn}: missing')
                        continue
                    if not (np.isfinite(m['w']).all() and np.isfinite(m['mu']).all() and np.isfinite(m['sd']).all()):
                        bad.append(f'{fold} b{b} {mn}: not finite')
                    if not m['converged']:
                        bad.append(f'{fold} b{b} {mn}: not converged ({m["iters"]} iterations)')
        notconv = [k for k, m in WT_RAW.items() if not m['converged']]
        return dict(ok=not bad, bad=bad, n_models=len(WT_RAW), not_converged_any_window=notconv)

    def learning_curve_m30(self):
        """learning_curve with the cal 0-31 test set and no pbcL (descriptive)"""
        global WT_RAW
        lc = self.res.setdefault('learning_curve', {})
        keep = dict(WT_RAW)
        for n, sub in self.S['lc'].items():
            tag = f'lc{n}'
            accA, perA, _ = run_tables(f'{tag}A', sub['A'], self.D, self.workers, self.work, self.amax_tr)
            accB, perB, _ = run_tables(f'{tag}B', sub['B'], self.D, self.workers, self.work, self.amax_tr)
            per = {**perA, **perB}
            w = {}
            for fold, tabset, half in (('A', 'A', 'B'), ('B', 'B', 'A')):
                rates, _ = rates_for(sub[half], per, self.cap)
                nr = build_rows(f'{tag}_{fold}', sub[half], self.D, self.work / f'tab_{tag}{tabset}', rates,
                                self.amax_tr, self.workers, self.work, ext=False, keep_b=(0, 1))
                w.update(fit_rows(tag, fold, f'{tag}_{fold}', fit_plan('lc'), nr, self.workers, self.work))
                if not self.a.keep_work:
                    shutil.rmtree(self.work / f'feat_{tag}_{fold}', ignore_errors=True)
            WT_RAW = {**keep, **w}
            dirs = {'A': str(self.work / f'tab_{tag}A'), 'B': str(self.work / f'tab_{tag}B')}
            agg, per_ = run_test(f'lc{n}', self.S['test'], self.D, tag, ['B1L+', 'pbcP'], False, dirs, self.amax_te,
                                 self.workers)
            s = summarize_test(agg, per_, ['B1L+', 'pbcP'], self.boot)
            lc[str(n)] = {pop: dict(pbcP=s['models']['pbcP'][pop]['1']['auc_w'], B1Lp=s['models']['B1L+'][pop]['1']['auc_w'],
                                    d=boot_delta(s, 'pbcP', 'B1L+', pop, 1)) for pop in POPS[:2]}
        WT_RAW = keep
        full = self.res['trace']['cal_a']['models']
        lc[str(len(self.S['F']))] = {pop: dict(pbcP=full['pbcP'][pop]['1']['auc_w'], B1Lp=full['B1L+'][pop]['1']['auc_w'],
                                               d=dict(d=full['pbcP'][pop]['1'].get('d_ref'),
                                                      lo=full['pbcP'][pop]['1'].get('d_ref_ci', [None, None])[0],
                                                      hi=full['pbcP'][pop]['1'].get('d_ref_ci', [None, None])[1]))
                                     for pop in POPS[:2]}
        log('learning curve', {k: v for k, v in lc.items()})

    def trace_m30(self):
        global WT_RAW
        t0 = time.time()
        tm = self.res.setdefault('timing_s', {})
        G = self.res.setdefault('gates', {})
        G['sets'] = self.sets_check()
        log('sets', G['sets'])
        self.tables()
        tm['tables'] = time.time() - t0
        G['V5'] = gate_v5(self.S, self.D)
        log('V5', 'PASS' if G['V5']['ok'] else 'FAIL', G['V5']['sizes'])
        t1 = time.time()
        G['V1'] = gate_v1_m30(self.D, self.S, self.dirs, self.smoke)
        tm['V1'] = time.time() - t1
        log('V1', 'PASS' if G['V1']['ok'] else 'FAIL', [(p['u'], p['l'], p['identical'], p['perturbation_visible'],
                                                         p['wiring']['extract_rows'], p['wiring']['test_rows'])
                                                        for p in G['V1']['points']])
        self.save_m30()
        if not (G['sets']['ok'] and G['V5']['ok'] and G['V1']['ok']):
            log('!!! M30 GATE FAILED before the fit:', [g for g in ('sets', 'V5', 'V1') if not G[g]['ok']])
            return 2
        t1 = time.time()
        self.fit_main_m30()
        tm['fit'] = time.time() - t1
        G['models'] = self.models_gate()
        log('models', 'PASS' if G['models']['ok'] else 'FAIL', G['models']['bad'][:8])
        self.save_m30()
        if not G['models']['ok']:
            return 2
        t1 = time.time()
        agg, per = run_test('cal_a', self.S['test'], self.D, 'main', TRACE_MODELS, False, self.dirs, self.amax_te,
                            self.workers)
        summ = summarize_test(agg, per, TRACE_MODELS, self.boot)
        summ['attrib'] = {pop: boot_delta(summ, 'pbcP', 'B3L', pop, 1) for pop in POPS}
        summ['pbcE_vs_pbcP'] = {pop: boot_delta(summ, 'pbcE', 'pbcP', pop, 1) for pop in POPS}
        self.res.setdefault('trace', {})['cal_a'] = {k: v for k, v in summ.items() if k != '_boot'}
        tm['test'] = time.time() - t1
        auc = {f'{mn} {pop}': summ['models'][mn][pop]['1']['auc_w'] for mn in ('B3L', 'pbcP', 'pbcE')
               for pop in POPS[:2]}
        G['discrimination'] = dict(ok=bool(all(np.isfinite(v) and v > M30_AUC_MIN for v in auc.values())),
                                   min=M30_AUC_MIN, auc_h1=auc, set='cal 0-31')
        log('discrimination (cal 0-31, h=1)', 'PASS' if G['discrimination']['ok'] else 'FAIL',
            {k: round(v, 4) for k, v in auc.items()})
        self.save_m30()
        if not G['discrimination']['ok']:
            return 2
        if not self.a.no_lc:
            t1 = time.time()
            self.learning_curve_m30()
            tm['learning_curve'] = time.time() - t1
        G['all_ok'] = True
        self.res['elapsed_s'] = time.time() - t0
        self.save_m30()
        log(f'm30trace done in {time.time() - t0:.0f}s -> {self.J}, {self.out / "pbc_models.json"}')
        return 0


def render_m30(res):
    """a short table of the 30B trace fit (pbc_tables.md)"""
    L_ = ['# PbC statistics on Qwen3-30B-A3B (trace fit, M30 stage 2)', '']
    c = res.get('config', {})
    L_.append(f"model {c.get('model')}, F {c.get('F')} (A {c.get('A')}, B {c.get('B')}), test {c.get('test')} "
              f"({c.get('test_set')}), smoke {c.get('smoke')}, code_sig {c.get('code_sig')}")
    L_.append('')
    G = res.get('gates', {})
    for g in ('sets', 'V5', 'V1', 'models', 'discrimination'):
        if g in G:
            L_.append(f"- gate {g}: {'PASS' if G[g].get('ok') else 'FAIL'}")
    tr = res.get('trace', {}).get('cal_a')
    if tr:
        L_ += ['', '| model | ' + ' | '.join(f'{POPN[p]} h{h}' for p in POPS for h in HS) + ' |',
               '|---|' + '---|' * (len(POPS) * len(HS))]
        for mn in TRACE_MODELS:
            m = tr['models'].get(mn)
            if m:
                L_.append(f'| {LABEL.get(mn, mn)} | ' + ' | '.join(f4(m[p][str(h)]['auc_w']) for p in POPS for h in HS)
                          + ' |')
        L_ += ['', 'within-(request, anchor) AUC, pair-weighted; cal 0-31']
    lc = res.get('learning_curve')
    if lc:
        L_ += ['', '| F requests | pbc-P C∪SR | B1L+ C∪SR | pbc-P SL | B1L+ SL |', '|---|---|---|---|---|']
        for n in sorted((k for k in lc if k.isdigit()), key=int):
            v = lc[n]
            L_.append(f"| {n} | {f4(v['CSR']['pbcP'])} | {f4(v['CSR']['B1Lp'])} | {f4(v['SL']['pbcP'])} | "
                      f"{f4(v['SL']['B1Lp'])} |")
    return '\n'.join(L_) + '\n'


# ───────────────────────────── report ─────────────────────────────
def f4(v, d=4):
    return '–' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.{d}f}'


def decide(res, split):
    tr = res.get('trace', {}).get(split, {})
    nm = res.get('names', {}).get('spec', {}).get(split, {})
    if 'models' not in tr:
        return None
    out = {}
    dA = {}
    for pop in ('CSR', 'SL'):
        e = tr['models']['pbcP'][pop]['1']
        dA[pop] = dict(d=e.get('d_ref'), lo=e.get('d_ref_ci', [np.nan, np.nan])[0], hi=e.get('d_ref_ci', [np.nan, np.nan])[1])
    out['dA'] = dA
    dG = None
    if 'pbcp' in nm and 'b1lp' in nm:
        dG = nm['pbcp']['pred_gain'] - nm['b1lp']['pred_gain']
    out['dG'] = dG
    port_dA = any(dA[p]['lo'] is not None and dA[p]['lo'] > .01 for p in dA)
    port = (dG is not None and dG >= .5) or port_dA
    null = (dG is not None and dG < .25) and all(dA[p]['hi'] is not None and dA[p]['hi'] < .01 for p in dA)
    out['port_by_dA_alone'] = bool(port_dA)
    if dG is None:
        out['outcome'] = 'PENDING (ΔG needs names)'           # never decided without ΔG (prereg)
    else:
        out['outcome'] = 'PORT' if port else ('NULL' if null else 'SMALL')
    att = {}
    if 'pbce' in nm and 'pbcp' in nm:
        att['dG_pbcE_minus_pbcP'] = nm['pbce']['pred_gain'] - nm['pbcp']['pred_gain']
        att['port_pbcE'] = bool(att['dG_pbcE_minus_pbcP'] >= .5)
    b3 = {pop: tr['models']['pbcP'][pop]['1']['auc_w'] - tr['models']['B3L'][pop]['1']['auc_w'] for pop in ('CSR', 'SL')}
    att['pbcP_minus_B3L'] = b3
    att['training_fix'] = bool(all(v <= .005 for v in b3.values()))
    st = tr.get('stacking', {})
    if st and st.get('CSR_h1', {}).get('lit'):
        sd = {pop: st[f'{pop}_h1']['lit']['d'] for pop in ('CSR', 'SL') if st.get(f'{pop}_h1', {}).get('lit')}
        att['stacking_delta'] = sd
        att['grul1_subsumes'] = bool(all(v < .005 for v in sd.values()))
        sn = {pop: st[f'{pop}_h1']['nolook']['d'] for pop in ('CSR', 'SL') if st.get(f'{pop}_h1', {}).get('nolook')}
        if sn:
            att['stacking_delta_no_lookahead'] = sn
            att['grul1_subsumes_no_lookahead'] = bool(all(v < .005 for v in sn.values()))
    out['attribution'] = att
    return out


def render(res):
    W = ['# PbC 통계 → eviction 특징: trace 검정 (pre-registered)', '']
    pr = res.get('prereg', {})
    cfg = res.get('config', {})
    W.append(f"prereg: **{pr.get('status')}** sha256 `{pr.get('sha256')}` stamp {pr.get('stamp')} · "
             f"{'**SMOKE RUN — numbers are not results**' if cfg.get('smoke') else 'full run'} · F {cfg.get('F')} "
             f"(A {cfg.get('A')} / B {cfg.get('B')}), test val even {cfg.get('test')}, val3 {cfg.get('val3')}")
    W.append('')
    G = res.get('gates', {})
    if G:
        W += ['## 게이트', '']
        if not G.get('all_ok', False):
            W += ['> **!!! VALIDITY GATE FAILED — the results below must not be read !!!**', '']
        W += ['| gate | 결과 | 값 |', '|---|---|---|']
        if 'V1' in G:
            v = G['V1']
            nf = G.get('V1_names_fitted')
            wr = [p['wiring'] for p in v['points'] if 'wiring' in p]
            W.append(f"| V1 causality | {'PASS' if v['ok'] and (nf is None or nf['ok']) else 'FAIL'} | features "
                     f"{sum(p['identical'] for p in v['points'])}/{len(v['points'])} decision points identical "
                     f"(perturbation visible outside: {sum(p['perturbation_visible'] for p in v['points'])}); "
                     + (f"row builders: training {sum(w['extract_rows'] for w in wr)}/{len(wr)}, test "
                        f"{sum(w['test_rows'] for w in wr)}/{len(wr)} ({sum(w['n_rows_compared'] for w in wr):,} test rows); "
                        if wr else '') +
                     f"names rows {sum(p['identical'] for p in v['names'])}/{len(v['names'])}"
                     + (f", fitted {sum(p['identical'] for p in nf['names'])}/{len(nf['names'])}" if nf else '')
                     + '. Scope: pbc/baseline features, row wiring, names — not the stacking grul1 columns |')
        if 'V2' in G and 'C' in G['V2']:
            v = G['V2']
            W.append(f"| V2 predict30b | {'PASS' if v['ok'] else 'FAIL'} | C y1 {v['C']['auc']:.4f} (ref 0.7356), "
                     f"ageing y1 {v['ageing']['auc']:.4f} (ref 0.6771) {v.get('smoke_note', '')} |")
        if 'V3' in G:
            v = G['V3']
            W.append(f"| V3 spec | {'PASS' if v['ok'] else 'FAIL'} | " +
                     (f"MI_cache {v['mi_cache']:.1f} ({v['mi_cur']:.1f} / {v['mi_stale']:.1f}), ref 144.8 (54.3 / 90.5) "
                      f"{v.get('smoke_note', '')}" if 'mi_cache' in v else 'grul1 names missing') + ' |')
        if 'V4' in G:
            v = G['V4']
            a, b = v['a'], v['b']
            W.append(f"| V4 paper stats (labels) | (a) {'PASS' if a['ok'] else 'FAIL'} | top-1 row top-26 mass "
                     f"{a['top1_row_top26_mass'] * 100:.1f}% (paper 62, gate 56–68); all rows {a['all_rows_mean'] * 100:.1f}%, "
                     f"marginal {a['marginal_top26_mass'] * 100:.1f}% → X, K26 = **{v['label_X_K26']}** |")
            W.append(f"| | (b) | pooled (token-weighted, deciding) overlap k=5/10/20 "
                     + '/'.join(f'{x * 100:.0f}' for x in b['pooled']['overlap'])
                     + f", ρ {b['pooled']['spearman_mean']:.2f} (request-weighted: "
                     + '/'.join(f'{x * 100:.0f}' for x in b['pooled'].get('request_weighted', {}).get('overlap', []))
                     + f"); per request " + '/'.join(f'{x * 100:.0f}' for x in b['per_request']['overlap'])
                     + f", ρ {b['per_request']['spearman_mean_over_requests']:.2f} (paper 60/75/90, 0.77–0.9; match = "
                       f"overlap ≥ paper − 10 pt, ρ ≥ 0.77) → **{v['label_Pf0']}** |")
        if 'V5' in G:
            v = G['V5']
            W.append(f"| V5 domain balance | {'PASS' if v['ok'] else 'FAIL'} | A {v['A']} / B {v['B']} |")
        W.append('')
    lab = dict(LABEL)
    if G.get('V4', {}).get('label_X_K26') == 'our table':
        lab['P0'] = 'P0 (K26, our table)'
        lab['loo_x'] = 'pbc-P −X (our table)'
    for split, title in (('val_even', 'val even (descriptive)'), ('val3', 'val3 (confirmatory)')):
        tr = res.get('trace', {}).get(split)
        if not tr or 'models' not in tr:
            if tr and 'skipped' in tr:
                W += [f'## {title}: skipped ({tr["skipped"]})', '']
            continue
        W += [f'## 모집단 — {title}', '']
        for pop in POPS:
            pp = tr['populations'][pop]
            W += [f"### {POPN[pop]} — n {pp['1']['n']:,}, base y≤1 {pp['1']['base']:.3f} / y≤2 {pp['2']['base']:.3f} / "
                  f"y≤4 {pp['4']['base']:.3f}", '',
                  '| row | AUC_w h1 | h2 | h4 | ΔA h1 vs B1L+ [95% CI] | pooled AUC h1 | AP h1 | Brier h1 | slope h1 |',
                  '|---|---|---|---|---|---|---|---|---|']
            for mn in EVAL[:13]:
                e = tr['models'][mn][pop]
                d = e['1'].get('d_ref')
                ci = e['1'].get('d_ref_ci')
                rl = lab[mn] + (' — Δ constant in this population: 0.5 by construction, uninformative'
                                if mn == 'R' and pop in ('CSR', 'SL') else '')
                W.append(f"| {rl} | {f4(e['1']['auc_w'])} | {f4(e['2']['auc_w'])} | {f4(e['4']['auc_w'])} | "
                         + (f"{d:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if d is not None and ci else '–') + ' | '
                         f"{f4(e['1'].get('auc_pooled'))} | {f4(e['1'].get('ap_pooled'))} | {f4(e['1'].get('brier'))} | "
                         f"{f4(e['1'].get('slope'), 3)} |")
            W.append('')
        if 'p0_pass_rate_C' in tr:
            W += [f"P0 binary pass rate on C∪SR (K26 ≥ 1): {tr['p0_pass_rate_C']:.3f} (pre-registered prediction ≥ 0.95)", '']
        e1, e0 = tr['models']['pbcP'], tr['models']['B1L+']
        W += ['### 세부 (h1 within AUC, pbc-P − B1L+)', '', '| 구분 | C∪SR | SL |', '|---|---|---|']
        for j, nmn in enumerate(('a∈[1,8)', 'a∈[8,32)', 'a∈[32,T−5]')):
            W.append(f"| {nmn} | " + ' | '.join(f"{f4(e1[p]['1']['by_anchor'][j])} − {f4(e0[p]['1']['by_anchor'][j])}"
                                                 for p in ('CSR', 'SL')) + ' |')
        for j in range(3):
            W.append(f"| plen tercile {j + 1} | " + ' | '.join(f"{f4(e1[p]['1']['by_plen'][j])} − {f4(e0[p]['1']['by_plen'][j])}"
                                                               for p in ('CSR', 'SL')) + ' |')
        for b in tr['benches']:
            W.append(f"| {b} | " + ' | '.join(f"{f4(e1[p]['1']['by_bench'][b])} − {f4(e0[p]['1']['by_bench'][b])}"
                                               for p in ('CSR', 'SL')) + ' |')
        W.append('')
        st = tr.get('stacking', {})
        if st and any(v.get('lit') for v in st.values()):
            W += ['### stacking (fit cal 0–63, test here; within AUC Δ [95% CI])', '',
                  'grul1 columns: γ = m//8+1 ("earliest group that knows m", the decision reading) also know token a\'s '
                  'layers m < m\' < 8γ — a within-token look-ahead for C-role points, '
                  'favouring "grul1 subsumes"; γ = m//8 is the no-look-ahead bound (lacks S_{a,m}). Outside V1.', '',
                  '| pop, h | [F0+grul1] → +pbc-P cols | [F0⁺+grul1] → +tables | bound γ=m//8: [F0+grul1] → +pbc-P cols |',
                  '|---|---|---|---|']
            for k, v in st.items():
                W.append(f"| {k} | " + ' | '.join(f"{v[x]['d']:+.4f} [{v[x]['lo']:+.4f}, {v[x]['hi']:+.4f}]" if v.get(x) else '–'
                                                 for x in ('lit', 'tab', 'nolook')) + ' |')
            W.append('')
    nm = res.get('names', {}).get('spec', {})
    for split in ('val_even', 'val3'):
        sp = nm.get(split)
        if not sp:
            continue
        W += [f'## 지목 (EXL names) — spec metric, {split}', '',
              '| names | MI_cache (cur / stale) | MI_cache+ | J: C / SR / SL / A23 | 예측 이득 (pt) |', '|---|---|---|---|---|']
        for n in NAME_ROWS:
            if n not in sp:
                continue
            s = sp[n]
            W.append(f"| {NLABEL.get(n, n)} | {s['mi_cache']:.1f} ({s['mi_cur']:.1f} / {s['mi_stale']:.1f}) | "
                     f"{s['mi_cache_plus']:.1f} | " + ' / '.join(f"{s['classes'][c]['J']:.2f}" for c in SM.CLS)
                     + f" | {s['pred_gain']:.2f} |")
        W += ['', '(예측 이득 = 0.051·MI_cur + 0.0218·MI_stale + 1.345, logistic family 안의 차이로만 읽음)', '']
    if res.get('names', {}).get('missing'):
        W += [f"names rows not available here: {res['names']['missing']}", '']
    lc = res.get('learning_curve')
    if lc:
        W += ['## learning curve (stratified subsamples of F; within AUC h1)', '',
              '| n | C∪SR pbc-P / B1L+ / Δ | SL pbc-P / B1L+ / Δ |', '|---|---|---|']
        for k in sorted((k for k in lc if k.isdigit()), key=int):
            W.append(f'| {k} | ' + ' | '.join(f"{f4(lc[k][p]['pbcP'])} / {f4(lc[k][p]['B1Lp'])} / "
                                               f"{f4((lc[k][p]['d'] or {}).get('d'))}" for p in ('CSR', 'SL')) + ' |')
        if 'pbcL_trigger' in lc:
            t = lc['pbcL_trigger']
            W.append(f"\npbcL trigger (C∪SR pbc-P, last step): {t['step']:+.4f} → "
                     f"{'**pbcL REQUIRED**' if t['build'] else 'not needed'}")
        pl = lc.get('pbcL')
        if pl:
            W.append('')
            if 'skipped' in pl:
                W.append(f"pbcL: **not built** ({pl['skipped']})")
            else:
                W.append(f"pbcL ({pl['why']}; tables from {pl['n_tables']:,} corpus train requests, model fitted on F "
                         f"{pl['n_fit']}; reported separately, not in the decision):")
                W += ['', '| | C∪SR pbc-P / B1L+ / Δ [95% CI] | SL pbc-P / B1L+ / Δ [95% CI] |', '|---|---|---|']
                W.append('| pbcL | ' + ' | '.join(
                    f"{f4(pl[p]['pbcP'])} / {f4(pl[p]['B1Lp'])} / {f4((pl[p]['d'] or {}).get('d'))} "
                    f"[{f4((pl[p]['d'] or {}).get('lo'))}, {f4((pl[p]['d'] or {}).get('hi'))}]" for p in ('CSR', 'SL')) + ' |')
        W.append('')
    W += ['## 결정 (pre-registered)', '']
    for split in ('val_even', 'val3'):
        d = decide(res, split)
        if d is None:
            continue
        valid = res.get('gates', {}).get('all_ok', False) and res.get('prereg', {}).get('status') == 'ok' and \
            not cfg.get('smoke')
        W.append(f"**{split}: {d['outcome']}**" + ('' if valid else '  _(not valid: gate failed, prereg missing / not '
                                                                    'stamped before the run, or smoke)_'))
        if d['dG'] is None and d.get('port_by_dA_alone'):
            W.append('- (ΔA alone already meets the PORT condition; the outcome is still PENDING until ΔG exists)')
        W.append(f"- ΔG (pbc-P − B1L+ names, predicted pt) = {f4(d['dG'], 2)}  [PORT ≥ 0.5; NULL < 0.25]")
        for pop in ('CSR', 'SL'):
            x = d['dA'][pop]
            W.append(f"- ΔA {POPN[pop]} h1 = {f4(x['d'])} [{f4(x['lo'])}, {f4(x['hi'])}]  [PORT: lower > 0.01; NULL: upper < 0.01 on both]")
        a = d['attribution']
        if 'dG_pbcE_minus_pbcP' in a:
            W.append(f"- pbc-E − pbc-P ΔG = {a['dG_pbcE_minus_pbcP']:.2f} pt → pbc-E {'ported' if a['port_pbcE'] else 'not ported'} (needs ≥ 0.5)")
        W.append(f"- pbc-P − B3L (h1): C∪SR {f4(a['pbcP_minus_B3L']['CSR'])}, SL {f4(a['pbcP_minus_B3L']['SL'])} → "
                 + ('**training fix** (Plan B runs erdL, not pbc)' if a['training_fix'] else 'not the training fix alone'))
        if 'stacking_delta' in a:
            W.append(f"- stacking Δ (h1, grul1 at γ = m//8+1, within-token look-ahead): "
                     + ', '.join(f'{POPN[k]} {v:+.4f}' for k, v in a['stacking_delta'].items())
                     + (' → **grul1 subsumes the tables**' if a['grul1_subsumes'] else ' → tables add beyond grul1'))
            if 'stacking_delta_no_lookahead' in a:
                W.append(f"  - bound γ = m//8 (no look-ahead): " + ', '.join(
                    f'{POPN[k]} {v:+.4f}' for k, v in a['stacking_delta_no_lookahead'].items())
                    + (' (agrees)' if a['grul1_subsumes_no_lookahead'] == a['grul1_subsumes'] else
                       (' → record: "grul1 subsumes the tables only with within-token look-ahead"'
                        if a['grul1_subsumes'] else ' → tables add beyond grul1 only without its look-ahead')))
        elif split == 'val_even' and res.get('stacking_skipped'):
            W.append(f"- stacking diagnostic: **SKIPPED** ({res['stacking_skipped']}) — attribution incomplete")
        if d['outcome'] == 'NULL':
            W.append('- record: "paper-defined statistics add < 0.01 AUC and < 0.25 pt beyond layer-unit IDs at batch 1"')
        t = (res.get('learning_curve') or {}).get('pbcL_trigger')
        if split == 'val_even' and t and t.get('build'):
            pl = res['learning_curve'].get('pbcL', {})
            W.append('- **pbcL REQUIRED** (192 → 384 added ≥ 0.005 on C∪SR): '
                     + ('built, reported above (not part of this decision)' if pl and 'skipped' not in pl else
                        f"NOT built here ({pl.get('skipped', 'no corpus')}) — run `pbcl --corpus <dir>`"))
        W.append('')
    return '\n'.join(W) + '\n'


# ───────────────────────────── main ─────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['prereg', 'gates', 'trace', 'names', 'all', 'report', 'pbcl', 'm30trace'])
    ap.add_argument('--workers', type=int, default=min(32, os.cpu_count() or 4))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--work', default=None)
    ap.add_argument('--cap', type=int, default=CAP)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--stamp', default=None)
    ap.add_argument('--pbce', action='store_true', help='also write data/extl_pbce')
    ap.add_argument('--p3cal', action='store_true', help='calibrate the written names and merge into out/p3cal.json')
    ap.add_argument('--keep_work', action='store_true')
    ap.add_argument('--val_all', action='store_true',
                    help='also write names for val odd (spec 4A step 1 "val 0-127") into data/extl_<name>_insample/; '
                         'they are in F, i.e. in-sample, and are not scored (the EXL grids run val even: --reqs 64 '
                         '--stride 2)')
    ap.add_argument('--pbcl', action='store_true', help='build pbcL even if the learning-curve trigger does not fire')
    ap.add_argument('--corpus', default=str(HERE.parents[1] / 'data/corpus'),
                    help='corpus root with splits.json and compact/ (pbcL)')
    ap.add_argument('--skip_disk_check', action='store_true')
    ap.add_argument('--no_lc', action='store_true', help='m30trace: skip the learning curve (2026-10-17)')
    a = ap.parse_args()
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(errors='replace')     # Windows consoles (cp949) cannot print every symbol of the tables
        except (AttributeError, ValueError):
            pass
    t0 = time.time()
    if a.cmd == 'm30trace':                  # 2026-10-17 (M30 stage 2): Qwen3-30B-A3B fit (RunM30); exit 2 = a gate failed
        raise SystemExit(RunM30(a).trace_m30())
    if a.cmd == 'prereg':
        out = Path(a.out) if a.out else (HERE / ('out/pbc_smoke' if a.smoke else 'out'))
        out = out if out.is_absolute() else HERE / out
        out.mkdir(parents=True, exist_ok=True)
        Log.path = out / 'pbc_stats.log'
        write_prereg(out, a.stamp or datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
        return
    out = Path(a.out) if a.out else (HERE / ('out/pbc_smoke' if a.smoke else 'out'))
    out = out if out.is_absolute() else HERE / out
    if a.smoke:
        # a smoke run writes its own prereg (status AUTO_AT_RUN_START, never 'ok'); a full run never does
        out.mkdir(parents=True, exist_ok=True)
        if check_prereg(out)['status'] not in ('AUTO_AT_RUN_START', 'ok'):
            Log.path = out / 'pbc_stats.log'
            write_prereg(out, AUTO_STAMP + datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'))
    elif a.cmd == 'all':
        pr = check_prereg(out)
        if pr['status'] != 'ok':
            raise SystemExit(f"prereg {pr['status']} in {out}: write and stamp it before the run "
                             f"(python -m diagnostics.flowsim.pbc_stats prereg --stamp <time>); a full run never "
                             f"writes it itself")
    R = Run(a)
    tm = R.res.setdefault('timing_s', {})
    for step, fn in (('gates', R.gates), ('trace', R.trace), ('names', R.names)):
        if a.cmd in (step, 'all'):
            t1 = time.time()
            fn()
            tm[step] = time.time() - t1
    if a.cmd == 'pbcl':
        t1 = time.time()
        R.pbcl('forced (pbcl command)')
        tm['pbcl'] = time.time() - t1
    R.res['elapsed_s'] = time.time() - t0
    R.save()
    d = decide(R.res, 'val_even')
    if d:
        log('DECISION val even:', d['outcome'], 'dG', d['dG'], 'dA', d['dA'])
    log(f'done in {time.time() - t0:.0f}s -> {R.out / "pbc_trace.json"}, {R.out / "pbc_tables.md"}')


if __name__ == '__main__':
    main()
