# -*- coding: utf-8 -*-
"""Expected-reuse-distance hook for the PbC statistics.

Per-layer next-opportunity probabilities from the models the trace test fitted (out/pbc_models.json, cross-fit on F
with the fold tables out/pbc_work/tab_{A,B}), computed with pbc_stats' own code (walk, anchor_feats, bag_logit; nothing
here re-implements a feature), for the engine's per-layer erd hook (stats.PassStats, engine `layer_pass`).

  pi_table(model, r, pc, plen) -> float32 [T + 1, P]: row a + 1 = sigmoid(bagged within-1 logit) of every page at
  anchor a (a = -1: the prefill-only anchor), i.e. P(e in S_{a+1,m} | layer m's routing of tokens <= a, the request's
  prompt counts, tables and weights fitted on F). Row a + 1 of layer m depends on layer m's routing of tokens <= a
  only (pbc_stats gate V1; `check` repeats it on this function), so the engine may read it once layer m of token a
  has been gated. Rows are rounded to float32 on every path (one value per page whatever computes it).

Hooked stats (run.py `stats=`): erdL = B3L (erd's features, refit on F at the natural class rate), erd-b1lp = B1L+,
erd-pbcp = pbc-P, erd-pbce = pbc-E; each enters the shipped erd key E = d0 + L (1 - pi) / pi unchanged.

  python -m diagnostics.flowsim.pbc_erd check [--work DIR] [--models FILE]     causality, wiring, timing (one request)
  python -m diagnostics.flowsim.pbc_erd p3cal --names pbcp b1lp pbce b3l --workers 4
        (calibration of the EXL names data/extl_<name>/cal_0..63 for grid pbc1, merged into out/p3cal.json, tag pbc1)
  python -m diagnostics.flowsim.pbc_erd checkg [--gru-model DIR]      (2026-10-16, venv-torch: erd-pbceg's causality
        with the GRU recomputed on the perturbed routing; cal 0 and val 1, outside every decision set)
Env: PBC_WORK (default out/pbc_work: tab_A, tab_B), PBC_MODELS (default out/pbc_models.json); erd-pbceg only:
PBC_FUSE (default out/pbc_fuse_eg.json: the hold-fit fusion), PBC_GRU (default data/gruc_grul1: gru_prep.py's scores);
erd-pbcer (reported row, pbc-E refit on hold without the GRU): PBC_FUSE_R (default out/pbc_fuse_er.json).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import L, X, K, P
from diagnostics.flowsim import pbc_stats as PS
from diagnostics.flowsim import model_cfg as MC          # 2026-10-17 (M30 stage 2); unset FLOWSIM_MODEL = 235B as before

HERE = Path(__file__).resolve().parent
MODEL_OF = {'erdL': 'B3L', 'erd-b1lp': 'B1L+', 'erd-pbcp': 'pbcP', 'erd-pbce': 'pbcE'}
WI = 0                                   # window k1 = lag 1 = within 1: the next opportunity of the page's layer
_ST = {}
# 2026-10-15 (grid lsfix; design critique P1', "hazard-E"). erd's key E = d0 + L (1 - pi) / pi = d0 + L sum_k (1 - pi)^k has
# a geometric token term. erd-pbch keeps d0 and replaces the geometric survival S_k (k = opportunities of the page's
# layer after the anchor) by pbcP's own window models (pbc_stats.WINDOWS; the same features and fold tables as erd-pbcp):
#   buckets 0-2 (Delta 0, 1, 2-3): S_1 = 1 - p(lag 1), S_2 = 1 - p(within 2), S_4 = 1 - p(within 4); S_2 <= S_1 and
#     S_4 <= S_2 enforced by a running minimum; S_3 = sqrt(S_2 S_4)
#   buckets 3-4 (no within models were fitted): S_k = prod_{j <= k} (1 - p(lag j)), k <= 4 (independence assumed)
#   tail sum_{k >= 5} S_k = S_4 (1 - h_b) / h_b, h_b = HAZ_TAIL[b]: the count-based conditional hazard
#     P(used at +j | not used at +1 .. +j-1) of bucket b, pooled over j = 5..8, on F's traces (`tail` recomputes it)
# The table holds pi_eff = 1 / (1 + sum_k S_k), so the unchanged erd key gives E = d0 + L sum_k S_k exactly (no engine
# change; erd's pi_post at a use is the same row). Geometric windows (p(lag j) = pi, p(within h) = 1 - (1 - pi)^h,
# h_b = pi) give pi_eff = pi (hazard_sum's identity, test_engine LsfFix).
HAZ_OF = {'erd-pbch': 'pbcP'}
HAZ_WI = (0, 1, 2, 3, 6, 7)              # lag 1..4, within 2, within 4
HAZ_NEED = {0: (0, 1, 2, 3, 4), 1: (3, 4), 2: (3, 4), 3: (3, 4), 6: (0, 1, 2), 7: (0, 1, 2)}   # wi -> buckets that use it
HAZ_J = (5, 8)
# `python -m diagnostics.flowsim.pbc_erd tail` on F = cal 64-255 + val2 + val odd (pbc_stats.make_sets), routes_v2.npz
# md5 ebab2d92de6a7faf4d6ca23387d4fbd3, decode anchors a = 0 .. T - 9 (every page, every layer); fixed 2026-10-15:
# 384 requests, events / at risk per bucket 3788385 / 39512013, 3131312 / 35431584, 4911326 / 61163933,
# 6404451 / 94484247, 21365340 / 1595037665
HAZ_TAIL = (0.09587932156228031, 0.08837629161597743, 0.08029774671291985, 0.06778326761708753, 0.01339488117981214)
# 2026-10-16 (grid pbcg):
# erd-pbceg = pbc-E's pi fused with the layer-wise GRU grul1. At every decode anchor a >= 0, a page of bucket 0-2 takes
#   z' = ((X - mu_b) / sd_b) @ w_b[:3] + w_b[3],   X = [z_pbcE, g1, g2]
# z_pbcE = pbc-E's fold-averaged within-1 logit exactly as erd-pbce computes it (bag_logit), g1 / g2 = grul1's per-layer
# log-softmax for that expert at that layer for token a + 1 / a + 2, computed when layers 0..m of token a are known
# (k = m + 1; gru_prep.py, the Q2 study's q2_gru.scores 'c'); GRU row a belongs to table row a + 1 (anchor a). (mu, sd,
# w) per bucket = the Q2 study's 'pbcE+gru_c' y1 logistic refitted on hold exactly as q2_hold.py (pbcg_report fusefit),
# stored in PBC_FUSE. Buckets 3-4 and the prefill-only row 0 keep pbc-E's value. A fusion with mu 0, sd 1, w (1, 0, 0, 0)
# gives erd-pbce's table bit for bit (test_engine FuseHook).
# erd-pbcer (reported only; review of the build): the same per-bucket logistic refit on hold WITHOUT the GRU ('pbcE_recal',
# X = [z_pbcE]; stored as the 3-feature form with GRU weights exactly 0, PBC_FUSE_R), so erd-pbceg - erd-pbcer is what
# the GRU adds and erd-pbcer - erd-pbce is what the refit of pbc-E's per-bucket scale and intercept alone does. It reads
# no GRU file (pass_stats gives it zeros; fuse_setup refuses a GRU-free model whose GRU weights are not 0).
FUSE_OF = {'erd-pbceg': 'pbcE', 'erd-pbcer': 'pbcE'}
FUSE_FILE = {'erd-pbceg': ('PBC_FUSE', 'out/pbc_fuse_eg.json'), 'erd-pbcer': ('PBC_FUSE_R', 'out/pbc_fuse_er.json')}
FUSE_GRU_FREE = ('erd-pbcer',)
FUSE_B = (0, 1, 2)
FUSE_NF = 3
_FU = {}                                 # model -> {path, par, sha1, meta}
# GRU score files (gru_prep.py): the sidecar must name this variant and the gru_prep.py that is installed next to this
# file (sha256), so a file from another variant, an older gru_prep or a hand-made sidecar without these keys is refused
GRU_VARIANT = dict(variant='c', k='m+1')
GRU_KC = np.arange(L) + 1                # variant 'c': layer m's row knows layers 0..m of the current token
# 2026-10-17 (stage 2): the models whose tables / models / fusion this hook has.
# run.py (30B branch) stops a statistics row unless its model is listed. Default paths per model: 235B = the literals
# below (unchanged); 30B = out/m30/pbc (trace fit, pbc_stats m30trace), out/m30/pbc_fuse_eg.json (m30_fuse.py),
# data/m30/gruc_grul1 (m30_gru.py, which also is the code a 30B score file's sidecar must name: gru_prep.py is the
# 235B writer; score-file sidecars record which writer version was used).
MODELS_READY = ('qwen235b', 'qwen30b')
GRU_CODE = 'gru_prep.py'
GRU_DIR = 'data/gruc_grul1'
PBC_WORK, PBC_MODELS = 'out/pbc_work', 'out/pbc_models.json'
if not MC.IS_DEFAULT:
    FUSE_FILE = {'erd-pbceg': ('PBC_FUSE', 'out/m30/pbc_fuse_eg.json'), 'erd-pbcer': ('PBC_FUSE_R', 'out/m30/pbc_fuse_er.json')}
    GRU_CODE = 'm30_gru.py'
    GRU_DIR = 'data/m30/gruc_grul1'
    PBC_WORK, PBC_MODELS = 'out/m30/pbc/pbc_work', 'out/m30/pbc/pbc_models.json'
    HAZ_TAIL = None                      # fitted on 235B F (erd-pbch is not a 30B row; haz_row stops)


def gru_kc_sha1(kc=None):
    return hashlib.sha1(np.ascontiguousarray(GRU_KC if kc is None else kc, np.int64).tobytes()).hexdigest()


def gru_code_sha256():
    """sha256 of the installed gru_prep.py (the code that writes the score files; 30B: m30_gru.py)"""
    return hashlib.sha256((HERE / GRU_CODE).read_bytes()).hexdigest()


# These writer pairs differ only in comments and docstrings. Accept the prior hash only while the installed writer
# matches the corresponding cleaned version; any future code change requires score files to be regenerated.
GRU_COMMENT_ONLY_VERSIONS = {
    'gru_prep.py': (
        'ddfa89e60ad8f80f86a043d6613b01f479419713efd21ab873263219a4f40785',
        '4e87cacdafc5e4a6bf4f8c7a6a3543c01d0837ecefc9d5425c4a61183a2a15ba',
    ),
    'm30_gru.py': (
        'e26c56c41a57c5c0111c230fac92de476bec793d66db42ad213c45374e9b6d4c',
        '6383cd842f61471f3b168b38b22396fc19c3f3447dae8b7c6c56d489aae1e42e',
    ),
}


def gru_meta_problems(meta, sig=None, sha=None, seql=None):
    """what is wrong with a score file's sidecar (empty = fine): route_sig (sig), file sha256 (sha), seql sha1 (seql),
    variant / k / kc_sha1 and code_sha256 (= the installed gru_prep.py)"""
    bad = []
    if not isinstance(meta, dict):
        return ['sidecar is not a json object']
    if sig is not None and meta.get('route_sig') != sig:
        bad.append(f'route_sig {str(meta.get("route_sig"))[:16]} is not this request\'s {sig[:16]}')
    if sha is not None and meta.get('sha256') != sha:
        bad.append(f'sha256 {sha[:16]} differs from its sidecar {str(meta.get("sha256"))[:16]}')
    if seql is not None and meta.get('seql_sha1') != seql:
        bad.append(f'made with seql {meta.get("seql_sha1")}, want {seql}')
    for k, v in GRU_VARIANT.items():
        if meta.get(k) != v:
            bad.append(f'{k} {meta.get(k)!r} is not {v!r}')
    if meta.get('kc_sha1') != gru_kc_sha1():
        bad.append(f'kc_sha1 {meta.get("kc_sha1")!r} is not variant c\'s')
    installed_sha = gru_code_sha256()
    allowed_shas = {installed_sha}
    cleaned_sha, previous_sha = GRU_COMMENT_ONLY_VERSIONS[GRU_CODE]
    if installed_sha == cleaned_sha:
        allowed_shas.add(previous_sha)
    if meta.get('code_sha256') not in allowed_shas:
        bad.append(f'code_sha256 {str(meta.get("code_sha256"))[:16]} is not the installed gru_prep.py\'s '
                   f'{installed_sha[:16]}')
    return bad


def fuse_path(model='erd-pbceg'):
    env, dflt = FUSE_FILE[model]
    return Path(os.environ.get(env, HERE / dflt))


def fuse_setup(path=None, model='erd-pbceg'):
    """the fusion parameters of a FUSE_OF model (PBC_FUSE / PBC_FUSE_R), validated, once per process (a new path
    reloads)"""
    path = Path(path) if path else fuse_path(model)
    e = _FU.get(model)
    if e is not None and e['path'] == str(path):
        return e
    if not path.exists():
        raise RuntimeError(f'{path}: fusion parameters missing (pbcg_report fusefit writes them)')
    raw = path.read_bytes()
    d = json.loads(raw.decode('utf-8'))
    par = {}
    for b in FUSE_B:
        e = d['buckets'][str(b)]
        mu, sd, w = (np.asarray(e[k], np.float64) for k in ('mu', 'sd', 'w'))
        if mu.shape != (FUSE_NF,) or sd.shape != (FUSE_NF,) or w.shape != (FUSE_NF + 1,):
            raise RuntimeError(f'{path}: bucket {b} has mu {mu.shape} sd {sd.shape} w {w.shape}')
        if not (np.isfinite(mu).all() and np.isfinite(w).all() and np.isfinite(sd).all() and (sd > 0).all()):
            raise RuntimeError(f'{path}: bucket {b} has non-finite parameters or sd <= 0')
        if model in FUSE_GRU_FREE and (w[1] != 0 or w[2] != 0):
            raise RuntimeError(f'{path}: {model} is GRU-free but bucket {b} has GRU weights {w[1:3].tolist()}')
        par[b] = (mu, sd, w)
    if not MC.IS_DEFAULT and d.get('flowsim_model') != MC.MODEL:     # 2026-10-17 (M30): the file names its model
        raise RuntimeError(f'{path}: fusion of model {d.get("flowsim_model")!r}, this process is {MC.MODEL}')
    _FU[model] = dict(path=str(path), par=par, sha1=hashlib.sha1(raw).hexdigest()[:16], meta=d)
    return _FU[model]


def fuse_provenance(model='erd-pbceg'):
    """what a FUSE_OF table was built with (run.py records it as 'pbc_fuse' with the request's GRU file hash)"""
    fu = fuse_setup(model=model)
    g = fu['meta'].get('gru') or {}
    return dict(fuse_sha1=fu['sha1'], model=fu['meta'].get('model'), label=fu['meta'].get('label'),
                fit_on=fu['meta'].get('fit_on'), seql_sha1=g.get('seql_sha1'))


def fuse_logit(z, bk, g, par=None):
    """z [n] pbc-E logits, bk [n] buckets, g [n, 2] GRU log-probabilities (token a + 1, a + 2) -> fused logits [n]
    (float64; buckets outside FUSE_B unchanged) - q2_fuse.apply on X = [z, g1, g2] per bucket"""
    par = par or fuse_setup()['par']
    out = np.array(z, np.float64, copy=True)
    bk = np.asarray(bk)
    for b in FUSE_B:
        sel = np.flatnonzero(bk == b)
        if sel.size == 0:
            continue
        mu, sd, w = par[b]
        X = np.column_stack([out[sel], np.asarray(g[sel, 0], np.float64), np.asarray(g[sel, 1], np.float64)])
        out[sel] = ((X - mu) / sd) @ w[:-1] + w[-1]
    return out


def route_sig(r, pc, plen):
    """sha256 of one request's decode routing [T, L, 8], prompt counts [L, X] and prompt length (dtype-free: int16 /
    int64 / str), the key gru_prep.py writes into a score file's sidecar and the hook checks"""
    r = np.asarray(r)
    h = hashlib.sha256()
    h.update(repr(tuple(r.shape)).encode())
    h.update(np.ascontiguousarray(r, np.int16).tobytes())
    h.update(np.ascontiguousarray(np.asarray(pc), np.int64).tobytes())
    h.update(str(int(plen)).encode())
    return h.hexdigest()


def gru_dir():
    return Path(os.environ.get('PBC_GRU', HERE / GRU_DIR))


def load_gru(split, i, r, pc, plen, gdir=None, model='erd-pbceg'):
    """(scores float16 [T, P, 2], provenance) of request i of split ('cal', 'val', 'val3', 'hold') from gru_prep.py's
    files; r = the request's full stored routing (the file covers all of it). Stops unless the sidecar's route_sig is
    this request's, the file's sha256 is the sidecar's, the GRU weights are the fusion's (seql sha1), and the sidecar
    names variant 'c' (k = m + 1, kc_sha1) and the installed gru_prep.py (code_sha256; gru_meta_problems)."""
    gdir = Path(gdir or gru_dir())
    f, sf = gdir / f'{split}_{i}.npy', gdir / f'{split}_{i}.json'
    if not (f.exists() and sf.exists()):
        raise RuntimeError(f'{f}: GRU scores missing (gru_prep.py writes {split}_{i}.npy + .json)')
    meta = json.loads(sf.read_text(encoding='utf-8'))
    rs = route_sig(r, pc, plen)
    raw = f.read_bytes()
    sh = hashlib.sha256(raw).hexdigest()
    want = (fuse_setup(model=model)['meta'].get('gru') or {}).get('seql_sha1')
    if not want:
        raise RuntimeError(f'{fuse_path(model)}: the fusion names no GRU (gru.seql_sha1)')
    bad = gru_meta_problems(meta, rs, sh, want)
    if bad:
        raise RuntimeError(f'{f}: ' + '; '.join(bad))
    g = np.load(f)
    T = np.asarray(r).shape[0]
    if g.dtype != np.float16 or g.shape != (T, L, X, 2) or not np.isfinite(g).all():
        raise RuntimeError(f'{f}: {g.dtype} {g.shape} (want float16 {(T, L, X, 2)}, finite)')
    return g.reshape(T, P, 2), dict(gru_file=f.name, gru_sha256=sh[:16], route_sig=rs[:16],
                                    gru_seql_sha1=meta.get('seql_sha1'), gru_code=str(meta.get('code_sha256'))[:16],
                                    gru_torch=meta.get('torch'))


def setup(work=None, models=None):
    """load the bagged weights into pbc_stats (its bag_logit reads PS.WT) and the fold tables, once per process"""
    if work is None and models is None and _ST:
        return _ST
    work = Path(work or os.environ.get('PBC_WORK', HERE / PBC_WORK))
    models = Path(models or os.environ.get('PBC_MODELS', HERE / PBC_MODELS))
    key = (str(work), str(models))
    if _ST.get('key') == key:
        return _ST
    raw = models.read_bytes()
    wt = json.loads(raw.decode('utf-8'))
    if not MC.IS_DEFAULT:                # 2026-10-17 (M30): the fit's sidecar names this model and these exact weights
        mt = models.with_name('pbc_models.meta.json')
        meta = json.loads(mt.read_text(encoding='utf-8')) if mt.exists() else {}
        if meta.get('model') != MC.MODEL or meta.get('L') != L or \
                meta.get('models_sha1') != hashlib.sha1(raw).hexdigest()[:16]:
            raise RuntimeError(f'{models}: sidecar {mt.name} names model {meta.get("model")} L {meta.get("L")} sha1 '
                               f'{meta.get("models_sha1")} (want {MC.MODEL}, {L}, {hashlib.sha1(raw).hexdigest()[:16]})')
    for fold in ('A', 'B'):
        for b in range(5):
            for mn in set(MODEL_OF.values()):
                k = PS.wkey('main', fold, b, WI, mn)
                if k not in wt:
                    raise RuntimeError(f'{models}: model {k} missing (needs the full pbc_stats trace fit)')
    PS.pool_init(wt, {})
    dirs = {f: work / f'tab_{f}' for f in ('A', 'B')}
    for f, d in dirs.items():
        if not (d / 'p.npy').exists():
            raise RuntimeError(f'{d}: fold tables missing (pbc_stats gates/trace write them to <work>/tab_{f})')
        if not MC.IS_DEFAULT and np.load(d / 'p.npy').shape != (L, X):          # 2026-10-17 (M30)
            raise RuntimeError(f'{d}: fold table of shape {np.load(d / "p.npy").shape}, the engine has {(L, X)}')
    tabsig = {}
    for f, d in dirs.items():
        mf = d / 'meta.json'
        tabsig[f] = json.loads(mf.read_text())['tabsig'] if mf.exists() else PS.tab_sig(d)
    _ST.clear()
    _ST.update(key=key, dirs={f: str(d) for f, d in dirs.items()},
               prov=dict(models_sha1=hashlib.sha1(raw).hexdigest()[:16], tabsig=tabsig, work=str(work),
                         code_sig=PS.code_sig()))
    return _ST


def provenance():
    return dict(setup()['prov'])


def hazard_sum(p, bk, h):
    """hazard-E's token term. p: {wi: P(window) [n]} for wi in HAZ_WI (an entry may hold anything where its bucket does
    not use it, HAZ_NEED); bk [n] pbc bucket; h tail hazard [n] or scalar, in (0, 1). Returns (sum_k S_k [n], viol [n]:
    buckets 0-2 whose raw S_1 >= S_2 >= S_4 did not hold before the running minimum)."""
    bk = np.asarray(bk)
    lo = bk <= 2
    f = lambda wi: np.where(np.isfinite(p[wi]), p[wi], .5).astype(np.float64)
    h = np.broadcast_to(np.asarray(h, np.float64), bk.shape)
    s1 = 1 - f(0)
    s2r, s4r = 1 - f(6), 1 - f(7)
    viol = lo & ((s2r > s1) | (s4r > s2r))
    s2 = np.minimum(s2r, s1)
    s4 = np.minimum(s4r, s2)
    t2 = s1 * (1 - f(1))
    t3 = t2 * (1 - f(2))
    t4 = t3 * (1 - f(3))
    S2, S3, S4 = np.where(lo, s2, t2), np.where(lo, np.sqrt(s2 * s4), t3), np.where(lo, s4, t4)
    return s1 + S2 + S3 + S4 + S4 * (1 - h) / h, viol


def haz_row(mn, FA, FB, bk):
    """(pi_eff, pi_k1, viol) [P] of one anchor from the bagged window logits of model mn (pi_k1 = erd-pbcp's pi)"""
    if HAZ_TAIL is None:
        raise RuntimeError('pbc_erd.HAZ_TAIL not set (run `pbc_erd tail` and fix the constants; 30B: not fitted)')
    p = {}
    for wi in HAZ_WI:
        z = PS.bag_logit('main', mn, wi, FA, FB, bk)
        sel = np.isin(bk, HAZ_NEED[wi])
        if np.isnan(z[sel]).any():
            raise RuntimeError(f'{mn}: window {wi} has no model for buckets {np.unique(bk[sel & np.isnan(z)]).tolist()}')
        p[wi] = 1 / (1 + np.exp(-np.clip(np.where(sel, z, 0.), -30, 30)))
    tot, viol = hazard_sum(p, bk, np.asarray(HAZ_TAIL, np.float64)[bk])
    return 1 / (1 + tot), p[0], viol


def haz_provenance():
    """what an erd-pbch table was built with (run.py records it as 'pbc_haz' on those rows only)"""
    sig = hashlib.sha1(json.dumps([HAZ_OF, HAZ_WI, HAZ_NEED, HAZ_J, HAZ_TAIL], sort_keys=True).encode()).hexdigest()[:16]
    return dict(tail=list(HAZ_TAIL) if HAZ_TAIL is not None else None, j=list(HAZ_J), sig=sig)


def tail_counts(r, j=HAZ_J):
    """one request's tail-hazard counts per bucket: at every decode anchor a <= T - 1 - j[1], for every page, at[b] +=
    1[no use at a+1 .. a+k-1] and ev[b] += 1[first use at a+k], k = j[0] .. j[1]; b = the page's bucket at a"""
    M = PS.masks(r)
    T = M.shape[0]
    Mf = M.reshape(T, P)
    bka = PS.buckets_all(M).astype(np.int64)
    at, ev = np.zeros(5), np.zeros(5)
    for a in range(T - j[1]):
        none = np.ones(P, bool)
        for k in range(1, j[1] + 1):
            u = Mf[a + k]
            if k >= j[0]:
                at += np.bincount(bka[a], weights=none, minlength=5)
                ev += np.bincount(bka[a], weights=none & u, minlength=5)
            none &= ~u
    return at, ev


def pi_table(model, r, pc, plen, gru=None, logit=False):
    """float32 [T + 1, P]: row a + 1 = bagged within-1 pi at anchor a, a = -1 .. T - 1 (names_core's anchor loop).
    A HAZ_OF model (erd-pbch) gives hazard-E's pi_eff instead (haz_row; the same anchors, features and tables).
    A FUSE_OF model (erd-pbceg, 2026-10-16) needs gru = the request's GRU scores [T, P, 2] (load_gru): at anchors a >= 0
    the pages of buckets 0-2 take fuse_logit(pbc-E's logit, gru[a]) (GRU row a = table row a + 1); buckets 3-4 and row 0
    keep pbc-E's (erd-pbcer: GRU weights 0, gru = zeros). logit=True (not for HAZ_OF) returns (table, logits float64
    [T + 1, P]); for a FUSE_OF model the
    logits are [2, T + 1, P]: [0] = pbc-E's (before the fusion), [1] = the fused ones the table holds (pbcg_report V-F)."""
    st = setup()
    hz = model in HAZ_OF
    fz = model in FUSE_OF                                        # 2026-10-16
    mn = HAZ_OF[model] if hz else (FUSE_OF[model] if fz else MODEL_OF.get(model, model))
    tabA, tabB = PS.load_tab(st['dirs']['A']), PS.load_tab(st['dirs']['B'])
    pfA, pfB = PS.pf0_of(pc, plen, tabA), PS.pf0_of(pc, plen, tabB)
    ext, b3 = mn == 'pbcE', mn == 'B3L'
    M = PS.masks(r)
    T = M.shape[0]
    out = np.empty((T + 1, P), np.float32)
    if fz:
        par = fuse_setup(model=model)['par']
        if gru is None or np.shape(gru) != (T, P, 2):
            raise RuntimeError(f'{model}: needs the request\'s GRU scores [{T}, {P}, 2], got {np.shape(gru)}')
    elif gru is not None:
        raise RuntimeError(f'{model}: GRU scores are only for {sorted(FUSE_OF)}')
    if logit and hz:
        raise RuntimeError('pi_table: logit=True is not defined for hazard-E')
    zt = np.empty((2 if fz else 1, T + 1, P)) if logit else None

    def row(a, H, sa):
        FA, bk = PS.anchor_feats(a, H, sa, tabA, pfA, ext, b3)
        FB, _ = PS.anchor_feats(a, H, sa, tabB, pfB, ext, b3)
        if hz:
            return haz_row(mn, FA, FB, bk)[0]
        z = PS.bag_logit('main', mn, WI, FA, FB, bk)
        if np.isnan(z).any():
            raise RuntimeError(f'{mn}: no model for buckets {np.unique(bk[np.isnan(z)]).tolist()}')
        if zt is not None:
            zt[0, a + 1] = z
        if fz and a >= 0:                                        # 2026-10-16: erd-pbceg, buckets 0-2
            z = fuse_logit(z, bk, gru[a], par)
        if zt is not None:
            zt[-1, a + 1] = z
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    out[0] = row(-1, PS.Hist(), None)
    for a, H, sa, _, _, _ in PS.walk(M, r, T - 1):
        out[a + 1] = row(a, H, sa)
    return (out, zt if fz else zt[0]) if logit else out


def check_causal(model, r, pc, plen, pts, seed=PS.SEED + 41, gru_fn=None):
    """pbc_stats gate V1 on pi_table: perturb tokens > u and token u's layers >= lb; rows of anchors < u and layers < lb
    of anchor u must be bit-identical, and the perturbation must show outside that boundary. gru_fn (2026-10-16, a
    FUSE_OF model): routing -> its GRU scores [T, P, 2], recomputed on every perturbed routing (the GRU path's causality
    is tested with the table's)"""
    rng = np.random.default_rng(seed)
    kw = (lambda rr: {}) if gru_fn is None else (lambda rr: dict(gru=gru_fn(rr)))
    t1 = pi_table(model, r, pc, plen, **kw(r))
    res = []
    for u, lb in pts:
        r2 = PS.perturb(r, u, lb, rng)
        t2 = pi_table(model, r2, pc, plen, **kw(r2))
        same = np.array_equal(t1[:u + 1], t2[:u + 1]) and np.array_equal(t1[u + 1, :lb * X], t2[u + 1, :lb * X])
        moved = lb == L or not np.array_equal(t1[u + 1, lb * X:], t2[u + 1, lb * X:])
        res.append(dict(u=u, l=lb, identical=bool(same), perturbation_visible=bool(moved)))
    return res


def cmd_check(a):
    if not MC.IS_DEFAULT:                # 2026-10-17 (M30 stage 2)
        return cmd_check_m30(a)
    setup(a.work, a.models)
    D = PS.Data()
    out = dict(prov=provenance(), models={})
    for split, i in (('val', 0), ('val3', 0)):
        if split not in D.r:
            continue
        r, pc, plen = D.req((split, i))
        if plen != int(pc[0].sum() // K):
            raise SystemExit(f'{split} {i}: stored plen {plen} != prompt counts / 8 {int(pc[0].sum() // K)}')
        for model in list(MODEL_OF) + list(HAZ_OF):       # 2026-10-15: + hazard-E (erd-pbch)
            t0 = time.time()
            tab = pi_table(model, r, pc, plen)
            dt = time.time() - t0
            pts = [(1, 0), (9, 37), (40, 93)] if split == 'val' else [(77, 64)]
            cz = check_causal(model, r, pc, plen, pts)
            ok = all(c['identical'] and c['perturbation_visible'] for c in cz)
            out['models'][f'{model} {split}'] = dict(sec=round(dt, 2), causal=cz, ok=ok,
                                                     mean_pi=float(tab[1:].mean()), min=float(tab.min()),
                                                     max=float(tab.max()))
            print(model, split, f'{dt:.1f}s', 'causal', 'PASS' if ok else 'FAIL', cz, flush=True)
    print(json.dumps(out, indent=1))
    if not all(v['ok'] for v in out['models'].values()):
        raise SystemExit('pi_table causality FAILED')


def cmd_checkg(a):
    """erd-pbceg (2026-10-16; venv-torch, needs gru_prep.py): on cal 0 and val 1 (outside every decision set) -
    (1) the GRU scores' own boundary: tokens > u and token u's layers >= lb perturbed -> GRU rows < u and row u's layers
        < lb bit-identical (gru_prep.flat recomputed on the perturbed routing);
    (2) pbc_stats V1 on pi_table('erd-pbceg') with the GRU recomputed on every perturbed routing (check_causal gru_fn);
    (3) the fusion's scope: row 0 and every bucket 3-4 page equal erd-pbce's table bit for bit, buckets 0-2 differ;
    (4) erd-pbcer (reported row; no GRU): pbc_stats V1 and the same scope.
    --fuse / --fuse-r set PBC_FUSE / PBC_FUSE_R for this process (so the tables use them, not the default)."""
    if not MC.IS_DEFAULT:                # 2026-10-17 (M30 stage 2)
        return cmd_checkg_m30(a)
    import torch
    from diagnostics.flowsim import gru_prep as GP
    setup(a.work, a.models)
    if a.fuse:
        os.environ['PBC_FUSE'] = str(a.fuse)
    if a.fuse_r:
        os.environ['PBC_FUSE_R'] = str(a.fuse_r)
    fuse_setup()
    torch.set_num_threads(a.threads)
    mdir = Path(a.gru_model) if a.gru_model else GP.model_dir()
    model = GP.load_model(mdir)
    D = PS.Data()
    out = dict(prov=provenance(), fuse=fuse_provenance(), seql_sha1=GP.seql_sha1(mdir), models={})
    rng = np.random.default_rng(PS.SEED + 43)
    for split, i, pts in (('cal', 0, [(1, 0), (9, 37), (40, 93)]), ('val', 1, [(77, 64)])):
        if split != 'cal' and (split != 'val' or i % 2 == 0):
            raise SystemExit(f'checkg: {split} {i} is a decision request')
        r, pc, plen = D.req((split, i))
        if plen != int(pc[0].sum() // K):
            raise SystemExit(f'{split} {i}: stored plen {plen} != prompt counts / 8 {int(pc[0].sum() // K)}')
        fn = lambda rr, pc=pc, plen=plen: GP.flat(model, rr, pc, plen)
        t0 = time.time()
        g = fn(r)
        gb = []
        for u, lb in pts:
            g2 = fn(PS.perturb(r, u, lb, rng))
            same = np.array_equal(g[:u], g2[:u]) and np.array_equal(g[u, :lb * X], g2[u, :lb * X])
            moved = lb == L or not np.array_equal(g[u, lb * X:], g2[u, lb * X:])
            gb.append(dict(u=u, l=lb, identical=bool(same), perturbation_visible=bool(moved)))
        tg = pi_table('erd-pbceg', r, pc, plen, gru=g)
        te = pi_table('erd-pbce', r, pc, plen)
        bk = PS.buckets_all(PS.masks(r)).astype(np.int64)                 # bk[a] = buckets at anchor a
        hi = bk >= 3
        scope = dict(row0_identical=bool(np.array_equal(tg[0], te[0])),
                     b34_identical=bool(np.array_equal(tg[1:][hi], te[1:][hi])),
                     b012_differ=float(np.mean(tg[1:][~hi] != te[1:][~hi])))
        cz = check_causal('erd-pbceg', r, pc, plen, pts, gru_fn=fn)
        ok = (all(c['identical'] and c['perturbation_visible'] for c in cz + gb) and scope['row0_identical']
              and scope['b34_identical'] and scope['b012_differ'] > .5)
        out['models'][f'erd-pbceg {split} {i}'] = dict(sec=round(time.time() - t0, 2), causal=cz, gru_boundary=gb,
                                                        scope=scope, ok=ok, mean_pi=float(tg[1:].mean()))
        print('erd-pbceg', split, i, f'{time.time() - t0:.1f}s', 'causal', 'PASS' if ok else 'FAIL', cz, gb, scope,
              flush=True)
        t0 = time.time()                                                   # erd-pbcer: GRU-free (zeros)
        zf = lambda rr: np.zeros((np.asarray(rr).shape[0], P, 2), np.float16)
        tr = pi_table('erd-pbcer', r, pc, plen, gru=zf(r))
        scr = dict(row0_identical=bool(np.array_equal(tr[0], te[0])),
                   b34_identical=bool(np.array_equal(tr[1:][hi], te[1:][hi])),
                   b012_differ=float(np.mean(tr[1:][~hi] != te[1:][~hi])))
        czr = check_causal('erd-pbcer', r, pc, plen, pts, gru_fn=zf)
        okr = (all(c['identical'] and c['perturbation_visible'] for c in czr) and scr['row0_identical']
               and scr['b34_identical'] and scr['b012_differ'] > .5)
        out['models'][f'erd-pbcer {split} {i}'] = dict(sec=round(time.time() - t0, 2), causal=czr, scope=scr, ok=okr,
                                                        mean_pi=float(tr[1:].mean()))
        print('erd-pbcer', split, i, f'{time.time() - t0:.1f}s', 'causal', 'PASS' if okr else 'FAIL', czr, scr,
              flush=True)
    print(json.dumps(out, indent=1))
    if not all(v['ok'] for v in out['models'].values()):
        raise SystemExit('erd-pbceg / erd-pbcer causality / scope FAILED')


def cmd_p3cal(a):
    """grid pbc1's calibration (4.md 4A step 2): pbc_stats.cal_job on cal 0-63 (34, 8, 376, EDGES), merged as
    synth_names does (out/p3cal.json, backup out/p3cal.json.bak_pbc1)"""
    from multiprocessing import get_context
    from diagnostics.flowsim.synth_names import merge_cal
    names = [n for n in a.names if (HERE / f'data/extl_{n}').is_dir()]
    miss = [n for n in a.names if n not in names]
    if miss:
        print('names missing (skipped):', miss, flush=True)
    for n in names:
        bad = [i for i in range(a.ncal) if not (HERE / f'data/extl_{n}/cal_{i}.npy').exists()]
        if bad:
            raise SystemExit(f'data/extl_{n}: cal names missing for {bad[:5]}...')
    ctx = get_context('forkserver') if sys.platform.startswith('linux') else get_context()
    t0 = time.time()
    with ctx.Pool(max(1, min(a.workers, len(names)))) as pool:
        cals = pool.map(PS.cal_job, [(n, str(HERE / f'data/extl_{n}'), a.ncal) for n in names])
    if a.dry:
        for n, _, rho in cals:
            print(n, rho)
        return
    merge_cal(cals, 'pbc1')
    for n, _, rho in cals:
        print('p3cal', n, {c: v[:3] for c, v in rho.items()}, flush=True)
    print(f'p3cal: {len(cals)} names in {time.time() - t0:.0f}s', flush=True)


def _tail_job(key):
    if 'D' not in _TAIL_D:
        _TAIL_D['D'] = PS.Data()
    r, _, _ = _TAIL_D['D'].req(key)
    return tail_counts(r[:PS.T_DEC])


_TAIL_D = {}


def tail_hazard(workers=1):
    """HAZ_TAIL recomputed: (h [5], at [5], ev [5], n requests) on F (pbc_stats.make_sets, every request, T_DEC tokens)"""
    from multiprocessing import get_context
    keys = PS.make_sets(PS.Data(), False)['F']
    if workers > 1:
        ctx = get_context('forkserver') if sys.platform.startswith('linux') else get_context()
        with ctx.Pool(workers) as pool:
            res = pool.map(_tail_job, keys, chunksize=4)
    else:
        res = [_tail_job(k) for k in keys]
    at = np.sum([a for a, _ in res], axis=0)
    ev = np.sum([e for _, e in res], axis=0)
    return ev / at, at, ev, len(keys)


def cmd_tail(a):
    """recompute the tail hazards on F; --check: exit 1 unless they equal HAZ_TAIL (to 1e-12)"""
    h, at, ev, n = tail_hazard(a.workers)
    md5 = hashlib.md5((PS.HERE / 'data/routes_v2.npz').read_bytes()).hexdigest()
    out = dict(h=[float(v) for v in h], at=at.tolist(), ev=ev.tolist(), requests=n, j=list(HAZ_J), routes_v2_md5=md5,
               fixed=None if HAZ_TAIL is None else list(HAZ_TAIL))
    print(json.dumps(out))
    if a.check:
        ok = HAZ_TAIL is not None and np.allclose(h, HAZ_TAIL, rtol=0, atol=1e-12)
        print('tail', 'MATCH' if ok else 'MISMATCH', flush=True)
        if not ok:
            raise SystemExit(1)


# ───── 2026-10-17 (M30 stage 2): the hook's checks on Qwen3-30B-A3B (48 layers); cal = calibration / analysis 0-31 ─────
M30_PTS = ((1, 0), (9, 19), (40, L - 1))        # (token u, first perturbed layer); 235B: (1, 0), (9, 37), (40, 93)


def cmd_check_m30(a):
    """pbc_stats V1 on pi_table (erdL, erd-b1lp, erd-pbcp, erd-pbce) on cal 0 and cal 1 (outside every decision set,
    the fit and the fusion); writes --json if given; exit 1 on a failure"""
    setup(a.work, a.models)
    D = PS.Data()
    out = dict(model=MC.MODEL, prov=provenance(), models={})
    for split, i, pts in (('cal', 0, M30_PTS), ('cal', 1, ((77, 32),))):
        r, pc, plen = D.req((split, i))
        if plen != int(pc[0].sum() // K):
            raise SystemExit(f'{split} {i}: stored plen {plen} != prompt counts / 8 {int(pc[0].sum() // K)}')
        for model in MODEL_OF:
            t0 = time.time()
            tab = pi_table(model, r, pc, plen)
            dt = time.time() - t0
            cz = check_causal(model, r, pc, plen, list(pts))
            ok = all(c['identical'] and c['perturbation_visible'] for c in cz) and bool(np.isfinite(tab).all()) and \
                tab.shape == (r.shape[0] + 1, P)
            out['models'][f'{model} {split} {i}'] = dict(sec=round(dt, 2), causal=cz, ok=ok, shape=list(tab.shape),
                                                         mean_pi=float(tab[1:].mean()), min=float(tab.min()),
                                                         max=float(tab.max()))
            print(model, split, i, f'{dt:.1f}s', 'causal', 'PASS' if ok else 'FAIL', cz, flush=True)
    out['ok'] = all(v['ok'] for v in out['models'].values())
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding='utf-8')
    if not out['ok']:
        raise SystemExit('pi_table causality FAILED (30B)')


def cmd_checkg_m30(a):
    """cmd_checkg on 30B (venv-torch, m30_gru.py, models/m30_grul1): cal 0 and cal 1 - (1) the GRU scores' own boundary,
    (2) V1 on pi_table('erd-pbceg') with the GRU recomputed on every perturbed routing, (3) the fusion's scope (row 0
    and buckets 3-4 = erd-pbce's table, buckets 0-2 differ). erd-pbcer is not a 30B row (no file is made for it)."""
    import torch
    from diagnostics.flowsim import m30_gru as GP
    setup(a.work, a.models)
    if a.fuse:
        os.environ['PBC_FUSE'] = str(a.fuse)
    fuse_setup()
    torch.set_num_threads(a.threads)
    mdir = Path(a.gru_model) if a.gru_model else GP.model_dir()
    model = GP.load_model(mdir)
    D = PS.Data()
    out = dict(model=MC.MODEL, prov=provenance(), fuse=fuse_provenance(), seql_sha1=GP.seql_sha1(mdir), models={})
    rng = np.random.default_rng(PS.SEED + 43)
    for split, i, pts in (('cal', 0, M30_PTS), ('cal', 1, ((77, 32),))):
        r, pc, plen = D.req((split, i))
        fn = lambda rr, pc=pc, plen=plen: GP.flat(model, rr, pc, plen)
        t0 = time.time()
        g = fn(r)
        gb = []
        for u, lb in pts:
            g2 = fn(PS.perturb(r, u, lb, rng))
            same = np.array_equal(g[:u], g2[:u]) and np.array_equal(g[u, :lb * X], g2[u, :lb * X])
            # 2026-10-17 (stage 2): the perturbation must reach the GRU somewhere past the boundary - row u's layers
            # >= lb (variant c reads token u's known layers) or a later row (the GRU state). A layer-wise model whose
            # within-token weights (pin, pw: zero at init) never moved, because trainl did not beat its start on hold,
            # does not read token u's layers; then only the later rows show it. 'identical' (no leak) is unchanged.
            row_u = lb == L or not np.array_equal(g[u, lb * X:], g2[u, lb * X:])
            later = not np.array_equal(g[u + 1:], g2[u + 1:])
            gb.append(dict(u=u, l=lb, identical=bool(same), perturbation_visible=bool(row_u or later),
                           visible_row_u=bool(row_u), visible_later=bool(later)))
        tg = pi_table('erd-pbceg', r, pc, plen, gru=g)
        te = pi_table('erd-pbce', r, pc, plen)
        bk = PS.buckets_all(PS.masks(r)).astype(np.int64)
        hi = bk >= 3
        scope = dict(row0_identical=bool(np.array_equal(tg[0], te[0])),
                     b34_identical=bool(np.array_equal(tg[1:][hi], te[1:][hi])),
                     b012_differ=float(np.mean(tg[1:][~hi] != te[1:][~hi])))
        cz = check_causal('erd-pbceg', r, pc, plen, list(pts), gru_fn=fn)
        ok = (all(c['identical'] and c['perturbation_visible'] for c in cz + gb) and scope['row0_identical']
              and scope['b34_identical'] and scope['b012_differ'] > .5)
        out['models'][f'erd-pbceg {split} {i}'] = dict(sec=round(time.time() - t0, 2), causal=cz, gru_boundary=gb,
                                                        scope=scope, ok=ok, mean_pi=float(tg[1:].mean()),
                                                        gru_reads_current_token=any(c['visible_row_u'] for c in gb))
        print('erd-pbceg', split, i, f'{time.time() - t0:.1f}s', 'causal', 'PASS' if ok else 'FAIL', cz, gb, scope,
              flush=True)
    out['ok'] = all(v['ok'] for v in out['models'].values())
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1), encoding='utf-8')
    if not out['ok']:
        raise SystemExit('erd-pbceg causality / scope FAILED (30B)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('check', 'p3cal', 'tail', 'checkg'))
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--work', default=None)
    ap.add_argument('--models', default=None)
    ap.add_argument('--fuse', default=None)                   # checkg (2026-10-16): PBC_FUSE
    ap.add_argument('--fuse-r', default=None)                 # checkg: PBC_FUSE_R (erd-pbcer)
    ap.add_argument('--gru-model', default=None)              # checkg: grul1 weights dir (gru_prep.model_dir())
    ap.add_argument('--threads', type=int, default=16)        # checkg: torch threads
    ap.add_argument('--names', nargs='*', default=['pbcp', 'b1lp', 'pbce', 'b3l'])
    ap.add_argument('--ncal', type=int, default=64)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--json', default=None)                   # 2026-10-17 (M30): check / checkg result file
    a = ap.parse_args()
    {'check': cmd_check, 'p3cal': cmd_p3cal, 'tail': cmd_tail, 'checkg': cmd_checkg}[a.cmd](a)


if __name__ == '__main__':
    main()
