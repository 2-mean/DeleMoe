# -*- coding: utf-8 -*-
"""pi sources of the second external review (2026-10-18).

Every name here is a refit of the statistics the hook pbc_erd already runs (erdL = B3L, erd-pbcp = pbcP, erd-pbce =
pbcE): the same anchor loop (pbc_stats.walk), the same features (pbc_stats.anchor_feats with pbc_erd's flags), the same
fold-bagged logistic (mean of the fold A and fold B logits), the same float32 table [T + 1, P] that stats.PassStats reads
per layer. Only the fitted weights (and for E5 the fold tables) differ. The engine runs these rows as policy erd, as
the PASS_STATS names (run.py REVIEW2 branch).

E3 (learned target horizon): '<stat>-k<k>', stat in {erdL, erd-pbce}, k in {1, 4, 16}. Weights fitted by
  review2_fit kfit with the label "used within the next k turns of the page's layer" (k = 1 is the shipped label) on the
  shipped training rows (same requests, folds, tables, bucket sampling, features). The model gives q = P(used within k
  turns); the table holds the per-turn probability pi = 1 - (1 - q)^(1/k) (k = 1: pi = q, computed exactly as pbc_erd),
  so erd's key E = d0 + L (1 - pi) / pi keeps its meaning (expected layers to the next use under a constant per-turn
  rate). Tables: the shipped fold tables (235B out/pbc_work/tab_{A,B}; 30B out/m30/pbc/pbc_work/tab_{A,B}).
E1 (cost, 235B): '<stat>-tb' = the shipped table, refreshed once per token (token_batched): what the cheap per-token
  batch implementation timed in review2_cost.py simulates.
E5 (training variation, 235B only): '<stat>-s<j>', stat in {erdL, erd-pbcp, erd-pbce}, j in {0, 1, 2}: the whole
  pipeline (fold tables, bucket rates, rows, weights) refit on the j-th third of the 384 training requests
  (review2_fit e5), shipped label k = 1.

  python -m diagnostics.flowsim.review2_stats check      (data needed: erdL-k1 / erd-pbce-k1 tables made from the
                                                          shipped weights equal pbc_erd.pi_table bit for bit)
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import L, X, P
from diagnostics.flowsim import model_cfg as MC

HERE = Path(__file__).resolve().parent
STAT_OF = {'erdL': 'B3L', 'erd-pbcp': 'pbcP', 'erd-pbce': 'pbcE'}
KS = (1, 4, 16)
SUBSETS = (0, 1, 2)
NAME_RE = re.compile(r'(erdL|erd-pbcp|erd-pbce)-(?:(k|s)(\d+)|(tb))')
WI = 0
TAG = 'main'
_W = {}                                  # models file -> {key: weights}


def parse(name):
    """(stat, kind 'k' | 's', number) of a review-2 pi name, or None"""
    m = NAME_RE.fullmatch(str(name))
    if not m:
        return None
    if m.group(4):                       # E1: shipped weights, pi refreshed once per token (TokBatch)
        return m.group(1), 'tb', 0
    st, kind, n = m.group(1), m.group(2), int(m.group(3))
    if kind == 'k' and (n not in KS or st == 'erd-pbcp'):
        return None
    if kind == 's' and n not in SUBSETS:
        return None
    return st, kind, n


def is_r2(name):
    return parse(name) is not None


def root():
    """out/review2 (235B) or out/review2/m30 (30B); env REVIEW2_ROOT overrides (smoke copies)"""
    d = Path(os.environ.get('REVIEW2_ROOT', HERE / 'out/review2'))
    return d if MC.IS_DEFAULT else d / 'm30'


def shipped_work():
    return HERE / ('out/pbc_work' if MC.IS_DEFAULT else 'out/m30/pbc/pbc_work')


def paths(name):
    """(models json, tab_A dir, tab_B dir) of a review-2 name"""
    st, kind, n = parse(name)
    if kind == 'k':
        w = shipped_work()
        return root() / 'kfit' / f'models_k{n}.json', w / 'tab_A', w / 'tab_B'
    assert MC.IS_DEFAULT, 'E5 subsets are a Qwen3-235B experiment'
    d = root() / 'e5' / f's{n}'
    return d / 'models.json', d / 'pbc_work' / 'tab_A', d / 'pbc_work' / 'tab_B'


def load_weights(path):
    path = Path(path)
    e = _W.get(str(path))
    if e is not None:
        return e
    raw = path.read_bytes()
    d = json.loads(raw.decode('utf-8'))
    meta = d.get('_meta', {})
    if '_meta' in d and meta.get('model') != MC.MODEL:        # review-2 files name their model (shipped files: no _meta)
        raise RuntimeError(f'{path}: weights of model {meta.get("model")}, this process is {MC.MODEL}')
    wt = {}
    for k, m in d.items():
        if k.startswith('_'):
            continue
        wt[k] = dict(idx=np.asarray(m['idx'], np.int64), mu=np.asarray(m['mu']), sd=np.asarray(m['sd']),
                     w=np.asarray(m['w']))
    e = dict(wt=wt, meta=meta, sha1=hashlib.sha1(raw).hexdigest()[:16])
    _W[str(path)] = e
    return e


def _apply(m, F):
    Z = (F[:, m['idx']] - m['mu']) / m['sd']           # pbc_stats.apply_model
    return Z @ m['w'][:-1] + m['w'][-1]


def bag_logit(wt, mn, FA, FB, bk, tag=TAG):
    """pbc_stats.bag_logit on a given weight dict"""
    from diagnostics.flowsim import pbc_stats as PS
    out = np.full(len(bk), np.nan)
    for b in np.unique(bk):
        sel = np.flatnonzero(bk == b)
        ma = wt.get(PS.wkey(tag, 'A', int(b), WI, mn))
        mb = wt.get(PS.wkey(tag, 'B', int(b), WI, mn))
        if ma is not None and mb is not None:
            out[sel] = .5 * (_apply(ma, FA[sel]) + _apply(mb, FB[sel]))
    return out


def per_turn(z, k):
    """pi = 1 - (1 - q)^(1/k) with q = sigmoid(z), computed as -expm1(log(1 - q) / k), log(1 - q) = -log(1 + e^z)
    (no cancellation near q = 1, no clip: pbc_erd's clip at |z| = 30 would cap pi at 1 - (1 - sigmoid(30))^(1/k), 0.85
    for k = 16)"""
    z = np.asarray(z, np.float64)
    return -np.expm1(-np.logaddexp(0., z) / k)


def pi_table(name, r, pc, plen, models=None, tabs=None, k=None):
    """float32 [T + 1, P] (pbc_erd.pi_table's loop and features; weights / tables of the review-2 name)"""
    from diagnostics.flowsim import pbc_stats as PS
    st, kind, n = parse(name)
    mn = STAT_OF[st]
    k = (n if kind == 'k' else 1) if k is None else k
    if models is None or tabs is None:
        mp, ta, tb = paths(name)
    if models is not None:
        mp = models
    if tabs is not None:
        ta, tb = tabs
    wt = load_weights(mp)['wt']
    tabA, tabB = PS.load_tab(ta), PS.load_tab(tb)
    pfA, pfB = PS.pf0_of(pc, plen, tabA), PS.pf0_of(pc, plen, tabB)
    ext, b3 = mn == 'pbcE', mn == 'B3L'
    M = PS.masks(r)
    T = M.shape[0]
    out = np.empty((T + 1, P), np.float32)

    def row(a, H, sa):
        FA, bk = PS.anchor_feats(a, H, sa, tabA, pfA, ext, b3)
        FB, _ = PS.anchor_feats(a, H, sa, tabB, pfB, ext, b3)
        z = bag_logit(wt, mn, FA, FB, bk)
        if np.isnan(z).any():
            raise RuntimeError(f'{name}: no model for buckets {np.unique(bk[np.isnan(z)]).tolist()} in {mp}')
        if k == 1:                                     # exactly pbc_erd.pi_table's row
            return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return per_turn(z, k)
    out[0] = row(-1, PS.Hist(), None)
    for a, H, sa, _, _, _ in PS.walk(M, r, T - 1):
        out[a + 1] = row(a, H, sa)
    return out


def provenance(name):
    if parse(name)[1] == 'tb':
        from diagnostics.flowsim import pbc_erd
        return dict(pbc_erd.provenance(), token_batched=True)
    mp, ta, tb = paths(name)
    from diagnostics.flowsim import pbc_stats as PS
    e = load_weights(mp)
    return dict(models=str(mp.relative_to(HERE)) if mp.is_relative_to(HERE) else str(mp), models_sha1=e['sha1'],
                label_k=e['meta'].get('k'), fit=e['meta'].get('fit'), tabsig=dict(A=PS.tab_sig(ta), B=PS.tab_sig(tb)))


def pass_stats(base, cfg, i, req):
    """the PassStats of a review-2 row (run.make_stats)"""
    from diagnostics.flowsim import run as R
    from diagnostics.flowsim.stats import PassStats
    assert i is not None and req is not None and 'batch' not in cfg and not cfg.get('warm_prev') \
        and not cfg.get('pfseed'), 'review-2 stats: one request, cold start'
    r = R.G[R.SPLITS[cfg.get('split', 'validation')]][i, :cfg.get('tokens', 128)]
    pc = np.stack(req.ntok[0]).astype(np.int64) if req.has_prefill else np.zeros((L, X), np.int64)
    st, kind, _ = parse(base)
    if kind == 'tb':
        from diagnostics.flowsim import pbc_erd
        return token_batched()(pbc_erd.pi_table(st, r, pc, int(req.prompt_len)), R.G['q'], routes=r, name=base)
    return PassStats(pi_table(base, r, pc, int(req.prompt_len)), R.G['q'], routes=r, name=base)


def token_batched():
    """E1 (cost): the shipped table read once per token. A layer's gate does not refresh its pages (they keep row t,
    the token-start value, until token t + 1 starts), so a real implementation can compute every cached page's pi in
    one batch at the token end instead of 94 per-layer calls. Guards of PassStats kept."""
    from diagnostics.flowsim.stats import PassStats

    class TokBatch(PassStats):
        def layer_pass(self, t, m, used_m):
            super().layer_pass(t, m, used_m)
            v = self.tab[t, m * X:(m + 1) * X].astype(np.float64)
            return v, v.copy()
    return TokBatch


def check():
    """k = 1 tables from the shipped models file equal pbc_erd.pi_table (erdL, erd-pbce; erd-pbcp too); and, if the
    refit files exist, their k = 1 weights against the shipped ones"""
    from diagnostics.flowsim import pbc_erd
    from diagnostics.flowsim import pbc_stats as PS
    pbc_erd.setup()
    D = PS.Data()
    shipped = Path(os.environ.get('PBC_MODELS', HERE / pbc_erd.PBC_MODELS))
    w = shipped_work()
    res = {}
    for split, i in (('val', 0), ('cal', 1)):
        r, pc, plen = D.req((split, i))
        for st in ('erdL', 'erd-pbce', 'erd-pbcp'):
            a = pbc_erd.pi_table(st, r, pc, plen)
            nm = f'{st}-s0' if st == 'erd-pbcp' else f'{st}-k1'
            b = pi_table(nm, r, pc, plen, models=shipped, tabs=(w / 'tab_A', w / 'tab_B'), k=1)
            res[f'{split}{i} {st}'] = dict(equal=bool(np.array_equal(a, b)), max_abs=float(np.abs(a - b).max()))
    kf = root() / 'kfit' / 'models_k1.json'
    if kf.exists():
        sw = json.loads(shipped.read_text(encoding='utf-8'))
        nw = json.loads(kf.read_text(encoding='utf-8'))
        d = {}
        for key, m in nw.items():
            if key.startswith('_'):
                continue
            s = sw.get(key)
            d[key] = None if s is None else float(np.max(np.abs(np.asarray(s['w']) - np.asarray(m['w']))))
        res['k1_weights_max_abs_diff'] = d
    print(json.dumps(res, indent=1))
    return res


if __name__ == '__main__':
    if sys.argv[1:] == ['check']:
        check()
    else:
        raise SystemExit(__doc__)
