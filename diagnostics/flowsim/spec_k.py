# -*- coding: utf-8 -*-
"""Labels over the next k opportunities for the eviction spec (2026-10-14). spec_metric.py is not touched.

spec_metric.py judges every cached expert on its NEXT opportunity only (k = 1). The engine's key reads K = 4
opportunities (out/k2.json), and the D376 analysis needs names rows w = 0..4.
This script measures, from the trace and a predictor's names alone,
the same five class parts as spec_metric.counts (C, SR, SL, A23 passed / ahead), with first opportunity row w0 and
target t0, for windows k = 1, 2, 4:
  binary   named in any of rows w0 .. w0+k-1   vs   reused at any of t0 .. t0+k-1        (tpr, fpr, mi_bin)
  pattern  the k name bits (a 2^k x 2 table)  vs   reused within the k opportunities    (mi_pat)
  per opportunity j = 0..3: named at row w0+j vs reused at t0+j, unconditional and hazard-conditional (not reused at
  an earlier opportunity); d' = Phi^-1(tpr) - Phi^-1(fpr). grul1's d'_j / d'_0 is the far profile 'g' of the spec
  names (synth_names.py spec).
All windows use the same decode positions u = 4 .. T-6 (so every window has its k opportunities); 'std' = k = 1 on
spec_metric's positions u = 4 .. T-2, equal to spec_metric.counts bit for bit (--selftest).
Added after the specv1 review (2026-10-14), outputs only (std / k / perj / haz unchanged):
  pers  row-to-row persistence: the joint table of (named at the first two opportunities j = 0, 1) within each truth
        stratum (reused at j = 0, at j = 1); summary = Mantel-Haenszel common log odds ratio of the two name bits given
        the truth (0 = names drawn independently given the truth, as the first spec names were), and P(named at j = 1 |
        named / not named at j = 0, reused at neither). grul1's is the persistence target of the spec names.
  rd    k = 1 rates on the cells the engine reads inside one token (D93): passed layers that the names' origin group
        has not seen (8g <= m < current layer) are left out; for them the k = 1 label (next token) is the names' second
        row (j = 1 from the names' origin), which a one-token window does not read. The std rates count them,
        so 'D93 = k = 1' holds only on rd. The same layers make 'D376 = k = 4' approximate: their 4th
        opportunity is row w = 5 of the names' origin, beyond 376 layers, so a 4-token window reads rows 1..3 there.
  nb    the N branch (retry of the review, issue 12): experts not used in the last 3 tokens (passed layers: not in
        tokens u .. u-3, row w = 1, reused at u+1; layers ahead: not in u-1 .. u-3, row w = 0, reused at u), k = 1
        rates on spec_metric's positions. The spec names fill free slots with N experts regardless of the truth; grul1
        names them informatively, so the table states that difference as an assumption.
Gains (gains_k): decode time vs the fastest re-implemented public system, same rule as spec_metric.gains, for the D376
set of spec_metric (33 / 30 points), the h94 rows (H94 / H376), the spec points (grid specv1) and the kappa reference
rows (grid specv1ref).

  python -m diagnostics.flowsim.spec_k [--workers 54]                     -> out/spec_k.json, out/spec_k_tables.md
  python -m diagnostics.flowsim.spec_k --names spec_p0 .. --tag specv1    -> out/spec_k_specv1.json (+ tables)
  python -m diagnostics.flowsim.spec_k --selftest                         (gru3 and grul1, requests 0 and 2)
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from statistics import NormalDist

import numpy as np

from diagnostics.flowsim.engine import L, X, K
from diagnostics.flowsim.synth_names import masks, SPEC_V1_NAMES
from diagnostics.flowsim.spec_metric import (init, G, names_of, counts, H, fit, rank, ROWS, EXT, EXTL, KAPPA, REQS,
                                             OUT, FILES, CLS, HERE, score_names)

KS = (1, 2, 4)
JMAX = 4                       # per-opportunity tables j = 0 .. JMAX-1
NB = ('N_pass', 'N_ahead')     # the N branch (not used in the last 3 tokens), outputs only
KAPPA_X = {'kappa0.5': .5, 'kappa1.5': 1.5}          # extra score-model names for the specv1ref rows (--kappa-extra)
ND = NormalDist()
# the h94 rows (grid h94): predictor -> row key
H94_KEYS = {'kappa0': 'lay k0.0', 'kappa1': 'lay k1.0', 'gru3': 'gru3', 'logit1': 'logit1', 'grul1': 'grul1',
            'grulc4': 'grulc4', 'syn_c_k1_rec': 'syn_c_k1_rec', 'syn_o_cache': 'syn_o_cache', 'syn_o_cur': 'syn_o_cur',
            'syn_o_rec4': 'syn_o_rec4', 'syn_o_all': 'syn_o_all', 'syn_o_nov': 'syn_o_nov'}
SPEC_NAMES = list(SPEC_V1_NAMES)                     # synth_names.SPEC_V1 (P0, P0i, P1-P8, P8i, P9-P11)
SETS = {
    'D376': ROWS,
    'H94': {n: {c: f'H94 4090 C{c} {k}' for c in (821, 636)} for n, k in H94_KEYS.items()},
    'H376': {n: {c: f'H376 4090 C{c} {k}' for c in (821, 636)} for n, k in H94_KEYS.items()},
    'SPEC': {n: {c: f'SY 4090 C{c} {n} D376' for c in (821, 636)} for n in SPEC_NAMES},
    'SPEC93': {n: {c: f'SY 4090 C{c} {n} D93' for c in (821, 636)} for n in ('spec_p7', 'spec_p8')},   # spec_grid.py
    'REF': {'kappa0': {636: 'LW 4090 C636 lay k0.0 D376'}, 'kappa0.5': {c: f'LW 4090 C{c} lay k0.5 D376' for c in (821, 636)},
            'kappa1': {636: 'LW 4090 C636 lay k1.0 D376'}, 'kappa1.5': {c: f'LW 4090 C{c} lay k1.5 D376' for c in (821, 636)},
            'kappa2': {636: 'LW 4090 C636 lay k2.0 D376'}},
}
FILES_K = tuple(FILES) + ('h94', 'specv1', 'specv1ref')


def names_of_k(name, i):
    """names with rows w = 0..4 at least (kappa: the score model with J = 5)"""
    if name in KAPPA:
        return score_names(i, KAPPA[name], J=5)
    if name in KAPPA_X:
        return score_names(i, KAPPA_X[name], J=5)
    return names_of(name, i)


def _groups(NG):
    lay = np.arange(L)
    groups = [np.arange(L)] if NG == 1 else [np.arange(8 * g, min(8 * g + 8, L)) for g in range(NG)]
    gt = np.array([(ls[None, :] > lay[:, None]).sum(1) for ls in groups], np.int64)     # [NG, L] positions after m
    lt = np.array([(ls[None, :] < lay[:, None]).sum(1) for ls in groups], np.int64)     # ... before m
    return gt, lt


def counts_k(m, N, ks=KS, u_lo=4, u_hi=None, jmax=JMAX, std=True):
    """per-class weighted counts for one request: mask m [T, L, X], names N [T, NG, J, L, K].
    Returns std (k = 1 on u = 4 .. T-2, = spec_metric.counts), pat[k][c] (2^k x 2 tables, rows = name pattern
    sum_i named_i 2^i, columns = not reused / reused within k), perj / haz [c] (jmax x 4: tp, fn, fp, tn) on
    u = u_lo .. u_hi-1, and recall@8 as in counts. Also (2026-10-14 review): rd (std restricted to the cells a
    one-token window reads, on the std positions) and pers [c] (16: index 8 y0 + 4 y1 + 2 n0 + n1 over rows w0, w0+1
    and truths t0, t0+1, on u = u_lo .. u_hi-1; when 2 opportunities are counted)."""
    T = m.shape[0]
    u_hi = T - 5 if u_hi is None else u_hi
    NG, J = N.shape[1], N.shape[2]
    kmax = max(max(ks) if ks else 1, jmax)
    Wn = 1 + kmax                                            # rows w = 0 .. kmax (w0 <= 1)
    assert Wn <= J, f'names have {J} rows, {Wn} needed'
    assert u_hi + kmax - 1 <= T - 1
    gt, lt = _groups(NG)
    std_acc = {c: np.zeros(4, np.int64) for c in CLS}
    rd_acc = {c: np.zeros(4, np.int64) for c in CLS}
    nb_acc = {c: np.zeros(4, np.int64) for c in NB}
    pat = {k: {c: np.zeros((2 ** k, 2)) for c in CLS} for k in ks}
    perj = {c: np.zeros((jmax, 4), np.int64) for c in CLS}
    haz = {c: np.zeros((jmax, 4), np.int64) for c in CLS}
    pers = {c: np.zeros(16) for c in CLS}
    pers_on = kmax >= 2
    rec = np.zeros(2, np.int64)
    lay = np.arange(L)
    # passed layers the names' origin group has seen: m < 8g (one group: every layer)
    seen = (lay[None, :] < 8 * np.arange(NG)[:, None]) if NG > 1 else np.ones((1, L), bool)     # [NG, L]

    def four(Wm, nm, y):
        """weighted tp, fn, fp, tn over members: Wm [NG, n] weights, nm [NG, n] named, y [n] reused"""
        return np.array([(Wm * (nm & y)).sum(), (Wm * (~nm & y)).sum(), (Wm * (nm & ~y)).sum(),
                         (Wm * (~nm & ~y)).sum()], np.int64)

    u_end = T - 1 if std else u_hi
    for u in range(min(4, u_lo), u_end):
        main = u_lo <= u < u_hi
        cur, prv = m[u], m[u - 1]
        old = (m[u - 2] | m[u - 3]) & ~prv
        rows = Wn if main else 2
        Nu = np.asarray(N[u, :, :rows]).astype(np.int64)
        named = np.zeros((NG, rows, L, X), bool)
        np.put_along_axis(named, Nu, True, axis=3)
        if std:
            rec += ((named[0, 0] & cur).sum(), cur.sum())
        if std:                         # N branch (outputs only): dense over [NG, L, X]
            rec3 = prv | m[u - 2] | m[u - 3]
            for c, mem, Wg, w0, t0 in (('N_pass', ~(cur | rec3), gt, 1, u + 1), ('N_ahead', ~rec3, lt, 0, u)):
                Wf = Wg[:, :, None] * mem[None]                    # [NG, L, X] weights of the members
                nm, y = named[:, w0], m[t0][None]
                nb_acc[c] += np.array([(Wf * (nm & y)).sum(), (Wf * (~nm & y)).sum(), (Wf * (nm & ~y)).sum(),
                                       (Wf * (~nm & ~y)).sum()], np.int64)
        parts = (('C', cur, gt, 1, u + 1), ('SR', prv, lt, 0, u), ('SL', prv & ~cur, gt, 1, u + 1),
                 ('A23', old, lt, 0, u), ('A23', old & ~cur, gt, 1, u + 1))
        for c, mem, Wg, w0, t0 in parts:
            mr, mc = np.nonzero(mem)
            if mr.size == 0:
                continue
            Wm = Wg[:, mr]                                    # [NG, n]
            nmw = named[:, :, mr, mc]                         # [NG, rows, n]
            if std:
                std_acc[c] += four(Wm, nmw[:, w0], m[t0][mr, mc])
                # w0 = 1 parts (passed layers): only the layers the origin group has seen; w0 = 0 parts: all
                rd_acc[c] += four(Wm * seen[:, mr] if w0 == 1 else Wm, nmw[:, w0], m[t0][mr, mc])
            if not main:
                continue
            ys = np.stack([m[t0 + j][mr, mc] for j in range(kmax)])     # [kmax, n]
            if pers_on:
                idx = (ys[0].astype(np.int64) * 8 + ys[1].astype(np.int64) * 4)[None] + \
                    nmw[:, w0].astype(np.int64) * 2 + nmw[:, w0 + 1].astype(np.int64)
                pers[c] += np.bincount(idx.ravel(), weights=Wm.ravel().astype(float), minlength=16)
            before = np.zeros(mr.size, bool)
            for j in range(jmax):
                perj[c][j] += four(Wm, nmw[:, w0 + j], ys[j])
                haz[c][j] += four(Wm * ~before[None], nmw[:, w0 + j], ys[j])
                before |= ys[j]
            for k in ks:
                bits = np.zeros(nmw.shape[::2], np.int64)       # [NG, n]
                for i in range(k):
                    bits += nmw[:, w0 + i].astype(np.int64) << i
                yk = ys[:k].any(0)
                idx = bits + (yk.astype(np.int64) << k)[None]
                pat[k][c] += np.bincount(idx.ravel(), weights=Wm.ravel().astype(float),
                                         minlength=2 ** (k + 1)).reshape(2, 2 ** k).T
    return dict(std={c: v.tolist() for c, v in std_acc.items()}, rec=rec.tolist(), positions=(T - 5) * L,
                positions_k=(u_hi - u_lo) * L, pat={str(k): {c: v.tolist() for c, v in d.items()} for k, d in pat.items()},
                perj={c: v.tolist() for c, v in perj.items()}, haz={c: v.tolist() for c, v in haz.items()},
                rd={c: v.tolist() for c, v in rd_acc.items()},
                pers={c: v.tolist() for c, v in pers.items()} if pers_on else None,
                nb={c: v.tolist() for c, v in nb_acc.items()} if std else None)


def one_k(job):
    name, i, ks, jmax = job
    m = masks(G['val'][i])
    N = np.asarray(names_of_k(name, i))
    r = counts_k(m, N, ks=ks, jmax=jmax)
    return dict(name=name, req=i, **r)


def mi_b(t, f, p):
    q = p * t + (1 - p) * f
    return float(H(q) - (p * H(t) + (1 - p) * H(f)))


def mi_table(P):
    """mutual information (bits) of a weighted joint table P[rows, 2]"""
    P = np.asarray(P, float)
    n = P.sum()
    if n <= 0:
        return 0.
    p = P / n
    pr, pc = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log2(p[nz] / (pr @ pc)[nz])).sum())


def dprime(t, f):
    t = min(max(t, 1e-4), 1 - 1e-4)
    f = min(max(f, 1e-4), 1 - 1e-4)
    return ND.inv_cdf(t) - ND.inv_cdf(f)


def rates4(a):
    tp, fn, fp, tn = [float(v) for v in a]
    n = tp + fn + fp + tn
    return dict(n=n, base=(tp + fn) / max(n, 1e-9), tpr=tp / max(tp + fn, 1e-9), fpr=fp / max(fp + tn, 1e-9))


def pers_summary(A):
    """A [16] (index 8 y0 + 4 y1 + 2 n0 + n1): Mantel-Haenszel common odds ratio of (n0, n1) over the four truth
    strata, its log, and P(n1 | n0) / P(n1 | not n0) among members reused at neither opportunity"""
    A = np.asarray(A, float).reshape(2, 2, 2, 2)
    num = den = 0.
    for y0 in (0, 1):
        for y1 in (0, 1):
            t = A[y0, y1]
            n = t.sum()
            if n > 0:
                num += t[1, 1] * t[0, 0] / n
                den += t[1, 0] * t[0, 1] / n
    t = A[0, 0]
    orm = num / den if den > 0 else float('nan')
    return dict(or_mh=float(orm), log_or=float(np.log(orm)) if orm == orm and orm > 0 else float('nan'),
                p_n1_n0=float(t[1, 1] / max(t[1].sum(), 1e-9)), p_n1_not=float(t[0, 1] / max(t[0].sum(), 1e-9)),
                weight=float(A.sum()))


def summarize_k(rs):
    pos = sum(r['positions'] for r in rs)
    posk = sum(r['positions_k'] for r in rs)
    rec = np.sum([r['rec'] for r in rs], 0)
    out = dict(recall8=float(rec[0] / max(rec[1], 1)), std={}, k={}, perj={}, haz={})
    for c in CLS:                                   # std: spec_metric.summarize's numbers
        d = rates4(np.sum([r['std'][c] for r in rs], 0))
        out['std'][c] = dict(per_position=d['n'] / pos, base=d['base'], tpr=d['tpr'], fpr=d['fpr'],
                             J=d['tpr'] - d['fpr'], mi=mi_b(d['tpr'], d['fpr'], d['base']))
    out['std']['mi_cur'] = out['std']['C']['mi'] * out['std']['C']['per_position']
    out['std']['mi_stale'] = sum(out['std'][c]['mi'] * out['std'][c]['per_position'] for c in ('SR', 'SL'))
    out['std']['mi_cache'] = out['std']['mi_cur'] + out['std']['mi_stale']
    if all('rd' in r for r in rs):                  # one-token-readable cells (2026-10-14 review)
        out['rd'] = {}
        for c in CLS:
            d = rates4(np.sum([r['rd'][c] for r in rs], 0))
            out['rd'][c] = dict(per_position=d['n'] / pos, base=d['base'], tpr=d['tpr'], fpr=d['fpr'],
                                mi=mi_b(d['tpr'], d['fpr'], d['base']))
    if all(r.get('pers') for r in rs):             # row-to-row persistence (2026-10-14 review)
        out['pers'] = {c: pers_summary(np.sum([r['pers'][c] for r in rs], 0)) for c in CLS}
    if all(r.get('nb') for r in rs):               # the N branch (review issue 12), outputs only
        out['nb'] = {}
        for c in NB:
            d = rates4(np.sum([r['nb'][c] for r in rs], 0))
            out['nb'][c] = dict(per_position=d['n'] / pos, base=d['base'], tpr=d['tpr'], fpr=d['fpr'],
                                mi=mi_b(d['tpr'], d['fpr'], d['base']))
    for k in rs[0]['pat']:
        out['k'][k] = {}
        for c in CLS:
            P = np.sum([r['pat'][k][c] for r in rs], 0)           # [2^k, 2]
            tp, fn = P[1:, 1].sum(), P[0, 1]
            fp, tn = P[1:, 0].sum(), P[0, 0]
            d = rates4((tp, fn, fp, tn))
            out['k'][k][c] = dict(per_position=d['n'] / posk, base=d['base'], tpr=d['tpr'], fpr=d['fpr'],
                                  J=d['tpr'] - d['fpr'], mi_bin=mi_b(d['tpr'], d['fpr'], d['base']), mi_pat=mi_table(P))
        for f in ('bin', 'pat'):
            o = out['k'][k]
            o[f'MI_C_{f}'] = o['C'][f'mi_{f}'] * o['C']['per_position']
            o[f'MI_SR_{f}'] = o['SR'][f'mi_{f}'] * o['SR']['per_position']
            o[f'MI_SL_{f}'] = o['SL'][f'mi_{f}'] * o['SL']['per_position']
            o[f'MI_A23_{f}'] = o['A23'][f'mi_{f}'] * o['A23']['per_position']
    for key in ('perj', 'haz'):
        for c in CLS:
            A = np.sum([r[key][c] for r in rs], 0)
            rows = [rates4(a) for a in A]
            out[key][c] = dict(tpr=[d['tpr'] for d in rows], fpr=[d['fpr'] for d in rows],
                               base=[d['base'] for d in rows], dprime=[dprime(d['tpr'], d['fpr']) for d in rows])
    return out


def far_profile(S, ref='grul1'):
    """d'_j / d'_0 per class (unconditional) of the reference predictor: the 'g' far profile of the spec names"""
    if ref not in S:
        return None
    return {c: [float(v / S[ref]['perj'][c]['dprime'][0]) for v in S[ref]['perj'][c]['dprime']] for c in CLS}


def pers_ref(S, ref='grul1'):
    """the reference predictor's persistence summary per class: the target of the spec names' rho (synth_names)"""
    return S[ref].get('pers') if ref in S else None


def _rows(files):
    rows = defaultdict(dict)
    for f in files:
        p = OUT / f'{f}.jsonl'
        if not p.exists():
            continue
        for line in p.open(encoding='utf-8'):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'decode_ms' in r:
                rows[r['name']][r['req']] = r['decode_ms'] / 1000
    return rows


def gains_k(rows_map, files=FILES_K, rows=None, nboot=2000):
    """gain of every {key: {cap: row}} vs the fastest re-implemented public system on the same requests (the rule of
    spec_metric.gains), with a paired bootstrap 95% interval over requests and the share of Belady's gain"""
    rows = _rows(files) if rows is None else rows
    rng = np.random.default_rng(0)
    res = {}
    for n, cm in rows_map.items():
        for cap, row in cm.items():
            if row not in rows:
                continue
            reqs = set(rows[row])
            cand = [b for b in rows if re.match(rf'^R 4090 C{cap} sys ', b) and reqs <= set(rows[b])]
            if not cand:
                continue
            q = sorted(reqs)
            mb = lambda b: np.mean([rows[b][k] for k in q])
            b = min(cand, key=mb)
            bel = f'R 4090 C{cap} bound belady'
            qb = sorted(reqs & set(rows.get(bel, {})))
            xa = np.array([rows[row][k] for k in q])
            ya = np.array([rows[b][k] for k in q])
            g = xa.mean() / ya.mean() - 1
            idx = rng.integers(0, len(q), size=(nboot, len(q)))
            lo, hi = np.percentile(xa[idx].mean(1) / ya[idx].mean(1) - 1, [2.5, 97.5])
            share = (np.mean([rows[b][k] for k in qb]) - np.mean([rows[row][k] for k in qb])) / \
                    (np.mean([rows[b][k] for k in qb]) - np.mean([rows[bel][k] for k in qb])) if qb else None
            res.setdefault(n, {})[cap] = dict(gain=float(g), lo=float(lo), hi=float(hi), belady_share=share, n=len(q),
                                              base=b, row=row)
    return res


def loo(cols, y):
    """leave-one-out predictions of the least-squares fit y ~ cols + 1; returns (pred, R2, RMSE)"""
    A = np.column_stack(list(cols) + [np.ones(len(y))])
    pr = np.zeros(len(y))
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        w, *_ = np.linalg.lstsq(A[k], y[k], rcond=None)
        pr[i] = A[i] @ w
    r = y - pr
    return pr, float(1 - (r ** 2).mean() / y.var()), float(np.sqrt((r ** 2).mean()))


def feats(S, n, k, f):
    o = S[n]['k'][str(k)]
    return o[f'MI_C_{f}'], o[f'MI_SR_{f}'], o[f'MI_SL_{f}'], o[f'MI_A23_{f}']


def loo_tables(S, gains):
    """LOO R2 / RMSE per (set, k, bin|pat, 2|3 branches, cap, with|without oracles)"""
    res = {}
    for st in ('D376', 'H94', 'H376'):
        gs = gains.get(st, {})
        for k in KS:
            for f in ('bin', 'pat'):
                for nb in (2, 3):
                    for cap in (821, 636):
                        for orc in (True, False):
                            pts = [n for n in gs if cap in gs[n] and n in S and str(k) in S[n]['k']
                                   and (orc or not n.startswith('syn_o_'))]
                            if len(pts) < nb + 3:
                                continue
                            y = -np.array([gs[n][cap]['gain'] for n in pts]) * 100
                            F = np.array([feats(S, n, k, f) for n in pts])
                            cols = [F[:, 0], F[:, 1] + F[:, 2]] if nb == 2 else [F[:, 0], F[:, 1], F[:, 2]]
                            _, r2, rmse = loo(cols, y)
                            res[f'{st}|k{k}|{f}|{nb}|{cap}|{"all" if orc else "no_oracle"}'] = dict(n=len(pts), r2=r2, rmse=rmse)
    return res


def tables(S, gains, lt, tag, nreq=64):
    W = [f'# 다음 k번 기회 안의 재사용으로 본 예측기 사양 (2026-10-14{", " + tag if tag else ""})', '',
         f'검증 요청 {nreq}개, 위치 u = 4 .. T−6 (모든 창이 k번 기회를 다 가짐). 이진 = k개 지목 행 중 하나라도 지목 대 k번 기회 중 한 번이라도 재사용, '
         '패턴 = k개 지목 비트 전체(2^k칸) 대 재사용의 상호정보량. MI 는 비트/위치(묶음 MI × 위치당 개수). std = spec_metric 과 같은 k = 1(위치 u = 4 .. T−2).', '',
         '| 예측기 | std MI 이번 / 직전 | k=1 MI C / SR / SL | k=2 이진 C / SR / SL | k=2 패턴 C / S | k=4 이진 C / SR / SL | k=4 패턴 C / S |',
         '|---|---|---|---|---|---|---|']
    for n in sorted(S, key=lambda n: -S[n]['std']['mi_cache']):
        s = S[n]
        row = [n, f"{s['std']['mi_cur']:.0f} / {s['std']['mi_stale']:.0f}"]
        for k, f in ((1, 'bin'), (2, 'bin'), (2, 'pat'), (4, 'bin'), (4, 'pat')):
            o = s['k'].get(str(k))
            if o is None:
                row.append('–')
            elif f == 'bin':
                row.append(f"{o['MI_C_bin']:.0f} / {o['MI_SR_bin']:.0f} / {o['MI_SL_bin']:.0f}")
            else:
                row.append(f"{o['MI_C_pat']:.0f} / {o['MI_SR_pat'] + o['MI_SL_pat']:.0f}")
        W.append('| ' + ' | '.join(row) + ' |')
    if any('pers' in S[n] for n in S):
        W += ['', '## 행 사이 지속성 (2026-10-14 검토): 다음 두 기회(j = 0, 1)의 지목 두 비트, 진실(두 기회의 재사용)을 고정한 Mantel-Haenszel 로그 승산비', '',
              '0 = 진실이 주어지면 독립으로 지목(첫 spec 이름), 클수록 같은 expert 를 계속 지목. 괄호 = 두 기회 모두 재사용 안 된 C 의 P(j=1 지목 | j=0 지목) / P(j=1 지목 | j=0 안 지목). '
              'rd = 한 토큰 창(D93)이 읽는 칸만의 k = 1 TPR/FPR(이름의 원점 묶음이 아직 못 본 지난 layer 제외). '
              'N = 최근 3토큰에 안 쓰인 expert 의 k = 1 TPR/FPR (지난 layer / 앞 layer; spec 이름은 정보 없이 채움).', '',
              '| 예측기 | 로그 승산비 C / SR / SL / A23 | C 조건부 | std C / SL | rd C / SL | N 지난 / 앞 |', '|---|---|---|---|---|---|']
        for n in sorted(S, key=lambda n: -S[n]['std']['mi_cache']):
            ps, sd, rd, nb = S[n].get('pers'), S[n]['std'], S[n].get('rd'), S[n].get('nb')
            if not ps:
                continue
            W.append(f'| {n} | ' + ' / '.join(f"{ps[c]['log_or']:.2f}" for c in CLS)
                     + f" | {ps['C']['p_n1_n0']:.2f} / {ps['C']['p_n1_not']:.2f} | "
                     + ' / '.join(f"{sd[c]['tpr']:.3f}/{sd[c]['fpr']:.3f}" for c in ('C', 'SL')) + ' | '
                     + (' / '.join(f"{rd[c]['tpr']:.3f}/{rd[c]['fpr']:.3f}" for c in ('C', 'SL')) if rd else '–') + ' | '
                     + (' / '.join(f"{nb[c]['tpr']:.3f}/{nb[c]['fpr']:.4f}" for c in NB) if nb else '–') + ' |')
    if 'grul1' in S:
        g = S['grul1']
        W += ['', '## grul1 의 기회별 판별력 (j = 다음 기회부터 0, 1, 2, 3; 무조건 / 앞 기회에 재사용 안 된 것만)', '',
              '| 묶음 | TPR | FPR | d′ | d′ 비 (spec 의 먼 기회 g 모양) | 위험 조건부 d′ |', '|---|---|---|---|---|---|']
        for c in CLS:
            p, h = g['perj'][c], g['haz'][c]
            W.append(f'| {c} | ' + ' / '.join(f'{v:.2f}' for v in p['tpr']) + ' | ' + ' / '.join(f'{v:.2f}' for v in p['fpr'])
                     + ' | ' + ' / '.join(f'{v:.2f}' for v in p['dprime']) + ' | '
                     + ' / '.join(f'{v / p["dprime"][0]:.2f}' for v in p['dprime']) + ' | '
                     + ' / '.join(f'{v:.2f}' for v in h['dprime']) + ' |')
    if lt:
        W += ['', '## 어느 창이 이득을 설명하나: 한 점 빼기(LOO) R²', '',
              '미리 적은 예상: D94 는 k = 1, D376 은 k ≥ 2 가 가장 잘 설명. 두 갈래 = (이번 토큰 MI, 직전 토큰 MI), 세 갈래 = (C, SR, SL).', '',
              '| 묶음 | 칸 | 오라클 | k=1 두/세 | k=2 이진 두/세 | k=2 패턴 두/세 | k=4 이진 두/세 | k=4 패턴 두/세 |', '|---|---|---|---|---|---|---|---|']
        for st in ('D376', 'H94', 'H376'):
            for cap in (821, 636):
                for orc in ('all', 'no_oracle'):
                    cells = []
                    ok = False
                    for k, f in ((1, 'bin'), (2, 'bin'), (2, 'pat'), (4, 'bin'), (4, 'pat')):
                        a = lt.get(f'{st}|k{k}|{f}|2|{cap}|{orc}')
                        b = lt.get(f'{st}|k{k}|{f}|3|{cap}|{orc}')
                        ok = ok or a is not None
                        cells.append(f"{a['r2']:.2f} / {b['r2']:.2f}" if a and b else '–')
                    if ok:
                        n = next(lt[x]['n'] for x in lt if x.startswith(f'{st}|') and x.endswith(f'|{cap}|{orc}'))
                        W.append(f'| {st} ({n}점) | {cap} | {"포함" if orc == "all" else "제외"} | ' + ' | '.join(cells) + ' |')
    return W


def selftest(reqs=(0, 2)):
    """k = 1 binary counts on spec_metric's positions == spec_metric.counts, for gru3 and grul1"""
    init()
    ok = True
    for name in ('gru3', 'grul1'):
        for i in reqs:
            try:
                N = np.asarray(names_of(name, i)).astype(np.int64)
            except FileNotFoundError:
                print('selftest skip', name, i, '(names not on disk)', flush=True)
                continue
            m = masks(G['val'][i])
            t0 = time.perf_counter()
            a = counts(m, N)
            t1 = time.perf_counter()
            b = counts_k(m, N)
            t2 = time.perf_counter()
            same = all(a['acc'][c] == [float(v) for v in b['std'][c]] for c in CLS) and a['rec'] == [float(v) for v in b['rec']] \
                and a['positions'] == b['positions']
            print(f'selftest {name} req {i}: {"SAME" if same else "DIFF"}  (counts {t1 - t0:.1f}s, counts_k {t2 - t1:.1f}s)', flush=True)
            if not same:
                print('  spec_metric', a['acc'], '\n  spec_k     ', b['std'], flush=True)
            ok = ok and same
    assert ok
    return ok


def main():
    try:                                 # Korean tables on a Windows console
        __import__('sys').stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--names', nargs='*', default=None)
    ap.add_argument('--reqs', nargs='*', type=int, default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--kappa-extra', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--out', type=Path, default=None, help='output json (default out/spec_k[_tag].json)')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.names:
        names = a.names
    else:
        names = [n for n in EXT if (HERE / f'data/ext_{n}.npz').exists()] + \
                [n for n in EXTL if (HERE / f'data/extl_{n}').is_dir()] + list(KAPPA) + (list(KAPPA_X) if a.kappa_extra else [])
    reqs = a.reqs if a.reqs else REQS
    jobs = [(n, i, KS, JMAX) for n in names for i in reqs]
    t0 = time.perf_counter()
    with Pool(a.workers, initializer=init) as p:
        rs = p.map(one_k, jobs, chunksize=1)
    print(f'{len(jobs)} jobs {time.perf_counter() - t0:.0f}s', flush=True)
    S = {n: summarize_k([r for r in rs if r['name'] == n]) for n in names}
    rows = _rows(FILES_K)
    gains = {st: gains_k(rm, rows=rows) for st, rm in SETS.items()}
    lt = loo_tables(S, gains)
    fp = far_profile(S)
    out = a.out or OUT / (f'spec_k_{a.tag}.json' if a.tag else 'spec_k.json')
    meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ks=list(KS), jmax=JMAX, reqs=list(reqs),
                positions='u = 4 .. T-6 (k windows), std u = 4 .. T-2')
    out.write_text(json.dumps(dict(meta=meta, summary=S, gains=gains, loo=lt, far_profile=fp, pers_ref=pers_ref(S)),
                              indent=1, default=float), encoding='utf-8')
    W = tables(S, gains, lt, a.tag, len(reqs))
    out.with_name(out.stem + '_tables.md').write_text('\n'.join(W) + '\n', encoding='utf-8')
    print('\n'.join(W[-14:]), flush=True)


if __name__ == '__main__':
    main()
