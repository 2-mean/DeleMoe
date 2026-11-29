# -*- coding: utf-8 -*-
"""Synthetic predictors with the same overall recall but a different split between experts the last known token used
('recent') and the rest ('novel') — does the time gain follow overall recall@8, or the novel recall? (2026-10-11)

Names for row u (history = decode tokens 0..u-1) and target token u + w, every layer: n of the 8 experts the target
uses are named, n = floor(8R) or that + 1 so that E[n] = 8R(w) exactly (R = a reference recall curve: 'g3' = the GRU
gru3 0.546, 0.480, ...; 'k1' = the synthetic 0.66 predictor); WHICH n depends on the variant: rec = experts token u-1
also used at that layer first, nov = the others ('novel') first, bal = at random, novh = nov or bal at random (half
each). The rest of the 8 names are the history's most likely experts (EWMA of past usage, popularity breaks ties) that
the target does not use, so the false names are recency-coupled like a real history predictor's. So every variant of a
level has the same recall@8 at every distance; only the recent / novel split differs.
'syn_c_*' (argument c): the random draws (which truth experts, how many, novh's choice) are keyed by the TARGET (token,
layer, expert), not by the predicting row, so every prediction of a target names the same truth experts — consistent
over time like a real predictor or the engine's score model; the plain 'syn_*' draw again for every row.

Writes data/extl_<name>/{val,cal}_<i>.npy (uint8 [T, 1, J, L, 8]: one group, read by engine p3 'ext_G' at every
layer; for the calibration they are tiled to the engine's 12 groups so that every origin layer is counted — fixed
2026-10-12, the first syn1/syn1c runs calibrated origin layer 0 only), merges the per-distance calibration (p3cal.calibrate_ext_layer) into out/p3cal.json, and writes
out/synth_recall.json: overall / recent / novel recall@8 at w = 0..4 on the 64 even validation requests for these
variants and for the learned predictors on disk (ext_logit1/gru1/gru2/gru3, extl_grul1 group 0).

  python -m diagnostics.flowsim.synth_names [workers] [c]
  python -m diagnostics.flowsim.synth_names [workers] recal     -> recalibrate the names on disk only (2026-10-12)
  python -m diagnostics.flowsim.synth_names [workers] spec_tune [far.json]   -> out/spec_rates_in.json (2026-10-14)
  python -m diagnostics.flowsim.synth_names [workers] spec [far.json]        -> data/extl_spec_p*/, calibration, out/spec_names.json
  python -m diagnostics.flowsim.synth_names [workers] spec_smoke [far.json]  -> checks on validation request 0 only
  (spec_tune / spec / spec_smoke read the far profile and grul1's persistence from out/spec_k.json, or far.json)
  python -m diagnostics.flowsim.synth_names 1 spec_calcheck   -> exit 1 unless the spec entries of out/spec_cal.json
                                                                 are in out/p3cal.json (merges a lost one again)
  python -m diagnostics.flowsim.synth_names 8 names_split name=syn_o_cache split=val3 idx=0-127 [verify=<dir>]
      (2026-10-17: an oracle composition's names for one more split; no calibration or synth_recall.json written)
"""
import json
import os
import shutil
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from diagnostics.flowsim import p3cal
from diagnostics.flowsim.engine import L, X, K
from diagnostics.flowsim import model_cfg as _MC      # 2026-10-17 (M30 stage 2); unset FLOWSIM_MODEL = 235B as before

HERE = Path(__file__).resolve().parent
J = 6
EW_A = 0.7
EDGES = [8, 32, 93, 188, 282]
LEVELS = {'g3': [0.546, 0.480, 0.449, 0.431, 0.419, 0.410], 'k1': [0.66, 0.61, 0.59, 0.58, 0.57, 0.565]}
VARIANTS = [('g3', 'rec'), ('g3', 'bal'), ('g3', 'nov'), ('g3', 'novh'), ('k1', 'rec'), ('k1', 'bal'), ('k1', 'nov')]
VARIANTS_C = [('g3', 'rec'), ('g3', 'bal'), ('g3', 'nov'), ('k1', 'rec'), ('k1', 'bal'), ('k1', 'nov')]
# oracle compositions (2026-10-12, argument o): which part of a perfect predictor does eviction use? 'recent' =
# experts token u-1 used at that layer (the history's last token), 'recent3' = tokens u-3 .. u-1.
#   o_rec    every target expert that is recent is named, no other target expert; the rest of the 8 names are
#            non-recent non-target experts (EWMA order), so among recent experts named <=> used by the target
#   o_recew  the same target experts, the rest filled in EWMA order including recent non-target experts
#   o_r3     every target expert that is recent3 is named; fill excludes recent3 experts
#   o_nov    every target expert that is NOT recent is named; fill excludes recent experts (none of them named)
#   o_all    every target expert named (recall 1)
VARIANTS_O = ['o_rec', 'o_recew', 'o_r3', 'o_nov', 'o_all']
# controls after the 2026-10-12 check (argument o2):
#   o_rec4   o_rec's target experts, but the fill comes only from experts not used in the last 3 tokens, so no
#            expert of age 2-3 is named
#   o_cache  layer-wise (12 groups, like grul1): every target expert used in the last 3 tokens OR by the current
#            token's already-known layers is named; fill excludes both sets (perfect on the whole cache content)
#   o_cur    layer-wise: only the target experts used by the current token's known layers are named; fill excludes
#            them and the last 3 tokens' experts (perfect on current-token experts only)
VARIANTS_O2 = ['o_rec4', 'o_cache', 'o_cur']
LAYERWISE_O = ('o_cache', 'o_cur')


def load():
    z = np.load(HERE / 'data/routes_v2.npz')
    return {k: z[k] for k in ('val', 'cal')}


def masks(r):
    T = r.shape[0]
    m = np.zeros((T, L, X), bool)
    np.put_along_axis(m, r.astype(np.int64), True, axis=2)
    return m


def overlap(cal):
    """f(w) = E[share of the target's experts that token u-1 used at the same layer], rows u >= 1."""
    num, den = np.zeros(J), np.zeros(J)
    for r in cal:
        m = masks(r)
        T = m.shape[0]
        for w in range(J):
            a = m[0:T - 1 - w]           # token u-1
            b = m[1 + w:T]               # token u + w
            num[w] += (a & b).sum()
            den[w] += b.sum()
    return num / den


def gen(m, pop, level, mode, seed, consistent=False):
    """names [T, 1, J, L, K] for one request (mask m [T, L, X]); consistent: draws keyed by the target"""
    T = m.shape[0]
    R = np.asarray(LEVELS[level])
    rng = np.random.default_rng(seed)
    if consistent:          # one draw per target (token, layer[, expert]), shared by every row that predicts it
        Ut, Un, Uh = rng.random((T, L, X)), rng.random((T, L, 1)), rng.random((T, L, 1))
    out = np.zeros((T, (L - 1) // 8 + 1 if mode in LAYERWISE_O else 1, J, L, K), np.uint8)   # groups of 8 layers (235B 12)
    ew = np.zeros((L, X))
    tie = pop * 1e-6
    col = np.arange(X)[None, :]
    for u in range(T):
        prev = m[u - 1] if u >= 1 else np.zeros((L, X), bool)
        if u >= 1:
            ew = EW_A * ew + m[u - 1]
        fill = ew + tie
        if mode.startswith('o_'):
            rec3 = np.zeros((L, X), bool)
            for k in range(1, 4):
                if u - k >= 0:
                    rec3 |= m[u - k]
            if mode in LAYERWISE_O:
                lay = np.arange(L)[:, None]
                for g in range(out.shape[1]):
                    curp = m[u] & (lay < 8 * g)          # the current token's first 8g layers are known
                    sel = (rec3 | curp) if mode == 'o_cache' else curp
                    excl = rec3 | curp
                    for w in range(J):
                        t = u + w
                        if t >= T:
                            break
                        tr = m[t]
                        score = np.where(tr & sel, 1e9, np.where(excl, -1e8, fill))
                        out[u, g, w] = np.argpartition(-score, K - 1, axis=1)[:, :K]
                continue
            sel = dict(o_rec=prev, o_rec4=prev, o_recew=prev, o_r3=rec3, o_nov=~prev, o_all=np.ones((L, X), bool))[mode]
            excl = dict(o_rec=prev, o_rec4=rec3, o_recew=np.zeros((L, X), bool), o_r3=rec3, o_nov=prev,
                        o_all=np.zeros((L, X), bool))[mode]
            for w in range(J):
                t = u + w
                if t >= T:
                    break
                tr = m[t]
                inc = tr & sel
                score = np.where(inc, 1e9, np.where(excl, -1e8, fill))   # fill: history only (2026-10-12 fix)
                out[u, 0, w] = np.argpartition(-score, K - 1, axis=1)[:, :K]
            continue
        for w in range(J):
            t = u + w
            if t >= T:
                break
            tr = m[t]
            U = Ut[t] if consistent else rng.random((L, X))
            un = Un[t] if consistent else rng.random((L, 1))
            md = mode
            if mode == 'novh':
                md = np.where((Uh[t] if consistent else rng.random((L, 1))) < .5, 'nov', 'bal')
            first = np.where(md == 'rec', prev, np.where(md == 'nov', ~prev, False)) if mode != 'bal' else np.zeros((L, X), bool)
            prio = np.where(tr, np.where(first, 2., 1.) + U, -1.)            # truth: priority class + random; others: -1
            n = np.floor(8 * R[w]) + (un < (8 * R[w] - np.floor(8 * R[w])))
            rank = np.argsort(np.argsort(-prio, axis=1), axis=1)            # 0 = highest priority
            inc = tr & (rank < n)
            score = np.where(inc, 1e9, np.where(tr, -1e9, fill))
            out[u, 0, w] = np.argpartition(-score, K - 1, axis=1)[:, :K]
    return out


def job(a):
    if a[0].startswith('spec_'):            # 2026-10-14: off-trajectory spec points (gen_spec)
        return spec_job(a)
    name, level, mode, split, i, ri = a
    names = gen(masks(ri), POP, level, mode, [11, zlib.crc32(name.encode()) % 9973, 0 if split == 'val' else 1, i],
                consistent=name.startswith('syn_c_'))
    dst = HERE / f'data/extl_{name}'
    np.save(dst / f'{split}_{i}.npy', names)
    return name, split, i


def recall_stats(names_of, val, idx, J_eval=5):
    """overall / recent / novel recall@8 at w = 0..J_eval-1 (rows u >= 1); names_of(i) -> [T, J', L, K]"""
    hit = np.zeros((3, J_eval))
    cnt = np.zeros((3, J_eval))
    for i in idx:
        m = masks(val[i])
        ex = names_of(i).astype(np.int64)
        T = m.shape[0]
        for w in range(min(J_eval, ex.shape[1])):
            u = np.arange(1, T - w)
            nm = np.zeros((len(u), L, X), bool)
            np.put_along_axis(nm, ex[u, w], True, axis=2)
            tr = m[u + w]
            pv = m[u - 1]
            for k, sel in enumerate((tr, tr & pv, tr & ~pv)):
                hit[k, w] += (nm & sel).sum()
                cnt[k, w] += sel.sum()
    r = hit / np.maximum(cnt, 1)
    return dict(overall=r[0].round(4).tolist(), recent=r[1].round(4).tolist(), novel=r[2].round(4).tolist(),
                recent_share=(cnt[1] / np.maximum(cnt[0], 1)).round(4).tolist())


def cal_job(a):
    name, = a
    cal = load()['cal']
    ex = [np.load(HERE / f'data/extl_{name}/cal_{i}.npy') for i in range(64)]
    ng = -(-L // 8)
    ex = [np.repeat(e, ng, axis=1) if e.shape[1] == 1 else e for e in ex]     # the engine reads group 0 at every layer
    tabs = p3cal.calibrate_ext_layer(ex, cal[:64], 34, 8, 376, EDGES)
    entry = {}
    for c, t in tabs.items():
        q = dict(h=34, k=8, src='ext', ext=f'{name}#c{c}', kappa=float(c))
        entry[p3cal.signature(q, 'v2')] = dict(p3=q, **t)
    return name, entry, {c: t['rho_j'][:6] for c, t in tabs.items()}


POP = None


def init(pop):
    global POP
    POP = pop


def merge_cal(cals, tag):
    calp = HERE / 'out/p3cal.json'
    bak = HERE / f'out/p3cal.json.bak_{tag}'
    if not bak.exists():
        shutil.copy(calp, bak)
    allc = json.loads(calp.read_text(encoding='utf-8'))
    for name, entry, rho in cals:
        allc.update(entry)
    calp.write_text(json.dumps(allc), encoding='utf-8')
    print('calibration merged:', len(allc), flush=True)


def recal(workers):
    names = [f'syn_{lv}_{v}' for lv, v in VARIANTS] + [f'syn_c_{lv}_{v}' for lv, v in VARIANTS_C]
    names = [n for n in names if (HERE / f'data/extl_{n}').is_dir()]
    with Pool(min(workers, len(names))) as p:
        cals = p.map(cal_job, [(n,) for n in names])
    merge_cal(cals, 'recal1012')
    fp = HERE / 'out/synth_recall.json'
    old = json.loads(fp.read_text(encoding='utf-8'))
    for name, _, rho in cals:
        old['params'].setdefault(name, {})['rho_by_class'] = rho
    old['calibration'] = 'tiled to 12 groups (2026-10-12)'
    fp.write_text(json.dumps(old, indent=1), encoding='utf-8')


# ── 2026-10-14: off-trajectory spec points (spec_req.py, spec_k.py, spec_grid.py grid specv1) ──
# Layer-wise names (12 groups of 8 layers, like o_cache) whose per-branch rates at the next opportunity are set
# directly. Row u, group g, offset w, layer m: the layer is known if m < 8g (kappa_m = u), else not (kappa_m = u - 1);
# a = kappa_m - (last use <= kappa_m); known: a = 0 C, a = 1 SL, a in {2, 3} A; not known: a = 0 SR, a in {1, 2} A;
# everything else N. Opportunity j = u + w - kappa_m - 1 (one j per cell). A branch member is named if
# U[t, m, x] < r(branch, j, used by t); U and the fill order V are drawn once per TARGET t = u + w and shared by every
# row and group that predicts it (consistent over time, like syn_c), and they are common to all points (seed = split,
# request), so two points differ only where their rates differ. More than 8 named: the 8 smallest U / r; free
# slots: N experts in V order, ignoring the truth. Known-layer cells of row w = 0 (j = -1) are never read by the
# engine or the calibration; they hold the current token's experts.
# Far opportunities j >= 1: 'g' = FPR kept, d' = d'_0 x grul1's d'_j / d'_0 (unconditional, out/spec_k.json
# far_profile); 's' = the j = 0 rates; 'b' = TPR = FPR (no information); 'near_blind' = the j = 0 rates are the
# point's own (no information), j >= 1 the reference point's rates.
# Persistence: predictor names can remain correlated between targets. The construction uses
# U[t] = Phi(Z[t]), where Z is a stationary Gaussian AR(1) over the targets t of each (layer,
# expert) with innovations Phi^-1 of the same uniform draws, coefficient rho. The marginal of every cell is unchanged
# (so the k = 1 rates and the tuning are unchanged), rho = 0 is the independent draw bit for bit. rho is one number
# for every point, tuned on P0 so that the C branch's Mantel-Haenszel log odds ratio of (named at j = 0, named at
# j = 1) given the truth matches grul1's (spec_k.py pers); P0i and P8i keep rho = 0 as the persistence probes.
# Limit: that conditional dependence may in grul1 be partly signal (a latent reuse propensity that also predicts
# later opportunities) rather than persistent noise. The persistence setting can affect the generated predictor names.
SPEC_BR = ('C', 'SR', 'SL', 'A')                 # branch codes 0..3, 4 = N; 'A' = class A23 of spec_metric
SPEC_CLS = dict(C='C', SR='SR', SL='SL', A='A23')
SPEC_GRUL1 = dict(C=(.711, .267), SR=(.764, .248), SL=(.515, .142), A=(.520, .110))   # out_v2/spec_metric.json, grul1
SPEC_A = (.45, .06)
SPEC_SEED = 23
SPEC_TUNE_REQS = tuple(range(0, 256, 16))      # 16 calibration requests over every benchmark (cal is sorted by benchmark)
SPEC_TOL = .02                                    # validity gate on the realized j = 0 rates (C, SR, SL)
SPEC_RHO_GRID = (0., .5, .7, .8, .85, .9, .93, .96)     # rho grid of the persistence tuning (P0, design rates)
SPEC_RHO_MATCH = 'C'                                      # branch whose MH log odds ratio rho matches to grul1's


def _spec_pt(C, SR, SL, A=SPEC_A, far='g', **kw):
    return dict(C=tuple(C), SR=tuple(SR), SL=tuple(SL), A=tuple(A), far=far, **kw)


_G1 = SPEC_GRUL1
SPEC_V1 = {
    'spec_p0': _spec_pt(_G1['C'], _G1['SR'], _G1['SL'], _G1['A'], note='control: grul1 rates and persistence'),
    # P0 without persistence (rho = 0: names drawn independently given the truth), P0's tuned input rates
    'spec_p0i': _spec_pt(_G1['C'], _G1['SR'], _G1['SL'], _G1['A'], rho=0., rin_from='spec_p0',
                         note='persistence probe: grul1 rates, no persistence'),
    'spec_p1': _spec_pt((.90, .10), (.55, .30), (.35, .15), note='C good, stale poor'),
    'spec_p2': _spec_pt((.60, .33), (.92, .10), (.85, .08), note='C poor, stale good'),
    'spec_p3': _spec_pt((.634, .04), (.637, .04), _G1['SL'], note='low FPR, MI matched to P4'),
    'spec_p4': _spec_pt((.93, .30), (.93, .30), _G1['SL'], note='high TPR / high FPR'),
    'spec_p5': _spec_pt(_G1['C'], (.95, .08), _G1['SL'], note='SR alone'),
    'spec_p6': _spec_pt(_G1['C'], _G1['SR'], (.92, .05), note='SL alone'),
    # P7 shares P8's tuned j = 0 input rates (tie), so their j = 0 cells, the only ones D93 reads, are identical
    'spec_p7': _spec_pt((.90, .10), (.92, .08), (.85, .06), far='b', tie='spec_p8', note='strong now, no later information'),
    'spec_p8': _spec_pt((.90, .10), (.92, .08), (.85, .06), far='s', note='strong at all opportunities'),
    # P8 without persistence: the persistence effect at the strong end of the table (P0i: at grul1's rates)
    'spec_p8i': _spec_pt((.90, .10), (.92, .08), (.85, .06), far='s', rho=0., rin_from='spec_p8',
                         note='persistence probe: P8 rates, no persistence'),
    # P9 is defined cell by cell (j = 0 cells without information); not tuned, since tuning to the metric would make
    # its j = 0 cells anti-informative to cancel the passed-but-unknown layers of C / SL
    'spec_p9': _spec_pt((_G1['C'][1],) * 2, (_G1['SR'][1],) * 2, (_G1['SL'][1],) * 2, (_G1['A'][1],) * 2,
                        far='near_blind', ref='spec_p8', tune='none', note='later information only'),
    'spec_p10': _spec_pt((.85, .15), (.85, .15), (.85, .15), note='fills the empty middle'),
    'spec_p11': _spec_pt((.80, .20), (.80, .20), (.80, .20), note='balanced rates'),
}
SPEC_V1_NAMES = list(SPEC_V1)


_ACK_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02,
          -3.066479806614716e+01, 2.506628277459239e+00)
_ACK_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01,
          -1.328068155288572e+01)
_ACK_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00, 2.938163982698783e+00)
_ACK_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)


def _poly(c, x):
    r = np.zeros_like(x) + c[0]
    for v in c[1:]:
        r = r * x + v
    return r


def ndtri(p):
    """standard normal quantile (Acklam's rational approximation, relative error < 1.2e-9), numpy only"""
    p = np.asarray(p, float)
    x = np.empty_like(p)
    lo, hi = p < .02425, p > 1 - .02425
    mid = ~(lo | hi)
    q = p[mid] - .5
    r = q * q
    x[mid] = _poly(_ACK_A, r) * q / (_poly(_ACK_B, r) * r + 1)
    for sel, sg, pp in ((lo, 1., p[lo]), (hi, -1., 1 - p[hi])):
        q = np.sqrt(-2 * np.log(pp))
        x[sel] = sg * _poly(_ACK_C, q) / (_poly(_ACK_D, q) * q + 1)
    return x


def ndtr(x):
    """standard normal cdf through erfc (Numerical Recipes' Chebyshev fit, fractional error < 1.2e-7), numpy only"""
    x = np.asarray(x, float)
    z = np.abs(x) / np.sqrt(2.)
    t = 1. / (1. + .5 * z)
    e = t * np.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (.37409196 + t * (.09678418 + t * (-.18628806 + t * (
        .27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-.82215223 + t * .17087277)))))))))
    return np.where(x >= 0, 1. - .5 * e, .5 * e)


def spec_persist(U, rho):
    """U [T, L, X] uniform -> U' = Phi(Z), Z[0] = E[0], Z[t] = rho Z[t-1] + sqrt(1 - rho^2) E[t], E = Phi^-1(U):
    every U'[t] is uniform, consecutive targets of a (layer, expert) correlated (rho = 0: U itself)"""
    if not rho:
        return U
    E = ndtri(np.clip(U.astype(np.float64), 1e-7, 1 - 1e-7))
    Z = np.empty_like(E)
    Z[0] = E[0]
    c = np.sqrt(1 - rho * rho)
    for t in range(1, E.shape[0]):
        Z[t] = rho * Z[t - 1] + c * E[t]
    return ndtr(Z).astype(np.float32)


def spec_rho_of(n, rho_tuned):
    """the point's rho: its own if set (P0i: 0), else the tuned one"""
    r = SPEC_V1[n].get('rho')
    return float(rho_tuned if r is None else r)


def spec_pers_ref(path=None):
    """grul1's persistence summary per branch (out/spec_k.json pers_ref, spec_k.py)"""
    p = Path(path) if path else HERE / 'out/spec_k.json'
    pr = json.loads(p.read_text(encoding='utf-8')).get('pers_ref')
    assert pr, f'{p}: no pers_ref (run spec_k.py with grul1 first)'
    return pr


def spec_far(path=None):
    """grul1's d'_j / d'_0 per branch (j = 0..3) from spec_k.py's output"""
    p = Path(path) if path else HERE / 'out/spec_k.json'
    fp = json.loads(p.read_text(encoding='utf-8')).get('far_profile')
    assert fp, f'{p}: no far_profile (run spec_k.py with grul1 first)'
    return {b: [float(v) for v in fp[SPEC_CLS[b]]] for b in SPEC_BR}


def spec_rates(pt, br, j, rin=None, far=None, ref_rin=None):
    """(TPR, FPR) of branch br ('C', 'SR', 'SL', 'A' or its code) at opportunity j of point pt; rin = tuned j = 0 input
    rates (default: the design rates)"""
    from statistics import NormalDist
    nd = NormalDist()
    b = SPEC_BR[br] if isinstance(br, (int, np.integer)) else br
    t, f = (rin or pt)[b]
    prof = pt['far']
    if j <= 0:
        return float(t), float(f)
    if prof == 'near_blind':
        return spec_rates(SPEC_V1[pt['ref']], b, j, ref_rin, far)
    if prof == 's':
        return float(t), float(f)
    if prof == 'b':
        return float(f), float(f)
    assert prof == 'g' and far is not None, 'far profile g needs grul1 ratios (spec_far)'
    cl = lambda p: min(max(p, 1e-4), 1 - 1e-4)
    d0 = nd.inv_cdf(cl(t)) - nd.inv_cdf(cl(f))
    rat = far[b][min(j, len(far[b]) - 1)]
    return float(nd.cdf(nd.inv_cdf(cl(f)) + d0 * rat)), float(f)


def spec_table(pt, rin=None, far=None, ref_rin=None):
    """RT[branch code, j, used] (used 1 -> TPR, 0 -> FPR), j = 0..J-1; branch N (code 4) is never named by rate"""
    RT = np.zeros((5, J, 2))
    for b in range(4):
        for j in range(J):
            RT[b, j, 1], RT[b, j, 0] = spec_rates(pt, b, j, rin, far, ref_rin)
    return RT


def spec_last(m):
    """last[k + 1, m, x] = the last decode token <= k that used expert x at layer m (-99: none), k = -1 .. T-1"""
    T = m.shape[0]
    last = np.full((T + 1, L, X), -99, np.int16)
    for t in range(T):
        last[t + 1] = np.where(m[t], t, last[t])
    return last


def spec_class(last, u, g, w):
    """branch code [L, X] (0 C, 1 SR, 2 SL, 3 A, 4 N) and opportunity j [L] of the cells (row u, group g, offset w)"""
    known = np.arange(L) < 8 * g
    kap = np.where(known, u, u - 1)
    lu = np.where(known[:, None], last[u + 1], last[u]).astype(np.int64)      # last use <= kappa_m
    a = kap[:, None] - lu
    kn = known[:, None]
    br = np.full((L, X), 4, np.int8)
    br[kn & (a == 0)] = 0
    br[kn & (a == 1)] = 2
    br[kn & ((a == 2) | (a == 3))] = 3
    br[~kn & (a == 0)] = 1
    br[~kn & ((a == 1) | (a == 2))] = 3
    return br, u + w - kap - 1


def gen_spec(m, pt, seed, rin=None, far=None, ref_rin=None, rho=0.):
    """names [T, 12, J, L, K] uint8 of a spec point for one request (mask m [T, L, X]) and truncation counts;
    rho = persistence of U over targets (spec_persist; 0 = independent, the first build)"""
    T = m.shape[0]
    last = spec_last(m)
    RT = spec_table(pt, rin, far, ref_rin)
    rng = np.random.default_rng(seed)
    U = rng.random((T, L, X), dtype=np.float32)
    V = rng.random((T, L, X), dtype=np.float32)
    U = spec_persist(U, rho)
    NK = np.zeros((T, J, L, K), np.uint8)            # every layer known (kappa = u): used where m < 8g
    NU = np.zeros((T, J, L, K), np.uint8)            # no layer known (kappa = u - 1): used where m >= 8g
    cells = np.zeros((2, J + 1), np.int64)           # [type, j + 1]: layer cells, truncated cells, names dropped
    trunc = np.zeros((2, J + 1), np.int64)
    drop = np.zeros((2, J + 1), np.int64)
    named_n = np.zeros((2, J + 1))
    for u in range(T):
        for typ, (g, dst) in enumerate(((12, NK), (0, NU))):
            br, j0 = spec_class(last, u, g, 0)
            j0 = int(j0[0])
            isn = br == 4
            for w in range(J):
                t = u + w
                if t >= T:
                    break
                j = j0 + w
                if j < 0:                             # known layers, row w = 0: never read
                    dst[u, w] = np.argpartition(~m[u], K - 1, axis=1)[:, :K]
                    continue
                R = RT[br, min(j, J - 1), m[t].astype(np.int64)]
                R[isn] = 0.
                Ut = U[t]
                nm = Ut < R
                nn = nm.sum(1)
                score = np.where(nm, 3. - Ut / np.maximum(R, 1e-12), np.where(isn, 1. - V[t], -1.))
                dst[u, w] = np.argpartition(-score, K - 1, axis=1)[:, :K]
                cells[typ, j + 1] += L
                trunc[typ, j + 1] += int((nn > K).sum())
                drop[typ, j + 1] += int(np.maximum(nn - K, 0).sum())
                named_n[typ, j + 1] += float(nn.sum())
    out = np.empty((T, 12, J, L, K), np.uint8)
    lay = np.arange(L)
    for g in range(12):
        out[:, g] = np.where((lay < 8 * g)[None, None, :, None], NK, NU)
    return out, dict(cells=cells.tolist(), trunc=trunc.tolist(), drop=drop.tolist(), named=named_n.tolist())


def spec_job(a):
    """(name, payload, 'spec', split, i, route): payload rin / far / ref_rin / rho / save / measure / tag"""
    name, pl, _, split, i, ri = a
    m = masks(ri)
    names, st = gen_spec(m, SPEC_V1[name], [SPEC_SEED, 0 if split == 'val' else 1, int(i)], rin=pl.get('rin'),
                         far=pl.get('far'), ref_rin=pl.get('ref_rin'), rho=float(pl.get('rho') or 0.))
    out = dict(name=name, split=split, i=int(i), stats=st, tag=pl.get('tag'))
    if pl.get('save', True):
        dst = HERE / f'data/extl_{name}'
        dst.mkdir(parents=True, exist_ok=True)
        np.save(dst / f'{split}_{i}.npy', names)
    if pl.get('measure'):                    # realized rates at the next opportunity (spec_metric's classes, k = 1)
        from diagnostics.flowsim.spec_k import counts_k
        r = counts_k(m, names, ks=(), jmax=2)  # std on u = 4 .. T-2 as before; + persistence (j = 0, 1)
        out.update(std=r['std'], pers=r['pers'], rd=r['rd'])
    return out


def _spec_realized(rs, name):
    from diagnostics.flowsim.spec_k import rates4
    out = {}
    for b in SPEC_BR:
        d = rates4(np.sum([r['std'][SPEC_CLS[b]] for r in rs if r['name'] == name], 0))
        out[b] = (d['tpr'], d['fpr'])
    return out


def _spec_pers(rs, name=None, tag=None):
    from diagnostics.flowsim.spec_k import pers_summary
    q = [r for r in rs if (name is None or r['name'] == name) and (tag is None or r.get('tag') == tag)]
    return {b: pers_summary(np.sum([r['pers'][SPEC_CLS[b]] for r in q], 0)) for b in SPEC_BR}


def _spec_dev(real, target, brs=('C', 'SR', 'SL')):
    return max(abs(real[b][k] - target[b][k]) for b in brs for k in (0, 1))


def _spec_trunc(rs, name):
    """share of read layer cells with more than 8 named, at j = 0 (row w = 1 known layers, w = 0 the rest) and j >= 0"""
    c = np.sum([r['stats']['cells'] for r in rs if r['name'] == name], 0)
    t = np.sum([r['stats']['trunc'] for r in rs if r['name'] == name], 0)
    d = np.sum([r['stats']['drop'] for r in rs if r['name'] == name], 0)
    n = np.sum([r['stats']['named'] for r in rs if r['name'] == name], 0)
    j0 = c[:, 1].sum()
    return dict(j0_known=float(t[0, 1] / max(c[0, 1], 1)), j0_unknown=float(t[1, 1] / max(c[1, 1], 1)),
                all=float(t[:, 1:].sum() / max(c[:, 1:].sum(), 1)), dropped_per_cell_j0=float(d[:, 1].sum() / max(j0, 1)),
                named_per_cell_j0_known=float(n[0, 1] / max(c[0, 1], 1)), named_per_cell_j0_unknown=float(n[1, 1] / max(c[1, 1], 1)))


def spec_tune_mode(n):
    """'metric' (tuned to the realized k = 1 rates), 'tie' (the tie point's input rates, j = 0 cells identical),
    'from' (another point's tuned input rates, own rho; gated on its realized rates like 'metric') or 'none'"""
    pt = SPEC_V1[n]
    return 'tie' if pt.get('tie') else 'from' if pt.get('rin_from') else pt.get('tune', 'metric')


def spec_src(n):
    """the point whose tuned input rates n uses"""
    return SPEC_V1[n].get('tie') or SPEC_V1[n].get('rin_from') or n


def spec_rho_tune(workers, far, reqs, target, match=SPEC_RHO_MATCH, grid=SPEC_RHO_GRID):
    """rho of the spec names: P0 at its design rates on the tuning requests, for every rho of the grid; the
    persistence (MH log odds ratio of branch `match`) rises with rho; rho = linear interpolation where it crosses
    grul1's (target). Returns (rho, table)."""
    cal = load()['cal']
    jobs = [('spec_p0', dict(far=far, rho=r, save=False, measure=True, tag=r), 'spec', 'cal', i, cal[i])
            for r in grid for i in reqs]
    with Pool(min(workers, len(jobs))) as p:
        rs = p.map(spec_job, jobs, chunksize=1)
    tab = []
    for r in grid:
        ps = _spec_pers(rs, 'spec_p0', r)
        tab.append(dict(rho=r, **{b: ps[b]['log_or'] for b in ('C', 'SR', 'SL')},
                        p_n1_n0=ps[match]['p_n1_n0'], p_n1_not=ps[match]['p_n1_not']))
        print(f'spec_rho rho {r:.2f}: log OR C {ps["C"]["log_or"]:.2f} SR {ps["SR"]["log_or"]:.2f} SL {ps["SL"]["log_or"]:.2f}'
              f' (target {match} {target:.2f})', flush=True)
    x = np.array([t['rho'] for t in tab])
    y = np.array([t[match] for t in tab])
    if target <= y[0]:
        rho = float(x[0])
    elif target >= y[-1]:
        rho = float(x[-1])
    else:
        k = int(np.flatnonzero(y >= target)[0])
        rho = float(x[k - 1] + (target - y[k - 1]) / (y[k] - y[k - 1]) * (x[k] - x[k - 1]))
    return round(rho, 3), tab


def spec_tune(workers, far_path=None, names=None, reqs=SPEC_TUNE_REQS, out=None):
    """tune the j = 0 input rates on 16 calibration requests (every 16th: the split is sorted by benchmark, so 0..15
    would all be Chinese-SimpleQA; validation is stratified): r_in <- clip(r_in + target - realized), up to 3
    updates; the measured r_in closest to the target (max deviation over C, SR, SL) is kept. Tied points use their
    tie's rates, 'none' points the design rates; both are reported at the iteration their reference kept.
    First (2026-10-14 review) the persistence rho (spec_rho_tune: P0 matched to grul1's C log odds ratio); every
    point is then tuned and generated with its rho (spec_rho_of), and the persistence is measured along."""
    cal = load()['cal']
    far = spec_far(far_path)
    pref = spec_pers_ref(far_path)
    rho_t, rho_tab = spec_rho_tune(workers, far, reqs, pref[SPEC_CLS[SPEC_RHO_MATCH]]['log_or'])
    print(f'spec_tune: rho = {rho_t} (grul1 log OR C {pref["C"]["log_or"]:.2f} SR {pref["SR"]["log_or"]:.2f} '
          f'SL {pref["SL"]["log_or"]:.2f})', flush=True)
    names = list(names or SPEC_V1_NAMES)
    for n in list(names):                      # a tie / reference must be tuned along
        for d in (SPEC_V1[n].get('tie'), SPEC_V1[n].get('ref'), SPEC_V1[n].get('rin_from')):
            if d and d not in names:
                names.append(d)
    target = {n: {b: tuple(SPEC_V1[n][b]) for b in SPEC_BR} for n in names}
    rin = {n: {b: tuple(v) for b, v in target[n].items()} for n in names}
    hist, best = {n: [] for n in names}, {}
    metric = [n for n in names if spec_tune_mode(n) == 'metric']
    for it in range(4):
        cur = {n: rin[spec_src(n)] for n in names}
        jobs = [(n, dict(rin=cur[n], far=far, ref_rin=cur.get(SPEC_V1[n].get('ref')), rho=spec_rho_of(n, rho_t),
                         save=False, measure=True), 'spec', 'cal', i, cal[i]) for n in names for i in reqs]
        with Pool(min(workers, len(jobs))) as p:
            rs = p.map(spec_job, jobs, chunksize=1)
        for n in names:
            real = _spec_realized(rs, n)
            h = dict(iter=it, rin=cur[n], realized=real, dev=_spec_dev(real, target[n]),
                     dev_A=_spec_dev(real, target[n], ('A',)), trunc=_spec_trunc(rs, n),
                     pers={b: v['log_or'] for b, v in _spec_pers(rs, n).items()}, rho=spec_rho_of(n, rho_t))
            hist[n].append(h)
            if n in metric:
                if n not in best or h['dev'] < best[n]['dev']:
                    best[n] = h
                rin[n] = {b: tuple(float(np.clip(rin[n][b][k] + target[n][b][k] - real[b][k], .001, .999))
                                   for k in (0, 1)) for b in SPEC_BR}
        print(f'spec_tune iter {it}: max dev ' + ' '.join(f'{n[5:]} {hist[n][-1]["dev"]:.3f}' for n in names), flush=True)
        if all(best[n]['dev'] <= .005 for n in metric):
            break
    for n in names:
        if n not in metric:
            dep = SPEC_V1[n].get('tie') or SPEC_V1[n].get('rin_from') or SPEC_V1[n].get('ref')
            best[n] = hist[n][best[dep]['iter']] if dep in best else hist[n][0]
    fp = Path(out) if out else HERE / 'out/spec_rates_in.json'
    old = json.loads(fp.read_text(encoding='utf-8')) if fp.exists() else {}
    for n in names:
        old[n] = dict(target=target[n], mode=spec_tune_mode(n), rin=best[n]['rin'], realized_cal=best[n]['realized'],
                      dev=best[n]['dev'], pers_cal=best[n]['pers'], rho=best[n]['rho'], tuned_on=list(reqs),
                      history=hist[n])
    old['_far'] = far
    old['_rho'] = dict(rho=rho_t, match=SPEC_RHO_MATCH, target={b: pref[SPEC_CLS[b]]['log_or'] for b in SPEC_BR},
                       grid=rho_tab, tuned_on=list(reqs))
    fp.write_text(json.dumps(old, indent=1), encoding='utf-8')
    print('tuned rates ->', fp, flush=True)
    return old


def spec_generate(workers, far_path=None, names=None, untuned=False):
    """names for the 64 even validation and calibration requests 0..63, calibration merged into out/p3cal.json"""
    import os
    data = HERE / 'data'
    free = shutil.disk_usage(data).free
    if free < 15e9 and not os.environ.get('SPEC_NO_DISK_CHECK'):
        raise SystemExit(f'spec: {free / 1e9:.1f} GB free under {data}, 15 GB needed')
    z = load()
    val, cal = z['val'], z['cal']
    far = spec_far(far_path)
    names = names or SPEC_V1_NAMES
    tuned = {} if untuned else json.loads((HERE / 'out/spec_rates_in.json').read_text(encoding='utf-8'))
    rin = {n: ({b: tuple(v) for b, v in tuned[n]['rin'].items()} if n in tuned else None) for n in names}
    assert untuned or all(rin[n] for n in names), 'run spec_tune first (or pass untuned)'
    for n in SPEC_V1_NAMES:          # a reference point's tuned rates are needed even if it is not generated here
        if n not in rin and n in tuned:
            rin[n] = {b: tuple(v) for b, v in tuned[n]['rin'].items()}
    rho_t = tuned['_rho']['rho'] if '_rho' in tuned else 0.
    pl = lambda n: dict(rin=rin.get(n), far=far, ref_rin=rin.get(SPEC_V1[n].get('ref')), rho=spec_rho_of(n, rho_t),
                        save=True, measure=False)
    jobs = [(n, pl(n), 'spec', 'val', i, val[i]) for n in names for i in range(0, 128, 2)]
    jobs += [(n, pl(n), 'spec', 'cal', i, cal[i]) for n in names for i in range(64)]
    rs = []
    with Pool(workers) as p:
        for k, r in enumerate(p.imap_unordered(spec_job, jobs, chunksize=2)):
            rs.append(r)
            if k % 200 == 0:
                print('spec names', k, '/', len(jobs), flush=True)
    with Pool(min(workers, len(names))) as p:
        cals = p.map(cal_job, [(n,) for n in names])
    merge_cal(cals, 'specv1')
    # a copy of the spec entries (retry of the review): other work merges into out/p3cal.json too, so stage 3 checks
    # them there before the grid (spec_cal_check) and merges a lost one again
    sp = HERE / 'out/spec_cal.json'
    ent = json.loads(sp.read_text(encoding='utf-8')) if sp.exists() else {}
    for _, entry, _ in cals:
        ent.update(entry)
    sp.write_text(json.dumps(ent), encoding='utf-8')
    fp = HERE / 'out/spec_names.json'
    old = json.loads(fp.read_text(encoding='utf-8')) if fp.exists() else {}
    for name, _, rho in cals:
        old[name] = dict(design=SPEC_V1[name], mode=spec_tune_mode(name), rin=rin[name], rho=spec_rho_of(name, rho_t),
                         far=far if SPEC_V1[name]['far'] == 'g' else None,
                         trunc_val=_spec_trunc([r for r in rs if r['split'] == 'val'], name), rho_by_class=rho,
                         created=__import__('time').strftime('%Y-%m-%d %H:%M:%S'))
        tie = SPEC_V1[name].get('tie')
        if tie and (HERE / f'data/extl_{tie}').is_dir():
            old[name]['tie_j0_identical'] = all(spec_j0_same(name, tie, 'val', i) for i in range(0, 128, 2))
            print(name, 'j = 0 cells identical to', tie, old[name]['tie_j0_identical'], flush=True)
    fp.write_text(json.dumps(old, indent=1), encoding='utf-8')
    print('spec names ->', fp, flush=True)


def spec_cal_check(remerge=True):
    """before grid specv1: every spec calibration entry (out/spec_cal.json) is in out/p3cal.json unchanged; a missing
    or changed one (another job's read-modify-write of the shared file) is merged again. True when all are there."""
    ent = json.loads((HERE / 'out/spec_cal.json').read_text(encoding='utf-8'))
    calp = HERE / 'out/p3cal.json'
    same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    allc = json.loads(calp.read_text(encoding='utf-8'))
    bad = [k for k, v in ent.items() if not same(allc.get(k), v)]
    print(f'spec calibration: {len(ent)} entries, {len(bad)} missing or changed in {calp.name}', flush=True)
    if bad and remerge:
        merge_cal([('spec', {k: ent[k] for k in bad}, None)], 'specv1_remerge')
        allc = json.loads(calp.read_text(encoding='utf-8'))
        bad = [k for k, v in ent.items() if not same(allc.get(k), v)]
        print(f'merged again: {len(bad)} still missing', flush=True)
    return bool(ent) and not bad


def spec_j0_same(a, b, split, i):
    """the j = 0 cells (row w = 0 at layers >= 8g, row w = 1 at layers < 8g) of two names files are identical"""
    x = np.load(HERE / f'data/extl_{a}/{split}_{i}.npy')
    y = np.load(HERE / f'data/extl_{b}/{split}_{i}.npy')
    T = x.shape[0]
    return all(np.array_equal(x[:T, g, 0, 8 * g:], y[:T, g, 0, 8 * g:]) and
               np.array_equal(x[:T - 1, g, 1, :8 * g], y[:T - 1, g, 1, :8 * g]) for g in range(x.shape[1]))


def spec_smoke(far_path=None, reqs=(0,), names=('spec_p0', 'spec_p8'), rho=.9):
    """one or two validation requests: shape, 8 distinct names in every read cell, truncation, realized j = 0 rates
    within 0.05 of the design (untuned), D93 cells of P7 and P8 identical, and gen_spec == a cell-by-cell rebuild;
    persistence (2026-10-14 review): ndtr / ndtri against statistics.NormalDist, rho = 0 equals the independent draw,
    rho > 0 keeps every cell's marginal (uniform U, realized rates within 0.02 of rho = 0) and raises the persistence"""
    from statistics import NormalDist
    from diagnostics.flowsim.spec_k import counts_k, rates4, pers_summary
    val = load()['val']
    far = spec_far(far_path)
    ok = True
    nd = NormalDist()
    xs = np.linspace(-6, 6, 241)
    e1 = max(abs(float(ndtr(np.array([x]))[0]) - nd.cdf(x)) for x in xs)
    ps = np.concatenate([np.geomspace(1e-7, .02425, 40), np.linspace(.03, .97, 50), 1 - np.geomspace(1e-7, .02425, 40)])
    e2 = max(abs(float(ndtri(np.array([q]))[0]) - nd.inv_cdf(q)) for q in ps)
    print(f'ndtr max abs error {e1:.2e}, ndtri max abs error {e2:.2e}', flush=True)
    ok = ok and e1 < 1e-6 and e2 < 1e-6
    U0 = np.random.default_rng(5).random((60, 64, 512), dtype=np.float32)
    Up = spec_persist(U0, rho)
    hist = np.concatenate([np.histogram(Up[t], bins=10, range=(0, 1))[0] / Up[t].size for t in (0, 30, 59)])   # one target: independent
    lag = float(np.corrcoef(ndtri(np.clip(Up[1:].ravel().astype(float), 1e-7, 1 - 1e-7)),
                            ndtri(np.clip(Up[:-1].ravel().astype(float), 1e-7, 1 - 1e-7)))[0, 1])
    print(f'spec_persist rho {rho}: decile shares {hist.min():.4f}..{hist.max():.4f}, lag-1 normal-score corr {lag:.3f}; '
          f'rho 0 identity {spec_persist(U0, 0.) is U0}', flush=True)
    ok = ok and abs(hist - .1).max() < .008 and abs(lag - rho) < .02 and spec_persist(U0, 0.) is U0
    for i in reqs:
        m = masks(val[i])
        T = m.shape[0]
        last = spec_last(m)
        got = {}
        for n in tuple(names) + (('spec_p7',) if 'spec_p8' in names else ()):
            pt = SPEC_V1[n]
            nm, st = gen_spec(m, pt, [SPEC_SEED, 0, i], far=far)
            got[n] = nm
            if n == 'spec_p0':                     # persistence: rho > 0 against rho = 0, same draws
                npers, _ = gen_spec(m, pt, [SPEC_SEED, 0, i], far=far, rho=rho)
                r0, r1 = counts_k(m, nm, ks=(), jmax=2), counts_k(m, npers, ks=(), jmax=2)
                d = max(abs(rates4(r0['std'][c])[x] - rates4(r1['std'][c])[x]) for c in ('C', 'SR', 'SL') for x in ('tpr', 'fpr'))
                p0 = {c: pers_summary(r0['pers'][c]) for c in ('C', 'SR', 'SL')}
                p1 = {c: pers_summary(r1['pers'][c]) for c in ('C', 'SR', 'SL')}
                print(f'  rho {rho} vs 0: max |rate diff| C/SR/SL {d:.3f}; log OR ' + ' '.join(
                    f'{c} {p0[c]["log_or"]:.2f} -> {p1[c]["log_or"]:.2f}' for c in p0) + f'; P(n1|n0) / P(n1|~n0) C '
                    f'{p0["C"]["p_n1_n0"]:.3f}/{p0["C"]["p_n1_not"]:.3f} -> {p1["C"]["p_n1_n0"]:.3f}/{p1["C"]["p_n1_not"]:.3f}', flush=True)
                ok = ok and d <= .02 and all(abs(p0[c]['log_or']) < .3 and p1[c]['log_or'] > 1. for c in p0)
            assert nm.shape == (T, 12, J, L, K), nm.shape
            srt = np.sort(nm[:T - J], axis=-1)
            dup = int((srt[..., 1:] == srt[..., :-1]).sum())
            r = counts_k(m, nm, ks=(), jmax=0, u_hi=T - 1)['std']
            real = {b: (rates4(r[SPEC_CLS[b]])['tpr'], rates4(r[SPEC_CLS[b]])['fpr']) for b in SPEC_BR}
            dev = _spec_dev(real, pt)
            tr = _spec_trunc([dict(name=n, stats=st)], n)
            print(f'{n} req {i}: shape {nm.shape} duplicate names {dup} | realized j=0 ' +
                  ' '.join(f'{b} {real[b][0]:.3f}/{real[b][1]:.3f} (design {pt[b][0]:.3f}/{pt[b][1]:.3f})' for b in SPEC_BR)
                  + f' | max dev C/SR/SL {dev:.3f} | truncated cells j=0 known {tr["j0_known"]:.3f} unknown {tr["j0_unknown"]:.3f}'
                  f' all {tr["all"]:.3f}, names dropped per j=0 cell {tr["dropped_per_cell_j0"]:.3f}', flush=True)
            ok = ok and dup == 0 and (dev <= .05 or spec_tune_mode(n) != 'metric')
            # cell-by-cell rebuild of a few cells (spec_class with the cell's own group)
            rng = np.random.default_rng(1)
            RT = spec_table(pt, None, far, None)
            g0 = np.random.default_rng([SPEC_SEED, 0, i])
            U = g0.random((T, L, X), dtype=np.float32)
            V = g0.random((T, L, X), dtype=np.float32)
            bad = 0
            for _ in range(40):
                u, g, w = int(rng.integers(1, T - J)), int(rng.integers(0, 12)), int(rng.integers(0, J))
                br, j = spec_class(last, u, g, w)
                for mm in rng.integers(0, L, 3):
                    if j[mm] < 0:
                        continue
                    R = np.array([RT[br[mm, x], min(j[mm], J - 1), int(m[u + w, mm, x])] if br[mm, x] < 4 else 0.
                                  for x in range(X)])
                    sc = np.where(U[u + w, mm] < R, 3. - U[u + w, mm] / np.maximum(R, 1e-12),
                                  np.where(br[mm] == 4, 1. - V[u + w, mm], -1.))
                    want = set(np.argsort(-sc, kind='stable')[:K].tolist())
                    bad += want != set(nm[u, g, w, mm].tolist())
            print(f'  cell-by-cell rebuild: {bad} mismatching cells', flush=True)
            ok = ok and bad == 0
        if 'spec_p7' in got and 'spec_p8' in got:       # D93 reads exactly the j = 0 cells: they must coincide
            a, b = got['spec_p7'], got['spec_p8']
            lay = np.arange(L)
            same = all(np.array_equal(a[:T - 1, g, 0, 8 * g:], b[:T - 1, g, 0, 8 * g:]) and
                       np.array_equal(a[:T - 1, g, 1, :8 * g], b[:T - 1, g, 1, :8 * g]) for g in range(12))
            diff_far = int((a[:T - J, :, 2:] != b[:T - J, :, 2:]).any(-1).sum())
            print(f'  P7 vs P8: j = 0 cells identical {same}; differing cells at w >= 2: {diff_far}', flush=True)
            ok = ok and same and diff_far > 0
    print('spec_smoke', 'OK' if ok else 'FAILED', flush=True)
    return ok


def spec_main(workers, mode, rest):
    far = rest[0] if rest and rest[0].endswith('.json') else None
    if mode == 'spec_tune':
        return spec_tune(workers, far)
    if mode == 'spec':
        return spec_generate(workers, far, untuned='untuned' in rest)
    if mode == 'spec_smoke':
        assert spec_smoke(far)
    if mode == 'spec_calcheck':
        sys.exit(0 if spec_cal_check() else 1)


# ── 2026-10-17 (additive): oracle-composition names for one more split (val3, data/routes_v3.npz); main() unchanged ──
SPLIT_SRC = {'val3': HERE / 'data/routes_v3.npz'}      # any other split: data/routes_v2.npz (as load())
SPLIT_SEED = {'val': 0, 'cal': 1}                      # job()'s seed part; any other split 2 (the o_ modes draw nothing)


def split_job(a):
    name, mode, split, i, ri, out = a
    names = gen(masks(ri), POP, 'k1', mode, [11, zlib.crc32(name.encode()) % 9973, SPLIT_SEED.get(split, 2), i])
    f = Path(out) / f'{split}_{i}.npy'
    tmp = Path(out) / f'.{split}_{i}.tmp.npy'
    np.save(tmp, names)
    os.replace(tmp, f)
    return i


def names_split(workers, rest):
    """python -m diagnostics.flowsim.synth_names <workers> names_split [name=syn_o_cache] [split=val3] [idx=0-127]
    [verify=<dir>] [report=<json>]: data/extl_<name>/<split>_<i>.npy for an oracle composition (VARIANTS_O / O2, made
    exactly as main() makes them: same gen, same pop from cal[64:], level 'k1'). No calibration: the engine reads the
    table main() made from cal 0..63 (out/p3cal.json, keyed without the split); nothing here writes out/p3cal.json or
    out/synth_recall.json. An existing file is never overwritten (skipped); verify=<dir> makes every file there and
    compares it byte for byte with the stored one. Returns the exit code."""
    kv = dict(name='syn_o_cache', split='val3', idx='0-127', verify=None, report=None)
    for s in rest:
        k, _, v = s.partition('=')
        if k not in kv:
            print('unknown argument', s, flush=True)
            return 2
        kv[k] = v
    name, split = kv['name'], kv['split']
    mode = name[len('syn_'):] if name.startswith('syn_') else None
    if mode not in VARIANTS_O + VARIANTS_O2:
        print(f'{name}: not an oracle composition (o_*), whose names draw nothing', flush=True)
        return 2
    rng, _, st = kv['idx'].partition(':')
    lo, _, hi = rng.partition('-')
    idx = list(range(int(lo), int(hi or lo) + 1, int(st or 1)))
    cal = load()['cal']
    pop = np.zeros((L, X))
    for r in cal[64:]:
        pop += masks(r).sum(0)
    pop /= pop.sum(1, keepdims=True)
    src = np.load(SPLIT_SRC.get(split, HERE / 'data/routes_v2.npz'))[split]
    dst = HERE / f'data/extl_{name}'
    out = Path(kv['verify']) if kv['verify'] else dst
    out.mkdir(parents=True, exist_ok=True)
    todo = [i for i in idx if kv['verify'] or not (out / f'{split}_{i}.npy').exists()]
    t0 = time.time()
    with Pool(max(1, min(workers, len(todo))), initializer=init, initargs=(pop,)) as p:
        for k, _ in enumerate(p.imap_unordered(split_job, [(name, mode, split, i, src[i], str(out)) for i in todo]), 1):
            if k % 16 == 0 or k == len(todo):
                print(f'{name} {split}: {k}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
    rep = dict(cmd='names_split', name=name, mode=mode, split=split, idx=kv['idx'], out=str(out), made=len(todo),
               skipped=len(idx) - len(todo), numpy=np.__version__, sec=round(time.time() - t0, 1), compare={})
    bad = 0
    for i in idx:
        a = np.load(out / f'{split}_{i}.npy')
        if a.shape != (src.shape[1], 12 if mode in LAYERWISE_O else 1, J, L, K) or a.dtype != np.uint8:
            print(f'{split}_{i}: shape {a.shape} dtype {a.dtype}', flush=True)
            bad += 1
        if kv['verify']:
            ref = dst / f'{split}_{i}.npy'
            same = ref.exists() and (out / f'{split}_{i}.npy').read_bytes() == ref.read_bytes()
            rep['compare'][f'{split}_{i}'] = bool(same) if ref.exists() else 'no stored file'
            print(f'{split}_{i} byte-identical to {ref}: {rep["compare"][f"{split}_{i}"]}', flush=True)
    rep['bad_shape'] = bad
    if kv['report']:
        Path(kv['report']).write_text(json.dumps(rep, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in rep.items() if k != 'compare'}), flush=True)
    return 1 if bad else 0


# ── 2026-10-17 (M30 stage 2): Qwen3-30B-A3B (FLOWSIM_MODEL=qwen30b) ──
# m30names: an oracle composition's names (default syn_o_cache: 6 groups of 8 layers) for val 0-63 (evaluation) and
#   cal 0-31 (calibration), made by gen() exactly as main() does (level 'k1'; pop = the training requests cal 32-159);
#   calibration from cal 0-31 (p3cal.calibrate_ext_layer, h 34, G 8, D = 4 x 48 = 192, edges model_cfg.EDGES) ->
#   out/m30/p3cal_<name>.json, then merged into out/m30/p3cal.json (merge_cal_m30).
# m30merge file=<json> [file=...]: merge calibration entries (e.g. predictor_seq namesl's p3cal_grul1.json) into
#   out/m30/p3cal.json. Every entry key must be a 30B signature (p3cal.signature in this process); the file is written
#   whole (temp + rename) after a one-time backup. The 235B out/p3cal.json is never opened.
def merge_cal_m30(entries, tag):
    calp = p3cal.CACHE
    assert not _MC.IS_DEFAULT and calp == _MC.PATHS['p3cal'], calp
    calp.parent.mkdir(parents=True, exist_ok=True)
    for k, e in entries.items():
        if p3cal.signature(e['p3'], 'v2') != k:
            raise SystemExit(f'm30 merge: entry {k} is not this model\'s signature of {e["p3"]}')
    allc = json.loads(calp.read_text(encoding='utf-8')) if calp.exists() else {}
    bak = calp.with_name(f'{calp.name}.bak_{tag}')
    if calp.exists() and not bak.exists():
        shutil.copy(calp, bak)
    allc.update(entries)
    tmp = calp.with_name(f'.{calp.name}.tmp{os.getpid()}')
    tmp.write_text(json.dumps(allc), encoding='utf-8')
    os.replace(tmp, calp)
    print(f'calibration merged into {calp}: {len(entries)} entries, {len(allc)} in all', flush=True)
    return len(allc)


def m30_main(workers, cmd, rest):
    if _MC.IS_DEFAULT:
        print(f'{cmd}: set FLOWSIM_MODEL=qwen30b in the shell', flush=True)
        return 2
    kv = dict(name='syn_o_cache', idx='0-63', ncal='32')
    files = []
    for t in rest:
        k, _, v = t.partition('=')
        if k == 'file':
            files.append(v)
        elif k in kv:
            kv[k] = v
        else:
            print('unknown argument', t, flush=True)
            return 2
    if cmd == 'm30merge':
        ent = {}
        for f in files:
            ent.update(json.loads(Path(f).read_text(encoding='utf-8')))
        merge_cal_m30(ent, 'm30merge')
        return 0
    name = kv['name']
    mode = name[len('syn_'):] if name.startswith('syn_') else None
    if mode not in VARIANTS_O + VARIANTS_O2:
        print(f'{name}: not an oracle composition (o_*)', flush=True)
        return 2
    rng, _, st = kv['idx'].partition(':')
    lo, _, hi = rng.partition('-')
    vidx = list(range(int(lo), int(hi or lo) + 1, int(st or 1)))
    ncal = int(kv['ncal'])
    z = np.load(_MC.PATHS['routes'])
    val, cal = z['val'], z['cal']
    assert cal.shape[2] == L and val.shape[0] == 64 and cal.shape[0] == 160, (cal.shape, val.shape)
    pop = np.zeros((L, X))
    for r in cal[32:]:                                   # the training requests (235B: cal[64:])
        pop += masks(r).sum(0)
    pop /= pop.sum(1, keepdims=True)
    dst = _MC.PATHS['ext_root'] / f'extl_{name}'
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [(name, mode, 'val', i, val[i], str(dst)) for i in vidx] + \
           [(name, mode, 'cal', i, cal[i], str(dst)) for i in range(ncal)]
    t0 = time.time()
    with Pool(max(1, min(workers, len(jobs))), initializer=init, initargs=(pop,)) as p:
        for k, _ in enumerate(p.imap_unordered(split_job, jobs), 1):
            if k % 16 == 0 or k == len(jobs):
                print(f'{name}: {k}/{len(jobs)} {time.time() - t0:.0f}s', flush=True)
    ng = (L - 1) // 8 + 1
    bad = 0
    for split, idx in (('val', vidx), ('cal', range(ncal))):
        for i in idx:
            a = np.load(dst / f'{split}_{i}.npy')
            if a.shape != (val.shape[1], ng if mode in LAYERWISE_O else 1, J, L, K) or a.dtype != np.uint8:
                print(f'{split}_{i}: shape {a.shape} dtype {a.dtype}', flush=True)
                bad += 1
    if bad:
        return 1
    ex = [np.load(dst / f'cal_{i}.npy') for i in range(ncal)]
    ex = [np.repeat(e, ng, axis=1) if e.shape[1] == 1 else e for e in ex]
    tabs = p3cal.calibrate_ext_layer(ex, cal[:ncal], 34, 8, _MC.D_NAMES, list(_MC.EDGES))
    entry = {}
    for c, t in tabs.items():
        q = dict(h=34, k=8, src='ext', ext=f'{name}#c{c}', kappa=float(c))
        entry[p3cal.signature(q, 'v2')] = dict(p3=q, model=_MC.MODEL, **t)
        print('class', c, 'rho_j', t['rho_j'][:6], flush=True)
    cf = _MC.PATHS['out'] / f'p3cal_{name}.json'
    cf.parent.mkdir(parents=True, exist_ok=True)
    tmp = cf.with_name(f'.{cf.name}.tmp')
    tmp.write_text(json.dumps(entry), encoding='utf-8')
    os.replace(tmp, cf)
    merge_cal_m30(entry, f'm30names_{name}')
    rep = dict(cmd='m30names', model=_MC.MODEL, name=name, val=len(vidx), cal=ncal, groups=ng, D=_MC.D_NAMES,
               edges=list(_MC.EDGES), sec=round(time.time() - t0, 1),
               rho_by_class={c: t['rho_j'][:6] for c, t in tabs.items()})
    print(json.dumps(rep), flush=True)
    return 0


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    if len(sys.argv) > 2 and sys.argv[2] in ('m30names', 'm30merge'):    # 2026-10-17 (M30 stage 2, additive)
        raise SystemExit(m30_main(workers, sys.argv[2], sys.argv[3:]))
    if len(sys.argv) > 2 and sys.argv[2] == 'names_split':      # 2026-10-17 (additive)
        raise SystemExit(names_split(workers, sys.argv[3:]))
    if len(sys.argv) > 2 and sys.argv[2] in ('spec', 'spec_tune', 'spec_smoke', 'spec_calcheck'):
        return spec_main(workers, sys.argv[2], sys.argv[3:])
    if len(sys.argv) > 2 and sys.argv[2] == 'recal':
        return recal(workers)
    cons = len(sys.argv) > 2 and sys.argv[2] == 'c'
    orac = len(sys.argv) > 2 and sys.argv[2] in ('o', 'o2')
    variants = [(lv, v, f'syn_c_{lv}_{v}') for lv, v in VARIANTS_C] if cons else [(lv, v, f'syn_{lv}_{v}') for lv, v in VARIANTS]
    if orac:
        variants = [('k1', v, f'syn_{v}') for v in (VARIANTS_O if sys.argv[2] == 'o' else VARIANTS_O2)]
    z = load()
    val, cal = z['val'], z['cal']
    pop = np.zeros((L, X))
    for r in cal[64:]:
        pop += masks(r).sum(0)
    pop /= pop.sum(1, keepdims=True)
    f = overlap(cal[64:256])
    print('overlap f(w):', f.round(4).tolist(), flush=True)
    jobs, params = [], {}
    for level, var, name in variants:
        params[name] = dict(level=level, recall=None if var.startswith('o_') else LEVELS[level], mode=var)
        dst = HERE / f'data/extl_{name}'
        dst.mkdir(parents=True, exist_ok=True)
        jobs += [(name, level, var, 'val', i, val[i]) for i in range(0, 128, 2)]
        jobs += [(name, level, var, 'cal', i, cal[i]) for i in range(64)]
    with Pool(workers, initializer=init, initargs=(pop,)) as p:
        for k, _ in enumerate(p.imap_unordered(job, jobs, chunksize=4)):
            if k % 200 == 0:
                print('names', k, '/', len(jobs), flush=True)
    names = [nm for _, _, nm in variants]
    with Pool(min(workers, len(names))) as p:
        cals = p.map(cal_job, [(n,) for n in names])
    merge_cal(cals, sys.argv[2] if orac else 'syn1c' if cons else 'syn1')
    for name, _, rho in cals:
        params[name]['rho_by_class'] = rho
    idx = list(range(0, 128, 2))
    stats = {}
    for name in names:
        stats[name] = recall_stats(lambda i, n=name: np.load(HERE / f'data/extl_{n}/val_{i}.npy')[:, 0], val, idx)
    for n in (() if cons or orac else ('logit1', 'gru1', 'gru2', 'gru3')):
        fp = HERE / f'data/ext_{n}.npz'
        if fp.exists():
            arr = np.load(fp)['val']
            stats[n] = recall_stats(lambda i, a=arr: a[i], val, idx)
    if not cons and not orac and (HERE / 'data/extl_grul1').is_dir():
        stats['grul1_g0'] = recall_stats(lambda i: np.load(HERE / f'data/extl_grul1/val_{i}.npy')[:, 0], val, idx)
    for n, s in stats.items():
        print(n, 'overall', s['overall'], 'recent', s['recent'], 'novel', s['novel'], flush=True)
    fp = HERE / 'out/synth_recall.json'
    old = json.loads(fp.read_text(encoding='utf-8')) if fp.exists() else dict(params={}, stats={})
    old['params'].update(params)
    old['stats'].update(stats)
    old['overlap'] = f.round(4).tolist()
    fp.write_text(json.dumps(old, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
