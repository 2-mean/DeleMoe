# -*- coding: utf-8 -*-
"""calx (2026-11-05): calibration vs decision-focused recalibration of erd's pi.

Optional row key cfg['pi_affine'] = [a, b]: every pi the statistics MODEL hands to the engine becomes
    pi' = sigmoid(a * logit(pi) + b)
(an affine map of the logit; b shifts the prior: the token term L (1 - pi) / pi of erd's key E = d0 + L (1 - pi) / pi is
multiplied by about e^-b for small pi; a changes the spread). Scope:
  stats.Stats('learned') (shipped erd, engine policy erd): the logistic outputs, i.e. pi_now of pages used in decode
    (nuse > 0) and pi_post of every page. The logit is the model's own z = f @ w (no round trip through pi), so [1, 0]
    computes 1 / (1 + exp(-(1.0 * z + 0.0))) = Stats.pi's value bit for bit. Never-used pages keep the fallback (prior q,
    or the pfseed fb) untouched.
  stats.PassStats (erdL, erd-pbcp, erd-pbce, ...): every value of its table (pi rows t >= 0 and layer_pass rows), mapped
    once in float64 and stored back as float32 (one float32 value per page, as pbc_erd rounds it). [1, 0] returns every
    float32 value bit for bit (the float64 round trip errs by ~1e-16 relative, far below half a float32 ulp). The t < 0
    prefill prior q is untouched (PassStats.pi(-1) returns q, not the table).
Anything else (ConstPi, scores()-keyed stats, the p3 lw_prior pi source, warm_prev's first request) is refused.
Absent key: run.py does not import this module (default path unchanged).

  python -m diagnostics.flowsim.calx prior      -> out_v2/calx_prior.json (b* of the shipped erd; derivation inside)
"""
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

A_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
B_OFFS = (-2.0, -1.0, 0.0, 1.0, 2.0)


def parse(v):
    a, b = (float(x) for x in v)
    if not (math.isfinite(a) and math.isfinite(b) and a > 0):
        raise ValueError(f'pi_affine: need finite a > 0 and finite b, got {v}')
    return a, b


def affine_logit(z, a, b):
    """z' = a z + b (float64)"""
    return a * np.asarray(z, dtype=np.float64) + b


def affine_prob(p, a, b):
    """sigmoid(a logit(p) + b) for probabilities p in [0, 1] (0 and 1 stay 0 and 1 for a > 0), float64"""
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide='ignore'):
        z = np.log(p) - np.log1p(-p)
    return 1 / (1 + np.exp(-(a * z + b)))


def _learned_pi(self, t):
    """stats.Stats.pi with the affine map on the model's logit (the same code path; see the module doc)"""
    from diagnostics.flowsim.stats import feats, WARM
    a, b = self.calx_ab
    index = t - WARM
    m = self.model

    def prob(index, last, nuse, gsum, gn):
        f = (feats(index, last, nuse, gsum, gn, self.q) - m['mu']) / m['sd']
        return 1 / (1 + np.exp(-(a * (f @ m['w']) + b)))
    if self.fb is None:
        fb = self.q
    else:
        num, den0, decay = self.fb
        fb = num / (den0 + decay * max(t, 0))
    now = np.where(self.nuse > 0, prob(index, self.last, self.nuse, self.gsum, self.gn), fb)
    post = prob(index + 1, *self._after_use(index))
    return now, post


def wrap(stats, ab, cfg=None):
    """apply pi_affine [a, b] to a statistics object in place (returns it). See the module doc for the scope."""
    from diagnostics.flowsim.stats import Stats, PassStats
    a, b = parse(ab)
    cfg = cfg or {}
    if cfg.get('warm_prev') or (cfg.get('p3') or {}).get('lw_prior') or 'batch' in cfg:
        raise ValueError('pi_affine: one request, no warm_prev, no p3 lw_prior (their pi sources are not mapped)')
    if isinstance(stats, PassStats):
        tab = stats.tab
        stats.tab = affine_prob(tab, a, b).astype(np.float32)
        assert stats.tab.shape == tab.shape
        stats.calx_ab = (a, b)
        return stats
    if type(stats) is Stats and stats.mode == 'learned' and stats.model is not None:
        pol = cfg.get('stats', 'lru')
        if pol != 'erd' and cfg.get('pi') != 'erd':
            raise ValueError(f"pi_affine: Stats('learned') only as erd's pi (stats 'erd' or pi 'erd'), got {pol}")
        stats.calx_ab = (a, b)
        stats.pi = types.MethodType(_learned_pi, stats)
        return stats
    raise ValueError(f'pi_affine: not defined for {type(stats).__name__} (mode {getattr(stats, "mode", None)})')


def provenance(stats):
    a, b = stats.calx_ab
    out = dict(a=a, b=b, kind=type(stats).__name__)
    v = getattr(stats, 'calx_victims', None)
    if v is not None:
        out['victims'] = dict(v)
    return out


# ── amendment 1 (2026-11-05, before any result): victim pi source (mechanism logging; reads only) ──
FLOOR = 1e-3


def instrument(sim, stats):
    """Count, per eviction, where the victim's pi (the value sim.pi holds, from which its erd key was made) came from:
    'prior_q' = an UNMAPPED fallback (shipped erd: a never-used page's prior q / pfseed fb; PassStats: the t < 0 prefill
    prior q), 'floor' = pi <= 1e-3 (the engine's floor: key ties). Reads state only: wraps stats.pi to remember the
    last (now, fallback mask) the engine copied and the sim instance's _evict to count; decisions are unchanged
    (test_calx checks [1, 0] against no key, eviction sequence included). Stored in out['calx']['victims']."""
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim.engine import P
    vic = dict(n=0, prior_q=0, floor=0, prior_q_and_floor=0, demand=0, demand_prior_q=0, demand_floor=0)
    stats.calx_victims = vic
    last = dict(now=None, fbm=None)
    pi0 = stats.pi

    def pi_rec(t):
        if isinstance(stats, PassStats):
            fbm = np.full(P, t < 0)
        else:
            fbm = stats.nuse == 0                      # _learned_pi's np.where(nuse > 0, model, fb) mask, same moment
        now, post = pi0(t)
        last['now'], last['fbm'] = now, fbm
        return now, post
    stats.pi = pi_rec
    ev0 = sim._evict

    def evict(v, by):
        p = float(sim.pi[v])
        q = bool(last['fbm'] is not None and last['fbm'][v] and p == float(last['now'][v]))
        f = p <= FLOOR
        d = by.q == 'demand'
        vic['n'] += 1
        vic['prior_q'] += q
        vic['floor'] += f
        vic['prior_q_and_floor'] += q and f
        vic['demand'] += d
        vic['demand_prior_q'] += d and q
        vic['demand_floor'] += d and f
        return ev0(v, by)
    sim._evict = evict
    return vic


# ── amendment 1: Platt point (a_c, b_c) = logistic regression of y on the model's logit z, from a z histogram ──
def platt_hist(hp, hn, zlo, zw, iters=100):
    """max-likelihood (a, b) of y ~ sigmoid(a z + b) on binned z (bin centres zlo + (k + 1/2) zw; hp / hn = positives /
    negatives per bin). Newton's method from (1, 0)."""
    hp = np.asarray(hp, np.float64)
    hn = np.asarray(hn, np.float64)
    k = np.flatnonzero(hp + hn > 0)
    z = zlo + (k + 0.5) * zw
    yp, yn = hp[k], hn[k]
    w = np.array([1.0, 0.0])
    conv = False
    for it in range(iters):
        s = 1 / (1 + np.exp(-(w[0] * z + w[1])))
        g = yp * (1 - s) - yn * s                      # d loglik / d (a z + b)
        grad = np.array([(g * z).sum(), g.sum()])
        h = (yp + yn) * s * (1 - s)
        H = np.array([[(h * z * z).sum(), (h * z).sum()], [(h * z).sum(), h.sum()]])
        step = np.linalg.solve(H, grad)
        w = w + step
        if np.abs(step).max() < 1e-12:
            conv = True
            break
    return dict(a=float(w[0]), b=float(w[1]), iters=it + 1, converged=conv, n=float(hp.sum() + hn.sum()))


def hist_metrics(hp, hn, zlo, zw, ab=None, nb=10):
    """calibration metrics of sigmoid(a z + b) (identity if ab is None) from the z histogram, bin-centre z
    (approximation; bin width zw)"""
    hp = np.asarray(hp, np.float64)
    hn = np.asarray(hn, np.float64)
    z = zlo + (np.arange(hp.size) + 0.5) * zw
    a, b = (1.0, 0.0) if ab is None else ab
    p = 1 / (1 + np.exp(-(a * z + b)))
    nk = hp + hn
    n = nk.sum()
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    kb = np.minimum((p * nb).astype(np.int64), nb - 1)
    bp = np.bincount(kb, weights=nk * p, minlength=nb)
    by = np.bincount(kb, weights=hp, minlength=nb)
    return dict(n=float(n), mean_pi=float((nk * p).sum() / n), base_rate=float(hp.sum() / n),
                ece=float(np.abs(bp - by).sum() / n), brier=float((hp * (1 - p) ** 2 + hn * p ** 2).sum() / n),
                logloss=float(-(hp * np.log(pc) + hn * np.log1p(-pc)).sum() / n))


# ── b* of the shipped erd (prior-shift correction from train_stats.rows' own construction) ──
def prior_counts(k=1, reqs=range(24), every=2, neg_ratio=3):
    """train_stats.rows' anchors for the shipped model (k = 1, calibration requests 0..23 of the v1 routes, every 2nd
    token): per anchor pos = candidates (nuse > 0) used in [t, t + k), neg = the rest, kept = min(neg, 3 max(pos, 1)).
    The count kept does not depend on the rng (only which negatives), so this is exact without the features."""
    from diagnostics.flowsim.engine import P, L, X
    z = np.load(ROOT / 'diagnostics/persistent-cache-20260913/routes.npz')
    cal = z['calibration']
    T = cal.shape[1]
    out = dict(pos=0, neg=0, kept=0, anchors=0, capped=0, slogr_w=0.)
    for qi in reqs:
        used = np.zeros((T, P), dtype=bool)
        for l in range(L):
            used[np.arange(T)[:, None], cal[qi, :, l, :].astype(np.int64) + l * X] = True
        nuse = np.zeros(P, np.int64)
        for t in range(T):
            if t >= 1 and t % every == 0 and t + k <= T:
                cand = nuse > 0
                fut = used[t:t + k].any(axis=0)
                npos = int((cand & fut).sum())
                nneg = int((cand & ~fut).sum())
                kept = min(nneg, neg_ratio * max(npos, 1))
                out['pos'] += npos
                out['neg'] += nneg
                out['kept'] += kept
                out['anchors'] += 1
                out['capped'] += int(kept < nneg)
                if nneg:
                    out['slogr_w'] += (npos + kept) * math.log(kept / nneg)
            nuse[used[t]] += 1
    return out


def b_star_erd():
    c = prior_counts()
    wm = json.loads((HERE / 'wm_causal.json').read_text(encoding='utf-8'))['1']
    rows = c['pos'] + c['kept']
    r = c['kept'] / c['neg']
    b = math.log(r)
    nat = c['pos'] / (c['pos'] + c['neg'])
    fit = c['pos'] / rows
    chk = dict(rows=rows, rows_wm=wm['rows'], pos_rate=fit, pos_rate_wm=wm['pos_rate'])
    assert rows == wm['rows'] and abs(fit - wm['pos_rate']) < 1e-12, ('construction does not reproduce wm_causal.json', chk)
    return dict(
        b_star=b,
        derivation=(
            "Shipped erd = wm_causal.json k=1, fitted by train_stats.rows(cal, q, range(24), k=1, every=2, neg_ratio=3) "
            "on the v1 calibration routes (diagnostics/persistent-cache-20260913/routes.npz). At each anchor every "
            "positive (candidate page used in token t) is kept and negatives are subsampled uniformly to "
            "min(neg, 3*max(pos,1)), independently of the features. Pooled over the fit, a negative is kept with "
            "probability r = kept/neg, so the fitted odds are the natural odds / r and the prior-shift (Bayes) "
            "correction of the logit is z_nat = z_fit + log r. b* = log r (a* = 1)."),
        counts=c, r_pooled=r, natural_pos_rate=nat, fitted_pos_rate=fit,
        check_vs_wm_causal=chk,
        per_row_weighted_mean_log_r=c['slogr_w'] / rows,
        note=("r varies per anchor (capped anchors only); b* uses the pooled r as the model was fitted on the pooled "
              "rows; per_row_weighted_mean_log_r is shown for comparison only."))


def b_star_pbc():
    return dict(
        b_star=0.0,
        derivation=(
            "PbC models (erdL = B3L, erd-pbcp = pbcP, erd-pbce = pbcE) are fitted at the natural class rate: "
            "pbc_stats.extract_rows keeps a row iff U < rates[bucket] with U ~ uniform drawn per page before the "
            "label is looked at (keep = U < rates[bk]); a per-bucket rate independent of the label leaves each "
            "per-bucket model's class prior unchanged, so no prior-shift correction applies: b* = 0. "
            "(pbc_stats doc: 'natural class rate, bucket >= 2 uniformly subsampled'.) Bagging averages the two folds' "
            "logits (sigmoid((zA + zB)/2)), not a prior shift."),
        code_lines=['pbc_stats.py extract_rows: U = rng.random(P); keep = U < rates[bk]',
                    'pbc_stats.py doc: natural class rate, bucket >= 2 uniformly subsampled'])


def cmd_prior(out):
    e = b_star_erd()
    d = dict(date='2026-11-05', erd=e, pbc=b_star_pbc(),
             sweep=dict(a=list(A_GRID), b_offsets=list(B_OFFS),
                        erd_b=[e['b_star'] + o for o in B_OFFS], pbc_b=[0.0 + o for o in B_OFFS]))
    out.write_text(json.dumps(d, indent=1), encoding='utf-8')
    print(json.dumps({k: e[k] for k in ('b_star', 'r_pooled', 'natural_pos_rate', 'fitted_pos_rate')}, indent=1))
    print('saved', out)


def load_prior(path=None):
    p = Path(path) if path else None
    for c in ([p] if p else []) + [HERE / 'out' / 'calx_prior.json', HERE / 'out_v2' / 'calx_prior.json']:
        if c is not None and c.exists():
            return json.loads(c.read_text(encoding='utf-8'))
    raise FileNotFoundError('calx_prior.json (python -m diagnostics.flowsim.calx prior)')


def sweep_points(b_star):
    """the 25 sweep points (a, b), a-major, b = b* + offset"""
    return [(a, b_star + o) for a in A_GRID for o in B_OFFS]


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    if len(sys.argv) >= 2 and sys.argv[1] == 'prior':
        cmd_prior(Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / 'out_v2' / 'calx_prior.json')
    else:
        raise SystemExit(__doc__)
