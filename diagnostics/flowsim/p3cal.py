# -*- coding: utf-8 -*-
"""Calibration of the recency-coupled synthetic P3 (engine src='score') on calibration requests.

For a P3 config: realized recall by distance j (rho_j), recall on experts not used in the previous
token (rho_N, the part a recency cache cannot already see), distinct experts named per layer in the
horizon, and the likelihood tables of the Bayesian key:
  lr1[j, a] = P(named | used) / P(named | unused), lr0[j, a] = P(not named | used) / P(not named | unused)
at distance j and age a (tokens since the page's last decode use before the target; AGE_MAX = none).
Semantics mirror engine.Sim: step 0 = prefill, decode steps 1..S-1, EWMA over decode steps < s.

  python -m diagnostics.flowsim.p3cal --kappas 0 0.5 1 2 3 4 6     (prints the kappa -> rho map)
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .engine import L, X, K, P, AGE_MAX, score_names, Request
from . import model_cfg as _MC

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'out/p3cal.json'
if not _MC.IS_DEFAULT:                # 2026-10-17 (M30_DESIGN 1.4): a second model keeps its own cache (out/m30/p3cal.json)
    CACHE = _MC.PATHS['p3cal']


def signature(p3, data):
    keys = ('kappa', 'gamma_k', 'sigma', 'fix', 'h', 'ew_a', 'k', 'prompt_age')
    d = {k: p3.get(k) for k in keys}
    d.update(data=data, v=2)          # v2: prompt_age ages cap at AGE_MAX-2 (prompt only = AGE_MAX-1)
    if p3.get('src') == 'ext':        # an offline predictor: keyed by its name (score configs keep their old keys)
        d.update(src='ext', ext=p3.get('ext'))
    if not _MC.IS_DEFAULT:            # 2026-10-17 (M30): + the model name (235B signatures unchanged, never matched by 30B)
        d.update(model=_MC.MODEL)
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def calibrate_ext(ext_idx, reqs, h, prompts=None, prompt_age=False):
    """calibrate() for an offline predictor (engine src 'ext'): ext_idx[i][r, j-1] = the names for the token j
    steps after the history end r - 1 of request i (same layout as the engine). Same counts and tables."""
    nA = AGE_MAX + 1
    cnt = np.zeros((h, nA, 4))
    hit = np.zeros(h)
    tot = np.zeros(h)
    nov_hit = nov_tot = 0.
    named_h, npred = 0., 0
    for i, dec in enumerate(reqs):
        req = Request(dec)
        S, mask = req.S, req.mask
        ex = np.asarray(ext_idx[i]).astype(np.int64)
        age = np.full((S, P), AGE_MAX, dtype=np.int64)
        last = np.full(P, -1, dtype=np.int64)
        if prompt_age and prompts is not None:
            last[prompts[i].ravel() > 0] = -2
        for t in range(1, S):
            amax = AGE_MAX - 2 if prompt_age else AGE_MAX
            age[t] = np.where(last >= 0, np.clip(t - last, 1, amax), np.where(last == -2, AGE_MAX - 1, AGE_MAX))
            last[mask[t].ravel()] = t
        for s in range(1, S):
            bits = np.zeros((L, X), dtype=bool)
            for j in range(h):
                t = s + j
                if t >= S:
                    break
                pred = np.zeros((L, X), dtype=bool)
                np.put_along_axis(pred, ex[min(s - 1, ex.shape[0] - 1), min(j + 1, ex.shape[1]) - 1], True, axis=1)
                bits |= pred
                u, nm, a = mask[t].ravel(), pred.ravel(), age[t]
                cnt[j, :, 0] += np.bincount(a[u & nm], minlength=nA)
                cnt[j, :, 1] += np.bincount(a[u], minlength=nA)
                cnt[j, :, 2] += np.bincount(a[~u & nm], minlength=nA)
                cnt[j, :, 3] += np.bincount(a[~u], minlength=nA)
                hit[j] += (u & nm).sum()
                tot[j] += u.sum()
                if j == 0 and s >= 2:
                    nv = mask[t] & ~mask[s - 1]
                    nov_hit += (pred & nv).sum()
                    nov_tot += nv.sum()
            named_h += bits.sum() / L
            npred += 1
    pu = (cnt[..., 0] + 1) / (cnt[..., 1] + 2)
    pn = (cnt[..., 2] + 1) / (cnt[..., 3] + 2)
    lr1 = np.clip(pu / pn, 1e-3, 1e4)
    lr0 = np.clip((1 - pu) / (1 - pn), 1e-4, 1e3)
    return dict(rho_j=(hit / np.maximum(tot, 1)).round(4).tolist(), rho_n=round(float(nov_hit / max(nov_tot, 1)), 4),
                named_per_layer=round(named_h / max(npred, 1), 2), lr1=lr1.tolist(), lr0=lr0.tolist(),
                n_requests=int(len(reqs)))


def calibrate(p3, reqs, pop, prompts=None):
    """reqs: (N, T, L, 8) decode routing; pop: (L, X) popularity for the EWMA tie term;
    prompts (N, L, X) counts, used only for the prompt-only age bucket when p3['prompt_age']."""
    h = int(p3['h'])
    kap, gk, sig = float(p3['kappa']), float(p3.get('gamma_k', 1.)), float(p3.get('sigma', .15))
    fix, ew_a, k3 = float(p3.get('fix', 0.)), float(p3.get('ew_a', .7)), int(p3.get('k', K))
    tie = pop * 1e-6
    nA = AGE_MAX + 1
    cnt = np.zeros((h, nA, 4))          # [used&named, used, unused&named, unused]
    hit = np.zeros(h)
    tot = np.zeros(h)
    nov_hit = nov_tot = 0.
    named_h, npred = 0., 0
    for i, dec in enumerate(reqs):
        req = Request(dec)                          # no prefill: step 0 empty, decode steps 1..T
        S, mask = req.S, req.mask
        g5 = np.random.default_rng([10_000 + i, 5]).gumbel(size=(S, L, X)).astype(np.float32)
        if fix > 0:
            gf = np.random.default_rng([10_000 + i, 55]).gumbel(size=(L, X)).astype(np.float32)
            g5 = (np.sqrt(1 - fix) * g5 + np.sqrt(fix) * gf[None]).astype(np.float32)
        # age[t, p] = t - (last decode step < t that used p), AGE_MAX if none
        age = np.full((S, P), AGE_MAX, dtype=np.int64)
        last = np.full(P, -1, dtype=np.int64)
        if p3.get('prompt_age') and prompts is not None:
            last[prompts[i].ravel() > 0] = -2
        for t in range(1, S):
            amax = AGE_MAX - 2 if p3.get('prompt_age') else AGE_MAX
            age[t] = np.where(last >= 0, np.clip(t - last, 1, amax), np.where(last == -2, AGE_MAX - 1, AGE_MAX))
            last[mask[t].ravel()] = t
        ew = np.zeros((L, X))
        for s in range(1, S):
            if s >= 2:
                ew = ew_a * ew + mask[s - 1]
            bits = np.zeros((L, X), dtype=bool)
            for j in range(h):
                t = s + j
                if t >= S:
                    break
                pred = score_names(ew + tie, mask[t], g5[t], kap * gk ** j, sig, k3)
                bits |= pred
                u, nm, a = mask[t].ravel(), pred.ravel(), age[t]
                cnt[j, :, 0] += np.bincount(a[u & nm], minlength=nA)
                cnt[j, :, 1] += np.bincount(a[u], minlength=nA)
                cnt[j, :, 2] += np.bincount(a[~u & nm], minlength=nA)
                cnt[j, :, 3] += np.bincount(a[~u], minlength=nA)
                hit[j] += (u & nm).sum()
                tot[j] += u.sum()
                if j == 0 and s >= 2:
                    nv = mask[t] & ~mask[s - 1]
                    nov_hit += (pred & nv).sum()
                    nov_tot += nv.sum()
            named_h += bits.sum() / L
            npred += 1
    pu = (cnt[..., 0] + 1) / (cnt[..., 1] + 2)
    pn = (cnt[..., 2] + 1) / (cnt[..., 3] + 2)
    lr1 = np.clip(pu / pn, 1e-3, 1e4)
    lr0 = np.clip((1 - pu) / (1 - pn), 1e-4, 1e3)
    return dict(rho_j=(hit / np.maximum(tot, 1)).round(4).tolist(), rho_n=round(float(nov_hit / max(nov_tot, 1)), 4),
                named_per_layer=round(named_h / max(npred, 1), 2), lr1=lr1.tolist(), lr0=lr0.tolist(),
                n_requests=int(len(reqs)))


def calibrate_ext_layer(ext_idx, reqs, h, G, D, edges, every_origin=False):
    """calibrate_ext() for a layer-wise offline predictor (engine p3 'ext_G'): ext_idx[i][u, g, w] = the names for
    token u + w made when the first g*G layers of token u are known. For each step s (token u = s - 1) and origin
    group g (origin layer g*G - 1), target (s + j, m) at layer distance d = j*L + m - g*G + 1 (1 <= d <= D) is
    counted in class c = 1 + #(edges < d). Returns {c: tables} with the layout of calibrate() (rows j, ages a).
    every_origin (2026-10-12): count every origin layer k (group k // G), as the engine does (it measures d from the
    current layer, not from the group start); the default counts only the group starts k = g*G."""
    nA = AGE_MAX + 1
    ncls = len(edges) + 1
    cnt = np.zeros((ncls, h, nA, 4))
    hit = np.zeros((ncls, h))
    tot = np.zeros((ncls, h))
    lay = np.arange(L)
    for i, dec in enumerate(reqs):
        req = Request(dec)
        S, mask = req.S, req.mask
        ex = np.asarray(ext_idx[i]).astype(np.int64)
        NG, J = ex.shape[1], ex.shape[2]
        age = np.full((S, P), AGE_MAX, dtype=np.int64)
        last = np.full(P, -1, dtype=np.int64)
        for t in range(1, S):
            age[t] = np.where(last >= 0, np.clip(t - last, 1, AGE_MAX), AGE_MAX)
            last[mask[t].ravel()] = t
        for s in range(1, S):
            u = min(s - 1, ex.shape[0] - 1)
            for k in (range(min(L, NG * G)) if every_origin else [g * G for g in range(NG)]):
                g = min(k // G, NG - 1)
                for j in range(h):
                    t = s + j
                    if t >= S:
                        break
                    d = j * L + lay - k + 1                          # (L,)
                    ok = (d >= 1) & (d <= D)
                    if not ok.any():
                        if j * L - k + 1 > D:
                            break
                        continue
                    cls = np.searchsorted(np.asarray(edges), d, side='left')      # number of edges < d
                    pred = np.zeros((L, X), dtype=bool)
                    np.put_along_axis(pred, ex[u, g, min(j, J - 1)], True, axis=1)
                    tr = mask[t]
                    a = age[t].reshape(L, X)
                    for c in np.unique(cls[ok]):
                        rows = ok & (cls == c)
                        u_, nm, aa = tr[rows].ravel(), pred[rows].ravel(), a[rows].ravel()
                        cnt[c, j, :, 0] += np.bincount(aa[u_ & nm], minlength=nA)
                        cnt[c, j, :, 1] += np.bincount(aa[u_], minlength=nA)
                        cnt[c, j, :, 2] += np.bincount(aa[~u_ & nm], minlength=nA)
                        cnt[c, j, :, 3] += np.bincount(aa[~u_], minlength=nA)
                        hit[c, j] += (u_ & nm).sum()
                        tot[c, j] += u_.sum()
    out = {}
    for c in range(ncls):
        cc = cnt[c].copy()
        full = [j for j in range(h) if cc[j, :, 1].sum() + cc[j, :, 3].sum() > 0]
        for j in range(h):                                           # rows never reached: copy the nearest one
            if full and j not in full:
                cc[j] = cnt[c][min(full, key=lambda r: (abs(r - j), r))]
        pu = (cc[..., 0] + 1) / (cc[..., 1] + 2)
        pn = (cc[..., 2] + 1) / (cc[..., 3] + 2)
        out[c + 1] = dict(rho_j=(hit[c] / np.maximum(tot[c], 1)).round(4).tolist(), rho_n=None, named_per_layer=None,
                          lr1=np.clip(pu / pn, 1e-3, 1e4).tolist(), lr0=np.clip((1 - pu) / (1 - pn), 1e-4, 1e3).tolist(),
                          n_requests=int(len(reqs)))
    return out


def load_cache():
    return json.loads(CACHE.read_text(encoding='utf-8')) if CACHE.exists() else {}


def ensure(p3s, reqs, pop, data, n=64, prompts=None):
    """Calibrate every distinct score config in p3s (list of p3 dicts) that is not cached yet."""
    cache = load_cache()
    todo = {}
    for p3 in p3s:
        if p3 and p3.get('src') == 'score':
            sg = signature(p3, data)
            if sg not in cache:
                todo[sg] = p3
    for k, (sg, p3) in enumerate(todo.items(), 1):
        cache[sg] = dict(p3={kk: p3.get(kk) for kk in ('kappa', 'gamma_k', 'sigma', 'fix', 'h', 'ew_a', 'k', 'prompt_age')},
                         **calibrate(p3, reqs[:n], pop, None if prompts is None else prompts[:n]))
        print(f'p3cal {k}/{len(todo)} kappa={p3["kappa"]} gamma_k={p3.get("gamma_k", 1.)} -> rho0 {cache[sg]["rho_j"][0]}'
              f' rhoN {cache[sg]["rho_n"]}', flush=True)
        CACHE.write_text(json.dumps(cache), encoding='utf-8')
    return cache


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(HERE.parents[1]))
    from diagnostics.flowsim import run as R
    ap = argparse.ArgumentParser()
    ap.add_argument('--kappas', type=float, nargs='+', default=[0, .5, 1, 1.5, 2, 3, 4, 6])
    ap.add_argument('--gamma_k', type=float, default=1.)
    ap.add_argument('--sigma', type=float, default=.15)
    ap.add_argument('--fix', type=float, default=0.)
    ap.add_argument('--n', type=int, default=64)
    a = ap.parse_args()
    R.init()
    p3s = [dict(h=8, k=8, src='score', kappa=kv, gamma_k=a.gamma_k, sigma=a.sigma, fix=a.fix) for kv in a.kappas]
    cache = ensure(p3s, R.G['cal'], R.G['pop'], R.DATA, a.n)
    for p3 in p3s:
        c = cache[signature(p3, R.DATA)]
        print(f"kappa {p3['kappa']:4.1f}  rho_j {' '.join(f'{v:.3f}' for v in c['rho_j'])}  rhoN {c['rho_n']:.3f}  named/layer {c['named_per_layer']}")
