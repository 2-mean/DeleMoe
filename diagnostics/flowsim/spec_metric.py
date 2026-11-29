# -*- coding: utf-8 -*-
"""A predictor specification for eviction.

This script compares recall@8 with metrics describing which cached experts are reused. It computes the metrics
from the trace and predicted expert names, and compares them with simulated decode performance.

At every decode position (current token u, layer l) the experts the cache typically holds are split into Least-Stale's
classes, each judged on its next opportunity:
  C    used by token u at a layer m < l (this token, passed)        next opportunity u+1, names row w = 1
  SR   used by token u-1 at a layer m > l (stale, still ahead)      next opportunity u,   names row w = 0
  SL   used by token u-1 at a layer m < l, not by u (stale, passed) next opportunity u+1, names row w = 1
  A23  last used by token u-2 or u-3 (older stale)                  next opportunity u (m > l) or u+1 (m < l, not by u)
Each (position, expert) pair counts once; layer-wise names (12 groups of 8 layers) are read at the group of l, so the
current token's layers passed since the group start are not known to them, as in the engine (origin 'group').
Per class: TPR = P(named | reused at the next opportunity), FPR = P(named | not), Youden J = TPR - FPR, and the mutual
information between named and reused (bits per expert). MI_cache = sum over C, SR, SL of MI x pairs per position (bits
per position): how much the names tell about the next reuse of the last token's worth of experts. MI_cache+ adds A23.

Names: token-level offline predictors data/ext_<n>.npz (ext_idx[u, w] = names for token u + w, history < u), layer-wise
data/extl_<n>/val_<i>.npy ([u, group, w]), and the engine's score model (kappa 0 / 1 / 2: EWMA 0.7 of the history +
popularity tie + kappa x truth + 0.15 x the engine's per-request Gumbel, rebuilt exactly as predictor_ext.k0rep).
Gains: decode time vs the fastest re-implemented public system on the same requests (4090 C821 / C636).

  python -m diagnostics.flowsim.spec_metric [workers]      -> out/spec_metric.json, out/spec_tables.md
"""
import json
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import L, X, K
from diagnostics.flowsim.synth_names import masks

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
CLS = ('C', 'SR', 'SL', 'A23')
REQS = list(range(0, 128, 2))
EXT = ['logit1', 'gru1', 'gru2', 'gru3', 'logitres']
EXTL = ['grul1', 'grulc0', 'grulc1', 'grulc4'] + [f'syn_c_{a}_{b}' for a in ('g3', 'k1') for b in ('rec', 'bal', 'nov')] + \
       [f'syn_{a}_{b}' for a, b in (('g3', 'rec'), ('g3', 'bal'), ('g3', 'nov'), ('g3', 'novh'), ('k1', 'rec'),
                                    ('k1', 'bal'), ('k1', 'nov'))] + \
       [f'syn_o_{b}' for b in ('rec', 'rec4', 'recew', 'r3', 'nov', 'all', 'cache', 'cur')]
KAPPA = {'kappa0': 0., 'kappa1': 1., 'kappa2': 2.}
ROWS = {}           # predictor -> {cap: config name}
for n in EXT:
    ROWS[n] = {c: f'EX 4090 C{c} {n} D376' for c in (821, 636)}
for n in EXTL:
    ROWS[n] = {c: (f'EXL 4090 C{c} {n} D376' if n.startswith('grul') else f'SY 4090 C{c} {n} D376') for c in (821, 636)}
for n, k in KAPPA.items():
    ROWS[n] = {821: f'LW 4090 C821 lay k{k} D376'}
FILES = ('real', 'real_sys', 'lwise', 'ext1', 'ext3', 'ext5', 'ext7', 'ext9', 'extl1', 'extl3', 'syn1', 'syn1c', 'syn2', 'syn3')
G = {}


def init():
    z = np.load(HERE / 'data/routes_v2.npz')
    G['val'] = z['val']
    cal = z['cal']
    pop = np.zeros((L, X))
    for l in range(L):                          # = run.G['pop'] (all calibration requests, +1)
        pop[l] = np.bincount(cal[:, :, l].ravel().astype(np.int64), minlength=X) + 1.
    G['pop'] = pop / pop.sum(1, keepdims=True)


def score_names(i, kap, J=2):
    """the engine's score-model names for validation request i (predictor_ext.k0rep with kappa): [T, 1, J, L, K]"""
    m = masks(G['val'][i])
    T = m.shape[0]
    S = T + 1                                   # engine steps: step s = decode token s - 1
    g5 = np.random.default_rng([int(i), 5]).gumbel(size=(S, L, X)).astype(np.float32)
    tie = G['pop'] * 1e-6
    out = np.zeros((T, 1, J, L, K), np.uint8)
    ew = np.zeros((L, X))
    for s in range(1, S):
        if s >= 2:
            ew = .7 * ew + m[s - 2]             # step s-1 = token s-2
        for j in range(1, J + 1):
            t = min(s + j - 1, S - 1)           # target step
            sc = ew + tie + kap * m[t - 1] + .15 * g5[t]
            out[s - 1, 0, j - 1] = np.argpartition(-sc, K - 1, axis=1)[:, :K]
    return out


def names_of(name, i):
    if name in KAPPA:
        return score_names(i, KAPPA[name])
    if name in EXT:
        return np.load(HERE / f'data/ext_{name}.npz', mmap_mode='r')['val'][i][:, None]
    return np.load(HERE / f'data/extl_{name}/val_{i}.npy')


def one(job):
    name, i = job
    m = masks(G['val'][i])
    r = counts(m, np.asarray(names_of(name, i)).astype(np.int64))
    return dict(name=name, req=i, **r)


def counts(m, N):
    """per-class weighted (tp, fn, fp, tn) and the current token's recall@8 for one request: mask m [T, L, X], names
    N [T, NG, J>=2, L, K] (also used by predictor_seq for model selection)"""
    T = m.shape[0]
    NG = N.shape[1]
    lay = np.arange(L)
    acc = {c: np.zeros(4) for c in CLS}                       # weighted tp, fn, fp, tn
    rec = np.zeros(2)                                         # recall@8 of the current token (w = 0, group 0)
    groups = [(0, np.arange(L))] if NG == 1 else [(g, np.arange(8 * g, min(8 * g + 8, L))) for g in range(NG)]
    for u in range(4, T - 1):
        cur, prv, nxt = m[u], m[u - 1], m[u + 1]
        old = (m[u - 2] | m[u - 3]) & ~prv
        named0 = np.zeros((L, X), bool)
        np.put_along_axis(named0, N[u, 0, 0], True, axis=1)
        rec += ((named0 & cur).sum(), cur.sum())
        for g, ls in groups:
            gt = (ls[None, :] > lay[:, None]).sum(1)[:, None]          # positions of this group after layer m
            lt = (ls[None, :] < lay[:, None]).sum(1)[:, None]          # ... before layer m
            n0 = np.zeros((L, X), bool)
            n1 = np.zeros((L, X), bool)
            np.put_along_axis(n0, N[u, g, 0], True, axis=1)
            np.put_along_axis(n1, N[u, g, 1], True, axis=1)
            parts = (('C', cur, gt, n1, nxt), ('SR', prv, lt, n0, cur), ('SL', prv & ~cur, gt, n1, nxt),
                     ('A23', old, lt, n0, cur), ('A23', old & ~cur, gt, n1, nxt))
            for c, mem, w, nm, y in parts:
                wm = np.where(mem, w, 0)
                acc[c] += ((wm * (nm & y)).sum(), (wm * (~nm & y)).sum(), (wm * (nm & ~y)).sum(), (wm * (~nm & ~y)).sum())
    pos = (T - 5) * L
    return dict(acc={c: v.tolist() for c, v in acc.items()}, rec=rec.tolist(), positions=pos)


def H(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def summarize(rs):
    acc = {c: np.sum([r['acc'][c] for r in rs], 0) for c in CLS}
    pos = sum(r['positions'] for r in rs)
    rec = np.sum([r['rec'] for r in rs], 0)
    out = dict(recall8=rec[0] / rec[1], classes={})
    mi_cache, mi_a23 = 0., 0.
    for c, (tp, fn, fp, tn) in acc.items():
        n = tp + fn + fp + tn
        p = (tp + fn) / n
        tpr, fpr = tp / max(tp + fn, 1e-9), fp / max(fp + tn, 1e-9)
        q = p * tpr + (1 - p) * fpr
        mi = H(q) - (p * H(tpr) + (1 - p) * H(fpr))
        out['classes'][c] = dict(per_position=n / pos, base=p, tpr=tpr, fpr=fpr, J=tpr - fpr, mi=mi)
        if c == 'A23':
            mi_a23 = mi * n / pos
        else:
            mi_cache += mi * n / pos
    out['mi_cache'] = mi_cache
    out['mi_cache_plus'] = mi_cache + mi_a23
    out['mi_cur'] = out['classes']['C']['mi'] * out['classes']['C']['per_position']
    out['mi_stale'] = mi_cache - out['mi_cur']
    return out


def gains():
    rows = defaultdict(dict)
    for f in FILES:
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
    res = {}
    for n, cm in ROWS.items():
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
            g = mb(row) / mb(b) - 1
            share = (np.mean([rows[b][k] for k in qb]) - np.mean([rows[row][k] for k in qb])) / \
                    (np.mean([rows[b][k] for k in qb]) - np.mean([rows[bel][k] for k in qb])) if qb else None
            res.setdefault(n, {})[cap] = dict(gain=g, belady_share=share, n=len(q))
    return res


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def fit(cols, y):
    A = np.column_stack(cols + [np.ones(len(y))])
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ w
    return 1 - r.var() / y.var(), w


def selfcheck():
    """kappa-0 rebuild == data/ext_k0rep.npz (which reproduces the engine's 'lay k0.0 D376' bit for bit)"""
    init()
    ref = np.load(HERE / 'data/ext_k0rep.npz')['val']
    for i in (0, 2, 64):
        a = score_names(i, 0.)[:, 0]
        b = ref[i][:a.shape[0], :2]
        same = np.array_equal(np.sort(a, axis=-1), np.sort(b, axis=-1))
        print('k0rep check', i, 'SAME' if same else 'DIFF', flush=True)
        assert same


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    if (HERE / 'data/ext_k0rep.npz').exists():
        selfcheck()
    names = [n for n in EXT if (HERE / f'data/ext_{n}.npz').exists()] + \
            [n for n in EXTL if (HERE / f'data/extl_{n}').is_dir()] + list(KAPPA)
    jobs = [(n, i) for n in names for i in REQS]
    with Pool(workers, initializer=init) as p:
        rs = p.map(one, jobs, chunksize=1)
    S = {n: summarize([r for r in rs if r['name'] == n]) for n in names}
    gn = gains()
    for n in S:
        S[n]['gain'] = gn.get(n, {})
    W = ['# 내보내기용 예측기 사양: 캐시 안 expert 의 재사용 판별 (2026-10-12)', '',
         '정책 없이 trace 와 지목만으로 쟀다(검증 요청 64개). 묶음: C = 이번 토큰이 지난 layer 에서 쓴 expert, SR = 직전 토큰이 앞 layer 에서 쓴 expert, '
         'SL = 직전 토큰이 지난 layer 에서 썼고 이번 토큰은 안 쓴 expert, A23 = 2~3토큰 전에 마지막으로 쓴 expert. 각 expert 는 다음 기회(이번 토큰 또는 다음 토큰)에 다시 쓰이는지로 판정한다. '
         'J = TPR − FPR, MI = 지목과 재사용의 상호정보량(비트/expert), MI_cache = 묶음별 MI × 위치당 개수의 합(비트/위치). recall@8 = 이번 토큰 목표의 recall(그룹 0). '
         '이득 = 가장 빠른 공개 재구현 대비(821칸 / 636칸).', '',
         '| 예측기 | recall@8 | J: C / SR / SL / A23 | MI_cache (이번 토큰 / 직전 토큰) | MI_cache+ | 821칸 | 636칸 |', '|---|---|---|---|---|---|---|']
    order = sorted(S, key=lambda n: -S[n]['mi_cache'])
    for n in order:
        s = S[n]
        cl = s['classes']
        g8 = s['gain'].get(821, {}).get('gain')
        g6 = s['gain'].get(636, {}).get('gain')
        W.append(f"| {n} | {s['recall8']:.3f} | " + ' / '.join(f"{cl[c]['J']:.2f}" for c in CLS)
                 + f" | {s['mi_cache']:.1f} ({s['mi_cur']:.1f} / {s['mi_stale']:.1f}) | {s['mi_cache_plus']:.1f} | "
                 + (f'{g8 * 100:+.1f}%' if g8 is not None else '–') + ' | ' + (f'{g6 * 100:+.1f}%' if g6 is not None else '–') + ' |')
    W += ['', '묶음 크기(위치당 expert 수)와 기본 재사용률: ' + ', '.join(
        f"{c} {S[order[0]]['classes'][c]['per_position']:.0f}개·{S[order[0]]['classes'][c]['base'] * 100:.0f}%" for c in CLS), '']
    corr = {}
    W += ['## 어느 지표가 이득을 설명하나', '',
          '| 칸 | 점 수 | recall@8: 순위 상관 / R² | MI_cache: 순위 상관 / R² | MI_cache+: 순위 상관 / R² | 두 갈래(이번 토큰 MI, 직전 토큰 MI) 선형: R² | J 평균(C·SR·SL 가중): 순위 상관 |',
          '|---|---|---|---|---|---|---|']
    for cap in (821, 636):
        pts = [n for n in S if cap in S[n]['gain']]
        y = -np.array([S[n]['gain'][cap]['gain'] for n in pts])
        r8 = np.array([S[n]['recall8'] for n in pts])
        mc = np.array([S[n]['mi_cache'] for n in pts])
        mcp = np.array([S[n]['mi_cache_plus'] for n in pts])
        mcur = np.array([S[n]['mi_cur'] for n in pts])
        mst = np.array([S[n]['mi_stale'] for n in pts])
        jw = np.array([sum(S[n]['classes'][c]['J'] * S[n]['classes'][c]['per_position'] for c in CLS[:3]) /
                       sum(S[n]['classes'][c]['per_position'] for c in CLS[:3]) for n in pts])
        sp = lambda x: float(np.corrcoef(rank(x), rank(y))[0, 1])
        r2r, _ = fit([r8], y)
        r2m, _ = fit([mc], y)
        r2p, _ = fit([mcp], y)
        r2two, w2 = fit([mcur, mst], y)
        corr[cap] = dict(n=len(pts), spearman_recall=sp(r8), r2_recall=r2r, spearman_mi=sp(mc), r2_mi=r2m,
                         spearman_mi_plus=sp(mcp), r2_mi_plus=r2p, r2_two=r2two, w_two=w2.tolist(), spearman_jw=sp(jw))
        W.append(f'| {cap} | {len(pts)} | {sp(r8):.2f} / {r2r:.2f} | {sp(mc):.2f} / {r2m:.2f} | {sp(mcp):.2f} / {r2p:.2f} | {r2two:.2f} | {sp(jw):.2f} |')
    W += ['', '(이득은 줄어든 비율(−gain)로 셈. R² 는 1변수·2변수 최소제곱.)', '']
    (OUT / 'spec_metric.json').write_text(json.dumps(dict(summary=S, corr=corr), indent=1, default=float), encoding='utf-8')
    (OUT / 'spec_tables.md').write_text('\n'.join(W) + '\n', encoding='utf-8')
    print('\n'.join(W[-8:]), flush=True)


if __name__ == '__main__':
    main()
