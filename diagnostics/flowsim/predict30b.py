# -*- coding: utf-8 -*-
"""How predictable is the reuse that LRU cannot catch, from realistic signals? (2026-10-13, Qwen3-30B-A3B trace)

The headroom over LRU lies just beyond its recency window (HORIZON_20261013.md): experts the cache is about to drop
that come back one to two tokens later. Decision samples, at the point where token v has passed layer m:
  expert e of layer m used by token v-1 and NOT by token v (it is ageing out; LRU drops it within about a token)
  y1 = used by token v+1 (its next opportunity), y12 = used by token v+1 or v+2
Features known at that point (no future):
  ids    : used by v-2 / v-3, uses in the last 8 tokens, EWMA 0.7 of past use, popularity (train requests)
  router : router probability of e at layer m for tokens v, v-1, v-2 (v's probability although e was not chosen),
           its rank among the 128 at token v, EWMA 0.7 of the probability
Models: logistic regression (IRLS) and gradient-boosted trees, trained on 192 requests, tested on 64.
Metric: ROC AUC and average precision on the test requests, by feature set and target; also the same IDs-only model
on the Qwen3-235B trace (validation requests) for comparison between the two models.

  python -m diagnostics.flowsim.predict30b <trace dir> <out json>
"""
import json
import sys
from pathlib import Path

import numpy as np

E = 128
HERE = Path(__file__).resolve().parent


def load30(d):
    rs = []
    for f in sorted(Path(d).glob('req_*.npz'), key=lambda p: int(p.stem.split('_')[1])):
        z = np.load(f)
        k = z['decode_topk'].astype(np.int64)
        T, L, _ = k.shape
        m = np.zeros((T, L, E), bool)
        np.put_along_axis(m, k, True, axis=2)
        rs.append((m, z['decode_prob'].astype(np.float32)))
    return rs


def samples(m, p, pop):
    """features and labels for one request; p may be None (IDs only)"""
    T, L, _ = m.shape
    ew = np.zeros((L, E), np.float32)
    ewp = np.zeros((L, E), np.float32)
    X, Y1, Y12, R = [], [], [], []
    for v in range(T):
        if v >= 1:
            ew = .7 * ew + m[v - 1]
            if p is not None:
                ewp = .7 * ewp + p[v - 1]
        if v < 8 or v > T - 3:
            continue
        cand = m[v - 1] & ~m[v]
        li, ei = np.nonzero(cand)
        cnt8 = m[v - 8:v].sum(0)
        f_id = np.stack([m[v - 2][li, ei], m[v - 3][li, ei], cnt8[li, ei], ew[li, ei], pop[li, ei]], 1).astype(np.float32)
        if p is not None:
            rank = np.argsort(np.argsort(-p[v], axis=1), axis=1)
            f_r = np.stack([p[v][li, ei], p[v - 1][li, ei], p[v - 2][li, ei], rank[li, ei] / E, ewp[li, ei]], 1)
        else:
            f_r = np.zeros((len(li), 0), np.float32)
        X.append(np.concatenate([f_id, f_r], 1))
        Y1.append(m[v + 1][li, ei])
        Y12.append((m[v + 1] | m[v + 2])[li, ei])
    return np.concatenate(X), np.concatenate(Y1), np.concatenate(Y12)


def samples_c(m, p, pop):
    """branch C (2026-10-13): experts used by the current token v (passed layer m); y1 = used by v+1, y13 = used by
    v+1, v+2 or v+3. Features: ids (used by v-1 / v-2, uses in last 8 tokens, EWMA, popularity) + router (its
    probability and rank at v when chosen, its probability at v-1, EWMA of the probability)"""
    T, L, _ = m.shape
    ew = np.zeros((L, E), np.float32)
    ewp = np.zeros((L, E), np.float32)
    X, Y1, Y13 = [], [], []
    for v in range(T):
        if v >= 1:
            ew = .7 * ew + m[v - 1]
            if p is not None:
                ewp = .7 * ewp + p[v - 1]
        if v < 8 or v > T - 4:
            continue
        li, ei = np.nonzero(m[v])
        cnt8 = m[v - 8:v].sum(0)
        f_id = np.stack([m[v - 1][li, ei], m[v - 2][li, ei], cnt8[li, ei], ew[li, ei], pop[li, ei]], 1).astype(np.float32)
        if p is not None:
            rank = np.argsort(np.argsort(-p[v], axis=1), axis=1)
            f_r = np.stack([p[v][li, ei], rank[li, ei] / E, p[v - 1][li, ei], ewp[li, ei]], 1)
        else:
            f_r = np.zeros((len(li), 0), np.float32)
        X.append(np.concatenate([f_id, f_r], 1))
        Y1.append(m[v + 1][li, ei])
        Y13.append((m[v + 1] | m[v + 2] | m[v + 3])[li, ei])
    return np.concatenate(X), np.concatenate(Y1), np.concatenate(Y13)


def fit_logit(X, y, l2=1e-3, it=30):
    X = np.concatenate([X, np.ones((len(X), 1))], 1).astype(np.float64)
    w = np.zeros(X.shape[1])
    for _ in range(it):
        z = np.clip(X @ w, -30, 30)
        q = 1 / (1 + np.exp(-z))
        g = X.T @ (q - y) + l2 * w
        H = (X * (q * (1 - q))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def auc(s, y):
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(s, y):
    o = np.argsort(-s)
    yy = y[o]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


def evaluate(Xtr, ytr, Xte, yte, cols):
    mu, sd = Xtr[:, cols].mean(0), Xtr[:, cols].std(0) + 1e-6
    a, b = (Xtr[:, cols] - mu) / sd, (Xte[:, cols] - mu) / sd
    w = fit_logit(a, ytr.astype(np.float64))
    s = np.concatenate([b, np.ones((len(b), 1))], 1) @ w
    out = dict(logit_auc=auc(s, yte), logit_ap=ap(s, yte))
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(0)
        idx = rng.choice(len(a), size=min(len(a), 2_000_000), replace=False)
        gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=.1, max_leaf_nodes=31, random_state=0)
        gb.fit(Xtr[idx][:, cols], ytr[idx])
        s2 = gb.predict_proba(Xte[:, cols])[:, 1]
        out.update(gbt_auc=auc(s2, yte), gbt_ap=ap(s2, yte))
    except ImportError:
        pass
    return out


def main():
    d, outp = sys.argv[1], sys.argv[2]
    rs = load30(d)
    tr, te = rs[:192], rs[192:]
    L = rs[0][0].shape[1]
    pop = sum(m.sum(0) for m, _ in tr).astype(np.float32)
    pop /= pop.sum(1, keepdims=True)
    S_tr = [samples(m, p, pop) for m, p in tr]
    S_te = [samples(m, p, pop) for m, p in te]
    Xtr, Xte = np.concatenate([s[0] for s in S_tr]), np.concatenate([s[0] for s in S_te])
    res = dict(model='Qwen3-30B-A3B', layers=L, n_train=len(tr), n_test=len(te), samples_test=int(len(Xte)))
    sets = dict(ids=list(range(5)), router=list(range(5, 10)), ids_router=list(range(10)))
    for tgt, k in (('y1', 1), ('y12', 2)):
        ytr = np.concatenate([s[k] for s in S_tr])
        yte = np.concatenate([s[k] for s in S_te])
        res[tgt] = dict(base_rate=float(yte.mean()))
        for name, cols in sets.items():
            res[tgt][name] = evaluate(Xtr, ytr, Xte, yte, cols)
            print('30B', tgt, name, {k2: round(v, 3) for k2, v in res[tgt][name].items()}, 'base', round(float(yte.mean()), 3), flush=True)
    # the same IDs-only model on the 235B trace (validation requests: odd for training, even for test)
    z = np.load(HERE / 'data/routes_v2.npz')
    def masks(r):
        mm = np.zeros((r.shape[0], r.shape[1], E), bool)
        np.put_along_axis(mm, r.astype(np.int64), True, axis=2)
        return mm
    va = [masks(z['val'][i]) for i in range(128)]
    pop2 = sum(mm.sum(0) for mm in va[1::2]).astype(np.float32)
    pop2 /= pop2.sum(1, keepdims=True)
    T_tr = [samples(mm, None, pop2) for mm in va[1::2]]
    T_te = [samples(mm, None, pop2) for mm in va[0::2]]
    X2tr, X2te = np.concatenate([s[0] for s in T_tr]), np.concatenate([s[0] for s in T_te])
    res['235B_ids'] = {}
    for tgt, k in (('y1', 1), ('y12', 2)):
        ytr = np.concatenate([s[k] for s in T_tr])
        yte = np.concatenate([s[k] for s in T_te])
        res['235B_ids'][tgt] = dict(base_rate=float(yte.mean()), **evaluate(X2tr, ytr, X2te, yte, list(range(5))))
        print('235B ids', tgt, {k2: round(v, 3) for k2, v in res['235B_ids'][tgt].items()}, flush=True)
    # branch C: the current token's experts (the larger lever: Belady evicts mostly these)
    C_tr = [samples_c(m, p, pop) for m, p in tr]
    C_te = [samples_c(m, p, pop) for m, p in te]
    Xtr, Xte = np.concatenate([s[0] for s in C_tr]), np.concatenate([s[0] for s in C_te])
    setsC = dict(ids=list(range(5)), router=list(range(5, 9)), ids_router=list(range(9)))
    res['C'] = {}
    for tgt, k in (('y1', 1), ('y13', 2)):
        ytr = np.concatenate([s[k] for s in C_tr])
        yte = np.concatenate([s[k] for s in C_te])
        res['C'][tgt] = dict(base_rate=float(yte.mean()))
        for name, cols in setsC.items():
            res['C'][tgt][name] = evaluate(Xtr, ytr, Xte, yte, cols)
            print('30B C', tgt, name, {k2: round(v, 3) for k2, v in res['C'][tgt][name].items()}, 'base', round(float(yte.mean()), 3), flush=True)
    D_tr = [samples_c(mm, None, pop2) for mm in va[1::2]]
    D_te = [samples_c(mm, None, pop2) for mm in va[0::2]]
    X2tr, X2te = np.concatenate([s[0] for s in D_tr]), np.concatenate([s[0] for s in D_te])
    res['235B_ids_C'] = {}
    for tgt, k in (('y1', 1), ('y13', 2)):
        ytr = np.concatenate([s[k] for s in D_tr])
        yte = np.concatenate([s[k] for s in D_te])
        res['235B_ids_C'][tgt] = dict(base_rate=float(yte.mean()), **evaluate(X2tr, ytr, X2te, yte, list(range(5))))
        print('235B ids C', tgt, {k2: round(v, 3) for k2, v in res['235B_ids_C'][tgt].items()}, flush=True)
    Path(outp).write_text(json.dumps(res, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
