# -*- coding: utf-8 -*-
"""Token-level causal statistics for eviction.

Features use decode tokens < t only. Index convention of the trained model:
index = t - WARM, so decode token t has index t-16 (same as the training rows).
`scores(t)` -> (sc, sc_post): sc = score at the start of token t; sc_post = the
score a page gets once it has been used in token t. Larger = keep.
"""
import json
from pathlib import Path
import numpy as np
from .engine import P, L, X, BASE_MAX

WARM = 16
NF = 10


def prior_q(calib):
    """P(page used in one token of one request), calibration split."""
    q = np.zeros(P)
    for l in range(L):
        c = np.bincount(calib[:, :, l, :].ravel().astype(np.int64), minlength=X)
        q[l * X:(l + 1) * X] = c / (calib.shape[0] * calib.shape[1])
    return q


def feats(index, last, nuse, gsum, gn, qn):
    elapsed = max(index + WARM, 1)
    since = np.maximum(index - last, 1).astype(np.float64)
    mean_gap = np.where(gn > 0, gsum / np.maximum(gn, 1), 1.0 / np.maximum(qn, 1e-6))
    mean_gap = np.minimum(mean_gap, 1e4)
    due = (last + mean_gap) - (index + 1)
    f = np.empty((P, NF))
    f[:, 0] = 1.0
    f[:, 1] = np.log1p(since)
    f[:, 2] = nuse / elapsed
    f[:, 3] = np.log(qn + 1e-6)
    f[:, 4] = np.log1p(mean_gap)
    f[:, 5] = (gn > 0)
    f[:, 6] = np.clip(due, -20, 20) / 10.0
    f[:, 7] = (last == index - 1)
    f[:, 8] = (last == index - 2)
    f[:, 9] = (np.arange(P) // X) / L
    return f


def load_model(path, k=6):
    d = json.loads(Path(path).read_text(encoding='utf-8'))[str(k)]
    return {kk: np.asarray(d[kk]) for kk in ('w', 'mu', 'sd')}, dict(holdout_auc=d['holdout_auc'], k=k)


class Stats:
    # 2026-10-14 (pbc erd hook): True = the engine calls layer_pass(t, m, used_m) at every gated decode layer (PassStats)
    per_layer = False

    def __init__(self, mode, q, model=None, fb=None):
        assert mode in ('prior', 'rate', 'learned', 'win16')
        self.mode, self.q, self.model = mode, q, model
        # fb (2026-10-14, pfseed): pi()'s value for pages not used in decode yet = num / (den0 + decay * t) at decode
        # token t (t decode tokens seen) instead of q; fb = (num (P,), den0, decay). None = q (unchanged default)
        self.fb = fb
        self.last = np.full(P, -10 ** 6, dtype=np.int64)
        self.nuse = np.zeros(P, np.int64)
        self.gsum = np.zeros(P)
        self.gn = np.zeros(P, np.int64)
        self.recent = []                      # used masks of the last 16 decode tokens (win16)

    def touch(self, t, used):
        self.recent = (self.recent + [used.copy()])[-16:]
        index = t - WARM
        had = used & (self.last > -10 ** 5)
        self.gsum[had] += index - self.last[had]
        self.gn[had] += 1
        self.last[used] = index
        self.nuse[used] += 1

    def _after_use(self, index):
        had = self.last > -10 ** 5
        return (np.full(P, index, dtype=np.int64), self.nuse + 1,
                self.gsum + np.where(had, index - self.last, 0), self.gn + had)

    def _score(self, index, last, nuse, gsum, gn):
        if self.mode == 'prior':
            return (self.q * 1e9).astype(np.int64)
        if self.mode == 'rate':
            a = 8.0
            lam = (nuse + a * self.q) / (max(index + WARM, 0) + a)
            return (lam * 1e9).astype(np.int64)
        m = self.model
        f = (feats(index, last, nuse, gsum, gn, self.q) - m['mu']) / m['sd']
        pr = 1 / (1 + np.exp(-(f @ m['w'])))
        sc = (pr * 1e9).astype(np.int64)
        sc[nuse == 0] = -1
        return sc

    def scores(self, t):
        if self.mode == 'win16':    # the old baseline: uses in the last 16 tokens
            c = np.sum(self.recent, axis=0).astype(np.int64) if self.recent else np.zeros(P, np.int64)
            c15 = np.sum(self.recent[-15:], axis=0).astype(np.int64) if self.recent else np.zeros(P, np.int64)
            return c * 1000 + 1, (c15 + 1) * 1000 + 1
        index = t - WARM
        sc = self._score(index, self.last, self.nuse, self.gsum, self.gn)
        post = self._score(index + 1, *self._after_use(index))
        return np.clip(sc + 1, 0, BASE_MAX), np.clip(post + 1, 0, BASE_MAX)

    def pi(self, t):
        """(pi_now, pi_post): P(used in token t), and P(used in t+1) once used in t.
        Needs a k=1 model. Never-used pages fall back to the calibration prior."""
        index = t - WARM
        m = self.model
        def prob(index, last, nuse, gsum, gn):
            f = (feats(index, last, nuse, gsum, gn, self.q) - m['mu']) / m['sd']
            return 1 / (1 + np.exp(-(f @ m['w'])))
        if self.fb is None:
            fb = self.q
        else:
            num, den0, decay = self.fb
            fb = num / (den0 + decay * max(t, 0))
        now = np.where(self.nuse > 0, prob(index, self.last, self.nuse, self.gsum, self.gn), fb)
        post = prob(index + 1, *self._after_use(index))
        return now, post


class PassStats(Stats):
    """Expected-reuse-distance hook: per-layer pi from a table made offline by the trace
    test's own feature code (pbc_erd.pi_table): tab[a + 1, page of layer m] = P(used at token a + 1 | layer m's routing
    of tokens <= a, prompt counts, tables fitted on F), a = -1 .. T - 1 (row 0 = the prefill-only anchor).

    pi(t) at the start of token t returns row t (anchor t - 1: every token < t is known) for every page, as pi_now and
    as a placeholder pi_post; layer_pass(t, m, used_m), called when layer m of token t is gated (its routing known),
    returns row t + 1 of layer m (anchor t) as both pi (the engine sets it at the layer pass: used pages and, unlike the
    shipped erd, unused ones = P(used at t + 1 | not used at t)) and pi_post (a used page takes it at its use).
    The prefill step (t = -1) keeps the shipped prior q. Guards: layer_pass only forward in (t, m), pi(t) only once
    token t - 1 has passed every layer, and used_m must be the table's own routing (the right request)."""
    per_layer = True

    def __init__(self, tab, q, routes=None, name='pass'):
        self.mode, self.q, self.model = name, q, None
        self.tab = np.asarray(tab, dtype=np.float32)
        self.routes = None if routes is None else np.asarray(routes)
        assert self.tab.ndim == 2 and self.tab.shape[1] == P
        assert self.routes is None or self.routes.shape[0] + 1 == self.tab.shape[0]
        self.cur = (-1, L - 1)                 # last (token, layer) gated

    def touch(self, t, used):
        assert self.cur == (t, L - 1), ('touch before every layer of the token passed', t, self.cur)

    def scores(self, t):
        raise RuntimeError('PassStats is for the erd key only (engine policy erd or p3 lw_prior)')

    def pi(self, t):
        if t < 0:
            return self.q.copy(), self.q.copy()
        assert self.cur >= (t - 1, L - 1), ('pi of token t before token t - 1 has passed', t, self.cur)
        row = self.tab[t].astype(np.float64)
        return row, row.copy()

    def layer_pass(self, t, m, used_m):
        assert (t, m) > self.cur and (m == 0 or (t, m - 1) == self.cur or self.cur[0] < t), (t, m, self.cur)
        self.cur = (t, m)
        if self.routes is not None:
            assert np.array_equal(np.flatnonzero(used_m), np.unique(self.routes[t, m])), ('routing mismatch', t, m)
        v = self.tab[t + 1, m * X:(m + 1) * X].astype(np.float64)
        return v, v.copy()
