# -*- coding: utf-8 -*-
"""jmh routing-only features (2026-11-09; design D§3). numpy only; used by the table builder and the training extraction
(torch venv) and by the in-sim M4 forward (sim venv) - ONE function, walk_feats, so offline rows and in-sim inputs are the
same code (gate: test_jmh in-sim == offline; cross-venv check in the parity stage).

walk_feats(r, pc, plen, vers, lifts) yields, for every table row j = a + 1 (a = -1 .. T - 1), a dict of the features that
are causal at SEES(a, m) for the pages of layer m: PbC's pbc-E columns per version (pbc_stats.anchor_feats, its own code),
the 8 pbc-E window logits per version (pbc_stats.apply_model of that fold's model; buckets without a model -> window 0),
router rank (trace row order), position, per-layer competition of pi, cross-layer co-activation lift (cx) and churn.
A version v in {'A', 'B'} = the fold-v count tables, the fold-v window models and the fold-v cx lift tables. Outside F a
request has both (HGB: logits bagged over versions; M4: one forward on the version mean); inside F only the other fold's.
"""
import numpy as np

from diagnostics.flowsim.engine import L, X, P
from diagnostics.flowsim import pbc_stats as PS
from diagnostics.flowsim import jmh_core as C

NW = 8
PBC_COLS = PS.BASE + PS.EXTC                 # pbc-E's columns (b3 off for pbc-E: f1..f9 are zero there, dropped)
PBC_IDX = [PS.CI[c] for c in PBC_COLS]
ZN = [f'z_{w}' for w in PS.WN]
RANKN = ['rank_last', 'rank_prev', 'rank_mean']
POSN = ['pos_a', 'pos_loga', 'pos_m']
SETN = ['pi_rank_layer', 'pi_sum_m8', 'pi_share8', 'pi_gap8', 'pi_others']
CXN = ['cx_w', 'cx_x1', 'cx_x2', 'ch_cum', 'ch_lay', 'ch_tok']
COLS_M2NR = PBC_COLS + ['bucket'] + ZN + POSN
COLS_M2 = COLS_M2NR + RANKN
COLS_M3R = COLS_M2 + SETN + CXN
HGB_COLS = {'M2nr': COLS_M2NR, 'M2': COLS_M2, 'M3r': COLS_M3R}
# M4 per-expert routing features (29) + resident flag + cap (added by the caller) ; context (8)
M4_HIST = ['b1', 'b2', 'cnt8', 'ew', 'rate', 'ldelta']
M4_COLS = ZN + [f'bk{b}' for b in range(5)] + M4_HIST + RANKN + ['cx_w', 'cx_x1', 'cx_x2', 'pf0'] + POSN
NF4 = len(M4_COLS)                           # 29
NF4X = NF4 + 2                               # + resident flag, cap / 1000
NCTX = 8                                     # a/128, ch_cum, ch_lay, ch_tok, sum pi - 8, nres/16, nres(m-1)/16, nres(m+1)/16
NNB = 24                                     # neighbour experts: S_{a,m-1}, S_{a,m-2}, S_{a-1,m}
SHRINK = 16.


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def setup():
    from diagnostics.flowsim import pbc_erd as PE
    st = PE.setup()
    return {v: PS.load_tab(st['dirs'][v]) for v in ('A', 'B')}


def masks(r):
    return PS.masks(r)


# ── cx lift tables ──
def lift_counts(routes_list):
    """counts over decode tokens of a list of routings [T, L, 8]: c[L, X], N; within-token joint (m-1, m); cross-token
    joints (m-1 at t -> m at t+1) and (m-2 at t -> m at t+1); marginals for the pairs"""
    c = np.zeros((L, X))
    N = 0
    JW = np.zeros((L, X, X))
    J1 = np.zeros((L, X, X))
    J2 = np.zeros((L, X, X))
    c0 = np.zeros((L, X))                    # marginal at t of pairs (t, t+1)
    c1 = np.zeros((L, X))                    # marginal at t+1 of pairs
    Np = 0
    for r in routes_list:
        M = PS.masks(r).astype(np.float64)   # [T, L, X]
        T = M.shape[0]
        c += M.sum(0)
        N += T
        JW[1:] += np.einsum('tma,tmb->mab', M[:, :-1], M[:, 1:])
        if T > 1:
            J1[1:] += np.einsum('tma,tmb->mab', M[:-1, :-1], M[1:, 1:])
            J2[2:] += np.einsum('tma,tmb->mab', M[:-1, :-2], M[1:, 2:])
            c0 += M[:-1].sum(0)
            c1 += M[1:].sum(0)
            Np += T - 1
    return dict(c=c, N=N, JW=JW, J1=J1, J2=J2, c0=c0, c1=c1, Np=Np)


def lift_from_counts(k):
    """log((J + s) / (E + s)), E = marginal product / N (independence); float32 [3, L, X, X]: within (m-1 -> m), x1
    (m-1 at t -> m at t+1), x2 (m-2 at t -> m at t+1)"""
    out = np.zeros((3, L, X, X), np.float32)
    N, Np = max(k['N'], 1), max(k['Np'], 1)
    EW = k['c'][:-1, :, None] * k['c'][1:, None, :] / N
    out[0, 1:] = np.log((k['JW'][1:] + SHRINK) / (EW + SHRINK))
    E1 = k['c0'][:-1, :, None] * k['c1'][1:, None, :] / Np
    out[1, 1:] = np.log((k['J1'][1:] + SHRINK) / (E1 + SHRINK))
    E2 = k['c0'][:-2, :, None] * k['c1'][2:, None, :] / Np
    out[2, 2:] = np.log((k['J2'][2:] + SHRINK) / (E2 + SHRINK))
    return out


# ── per-anchor features ──
class RankHist:
    def __init__(self):
        self.last = np.full(P, 8., np.float64)
        self.prev = np.full(P, 8., np.float64)
        self.sum = np.zeros(P)
        self.n = np.zeros(P)

    def advance(self, ra):
        rk = np.full(P, -1, np.int64)
        pg = (np.arange(L)[:, None] * X + ra.astype(np.int64))      # [L, 8]
        for k in range(ra.shape[1] - 1, -1, -1):                     # first occurrence wins
            rk[pg[:, k]] = k
        u = rk >= 0
        self.prev = np.where(u, self.last, self.prev)
        self.last = np.where(u, rk, self.last)
        self.sum += np.where(u, rk, 0)
        self.n += u

    def feats(self):
        mean = np.where(self.n > 0, self.sum / np.maximum(self.n, 1), 8.)
        return np.stack([self.last, self.prev, mean], 1)


def layer_set_feats(pi):
    """per-layer competition of pi [P] -> [P, 5]"""
    pl = pi.reshape(L, X)
    o = np.argsort(-pl, axis=1, kind='stable')
    rk = np.empty((L, X))
    np.put_along_axis(rk, o, np.arange(X, dtype=np.float64)[None, :].repeat(L, 0), axis=1)
    s = pl.sum(1, keepdims=True)
    p8 = np.take_along_axis(pl, o[:, 7:8], axis=1)
    f = np.stack([rk / X, np.broadcast_to(s - 8, pl.shape), 8 * pl / np.maximum(s, 1e-9), pl - p8,
                  np.broadcast_to(s, pl.shape) - pl], -1)
    return f.reshape(P, 5)


def cx_feats(lift, sa):
    """lift [3, L, X, X]; sa = S_a [L, 8] (None for a = -1) -> [P, 3]"""
    out = np.zeros((L, X, 3))
    if sa is None:
        return out.reshape(P, 3)
    s = sa.astype(np.int64)
    out[1:, :, 0] = lift[0, np.arange(1, L)[:, None], s[:-1], :].mean(1)
    out[1:, :, 1] = lift[1, np.arange(1, L)[:, None], s[:-1], :].mean(1)
    out[2:, :, 2] = lift[2, np.arange(2, L)[:, None], s[:-2], :].mean(1)
    return out.reshape(P, 3)


def churn(sa, sp, spp):
    """[L, 3]: cumulative overlap of S_a with S_{a-1} through layer m / 8(m+1), the layer's overlap / 8, the full
    overlap of S_{a-1} with S_{a-2} / 8L"""
    out = np.zeros((L, 3))
    if sa is None or sp is None:
        return out
    ov = np.array([np.intersect1d(sa[m], sp[m]).size for m in range(L)], np.float64)
    out[:, 0] = np.cumsum(ov) / (8 * (np.arange(L) + 1))
    out[:, 1] = ov / 8
    if spp is not None:
        out[:, 2] = sum(np.intersect1d(sp[m], spp[m]).size for m in range(L)) / (8. * L)
    return out


def zwin(F, bk, v):
    """the 8 pbc-E window logits of fold v's models on fold-v features; missing (bucket without a model) -> window 0"""
    z = np.full((NW, P), np.nan)
    for b in np.unique(bk):
        sel = np.flatnonzero(bk == b)
        for wi in range(NW):
            m = PS.WT.get(PS.wkey('main', v, int(b), wi, 'pbcE'))
            if m is not None:
                z[wi, sel] = PS.apply_model(m, F[sel], None, b)
    if np.isnan(z[0]).any():
        raise RuntimeError('pbcE window 0 missing for a bucket')
    return np.where(np.isnan(z), z[0][None, :], z)


def walk_feats(r, pc, plen, vers, lifts, tabs=None, want_pbc=True):
    """yields (j, d) for j = 0 .. T (row j = anchor j - 1). d: bk [P]; z {v: [8, P]}; zbag [8, P] (pbc_stats.bag_logit
    when both versions; the single version otherwise); F {v: [P, 47]} (if want_pbc); rank [P, 3]; pos [P, 3];
    churn [L, 3]; set {v: [P, 5]}; cx {v: [P, 3]}; sa (S_a or None)"""
    tabs = tabs or setup()
    pfs = {v: PS.pf0_of(pc, plen, tabs[v]) for v in vers}
    M = PS.masks(r)
    T = M.shape[0]
    rh = RankHist()
    hist = [None, None]                       # S_{a-1}, S_{a-2}

    def one(a, H, sa):
        d = dict(a=a, sa=sa)
        Fs, bk = {}, None
        for v in vers:
            Fs[v], bk = PS.anchor_feats(a, H, sa, tabs[v], pfs[v], True, False)
        d['bk'] = bk
        d['z'] = {v: zwin(Fs[v], bk, v) for v in vers}
        if len(vers) == 2:
            zb = np.stack([PS.bag_logit('main', 'pbcE', wi, Fs['A'], Fs['B'], bk) for wi in range(NW)])
            zb = np.where(np.isnan(zb), zb[0][None, :], zb)
        else:
            zb = d['z'][vers[0]]
        d['zbag'] = zb
        if want_pbc:
            d['F'] = Fs
        d['rank'] = rh.feats()
        aa = float(a)
        d['pos'] = np.stack([np.full(P, aa / 128.), np.full(P, np.log(aa + 2.)), (np.arange(P) // X) / L], 1)
        d['churn'] = churn(sa, hist[0], hist[1])
        d['set'] = {v: layer_set_feats(sig(d['z'][v][0])) for v in vers}
        d['cx'] = {v: cx_feats(lifts[v], sa) for v in vers}
        return d
    yield 0, one(-1, PS.Hist(), None)
    for a, H, sa, _, _, _ in PS.walk(M, r, T - 1):
        rh.advance(r[a])
        yield a + 1, one(a, H, sa)
        hist = [sa, hist[0]]


def hgb_matrix(d, v, kind):
    """[P, ncol] float32 feature matrix of one version for model kind in HGB_COLS"""
    F = d['F'][v][:, PBC_IDX]
    parts = [F, d['bk'][:, None].astype(np.float64), d['z'][v].T, d['pos']]
    if kind in ('M2', 'M3r'):
        parts.append(d['rank'])
    if kind == 'M3r':
        ch = np.repeat(d['churn'], X, 0)
        parts += [d['set'][v], d['cx'][v], ch]
    out = np.concatenate([np.asarray(p, np.float64) for p in parts], 1).astype(np.float32)
    assert out.shape[1] == len(HGB_COLS[kind]), (kind, out.shape)
    if not np.isfinite(out).all():
        raise RuntimeError(f'non-finite feature in {kind}')
    return out


def m4_feats(d, vers):
    """[P, 29] float32 per-expert routing features of M4 (version mean of the version-dependent parts) and the per-page
    'pi sum' context part [L] (sum of pi - 8) and churn [L, 3]"""
    zm = np.mean([d['z'][v] for v in vers], 0)                    # [8, P]
    Fm = np.mean([d['F'][v] for v in vers], 0)
    cxm = np.mean([d['cx'][v] for v in vers], 0)
    bk1 = np.zeros((P, 5))
    bk1[np.arange(P), d['bk'].astype(np.int64)] = 1
    hist = Fm[:, [PS.CI[c] for c in M4_HIST]].astype(np.float64).copy()
    hist[:, 2] /= 8.
    out = np.concatenate([zm.T, bk1, hist, d['rank'] / 8., cxm, Fm[:, [PS.CI['pf0']]], d['pos']], 1).astype(np.float32)
    assert out.shape[1] == NF4
    pis = np.mean([sig(d['z'][v][0]) for v in vers], 0).reshape(L, X).sum(1) - 8
    return out, pis.astype(np.float32), d['churn'].astype(np.float32)


class RouteTable:
    """M4's routing-only inputs of one request: per-expert [T + 1, P, 29], pi-sum context [T + 1, L], churn [T + 1, L, 3],
    the routing r (for neighbour sets). Built by walk_feats; used in the simulator (jmh hook) and offline."""

    def __init__(self, r, pc, plen, vers, lifts, tabs=None):
        T = r.shape[0]
        self.r = np.asarray(r)
        self.T = T
        self.f = np.zeros((T + 1, P, NF4), np.float32)
        self.pis = np.zeros((T + 1, L), np.float32)
        self.ch = np.zeros((T + 1, L, 3), np.float32)
        for j, d in walk_feats(r, pc, plen, vers, lifts, tabs):
            self.f[j], self.pis[j], self.ch[j] = m4_feats(d, vers)

    def neighbours(self, j, m):
        """[24] page ids (-1 = absent) of S_{a,m-1}, S_{a,m-2} (row j) and S_{a-1,m} (row j - 1), and their rows"""
        a = j - 1
        pg = np.full(NNB, -1, np.int64)
        rw = np.zeros(NNB, np.int64)
        if a >= 0 and m >= 1:
            pg[0:8] = (m - 1) * X + self.r[a, m - 1].astype(np.int64)
            rw[0:8] = j
        if a >= 0 and m >= 2:
            pg[8:16] = (m - 2) * X + self.r[a, m - 2].astype(np.int64)
            rw[8:16] = j
        if a >= 1:
            pg[16:24] = m * X + self.r[a - 1, m].astype(np.int64)
            rw[16:24] = j - 1
        return pg, rw

    def nb_feats(self, j, m):
        pg, rw = self.neighbours(j, m)
        ok = pg >= 0
        f = np.zeros((NNB, NF4), np.float32)
        f[ok] = self.f[rw[ok], pg[ok]]
        return f, ok


def m4_inputs(rt, j, m, res_m, nres, cap):
    """(x [128, 31], ctx [8], nb [24, 29], nbm [24]) float32 for row j, layer m; res_m [128] bool resident flags; nres
    [L] resident counts per layer at that moment"""
    x = np.empty((X, NF4X), np.float32)
    x[:, :NF4] = rt.f[j, m * X:(m + 1) * X]
    x[:, NF4] = res_m
    x[:, NF4 + 1] = cap / 1000.
    ctx = np.array([(j - 1) / 128., rt.ch[j, m, 0], rt.ch[j, m, 1], rt.ch[j, m, 2], rt.pis[j, m],
                    nres[m] / 16., (nres[m - 1] if m >= 1 else 0) / 16., (nres[m + 1] if m + 1 < L else 0) / 16.],
                   np.float32)
    nb, nbm = rt.nb_feats(j, m)
    return x, ctx, nb, nbm


# ── M1 (non-learned multi-horizon PbC statistic: hazard-E's S_k from pbc-E's bagged window models) ──
def m1_c(zbag, bk):
    """c [P, 3] from the bagged window logits [8, P]: c_h = 1 - S_h with pbc_erd.hazard_sum's S_1, S_2, S_3"""
    f = sig(zbag)
    lo = np.asarray(bk) <= 2
    s1 = 1 - f[0]
    s2r, s4r = 1 - f[6], 1 - f[7]
    s2 = np.minimum(s2r, s1)
    s4 = np.minimum(s4r, s2)
    t2 = s1 * (1 - f[1])
    t3 = t2 * (1 - f[2])
    S2 = np.where(lo, s2, t2)
    S3 = np.where(lo, np.sqrt(s2 * s4), t3)
    return np.stack([1 - s1, 1 - S2, 1 - S3], 1)


def m1p_c(pi, bk, rank_last, maps, use_rank):
    """M1p (pi-only per bucket) / M1r (pi + rank at last use per bucket): c_h = iso_{h, bucket[, rank]}(pi);
    maps[str(key)] = [knots h1, h2, h3]; the cumulative max over h"""
    out = np.zeros((P, 3))
    keys = bk.astype(np.int64) * 10 + (rank_last.astype(np.int64) if use_rank else 9)
    for kk in np.unique(keys):
        s = keys == kk
        mk = maps.get(str(int(kk))) or maps[str(int(kk) // 10 * 10 + 9)]
        for h in range(3):
            out[s, h] = C.iso_apply((np.asarray(mk[h][0]), np.asarray(mk[h][1])), pi[s])
    return np.maximum.accumulate(out, axis=1)


# ── causality (gate V1-jmh) ──
def causal_check(fn, r, pc, plen, pts, seed=PS.SEED + 77):
    """fn(r) -> array [T + 1, P, ...] (any builder). Perturb tokens > u and token u's layers >= lb; rows j <= u and
    layers < lb of row u + 1 must be bit-identical; the perturbation must show outside the boundary"""
    rng = np.random.default_rng(seed)
    t1 = fn(r)
    res = []
    for u, lb in pts:
        r2 = PS.perturb(r, u, lb, rng)
        t2 = fn(r2)
        same = np.array_equal(t1[:u + 1], t2[:u + 1]) and np.array_equal(t1[u + 1, :lb * X], t2[u + 1, :lb * X])
        moved = lb == L or not np.array_equal(t1[u + 1:], t2[u + 1:])
        res.append(dict(u=int(u), l=int(lb), identical=bool(same), perturbation_visible=bool(moved)))
    return res
