# -*- coding: utf-8 -*-
"""jmh in-sim model scoring (2026-11-09; design D§4, D§7). ONE function per model scores a (row, layer) pass from the
cache state; the simulator hook calls it at each decode layer pass, and the offline code calls it with the residency of a
dump (BASE path for calibration / offline tables; model path for DAgger). numpy only (sim venv).

  M3 (stacked cache context, per cap): inputs per hot page = M3r's 4 class logits (float32 table) + 6 cache-context
     features: residents in layer m, own resident flag, share of the layer's residents with a larger M3r c1, sum of M3r c1
     over the layer's residents, residents in layers m - 1 and m + 1. Non-hot pages keep M3r's c.
  M4 / M4p / M4n: jmh_net.np_forward over the layer's 128 experts (attention keys = hot experts).
hot = resident at that moment or used in the anchor token (row j's anchor a = j - 1).
"""
import numpy as np

from diagnostics.flowsim.engine import L, X, P
from diagnostics.flowsim import jmh_core as C

STACK_COLS = ['l0', 'l1', 'l2', 'l3', 'nres', 'own', 'c1_rank_res', 'c1_sum_res', 'nres_m1', 'nres_p1']


def m3_feats(lgt, m3rc, res, nres, m):
    """[128, 10] float64 stacker inputs (all 128 pages of the layer)"""
    c1 = np.asarray(m3rc, np.float64)[:, 0]
    r = np.asarray(res, bool)
    n = float(r.sum())
    rc = np.sort(c1[r])
    larger = (rc.size - np.searchsorted(rc, c1, side='right')) / max(n, 1.)
    f = np.empty((X, 10))
    f[:, :4] = np.asarray(lgt, np.float64)
    f[:, 4] = nres[m]
    f[:, 5] = r
    f[:, 6] = larger
    f[:, 7] = rc.sum()
    f[:, 8] = nres[m - 1] if m >= 1 else 0
    f[:, 9] = nres[m + 1] if m + 1 < L else 0
    return f


def m3_layer(stk, lgt, m3rc, res, nres, m, hot):
    """c [128, 3]; only the hot rows are scored (the others are returned as M3r's c)"""
    out = np.asarray(m3rc, np.float64).copy()
    h = np.flatnonzero(hot)
    if h.size:
        f = m3_feats(lgt, m3rc, res, nres, m)[h]
        out[h] = C.c_from_logits(C.gb_raw(stk, f))
    return out


def m4_layer(W, arch, rt, j, m, res, nres, cap, hot):
    from diagnostics.flowsim import jmh_feat as JF
    from diagnostics.flowsim import jmh_net as JN
    x, ctx, nb, nbm = JF.m4_inputs(rt, j, m, res, nres, cap)
    return C.c_from_logits(JN.np_forward(W, arch, x, ctx, nb, nbm, hot))


def m4_logits(W, arch, rt, j, m, res, nres, cap, hot):
    from diagnostics.flowsim import jmh_feat as JF
    from diagnostics.flowsim import jmh_net as JN
    x, ctx, nb, nbm = JF.m4_inputs(rt, j, m, res, nres, cap)
    return JN.np_forward(W, arch, x, ctx, nb, nbm, hot)


def passes_from_dump(dump, routes):
    """yields (j, m, res [128], nres [L], hot [128]) for row 0 (decode-start residency) and every decode pass (t, m)
    -> row t + 1, from a dump (load_dump output)"""
    res0, res, cnt = dump[0], dump[1], dump[2]
    T = res.shape[0]
    n0 = res0.reshape(L, X).sum(1)
    for m in range(L):
        r = res0[m * X:(m + 1) * X]
        yield 0, m, r, n0, r.copy()
    for t in range(T):
        for m in range(L):
            r = res[t, m]
            used = np.zeros(X, bool)
            used[np.asarray(routes[t, m], np.int64)] = True
            yield t + 1, m, r, cnt[t, m].astype(np.int64), r | used


def offline_table(model, dump, routes, src):
    """raw c [T + 1, P, 3] of an in-sim model on the residency of a dump (the path that dump recorded).
    src: dict(stk=, lgt=, m3rc=) for M3; dict(W=, arch=, rt=, cap=) for M4*"""
    T = routes.shape[0]
    if model == 'M3':
        Q = np.asarray(src['m3rc'], np.float64).copy()
    else:
        Q = np.zeros((T + 1, P, 3))
    for j, m, res, nres, hot in passes_from_dump(dump, routes):
        sl = slice(m * X, (m + 1) * X)
        if model == 'M3':
            Q[j, sl] = m3_layer(src['stk'], src['lgt'][j, sl], src['m3rc'][j, sl], res, nres, m, hot)
        else:
            Q[j, sl] = m4_layer(src['W'], src['arch'], src['rt'], j, m, res, nres, src['cap'], hot)
    return Q


def hot_rows(dump, routes):
    """hot [T + 1, P] bool and resident [T + 1, P] bool at each row's pass (row 0: decode start)"""
    T = routes.shape[0]
    hot = np.zeros((T + 1, P), bool)
    resm = np.zeros((T + 1, P), bool)
    for j, m, res, _, h in passes_from_dump(dump, routes):
        hot[j, m * X:(m + 1) * X] = h
        resm[j, m * X:(m + 1) * X] = res
    return hot, resm
