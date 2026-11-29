# -*- coding: utf-8 -*-
"""jsel features (2026-11-07). ONE function per quantity, used by the state
collector AND the victim hook (jsel.py), so training inputs and live inputs are the same float32 values.

Strictly causal: only what the engine holds at the decision (pi it holds now, its key, stamps, past uses ptr - 1,
last_tok, P1 names, copies, queues). The true next use (r.use_pos[ptr]) appears ONLY in next_use(), which feeds labels
and logging, never a feature or a decision of a learned row.

Per candidate (NI = 20; 15 own + 5 global scalars broadcast to every candidate):
  0 logit pi (pi clipped [1e-3, 1 - 1e-6])        1 log(1 + E), E = (BASE_MAX - base) / 100 (the formula's key)
  2 d0 / L (0 -> L: the current layer counts as L layers away; column 3 flags it while its routing is not seen)
  3 page of the current layer whose routing is not seen yet
  4 log(1 + layers since last use) (never: log(1 + 4 L 128))
  5 never used   6 used by the prompt only so far   7 log(1 + uses so far)
  8 used in the current decode token   9 last decode use = previous token
  10 min(tokens since last decode use, 8) / 8 (never in decode: 1)
  11 prefetched, not used yet   12 log max(q, Q_FLOOR) (calibration prior; Amendment 2: q = 0 for pages no calibration
     request uses in decode -> floored at half the smallest positive q, 0.5 / (256 x 128))
  13 layer / L   14 log(1 + clock - stamp) (LRU age)
  15 demand eviction   16 live demand queue / 8   17 live prefetch queue / 8   18 current layer / L   19 current layer gated
Pooled resident context (NC = 8; 'tog' and 'sepctx' only): shares of residents with d0 <= 8, used this token, used
previous token; mean and sd of residents' logit pi; share P1-named; locked / cap; mean log(1 + LRU age).
"""
import math

import numpy as np

from diagnostics.flowsim.engine import L, X, P, INF, NEVER, T3, SHIFT, BASE_MAX

NI, NC = 20, 8
T3KEY = T3 << SHIFT                      # evkey >= T3KEY: P1-named (tier T3)
NEVER_AGE = float(np.log1p(4 * L * 128))
Q_FLOOR = 0.5 / (256 * 128)              # Amendment 2 (2026-11-07): prior q = 0 -> log q = -inf; floor it
NAMES = ('logit_pi', 'logE', 'd0', 'cur_ungated', 'since_use', 'never_used', 'prompt_only', 'log_uses',
         'used_this_tok', 'used_prev_tok', 'tok_since', 'pf_unused', 'log_q', 'layer', 'lru_age',
         'demand', 'dq', 'pq', 'cur_layer', 'cur_gated')
CNAMES = ('d0_le8', 'used_this', 'used_prev', 'pi_mean', 'pi_sd', 'p1_share', 'locked', 'age_mean')


def shortlist(sim, M):
    """(S, ev): S = the M evictable pages first in the formula's eviction order, P1-named pages masked unless every
    evictable page is P1-named (then those, in order); S[0] = argmin evkey = the engine's victim. ev = every evictable
    page (for logging). Evkeys are unique (stamps), so the order is deterministic."""
    ek = sim.evkey
    ev = np.flatnonzero(ek < INF)
    if ev.size == 0:
        return ev, ev
    eke = ek[ev]
    ok = eke < T3KEY
    cand, ekc = (ev[ok], eke[ok]) if ok.any() else (ev, eke)
    m = min(int(M), cand.size)
    if m < cand.size:
        part = np.argpartition(ekc, m - 1)[:m]
        cand, ekc = cand[part], ekc[part]
    o = np.argsort(ekc, kind='stable')
    return cand[o], ev


def next_use(sim, idx):
    """FUTURE (labels / logging only): position of the next use of each page in the request, NEVER if none"""
    ptr = sim.ptr[idx]
    up = sim.r.use_pos
    return np.where(ptr < sim.r.use_end[idx], up[np.minimum(ptr, up.size - 1)], NEVER)


def live_queues(sim):
    ln = sim.lanes[0]
    dq = sum(1 for x in ln.demand if x.state in ('queued', 'paused') and x.q == 'demand')
    pq = sum(1 for it in ln.pf if it[-1].state in ('queued', 'paused') and it[-1].q != 'demand')
    return dq, pq


def cand_feats(sim, idx, x, q):
    """float32 [len(idx), NI]; x = the Xfer the slot is for (demand flag); q = the calibration prior (stats.q)"""
    idx = np.asarray(idx, np.int64)
    n = idx.size
    F = np.empty((n, NI), np.float32)
    cl = sim.cur_pos % L
    lay = idx // X
    d0 = (lay - cl) % L
    d0[d0 == 0] = L
    pi = np.clip(sim.pi[idx], 1e-3, 1 - 1e-6)
    F[:, 0] = np.log(pi) - np.log1p(-pi)
    F[:, 1] = np.log1p((BASE_MAX - sim.base[idx]) / 100.)
    F[:, 2] = d0 / L
    F[:, 3] = (lay == cl) & (not sim.cur_gated)
    ptr = sim.ptr[idx]
    st = sim.r.use_start[idx]
    used = ptr > st
    lastpos = np.where(used, sim.r.use_pos[np.maximum(ptr - 1, 0)], -1)        # past use (ptr - 1): causal
    F[:, 4] = np.where(used, np.log1p(np.maximum(sim.cur_pos - lastpos, 0)), NEVER_AGE)
    lt = sim.last_tok[idx]
    F[:, 5] = ~used
    F[:, 6] = (lt < 1) & used
    F[:, 7] = np.log1p(ptr - st)
    s = sim.cur_step
    F[:, 8] = lt == s
    F[:, 9] = lt == s - 1
    F[:, 10] = np.where(lt >= 1, np.minimum(s - lt, 8), 8) / 8.
    cx = sim.copy_x
    F[:, 11] = [(c is not None and c.cls != 'demand' and not c.used) for c in (cx[p] for p in idx.tolist())]
    F[:, 12] = np.log(np.maximum(q[idx], Q_FLOOR))
    F[:, 13] = lay / L
    F[:, 14] = np.log1p(sim.clock - sim.stamp[idx])
    dq, pq = live_queues(sim)
    F[:, 15] = x.q == 'demand'
    F[:, 16] = dq / 8.
    F[:, 17] = pq / 8.
    F[:, 18] = cl / L
    F[:, 19] = bool(sim.cur_gated)
    return F


def pooled(sim):
    """float32 [NC]: summaries of every resident page (a gather over the resident set)"""
    res = np.flatnonzero(sim.resident)
    n = max(res.size, 1)
    c = np.zeros(NC, np.float32)
    if res.size == 0:
        return c
    cl = sim.cur_pos % L
    d0 = (res // X - cl) % L
    d0[d0 == 0] = L
    lt = sim.last_tok[res]
    pi = np.clip(sim.pi[res], 1e-3, 1 - 1e-6)
    z = np.log(pi) - np.log1p(-pi)
    c[0] = np.count_nonzero(d0 <= 8) / n
    c[1] = np.count_nonzero(lt == sim.cur_step) / n
    c[2] = np.count_nonzero(lt == sim.cur_step - 1) / n
    c[3] = z.mean()
    c[4] = z.std()
    c[5] = np.count_nonzero(sim.p1prot[res]) / n
    c[6] = np.count_nonzero(sim.locked) / max(sim.cap, 1)
    c[7] = np.log1p(sim.clock - sim.stamp[res]).mean()
    return c


def pi_label(sim, idx, nu):
    """FUTURE (diagnostic only): was each page used at the next opportunity of its layer (what pi predicts)?"""
    cl = sim.cur_pos % L
    s = sim.cur_step
    lay = np.asarray(idx) // X
    ahead = (lay > cl) | ((lay == cl) & (not sim.cur_gated))
    nxt = np.where(ahead, s * L + lay, (s + 1) * L + lay)
    return nu == nxt


def finite_check(F):
    return bool(np.isfinite(F).all())


assert len(NAMES) == NI and len(CNAMES) == NC and math.isfinite(NEVER_AGE)
