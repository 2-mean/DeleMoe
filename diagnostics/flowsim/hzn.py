# -*- coding: utf-8 -*-
"""hzn - horizon-limited whole-cache oracle (2026-11-09). Additive: run.py attaches
this hook when a row carries the key 'hzn' (as xact / jsel); the engine and xact.py are not edited. It reuses xact.Hook
(the same candidate set, decode-only scope, prefill = the formula, _take_slot counting) and replaces only the victim rule:

  candidates S = every evictable resident page (evkey < INF), in the formula's order (BASE's own key: the P1 protection
  tier T3, erd's E = d0 + L(1-pi)/pi with the multi-lag PbC pi, LRU stamp) - exactly xact R2's set (M all, mask False);
  nu = the page's true next use (jsel_feat.next_use); with 'end' = K: a use in a step > K (position >= (K + 1) L) counts as
  NEVER (the oracle believes the request ends after decode step K);
  KNOWN = D > 0 and nu < NEVER and nu - cur_pos <= D (layers from the current position, as engine erdbel_h<D>);
  if some candidate is not KNOWN: the victim = the FIRST unknown page in the formula's order (the beyond-horizon tier is
  BASE's key exactly, P1 protection included); else: the farthest next use, ties in the formula's order (= R2).

So D = 0 is the formula (= BASE bit for bit) and D >= the request length is xact R2 (= whole-cache Belady, FULL) bit for
bit: with every use known, the unknown pages are exactly the never-used ones, which R2 also evicts first in the formula's
order. Spec: {'D': int >= 0, 'end': None | int >= 1}. Every oracle row is a LOWER BOUND on the true headroom.
"""
import time

import numpy as np

from diagnostics.flowsim import xact as XA
from diagnostics.flowsim import jsel_feat as JF
from diagnostics.flowsim.engine import L, NEVER

KEYS = ('D', 'end')
LOG0 = dict(n=0, demand=0, pfv=0, known_pick=0, unk_pick=0, unk_never=0, unk_post_end=0, unk_beyond=0, t3_pick=0,
            nev=0, free_dec=0, sec=0.)


def parse_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('hzn spec: a dict')
    bad = [f'key {k}' for k in spec if k not in KEYS]
    s = dict(D=None, end=None)
    s.update(spec)
    D, e = s['D'], s['end']
    if not (isinstance(D, int) and not isinstance(D, bool) and D >= 0):
        bad.append(f'D {D!r} (int >= 0)')
    if e is not None and not (isinstance(e, int) and not isinstance(e, bool) and e >= 1):
        bad.append(f'end {e!r} (None or int >= 1)')
    if bad:
        raise ValueError('hzn spec: ' + '; '.join(bad))
    return s


def refusals(sim, cfg, s):
    """xact's refusals for its R2 spec (M all, mask False, no bp / pf) plus: not together with xact or jsel"""
    bad = XA.refusals(sim, cfg, XA.parse_spec({}))
    if 'xact' in cfg:
        bad.append('hzn and xact on one row')
    return bad


class Hook(XA.Hook):
    def __init__(self, sim, s):
        super().__init__(sim, XA.parse_spec({}))
        self.D, self.end = int(s['D']), s['end']
        self.hs = dict(s)
        self.lg = dict(LOG0)

    def install(self):
        sim = self.sim
        sim._victim = self
        sim._take_slot = self.take_slot
        sim.hzn_hook = self
        return self

    def __call__(self, x):
        sim = self.sim
        self.dec = None
        if not self.active():
            return self.v0(x)
        t0 = time.perf_counter()
        S = self.cands()
        if S.size == 0:                       # nothing evictable: the engine's own path (its assertion)
            return self.v0(x)
        tnu = JF.next_use(sim, S)             # true next use
        nu = tnu if self.end is None else np.where(tnu >= (self.end + 1) * L, NEVER, tnu)
        if self.D > 0:
            known = (nu < NEVER) & (nu - sim.cur_pos <= self.D)
        else:
            known = np.zeros(S.size, dtype=bool)
        lg = self.lg
        if known.all():
            j = int(np.argmax(nu))            # farthest next use, first maximum = the formula's order among ties
            lg['known_pick'] += 1
        else:
            j = int(np.argmin(known))         # first unknown page in the formula's order
            lg['unk_pick'] += 1
            tj = int(tnu[j])
            if tj >= NEVER:
                lg['unk_never'] += 1
            elif self.end is not None and tj >= (self.end + 1) * L:
                lg['unk_post_end'] += 1
            else:
                lg['unk_beyond'] += 1
        v = int(S[j])
        self.dec = (int(x.p), v, int(nu[j]), int(x.tpos))
        lg['n'] += 1
        lg['demand' if x.q == 'demand' else 'pfv'] += 1
        lg['t3_pick'] += int(sim.evkey[v] >= JF.T3KEY)
        lg['nev'] += int(tnu[j] >= NEVER)
        lg['sec'] += time.perf_counter() - t0
        return v

    def provenance(self):
        return dict(spec=dict(self.hs), log=dict(self.lg))


def attach(sim, spec, cfg, req_i=None):
    s = parse_spec(spec)
    bad = refusals(sim, cfg, s)
    if bad:
        raise ValueError('hzn: refused: ' + '; '.join(bad))
    return Hook(sim, s).install()


def provenance(sim):
    return sim.hzn_hook.provenance()
