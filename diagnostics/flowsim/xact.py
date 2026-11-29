# -*- coding: utf-8 -*-
"""xact - widened-action oracle ladder (2026-11-09). Additive: run.py attaches this hook when a row carries the key 'xact' (as jsel); the
engine is not edited. The hook replaces methods on the Sim INSTANCE only:
  _victim     the oracle victim (Belady over a candidate set, first maximum of the true next use)
  _post_key   (bp only) the engine's bypass question, answered by the oracle: stage iff the incoming page's next use
              AFTER this use is later than the oracle victim's next use (classic Belady with bypass)
  _age_of     (pf only) the engine's pf_guard question, answered by the oracle: do not start a speculative copy whose
              page's next use is not earlier than its victim's next use
  _take_slot  counting only (decode admissions that needed no victim); calls the engine's own method
Engine call sites (frozen by test_xact): _victim 3 (admit 'better' path, cache path, pf_buffer path; the first and the
last are refused here), _post_key 1, _age_of 1, _take_slot 2 (cache path; pf_buffer path, refused). The hook stores
its last decision (page, victim, victim's next use, target position) and the two questions are asked right after the
_victim call of the same copy (engine.py _start_next), so they refer to that decision.

Spec (dict; every key optional, defaults in brackets):
  M      'all' | int ['all']        candidates: every evictable page (evkey < INF) or the formula's first M
  mask   bool [False]               P1-named pages (tier T3) excluded (jsel_feat.shortlist; jsel's ORACLE does this)
  phase  'decode' | 'all' ['decode'] oracle on decode victims only (prefill = the formula) or on every victim (parity)
  tie    'formula' | 'stamp' ['formula']  among equal next uses: the formula's order (jsel) or the oldest stamp (engine)
  bp     bool [False]               oracle bypass (needs cfg bypass > 0; cfg bypass > 0 needs bp)
  pf     None | 'oracle' [None]     oracle choice whether to start a P1 copy (needs cfg pf_guard 0)
Every oracle row is a LOWER BOUND on the true headroom (Belady is not time-optimal with prefetch and a shared link).
"""
import time

import numpy as np

from diagnostics.flowsim.engine import INF, NEVER, P
from diagnostics.flowsim import jsel_feat as JF

BIG = 10 ** 9
KEYS = ('M', 'mask', 'phase', 'tie', 'bp', 'pf')
LOG0 = dict(n=0, demand=0, pfv=0, t3_pick=0, nev=0, bp_want=0, bp_full=0, bp_yes=0, pf_drop=0, pf_keep=0,
            pf_drop_true=0, pf_keep_false=0, free_dec=0, sec=0.)


def parse_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('xact spec: a dict')
    bad = [k for k in spec if k not in KEYS]
    s = dict(M='all', mask=False, phase='decode', tie='formula', bp=False, pf=None)
    s.update(spec)
    if not (s['M'] == 'all' or (isinstance(s['M'], int) and not isinstance(s['M'], bool) and s['M'] >= 1)):
        bad.append(f"M {s['M']!r}")
    for k in ('mask', 'bp'):
        if not isinstance(s[k], bool):
            bad.append(f'{k} must be a bool')
    if s['phase'] not in ('decode', 'all'):
        bad.append(f"phase {s['phase']!r}")
    if s['tie'] not in ('formula', 'stamp'):
        bad.append(f"tie {s['tie']!r}")
    if s['pf'] not in (None, 'oracle'):
        bad.append(f"pf {s['pf']!r}")
    if bad:
        raise ValueError('xact spec: ' + '; '.join(str(b) for b in bad))
    return s


def refusals(sim, cfg, s):
    """the settings the hook is valid for (design section 6, review defects 1-2)"""
    from diagnostics.flowsim.stats import PassStats
    bad = []
    if 'jsel' in cfg:
        bad.append('jsel and xact on one row')
    if sim.policy != 'erd':
        bad.append(f'policy {sim.policy} (erd only)')
    if sim.pf_victim != 'policy':
        bad.append(f'pf_victim {sim.pf_victim} (policy only: one victim function for demand and prefetch copies)')
    if sim.partition or sim.ndev > 1 or sim.pf_buf:
        bad.append('partition / several GPUs / pf_buffer')
    if sim.hyb or sim.p2 or sim.p3 or sim.fifo or sim.nv or sim.pi_src is not None:
        bad.append('hybrid / p2 / p3 / fifo / nvme / pi_src')
    if sim.eb_h is not None or sim.bel_h:
        bad.append('erdbel / belady_h')
    if sim.pf_guard:
        bad.append('cfg pf_guard must be 0 (the hook owns the pf_guard path)')
    if s['bp'] != (sim.bypass > 0):
        bad.append('bp needs cfg bypass > 0 and cfg bypass > 0 needs bp (no formula bypass in an xact row)')
    if (s['pf'] or s['mask']) and not (sim.p1 and sim.p1_tier):
        bad.append('pf / mask need P1 with its T3 tier')
    if sim.hook is None or not isinstance(sim.stats_model, PassStats):
        bad.append('PassStats (per-layer PbC pi) only')
    if 'batch' in cfg or cfg.get('warm_prev') or 'pi_affine' in cfg or cfg.get('admit') or cfg.get('trace'):
        bad.append('batch / warm_prev / pi_affine / admit / trace')
    return bad


def nu_after(sim, p):
    """FUTURE: position of page p's next use AFTER its current one (engine belady _post_key's nx = ptr + 1)"""
    nx = int(sim.ptr[p]) + 1
    return int(sim.r.use_pos[nx]) if nx < sim.r.use_end[p] else int(NEVER)


class Hook:
    def __init__(self, sim, s):
        self.sim, self.s = sim, dict(s)
        self.M = P if s['M'] == 'all' else int(s['M'])
        self.mask, self.phase, self.tie, self.bp, self.pf = s['mask'], s['phase'], s['tie'], s['bp'], s['pf']
        self.v0 = sim._victim
        self.ts0 = sim._take_slot
        self.dec = None                       # (page, victim, victim's next use, target position) of the last decision
        self.lg = dict(LOG0)

    def install(self):
        sim = self.sim
        sim._victim = self
        sim._take_slot = self.take_slot
        if self.bp:
            sim._post_key = self.post_key
        if self.pf:
            sim.pf_guard = 1                  # the engine asks _age_of(v) <= 1 -> the hook answers 0 (drop) or BIG
            sim._age_of = self.age_of
        sim.xact_hook = self
        return self

    def active(self):
        return self.phase == 'all' or self.sim.cur_step >= 1

    def cands(self):
        sim = self.sim
        if self.mask:
            return JF.shortlist(sim, self.M)[0]
        ek = sim.evkey
        ev = np.flatnonzero(ek < INF)
        o = np.argsort(ek[ev], kind='stable')
        return ev[o][:self.M]

    def __call__(self, x):
        sim = self.sim
        self.dec = None
        if not self.active():
            return self.v0(x)
        t0 = time.perf_counter()
        S = self.cands()
        if S.size == 0:                       # nothing evictable: the engine's own path (its assertion)
            return self.v0(x)
        nu = JF.next_use(sim, S)
        if self.tie == 'formula':
            j = int(np.argmax(nu))            # first maximum = the formula's order among ties
        else:
            w = np.flatnonzero(nu == nu.max())
            j = int(w[np.argmin(sim.stamp[S[w]])])
        v, nuv = int(S[j]), int(nu[j])
        self.dec = (int(x.p), v, nuv, int(x.tpos))
        lg = self.lg
        lg['n'] += 1
        lg['demand' if x.q == 'demand' else 'pfv'] += 1
        lg['t3_pick'] += int(sim.evkey[v] >= JF.T3KEY)
        lg['nev'] += int(nuv >= NEVER)
        if self.bp and x.q == 'demand':
            want = nu_after(sim, x.p) > nuv
            lg['bp_want'] += int(want)
            lg['bp_full'] += int(want and sim.stage_used >= sim.bypass)
        lg['sec'] += time.perf_counter() - t0
        return v

    def post_key(self, p):
        d = self.dec
        if not self.active() or d is None or d[0] != p:
            return INF                        # never staged (prefill: no bypass in any xact row)
        if nu_after(self.sim, p) > d[2]:
            self.lg['bp_yes'] += 1
            return -1                         # -1 < evkey[v]: the engine stages the copy
        return INF

    def age_of(self, v):
        d = self.dec
        if not self.active() or d is None or d[1] != v:
            return BIG
        nup = int(JF.next_use(self.sim, np.array([d[0]]))[0])
        if nup >= d[2]:
            self.lg['pf_drop'] += 1
            self.lg['pf_drop_true'] += int(nup == d[3])      # a copy whose page IS used at its target position
            return 0
        self.lg['pf_keep'] += 1
        self.lg['pf_keep_false'] += int(nup != d[3])         # kept although its page is not used at its target
        return BIG

    def take_slot(self, p):
        d = self.dec
        if self.active() and (d is None or d[0] != p):
            self.lg['free_dec'] += 1          # an admission that needed no victim (a free slot)
        self.dec = None
        return self.ts0(p)

    def provenance(self):
        return dict(spec=dict(self.s), log=dict(self.lg))


def attach(sim, spec, cfg, req_i=None):
    s = parse_spec(spec)
    bad = refusals(sim, cfg, s)
    if bad:
        raise ValueError('xact: refused: ' + '; '.join(bad))
    return Hook(sim, s).install()


def provenance(sim):
    return sim.xact_hook.provenance()
