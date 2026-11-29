# -*- coding: utf-8 -*-
"""jsel (2026-11-07): decode victims chosen by a scorer over a shortlist and a separate selector, and the state collector.

Optional row key cfg['jsel'] (run.py attaches this module only when the key is present: default path unchanged).
attach() replaces the Sim INSTANCE's _victim (the calx pattern; no engine change). With pf_victim 'policy' every victim,
demand and prefetch, is argmin(evkey) inside the engine; the hook takes over DECODE victims only (cur_step >= 1);
prefill victims come from the original method in every row.

spec keys
  scorer  'gate'   -> S[0] (the formula's victim; G0: record-identical to the row without the key)
          'base'   -> the formula's order (at-once rows: BASE-AO8 / BASE-AOT)
          'oracle' -> farthest TRUE next use (reference rows only; reads the future by design)
          'model'  -> the npz pointer network spec['model'] (sha256 spec['model_sha256'] checked)
  mode    'one' (re-score at every eviction) | 'ao8' (8-layer window at once) | 'aot' (token window at once)
          | 'ao8r' (8-layer window, candidate set frozen, survivors re-scored at every eviction)
  M       shortlist size (64; 512 for 'aot')
  sel     'S0' argmax (ties: formula order) | 'S1' defer to S[0] when conf < tau | 'S1R' defer with prob rho
          | 'S2' commit the prefix with c_k >= tau (ao8) | 'S2K' commit a fixed prefix k (ao8) | 'S3' logistic selector
          (Amendment 2: 'deferred' counts only decisions whose argmax differs from S[0], 'disagree' counts those
          decisions; S1R draws only on them, so rho = S1*'s deferred / disagree matches S1*'s override count)
  T       temperature (S1 / S2 / S3; default 1);  g [a, b]: conf = sigmoid(a logit(c1_T) + b) (S1; absent: conf = c1_T)
  tau, rho, k, s3 {w, mu, sd}: selector parameters
  collect {set, split, rate, every, M512}: store training states (jsel_states.py checks them)
Shortlist S = the M evictable pages first in the formula's order, P1-named pages masked (jsel_feat.shortlist).
Logging (reads only; the future is used for logging only): regret = share of evictable residents used later than the
victim; pick in Y (farthest in a fresh 64-shortlist); Belady victim inside the 64; overrides (pick != formula victim) and
those with d0 <= 1; deferrals; scorings (forwards) and scored rows; windows, freezes, exhaustions (re-freezes),
committed prefix, one-by-one decisions after a commitment; hook seconds.
"""
import hashlib
import io
import os
import time
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import L, X, INF, NEVER
from diagnostics.flowsim import jsel_feat as JF
from diagnostics.flowsim import jsel_net as JN

HERE = Path(__file__).resolve().parent
SEED = 20261107
SCORERS = ('gate', 'base', 'oracle', 'model')
MODES = ('one', 'ao8', 'aot', 'ao8r')
SELS = ('S0', 'S1', 'S1R', 'S2', 'S2K', 'S3')
SETCODE = {'train': 1, 'hold': 2, 'inf': 3, 'sel': 4, 'dagger_sep': 5, 'dagger_tog': 6}
M_LOG = 64
_MODELS = {}


def out_dir():
    return Path(os.environ.get('JSEL_OUT', HERE / 'out'))


def model_dir():
    return Path(os.environ.get('JSEL_DIR', out_dir() / 'jsel' / 'models'))


def state_dir():
    return Path(os.environ.get('JSEL_STATES', out_dir() / 'jsel' / 'states'))


def load_model(name, sha):
    p = model_dir() / name
    key = (str(p), sha)
    if key not in _MODELS:
        m = JN.Model(p)
        if m.sha256 != sha:
            raise ValueError(f'jsel: model {p} sha256 {m.sha256[:16]} is not the row\'s {str(sha)[:16]}')
        _MODELS[key] = m
    return _MODELS[key]


def parse_spec(spec):
    s = dict(spec)
    s.setdefault('mode', 'one')
    s.setdefault('sel', 'S0')
    s.setdefault('M', 512 if s['mode'] == 'aot' else 64)
    s.setdefault('T', 1.0)
    bad = []
    if s.get('scorer') not in SCORERS:
        bad.append(f"scorer {s.get('scorer')!r}")
    if s['mode'] not in MODES:
        bad.append(f"mode {s['mode']!r}")
    if s['sel'] not in SELS:
        bad.append(f"sel {s['sel']!r}")
    if not (isinstance(s['M'], int) and s['M'] >= 1):
        bad.append(f"M {s['M']!r}")
    if s['scorer'] == 'model' and not (s.get('model') and s.get('model_sha256')):
        bad.append('model / model_sha256 missing')
    if s['scorer'] != 'model' and s['sel'] != 'S0':
        bad.append('selectors need a model')
    if s['scorer'] == 'gate' and s['mode'] != 'one':
        bad.append('gate is one-by-one')
    if s['sel'] in ('S1', 'S1R', 'S3') and s['mode'] != 'one':
        bad.append(f"{s['sel']} is a one-by-one selector")
    if s['sel'] in ('S2', 'S2K') and s['mode'] != 'ao8':
        bad.append(f"{s['sel']} is an 8-layer at-once selector")
    if s['mode'] == 'ao8r' and s['scorer'] != 'model':
        bad.append('ao8r re-scores with a model')
    if s['sel'] in ('S1', 'S2') and not isinstance(s.get('tau'), (int, float)):
        bad.append('tau missing')
    if s['sel'] == 'S1R' and not (isinstance(s.get('rho'), (int, float)) and 0 <= s['rho'] <= 1):
        bad.append('rho missing / out of [0, 1]')
    if s['sel'] == 'S2K' and not (isinstance(s.get('k'), int) and s['k'] >= 0):
        bad.append('k missing')
    if s['sel'] == 'S3' and not isinstance(s.get('s3'), dict):
        bad.append('s3 weights missing')
    if not (isinstance(s['T'], (int, float)) and s['T'] > 0):
        bad.append('T must be > 0')
    if bad:
        raise ValueError('jsel spec: ' + '; '.join(bad))
    return s


def refusals(sim, cfg):
    from diagnostics.flowsim.stats import PassStats
    bad = []
    if sim.policy != 'erd':
        bad.append(f'policy {sim.policy} (erd only)')
    if sim.pf_victim != 'policy':
        bad.append(f'pf_victim {sim.pf_victim} (policy only: one key picks every victim)')
    if sim.partition or sim.ndev > 1 or sim.pf_buf or sim.pf_guard or sim.bypass:
        bad.append('partition / several GPUs / pf_buffer / pf_guard / bypass')
    if sim.hyb or sim.p2 or sim.p3 or sim.fifo or sim.nv or sim.pi_src is not None:
        bad.append('hybrid / p2 / p3 / fifo / nvme / pi_src')
    if sim.eb_h is not None or sim.bel_h:
        bad.append('erdbel / belady_h')
    if not sim.p1 or not sim.p1_tier:
        bad.append('P1 with its T3 protection is part of every jsel row')
    if sim.hook is None or not isinstance(sim.stats_model, PassStats):
        bad.append('PassStats (per-layer PbC pi) only')
    if 'batch' in cfg or cfg.get('warm_prev') or 'pi_affine' in cfg or cfg.get('admit') or cfg.get('trace'):
        bad.append('batch / warm_prev / pi_affine / admit / trace')
    return bad


def attach(sim, spec, cfg, req_i):
    """install the hook on this Sim instance (decode victims only); returns the Hook"""
    sp = parse_spec(spec)
    bad = refusals(sim, cfg)
    if bad:
        raise ValueError('jsel: refused: ' + '; '.join(bad))
    h = Hook(sim, sp, cfg, req_i)
    sim._victim = h
    sim.jsel_hook = h
    return h


def provenance(sim):
    return sim.jsel_hook.provenance()


class Window:
    __slots__ = ('wid', 'order', 'stamp', 'k', 'n', 'obo', 'alive', 'z')

    def __init__(self):
        self.wid, self.order, self.stamp, self.k, self.n, self.obo, self.alive, self.z = None, None, None, 0, 0, False, None, None


class Hook:
    def __init__(self, sim, sp, cfg, req_i):
        self.sim, self.sp = sim, sp
        self.v0 = sim._victim
        self.q = np.asarray(sim.stats_model.q, np.float64)
        self.model = load_model(sp['model'], sp['model_sha256']) if sp['scorer'] == 'model' else None
        self.mode, self.sel, self.scorer, self.M = sp['mode'], sp['sel'], sp['scorer'], int(sp['M'])
        self.T = float(sp['T'])
        self.g = None if sp.get('g') is None else (float(sp['g'][0]), float(sp['g'][1]))
        self.tau = sp.get('tau')
        self.rng = np.random.default_rng([SEED, 7, int(req_i), int(cfg['cap'])]) if self.sel == 'S1R' else None
        if self.sel == 'S3':
            s3 = sp['s3']
            self.s3 = (np.asarray(s3['w'], np.float64), np.asarray(s3['mu'], np.float64), np.asarray(s3['sd'], np.float64))
        self.W = Window()
        self.lg = dict(n=0, demand=0, pf=0, regret=0., pick_in_Y=0, belady_in_S=0, override=0, override_d0le1=0,
                       deferred=0, disagree=0, q0=0, scorings=0, scored_rows=0, windows=0, freezes=0, refreeze=0,
                       committed=0, after_commit=0, short=0, sec=0.)
        self.col = Collector(sim, sp['collect'], req_i, int(cfg['cap']), cfg.get('split', 'validation'), self.q) \
            if sp.get('collect') else None

    # ── the victim call ──
    def __call__(self, x):
        sim = self.sim
        if sim.cur_step < 1:
            return self.v0(x)
        t0 = time.perf_counter()
        S64, ev = JF.shortlist(sim, M_LOG)
        if ev.size == 0:                      # nothing evictable: the engine's own path (its assertion)
            return self.v0(x)
        if self.col is not None:
            self.col.observe(x, S64, ev)
        if self.mode == 'one':
            S = S64 if self.M == M_LOG else JF.shortlist(sim, self.M)[0]
            pick = self.one(x, S)
        else:
            pick = self.atonce(x, S64)
        self._log(pick, x, S64, ev)
        self.lg['sec'] += time.perf_counter() - t0
        return pick

    def _log(self, pick, x, S64, ev):
        sim, lg = self.sim, self.lg
        base = int(ev[np.argmin(sim.evkey[ev])])           # the formula's victim (engine: argmin evkey)
        lg['n'] += 1
        lg['demand' if x.q == 'demand' else 'pf'] += 1
        nu_ev = JF.next_use(sim, ev)
        nu_p = int(JF.next_use(sim, np.array([pick]))[0])
        lg['regret'] += float(np.count_nonzero(nu_ev > nu_p)) / ev.size
        nu_s = JF.next_use(sim, S64)
        ms = int(nu_s.max())
        lg['belady_in_S'] += ms == int(nu_ev.max())
        lg['pick_in_Y'] += nu_p >= ms
        lg['q0'] += bool((self.q[S64] <= 0).any())         # Amendment 2: a page with prior q = 0 in the shortlist
        if pick != base:
            lg['override'] += 1
            d0 = (pick // X - sim.cur_pos % L) % L
            if d0 == 0 and sim.cur_gated:                    # engine convention: the current layer, once gated, is L away
                d0 = L
            lg['override_d0le1'] += d0 <= 1

    # ── scoring ──
    def _score(self, x, S):
        """model logits over S (one forward)"""
        sim = self.sim
        F = JF.cand_feats(sim, S, x, self.q)
        c = JF.pooled(sim) if self.model.ctx else None
        self.lg['scorings'] += 1
        self.lg['scored_rows'] += S.size
        z = self.model.forward1(F, c)
        if not (np.isfinite(F).all() and (c is None or np.isfinite(c).all()) and np.isfinite(z).all()):
            # Amendment 2: a non-finite feature or logit is an error record (the chain STOPs), never a silent pick
            raise ValueError(f'jsel: non-finite features / logits at step {sim.cur_step} pos {sim.cur_pos}')
        return z

    def one(self, x, S):
        sc, lg = self.scorer, self.lg
        if S.size < self.M:
            lg['short'] += 1
        if sc in ('gate', 'base'):
            p = int(S[0])
            if sc == 'gate':
                assert p == self.v0(x), 'jsel gate: S[0] is not the engine victim'
            return p
        if sc == 'oracle':
            return int(S[int(np.argmax(JF.next_use(self.sim, S)))])
        z = self._score(x, S)
        a = int(np.argmax(z))                  # first maximum = formula order among ties
        lg['disagree'] += a != 0               # Amendment 2: deferral counts and S1R draws only where they change the pick
        if self.sel == 'S0':
            return int(S[a])
        if self.sel == 'S1':
            p = JN.softmax(z, self.T)
            c1 = float(p[a])
            conf = c1 if self.g is None else float(JN.platt(c1, *self.g))
            if conf >= self.tau:
                return int(S[a])
            lg['deferred'] += a != 0
            return int(S[0])
        if self.sel == 'S1R':
            if a == 0:
                return int(S[0])
            if self.rng.random() < self.sp['rho']:
                lg['deferred'] += 1
                return int(S[0])
            return int(S[a])
        if self.sel == 'S3':
            if a == 0:
                return int(S[0])
            f = s3_feats(z, a, self.T, S.size, JN.softmax(z, self.T), self._logE(S), x.q == 'demand')
            w, mu, sd = self.s3
            u = float(((f - mu) / sd) @ w[:-1] + w[-1])
            if u >= 0:                         # sigmoid(u) >= 0.5
                return int(S[a])
            lg['deferred'] += 1
            return int(S[0])
        raise AssertionError(self.sel)

    def _logE(self, S):
        from diagnostics.flowsim.engine import BASE_MAX
        return np.log1p((BASE_MAX - self.sim.base[S]) / 100.).astype(np.float32).astype(np.float64)   # = feature 1

    # ── at once ──
    def atonce(self, x, S64):
        sim, W, lg = self.sim, self.W, self.lg
        s, l = divmod(sim.cur_pos, L)
        wid = (s, -1) if self.mode == 'aot' else (s, l // 8)
        if wid != W.wid:
            W.wid = wid
            lg['windows'] += 1
            return self.freeze(x)
        if self.mode == 'ao8r':
            p = self.rescore(x)
            if p is not None:
                return p
            lg['refreeze'] += 1
            return self.freeze(x)
        ek, st = sim.evkey, sim.stamp
        while W.k < W.n:
            p = int(W.order[W.k])
            ok = ek[p] < JF.T3KEY and st[p] == W.stamp[W.k]
            W.k += 1
            if ok:
                return p
        if W.obo:                              # S2 / S2K: the committed prefix is used up -> one-by-one S0
            lg['after_commit'] += 1
            z = self._score(x, S64)
            return int(S64[int(np.argmax(z))])
        lg['refreeze'] += 1
        return self.freeze(x)

    def freeze(self, x):
        sim, W, lg = self.sim, self.W, self.lg
        S = JF.shortlist(sim, self.M)[0]
        lg['freezes'] += 1
        if S.size < self.M:
            lg['short'] += 1
        z = None
        if self.scorer == 'base':
            o = np.arange(S.size)
        elif self.scorer == 'oracle':
            o = np.argsort(-JF.next_use(sim, S), kind='stable')
        else:
            z = self._score(x, S)
            o = np.argsort(-z, kind='stable')
        W.order = S[o]
        W.stamp = sim.stamp[W.order].copy()
        if self.mode == 'ao8r':
            W.alive = np.ones(S.size, bool)
            W.alive[o[0]] = False
            W.order = S                      # candidate set in the formula's order
            W.stamp = sim.stamp[S].copy()
            return int(S[o[0]])
        n = W.order.size
        W.obo = self.sel in ('S2', 'S2K')
        if self.sel == 'S2':
            ck = JN.seq_conf(JN.softmax(z, self.T)[o])
            below = np.flatnonzero(ck < self.tau)
            n = int(below[0]) if below.size else W.order.size
        elif self.sel == 'S2K':
            n = min(int(self.sp['k']), W.order.size)
        W.n = n
        lg['committed'] += n
        if n == 0:                               # nothing committed: this pick is the one-by-one S0 pick (order[0])
            lg['after_commit'] += 1
            W.k = 0
        else:
            W.k = 1
        return int(W.order[0])

    def rescore(self, x):
        sim, W = self.sim, self.W
        ok = W.alive & (sim.evkey[W.order] < JF.T3KEY) & (sim.stamp[W.order] == W.stamp)
        W.alive &= ok
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            return None
        z = self._score(x, W.order[cand])
        j = int(cand[int(np.argmax(z))])
        W.alive[j] = False
        return int(W.order[j])

    def provenance(self):
        sp = self.sp
        out = dict(scorer=sp['scorer'], mode=sp['mode'], M=sp['M'], sel=sp['sel'],
                   model_sha256=None if self.model is None else self.model.sha256,
                   log=dict(self.lg))
        if self.col is not None:
            out['collect'] = self.col.save()
        return out


def s3_feats(z, a, T, m, p, logE, demand):
    """S3 inputs: c1, entropy / log M, margin c1 - c2, p(S[0]), log(1 + formula rank of the argmax),
    log E(argmax) - log E(S[0]), demand flag"""
    ps = np.sort(p)[::-1]
    c2 = ps[1] if ps.size > 1 else 0.
    ent = float(-(p * np.log(np.maximum(p, 1e-300))).sum() / np.log(max(m, 2)))
    return np.array([p[a], ent, ps[0] - c2, p[0], np.log1p(a), logE[a] - logE[0], float(demand)], np.float64)


# ───────────────────────── state collector ─────────────────────────
class Collector:
    """keeps a decode eviction's state with prob rate (M64 pool) and the first decode eviction of tokens with
    (step - 1) % every == 0 (M512 pool). Called BEFORE the row decides (on-policy for the row's own trajectory).
    Stored per state: F [M, NI] float32 (exactly the hook's features), ctx [NC], valid, nu int32 (engine NEVER for no
    further use, -1 padding), page ids, pi label (diagnostic), meta [step, layer, gated, demand, k, n_evictable,
    belady_in_S, regret of S[0]] (the last two use the future: logging only)."""

    def __init__(self, sim, col, req_i, cap, split, q):
        self.sim, self.q = sim, q
        self.set = col['set']
        self.split = split
        self.req, self.cap = int(req_i), int(cap)
        self.rate = float(col['rate'])
        self.every = int(col.get('every', 4))
        self.M512 = int(col.get('M512', 512))
        self.rng = np.random.default_rng([SEED, SETCODE[self.set], self.req, self.cap])
        self.k = 0
        self.tok = -1
        self.pool = {64: [], self.M512: []}

    def observe(self, x, S64, ev):
        sim = self.sim
        u = self.rng.random()
        if u < self.rate:
            self.pool[64].append(self.state(x, S64, ev, 64))
        s = sim.cur_step
        if s != self.tok:
            self.tok = s
            if (s - 1) % self.every == 0:
                S = JF.shortlist(sim, self.M512)[0]
                self.pool[self.M512].append(self.state(x, S, ev, self.M512))
        self.k += 1

    def state(self, x, S, ev, M):
        sim = self.sim
        n = S.size
        F = np.zeros((M, JF.NI), np.float32)
        F[:n] = JF.cand_feats(sim, S, x, self.q)
        nu = np.full(M, -1, np.int32)
        nus = JF.next_use(sim, S)
        nu[:n] = nus
        pid = np.full(M, -1, np.int32)
        pid[:n] = S
        pl = np.zeros(M, bool)
        pl[:n] = JF.pi_label(sim, S, nus)
        nue = JF.next_use(sim, ev)
        meta = np.array([sim.cur_step, sim.cur_pos % L, int(sim.cur_gated), int(x.q == 'demand'), self.k, ev.size,
                         int(nus.max() == nue.max()), int(round(1e6 * np.count_nonzero(nue > nus[0]) / ev.size))],
                        np.int64)
        return F, JF.pooled(sim), n, nu, pid, pl, meta

    def save(self):
        d = state_dir() / self.set
        d.mkdir(parents=True, exist_ok=True)
        arr = {}
        for M, lst in self.pool.items():
            tag = f'm{M}'
            if lst:
                F, C, n, nu, pid, pl, meta = zip(*lst)
                arr.update({f'{tag}_F': np.stack(F), f'{tag}_ctx': np.stack(C), f'{tag}_n': np.array(n, np.int32),
                            f'{tag}_nu': np.stack(nu), f'{tag}_pid': np.stack(pid), f'{tag}_pl': np.stack(pl),
                            f'{tag}_meta': np.stack(meta)})
            else:
                arr.update({f'{tag}_F': np.zeros((0, M, JF.NI), np.float32), f'{tag}_ctx': np.zeros((0, JF.NC), np.float32),
                            f'{tag}_n': np.zeros(0, np.int32), f'{tag}_nu': np.zeros((0, M), np.int32),
                            f'{tag}_pid': np.zeros((0, M), np.int32), f'{tag}_pl': np.zeros((0, M), bool),
                            f'{tag}_meta': np.zeros((0, 8), np.int64)})
        arr['info'] = np.array([self.req, self.cap, self.k, SETCODE[self.set], int(NEVER)], np.int64)
        buf = io.BytesIO()
        np.savez(buf, **arr)
        b = buf.getvalue()
        f = d / f'{self.split}_{self.req}_C{self.cap}.npz'
        tmp = f.with_name(f.name + f'.tmp{os.getpid()}')
        tmp.write_bytes(b)
        os.replace(tmp, f)
        return dict(file=str(f.relative_to(state_dir())).replace('\\', '/'), sha256=hashlib.sha256(b).hexdigest(),
                    n64=len(self.pool[64]), n512=len(self.pool[self.M512]), decode_evictions=self.k, rate=self.rate,
                    every=self.every, M512=self.M512, set=self.set, split=self.split)
