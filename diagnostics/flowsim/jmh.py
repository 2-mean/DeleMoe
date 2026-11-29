# -*- coding: utf-8 -*-
"""jmh - simulator hook (2026-11-09).
Additive: run.py attaches it when a row carries the key 'jmh' (as xact / hzn); the engine is not edited. The hook
replaces methods on the Sim INSTANCE only and never changes prefill.

Probabilities -> calibration -> selector, three separate steps:
  Q[j, p] (c_h, h = 1..3) from a precomputed per-request table (routing-only models), from the engine's own pi (M0,
  geometric; M0s8 = pi x 8 / sum_128 pi per (row, layer)), or from an in-sim model scored at each decode layer pass
  (M3: stacker on M3r's logits + cache context, hot pages; M4 / M4p / M4n: the set model over the layer's experts);
  calibration (jmh_core.calibrate, fitted on hold) or raw; the selector key (jmh_core.coef / key).
Anchor bookkeeping mirrors PassStats exactly: token t start -> every page row t; the SEES of layer m in token t ->
the layer's pages row t + 1 (used pages at their use, the rest at _pass_layer). The SHADOW key base2[P] is recomputed
exactly when the engine recomputes its erd base (decode _layer_start: every page; _use: the page; _pass_layer: the
layer, d0 = L), so with model M0 and selector 'Gint' base2 == the engine's base (gate G0, tested bit for bit).
Victim (decode only, demand and P1 copies alike - pf_victim 'policy'): among evictable pages (evkey < INF) that are not
P1-named (tier T3), the smallest base2, ties to the smallest stamp (the engine's LRU tie); if every evictable page is
T3: the engine's own choice (oldest stamp).

Amendment 2 (2026-11-10): in-sim models never get the frozen Qc (it hid the live scores from the selector when cal =
'iso'); gate G-insim-iso (jmh_calib insim_gate --iso) checks that the selector reads calibrate(offline score).

Spec (dict): model, cal ('raw' | 'iso'), sel ('Gint' | 'Sc' | 'Sa1' | 'Sa2' | 'Sb' | 'Sd' | 'SdR'), lam, mu (Sb; also
the base selector of Sd / SdR via base_sel / base_lam / base_mu), delta (Sd), rate (SdR), lag (0 | 1), root (artifact
dir), sha (dict of artifact sha256s the row was built with: checked), side (None | dir: 1/32 pass samples),
dump (None | dict(dir, bnd)): residency dumps / boundary samples, shadow (bool: compute and log the selector's victim
but return the engine's - the G-agree comparison on BASE's path).
"""
import time
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import INF, NEVER, L, X, P, T3, SHIFT, BASE_MAX
from diagnostics.flowsim import jmh_core as C

T3KEY = T3 << SHIFT
MASK24 = (1 << SHIFT) - 1
KEYS = ('model', 'cal', 'sel', 'lam', 'mu', 'base_sel', 'base_lam', 'base_mu', 'delta', 'rate', 'lag', 'root', 'sha',
        'side', 'dump', 'shadow', 'calib')
MODELS = C.ENGINE_MODELS + C.TABLE_MODELS + C.INSIM_MODELS + C.DAGGER_MODELS + ('none',)
LOG0 = dict(n=0, demand=0, pfv=0, agree=0, t3_pick=0, deferred=0, disagree=0, sampled=0, regret_sum=0., vcls=[0, 0, 0, 0, 0],
            sec_vic=0., sec_ls=0., sec_fwd=0., sec_pass=0., forwards=0, passes=0, g0_bad=0, shadow_agree=0)
INSIM_BASE = {'M3': 'M3', 'M3D': 'M3', 'M3Dr': 'M3', 'M3I': 'M3', 'M4': 'M4', 'M4p': 'M4p', 'M4n': 'M4n',
              'M4D': 'M4', 'M4Dl': 'M4', 'M4I': 'M4'}


def parse_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('jmh spec: a dict')
    bad = [f'key {k}' for k in spec if k not in KEYS]
    s = dict(model='none', cal='raw', sel='Gint', lam=None, mu=None, base_sel=None, base_lam=None, base_mu=None,
             delta=None, rate=None, lag=0, root=None, sha={}, side=None, dump=None, shadow=False, calib=None)
    s.update(spec)
    if s['model'] not in MODELS:
        bad.append(f"model {s['model']!r}")
    if s['cal'] not in ('raw', 'iso'):
        bad.append(f"cal {s['cal']!r}")
    if s['sel'] not in ('Gint', 'Sc', 'Sa1', 'Sa2', 'Sb', 'Sd', 'SdR'):
        bad.append(f"sel {s['sel']!r}")
    if s['sel'] == 'Sb' and (s['lam'] is None or s['mu'] is None):
        bad.append('Sb needs lam, mu')
    if s['sel'] in ('Sd', 'SdR'):
        if s['base_sel'] not in ('Sc', 'Sa1', 'Sa2', 'Sb'):
            bad.append('Sd / SdR need base_sel')
        if s['sel'] == 'Sd' and s['delta'] is None:
            bad.append('Sd needs delta')
        if s['sel'] == 'SdR' and s['rate'] is None:
            bad.append('SdR needs rate')
    if s['lag'] not in (0, 1):
        bad.append(f"lag {s['lag']!r}")
    if s['model'] == 'none' and s['dump'] is None:
        bad.append("model 'none' only in a dump row")
    if s['model'] == 'none' and (s['shadow'] or s['side']):
        bad.append("model 'none': no shadow / side")
    if s['sel'] == 'Gint' and s['model'] not in ('M0', 'none'):
        bad.append('Gint (the engine key) only with M0')
    if s['cal'] == 'iso' and s['calib'] is None and s['model'] != 'none':
        bad.append('cal iso needs calib (file name under root)')
    if bad:
        raise ValueError('jmh spec: ' + '; '.join(str(b) for b in bad))
    return s


def refusals(sim, cfg, s):
    from diagnostics.flowsim import xact as XA
    bad = XA.refusals(sim, cfg, XA.parse_spec({}))
    for k in ('xact', 'hzn', 'jsel'):
        if k in cfg:
            bad.append(f'jmh and {k} on one row')
    if s['dump'] is None and s['model'] == 'none':
        bad.append('nothing to do')
    return bad


def _check_sha(path, want, what):
    if want is None:
        raise ValueError(f'jmh: {what}: no sha256 in the row spec')
    got = C.sha256_file(path)
    if got != want:
        raise ValueError(f'jmh: {what} {path}: sha256 {got[:16]} != row spec {want[:16]}')


class Hook:
    def __init__(self, sim, s, cfg, req_i):
        self.sim, self.s, self.cfg, self.i = sim, s, cfg, int(req_i)
        self.split = cfg.get('split', 'validation')
        self.cap = int(cfg['cap'])
        self.T = sim.r.S - 1
        self.root = Path(s['root']) if s['root'] else None
        self.model = s['model']
        self.lg = {k: (list(v) if isinstance(v, list) else v) for k, v in LOG0.items()}
        self.A = np.zeros(P, np.int64)                    # current table row of every page
        self.base2 = np.zeros(P, np.float64)
        self.co = None
        self.prm = dict(lam=s['lam'], mu=s['mu'])
        self.sel = s['sel']
        self.ksel, self.kprm = (s['base_sel'], dict(lam=s['base_lam'], mu=s['base_mu'])) \
            if self.sel in ('Sd', 'SdR') else (self.sel, self.prm)
        self.layer_of = np.arange(P) // X
        d0 = (self.layer_of[None, :] - np.arange(L)[:, None]) % L
        self.D0 = np.where(d0 == 0, L, d0).astype(np.int64)        # [L, P]: d0 of every page at each current layer
        self.Qcs = None                                            # in-sim models: calibrated rows, filled at scoring
        self.nev = 0
        self.passes = []
        self.pending = None                               # LAG1: (row, layer) not yet effective
        self.dump = s['dump']
        self.dres = None
        self.rng = C.rng_for(9, self.split, self.i)
        self.Qr = self.Qc = None
        self._load()

    # ── probability sources ──
    def _calib(self):
        if self.s['cal'] != 'iso':
            return None
        p = self.root / self.s['calib']
        _check_sha(p, self.s['sha'].get('calib'), 'calibration')
        j = C.jload(p)
        key = f"{self.model}|C{self.cap}"
        if key not in j['maps']:
            raise ValueError(f'jmh: no calibration for {key} in {p}')
        return C.cal_from_json(j['maps'][key])

    def _load(self):
        sim, m = self.sim, self.model
        self.cal = self._calib() if m != 'none' else None
        T1 = self.T + 1
        if m == 'none':
            self.Q = None
        elif m in ('M0', 'M0s8'):
            tab = np.asarray(sim.hook.tab, np.float32)
            assert tab.shape == (T1, P), tab.shape
            self.pi_tab = tab
            pi = tab.astype(np.float64)
            if m == 'M0s8':
                pl = pi.reshape(T1, L, X)
                pi = np.minimum(pl * (8. / pl.sum(2, keepdims=True)), 1 - 1e-6).reshape(T1, P)
            self.Qr = C.geometric(pi)
        elif m in C.TABLE_MODELS:
            p = C.check_table(self.root, m, self.split, self.i, self.cap, self.s['sha'].get('tables'))
            z = np.load(p)
            self.Qr = z['c'].astype(np.float64)
            assert self.Qr.shape == (T1, P, 3), (self.Qr.shape, T1)
        else:
            self._load_insim()
        # amendment 2: in-sim models fill Qr / Qcs live at every pass; a Qc frozen here (calibrate of the not-yet-scored
        # table) would shadow them in qsel / set_row1 (the 66 bug: M4 family read zeros, M3 read M3r's table)
        if self.Qr is not None and m not in INSIM_BASE:
            self.Qc = self.Qr if self.cal is None else C.calibrate(self.Qr, self.cal, layer=self.layer_of[None, :])
        assert not (m in INSIM_BASE and self.Qc is not None), 'jmh: in-sim model with a frozen Qc'

    def _load_insim(self):
        from diagnostics.flowsim import jmh_feat as JF
        from diagnostics.flowsim import jmh_net as JN
        m = self.model
        base = INSIM_BASE[m]
        sh = self.s['sha']
        T1 = self.T + 1
        if base == 'M3':
            tm = 'M3rO' if C.in_train(self.split, self.i) else 'M3r'
            lp = C.check_table(self.root, tm, self.split, self.i, self.cap, sh.get('tables'))
            z = np.load(lp)
            self.lgt = z['logit']                          # float32 [T + 1, P, 4]
            self.m3rc = z['c']                             # float32 [T + 1, P, 3]: the stacker's c1 inputs
            self.Qr = z['c'].astype(np.float64)            # non-hot pages keep M3r's value
            sp = self.root / sh['stacker_file']
            _check_sha(sp, sh.get('stacker'), 'M3 stacker')
            self.stk = C.gb_load(sp)
        else:
            npth = self.root / sh['net_file']
            _check_sha(npth, sh.get('net'), f'{base} net')
            self.arch, self.W = JN.load(npth)
            assert self.arch == base, (self.arch, base)
            lf = self.root / 'lift.npz'
            _check_sha(lf, sh.get('lift'), 'cx lift tables')
            lz = np.load(lf)
            vers = C.versions(self.split, self.i)
            t0 = time.perf_counter()
            r = self.sim.r_routes
            self.rt = JF.RouteTable(r, self.sim.r_pc, self.sim.r_plen, vers, {v: lz[v] for v in vers})
            self.lg['sec_route'] = time.perf_counter() - t0
            self.Qr = np.zeros((T1, P, 3))
        self.Qc = None

    # ── in-sim scoring ──
    def hot_now(self, t, m):
        sim = self.sim
        res = sim.resident[m * X:(m + 1) * X].copy()
        used = np.zeros(X, bool)
        if t >= 0:
            used[sim.r_routes[t, m].astype(np.int64)] = True
        return res, used

    def nres_now(self):
        return self.sim.resident.reshape(L, X).sum(1)

    def score_layer(self, j, m, res, nres, hot):
        """raw c [128, 3] of row j, layer m (in-sim models; the same function scores offline)"""
        from diagnostics.flowsim import jmh_insim as JI
        if INSIM_BASE[self.model] == 'M3':
            sl = slice(m * X, (m + 1) * X)
            return JI.m3_layer(self.stk, self.lgt[j, sl], self.m3rc[j, sl], res, nres, m, hot)
        return JI.m4_layer(self.W, self.arch, self.rt, j, m, res, nres, self.cap, hot)

    def fill(self, j, m, res, nres, hot):
        t0 = time.perf_counter()
        c = self.score_layer(j, m, res, nres, hot)
        sl = slice(m * X, (m + 1) * X)
        if INSIM_BASE[self.model] == 'M3':
            self.Qr[j, sl][hot] = c[hot]                   # non-hot pages keep M3r's value
        else:
            self.Qr[j, sl] = c
        if self.cal is not None:
            if self.Qcs is None:
                self.Qcs = np.zeros_like(self.Qr)
            self.Qcs[j, sl] = C.calibrate(self.Qr[j, sl], self.cal, layer=np.full(X, m))
        self.lg['sec_fwd'] += time.perf_counter() - t0
        self.lg['forwards'] += 1

    def qsel(self, j, pages):
        """the selector's probabilities (calibrated or raw) of pages at row j"""
        if self.Qc is not None:
            return self.Qc[j, pages]
        if self.cal is None:
            return self.Qr[j, pages]
        if self.model in INSIM_BASE and self.Qcs is not None:
            return self.Qcs[j, pages]
        return C.calibrate(self.Qr[j, pages], self.cal, layer=self.layer_of[pages])

    def set_row1(self, p, j):
        """scalar fast path of set_rows + rekey for one page at its use (d0 = L)"""
        self.A[p] = j
        if self.Qc is not None:
            c = self.Qc[j, p]
        elif self.cal is None:
            c = self.Qr[j, p]
        elif self.Qcs is not None:
            c = self.Qcs[j, p]
        else:
            c = C.calibrate(self.Qr[j, p][None, :], self.cal, layer=np.array([p // X]))[0]
        co = C.coef1(self.ksel, c, self.kprm)
        for a, b in zip(self.co, co):
            a[p] = b
        self.base2[p] = C.key1(self.ksel, co, L, self.kprm, self.cap)

    # ── bookkeeping (mirrors PassStats / the engine's erd base) ──
    def set_rows(self, pages, j):
        self.A[pages] = j
        if self.co is None:
            return
        c = self.qsel(j, pages)
        new = C.coef(self.ksel, c, self.kprm)
        for a, b in zip(self.co, new):
            a[pages] = b

    def rekey(self, pages, cur_layer):
        """base2 of pages at the current layer (d0 = L for the current layer, as the engine)"""
        if pages is None:                                  # every page
            self.base2[:] = C.key(self.ksel, self.co, self.D0[cur_layer], self.kprm, self.cap)
            return
        d0 = self.D0[cur_layer][pages]
        self.base2[pages] = C.key(self.ksel, tuple(a[pages] for a in self.co), d0, self.kprm, self.cap)

    def install(self):
        sim = self.sim
        sim.jmh_hook = self
        o_nss, o_ls, o_use, o_pass, o_vic = sim._new_step_state, sim._layer_start, sim._use, sim._pass_layer, sim._victim
        self.v0 = o_vic
        ps = sim.hook
        o_lp = ps.layer_pass
        model = self.model
        insim = model in INSIM_BASE
        allp = np.arange(P)

        def new_step_state(s):
            o_nss(s)
            if s < 1 or s > self.T:
                return
            t = s - 1
            if s == 1:
                self._decode_start()
            if self.pending is not None:
                self._apply_pending()
            if model != 'none':
                if self.co is None:
                    self.co = tuple(np.zeros(P) for _ in C.coef(self.ksel, np.zeros((1, 3)), self.kprm))
                self.set_rows(allp, t)
            else:
                self.A[:] = t

        def layer_start(l):
            o_ls(l)
            if sim.cur_step >= 1 and model != 'none':
                t0 = time.perf_counter()
                self.rekey(None, l)
                self.lg['sec_ls'] += time.perf_counter() - t0

        def use(s, p):
            o_use(s, p)
            if s > 0 and model != 'none':
                if self.s['lag'] and self.pending is not None and self.pending[1] == p // X:
                    return                                # LAG1: the new row is not effective yet
                self.set_row1(p, s)
            elif s > 0:
                self.A[p] = s

        def pass_layer(s, l):
            o_pass(s, l)
            if s > 0:
                pg = np.arange(l * X, (l + 1) * X)
                if model != 'none':
                    if self.s['lag'] and self.pending is not None and self.pending[1] == l:
                        return
                    self.set_rows(pg, s)
                    self.rekey(pg, l)
                else:
                    self.A[pg] = s

        def layer_pass(t, m, used_m):
            v, post = o_lp(t, m, used_m)
            t0 = time.perf_counter()
            if self.pending is not None:
                self._apply_pending()
            if self.dump is not None:
                self._dump_pass(t, m)
            if insim:
                res, used = self.hot_now(t, m)
                self.fill(t + 1, m, res, self.nres_now(), res | used)
            if self.s['lag'] and model != 'none':
                self.pending = (t + 1, m)
            if self.s['side'] and (self.lg['passes'] % 32 == (self.i % 32)) and t <= self.T - 4:
                self._side_pass(t, m)
            self.lg['passes'] += 1
            self.lg['sec_pass'] += time.perf_counter() - t0
            return v, post

        sim._new_step_state = new_step_state
        sim._layer_start = layer_start
        sim._use = use
        sim._pass_layer = pass_layer
        ps.layer_pass = layer_pass
        sim._victim = self.victim
        return self

    def _apply_pending(self):
        """LAG1: row j of layer m becomes effective now (the SEES of the next layer)"""
        j, m = self.pending
        self.pending = None
        pg = np.arange(m * X, (m + 1) * X)
        self.set_rows(pg, j)
        self.rekey(pg, self.sim.cur_pos % L)

    def _decode_start(self):
        """end of prefill: row 0 of in-sim models (decode-start residency), dump of the decode-start cache"""
        sim = self.sim
        if self.dump is not None:
            self.dres0 = sim.resident.copy()
            self.dres = []
            self.dcnt = []
            self.bnd = []
        if self.model in INSIM_BASE:
            nres = self.nres_now()
            for m in range(L):
                res = sim.resident[m * X:(m + 1) * X].copy()
                self.fill(0, m, res, nres, res)
        if self.model in INSIM_BASE and self.cal is not None:
            pass                                          # calibrated on demand (qsel)

    # ── victim ──
    def shadow_victim(self):
        sim = self.sim
        ek = sim.evkey
        cand = ek < T3KEY                                   # evictable (< INF) and not P1-named
        b = np.where(cand, self.base2, np.inf)
        k = int(np.argmin(b))
        if not cand[k]:                                     # nothing evictable outside T3: the engine's choice
            return int(np.argmin(ek))
        w = np.flatnonzero(b == b[k])
        if w.size == 1:
            return k
        return int(w[np.argmin(ek[w] & MASK24)])

    def victim(self, x):
        sim = self.sim
        if sim.cur_step < 1 or self.model == 'none':
            v = self.v0(x)
            if sim.cur_step >= 1 and self.dump is not None and self.dump.get('bnd'):
                self._boundary(v)
            return v
        t0 = time.perf_counter()
        vb = self.v0(x)
        t1 = time.perf_counter()
        v = self.shadow_victim()
        lg = self.lg
        lg['sec_sel'] = lg.get('sec_sel', 0.) + time.perf_counter() - t1     # amendment 1 (review 1 #6): selector alone
        if self.sel == 'Gint' and v != vb:
            lg['g0_bad'] += 1
        if self.sel in ('Sd', 'SdR') and v != vb:
            lg['disagree'] += 1
            if self.sel == 'Sd':
                cl = sim.cur_pos % L
                pv = np.array([v, vb])
                c = np.stack([self.qsel(int(self.A[p]), np.array([p]))[0] for p in pv])
                vv = C.vwin(c, C.d0_of(pv, cl), self.cap)
                take = vv[1] - vv[0] >= float(self.s['delta'])
            else:
                take = self.rng.random() < float(self.s['rate'])
            if not take:
                lg['deferred'] += 1
                v = vb
        if self.s['shadow']:
            lg['shadow_agree'] += int(v == vb)
            v = vb
        lg['n'] += 1
        lg['demand' if x.q == 'demand' else 'pfv'] += 1
        lg['agree'] += int(v == vb)
        lg['t3_pick'] += int(sim.evkey[v] >= T3KEY)
        self.nev += 1
        if self.nev % 16 == 1:
            self._regret(v)
        if self.dump is not None and self.dump.get('bnd'):
            self._boundary(vb)
        lg['sec_vic'] += time.perf_counter() - t0
        return v

    def _regret(self, v):
        from diagnostics.flowsim import jsel_feat as JSF
        sim = self.sim
        ek = sim.evkey
        S = np.flatnonzero((ek < INF) & (ek < T3KEY))
        if S.size == 0:
            return
        nu = JSF.next_use(sim, S)
        nv = int(JSF.next_use(sim, np.array([v]))[0])
        self.lg['sampled'] += 1
        self.lg['regret_sum'] += float((nu > nv).mean())
        k = 4 if nv >= NEVER else min(nv // L - sim.cur_step, 4)
        self.lg['vcls'][max(k, 0)] += 1

    # ── dumps / samples (reads only; the future is used for labels only) ──
    def _dump_pass(self, t, m):
        sim = self.sim
        self.dres.append(np.packbits(sim.resident[m * X:(m + 1) * X]))
        self.dcnt.append(sim.resident.reshape(L, X).sum(1).astype(np.uint8))

    def _boundary(self, vb):
        from diagnostics.flowsim import jsel_feat as JSF
        sim = self.sim
        if self.nev_b() % 16 != 1:
            return
        ek = sim.evkey
        ev = np.flatnonzero(ek < INF)
        ok = ek[ev] < T3KEY
        cand = ev[ok] if ok.any() else ev
        o = cand[np.argsort(ek[cand], kind='stable')][:32]
        rnd = cand[self.rng.choice(cand.size, min(64, cand.size), replace=False)] if cand.size else cand
        cl = sim.cur_pos % L
        rec = []
        for grp in (o, rnd):
            rec.append(np.stack([grp, self.A[grp], C.d0_of(grp, cl), JSF.next_use(sim, grp)], 1).astype(np.int64))
        self.bnd.append((int(sim.cur_pos), int(cand.size), rec[0], rec[1]))

    def nev_b(self):
        self._nb = getattr(self, '_nb', 0) + 1
        return self._nb

    def _side_pass(self, t, m):
        sl = slice(m * X, (m + 1) * X)
        res, used = self.hot_now(t, m)
        j = t + 1
        raw = self.Qr[j, sl] if self.Qr is not None else None
        if raw is None:
            return
        self.passes.append((j, m, raw.astype(np.float32), self.qsel(j, np.arange(m * X, (m + 1) * X)).astype(np.float32),
                            res, used))

    def provenance(self):
        lg = dict(self.lg)
        out = dict(spec={k: v for k, v in self.s.items() if k != 'sha'}, log=lg)
        out['regret_mean'] = lg['regret_sum'] / max(lg['sampled'], 1)
        if self.dump is not None and self.dres is not None:
            p = C.dump_path(self.dump['dir'], self.cap, self.split, self.i)
            p.parent.mkdir(parents=True, exist_ok=True)
            kw = dict(res0=np.packbits(self.dres0), res=np.stack(self.dres), cnt=np.stack(self.dcnt))
            if self.bnd:
                kw['b_pos'] = np.array([b[0] for b in self.bnd], np.int64)
                kw['b_nev'] = np.array([b[1] for b in self.bnd], np.int64)
                kw['b_top'] = np.concatenate([np.c_[np.full(len(b[2]), k), b[2]] for k, b in enumerate(self.bnd)])
                kw['b_rnd'] = np.concatenate([np.c_[np.full(len(b[3]), k), b[3]] for k, b in enumerate(self.bnd)])
            tmp = p.with_name(p.stem + '.tmp.npz')
            np.savez_compressed(tmp, **kw)
            tmp.replace(p)
            out['dump_file'] = str(p)
            out['dump_sha256'] = C.sha256_file(p)
            assert len(self.dres) == self.T * L, (len(self.dres), self.T)
        if self.s['side'] and self.passes:
            p = Path(self.s['side']) / f"{self.cfg['name'].replace(' ', '_')}__{C.SKEY[self.split]}_{self.i}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.stem + '.tmp.npz')
            np.savez_compressed(tmp, j=np.array([x[0] for x in self.passes]), m=np.array([x[1] for x in self.passes]),
                                raw=np.stack([x[2] for x in self.passes]), cal=np.stack([x[3] for x in self.passes]),
                                res=np.stack([x[4] for x in self.passes]), used=np.stack([x[5] for x in self.passes]))
            tmp.replace(p)
            out['side_file'] = str(p)
        return out


LAST = []                                  # the last attached hook (in-process gates and tests only)


def attach(sim, spec, cfg, req_i=None):
    s = parse_spec(spec)
    bad = refusals(sim, cfg, s)
    if bad:
        raise ValueError('jmh: refused: ' + '; '.join(bad))
    r = np.asarray(sim.hook.routes)
    sim.r_routes = r
    from diagnostics.flowsim import run as R
    k = C.SKEY[cfg.get('split', 'validation')]
    sim.r_pc = np.stack(sim.r.ntok[0]).astype(np.int64) if sim.r.has_prefill else np.zeros((L, X), np.int64)
    sim.r_plen = int(sim.r.prompt_len)
    assert np.array_equal(r, R.G[k][req_i, :r.shape[0]]), 'jmh: routes'
    hk = Hook(sim, s, cfg, req_i).install()
    LAST[:] = [hk]
    return hk


def provenance(sim):
    return sim.jmh_hook.provenance()
