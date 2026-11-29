# -*- coding: utf-8 -*-
"""hdsim - simulator check of the hist_diag models (2026-11-23). 235B,
val3, venv-torch. New file. For each arm (hist_diag model trained on N requests), its val3 scores g [T, P, 2] are fused
into pbc-E's pi exactly as erd-pbceg fuses grul1 (pbc_erd.pi_table FUSE path, buckets 0-2), with the per-bucket fusion
weights hist_diag fitted on hold (arm_<name>.json 'fuse'). GRU = the stored grul1 scores with the stored out/pbc_fuse_eg.json
(reproduction: must equal erd-pbceg's table and the stored 'JM3 4090 C{cap} PBCEG' row).
  venv-torch/bin/python -m diagnostics.flowsim.hdsim tables --workers 24     -> out/histdiag/sim/{tabs, manifest.json}
run.py: cfg 'hdsim' = {'variant', 'manifest', 'manifest_sha256'} swaps BASE's (erd-pbce) table for the stored one.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from diagnostics.flowsim.engine import P  # noqa: E402

OUT = Path(os.environ.get('HDSIM_OUT', HERE / 'out/histdiag/sim'))
HD = HERE / 'out/histdiag'
ARMS = ('N384_full', 'N6000_full', 'N16000_full')
VARIANTS = ARMS + ('GRU',)
T = 128
SPEC_KEYS = ('variant', 'manifest', 'manifest_sha256')
# 2026-11-23 (follow-up): oracle pi tables from the TRUE future use (val3), through the pi / erd-key path
#   P1d   direct: pi = 0.99 for pages used at token a + 1 (row a + 1), else pbc-E           (vs horizon H94)
#   P12d  P1d + pi = 0.5 for pages used at token a + 2 but not a + 1 (L(1-pi)/pi = one token) (vs horizon H188)
#   P1f   fusion [z_pbcE, y1, 0] label y1 (buckets 0-2, fit on hold)         the realizable path's form
#   P12f  fusion [z_pbcE, y1, y2] label y1
#   P12w  fusion [z_pbcE, y1, y2] label (used at a + 1 or a + 2)
ORACLES = ('P1d', 'P12d', 'P1f', 'P12f', 'P12w')
# 2026-11-23 (follow-up 2): realizable scores into pi as an expected next-use DISTANCE (buckets 0-2, rows a + 1, a >= 0):
#   q1 = P(used at a + 1), q2 = P(used at a + 2, not a + 1): per-bucket logistics on [z_pbcE, g1, g2] fitted on hold
#   gap = q2 * 1 + (1 - q1 - q2) * (2 + (1 - pi_b) / pi_b) tokens  (pi_b = pbc-E's pi; memoryless beyond 2 tokens)
#   pi = 1 / (1 + gap)   (0/1 inputs give the P12d oracle's form; buckets 3-4 keep pi_b = the same rule under pi_b)
#   *_1 variants: q2 = (1 - q1) pi_b (only the 1-token prediction carries information)
DIST = ('D16k', 'D16k_1', 'DGRU', 'DGRU_1')
_M = {}


def sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def fuse_path(v):
    return HERE / 'out/pbc_fuse_eg.json' if v == 'GRU' else OUT / f'fuse_{v}.json'


def write_fuse(v):
    d = json.loads((HD / f'arm_{v}.json').read_text(encoding='utf-8'))
    out = dict(name='erd-pbchd', arm=v, fit_on='hold', gru=dict(seql_sha1=f'histdiag-{v}'), buckets={})
    for b in ('0', '1', '2'):
        mu, sd, w = d['fuse'][b]
        out['buckets'][b] = dict(mu=mu, sd=sd, w=w)
    fuse_path(v).write_text(json.dumps(out, indent=1), encoding='utf-8')


def register(v):
    from diagnostics.flowsim import pbc_erd as PE
    PE.FUSE_OF['erd-pbchd'] = 'pbcE'
    PE.FUSE_FILE['erd-pbchd'] = ('HDSIM_NOT_AN_ENV_VAR', str(fuse_path(v)))
    PE._FU.pop('erd-pbchd', None)


def model(v):
    if v not in _M:
        import torch
        from diagnostics.flowsim import hist_diag as H
        m = H.build_model()
        m.load_state_dict(torch.load(HD / f'arm_{v}.pt'))
        m.eval()
        _M[v] = m
    return _M[v]


def scores(v, i):
    if v == 'GRU':
        g = np.load(HERE / 'data/gruc_grul1' / f'val3_{i}.npy')
        return g.reshape(g.shape[0], P, 2)
    import torch
    from diagnostics.flowsim import hist_diag as H
    r, p = H.split_inputs('val3', i)
    with torch.no_grad():
        lg = model(v).logits(torch.tensor(H.multihot_u8(r[None])), torch.tensor(p[None]), None)
        return np.stack([torch.log_softmax(lg[w][0], -1).numpy().reshape(T, P) for w in (1, 2)], -1)


def table_job(i):
    import torch
    torch.set_num_threads(2)
    from diagnostics.flowsim import pbc_erd as PE
    PE.setup()
    z3 = np.load(HERE / 'data/routes_v3.npz')
    r, pc, plen = z3['val3'][i][:T], z3['val3_prompt'][i].astype(np.int64), int(z3['val3_plen'][i])
    base = PE.pi_table('erd-pbce', r, pc, plen)
    ent = dict(i=i, base_sha1=sha1(base), tables={})
    for v in VARIANTS:
        register(v)
        g = scores(v, i)
        tab = PE.pi_table('erd-pbchd', r, pc, plen, gru=g).astype(np.float32)
        if v == 'GRU':
            ent['gru_repro'] = bool(np.array_equal(PE.pi_table('erd-pbceg', r, pc, plen, gru=g).astype(np.float32), tab))
        f = OUT / 'tabs' / f'val3_{i}_{v}.npy'
        np.save(f, tab)
        ent['tables'][v] = dict(file=f.name, sha1=sha1(tab))
    return ent


def cmd_tables(a):
    (OUT / 'tabs').mkdir(parents=True, exist_ok=True)
    for v in ARMS:
        write_fuse(v)
    t0 = time.time()
    from multiprocessing import get_context
    with get_context('forkserver').Pool(a.workers) as pool:
        res = pool.map(table_job, range(128), chunksize=1)
    res.sort(key=lambda e: e['i'])
    man = dict(split='val3', tokens=T, variants=list(VARIANTS), reqs={str(e['i']): e for e in res},
               fuse={v: hashlib.sha256(fuse_path(v).read_bytes()).hexdigest() for v in VARIANTS})
    p = OUT / 'manifest.json'
    p.write_text(json.dumps(man, indent=1), encoding='utf-8')
    print('gru_repro all', all(e['gru_repro'] for e in res), 'manifest', hashlib.sha256(p.read_bytes()).hexdigest(),
          f'{time.time() - t0:.0f}s', flush=True)


def orc_feats(y, an):
    """y [T, P] bool use -> (y1, y2) float [P] at anchor an (tokens past the end = 0)"""
    y1 = y[an + 1].astype(np.float64) if an + 1 < y.shape[0] else np.zeros(P)
    y2 = y[an + 2].astype(np.float64) if an + 2 < y.shape[0] else np.zeros(P)
    return y1, y2


def orc_fit():
    """per-variant fusion weights on hold from hist_diag's cache (zt, bk, y)"""
    from diagnostics.flowsim import hist_diag as H
    par = {}
    for v, lab in (('P1f', 1), ('P12f', 1), ('P12w', 2)):
        Xs, Ys, Bs = [], [], []
        for i in range(48):
            zt, bk, y = H.load_cache('hold', i)
            for an in range(1, T - 5 + 1):
                sel = np.flatnonzero(bk[an] <= 2)
                y1, y2 = orc_feats(y, an)
                g2 = y2[sel] if v != 'P1f' else np.zeros(len(sel))
                Xs.append(np.column_stack([zt[an + 1, sel], y1[sel], g2]))
                Ys.append(y1[sel] if lab == 1 else np.maximum(y1[sel], y2[sel]))
                Bs.append(bk[an, sel])
        X_, Y_, B_ = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Bs)
        out = dict(name='erd-pbchd', arm=v, fit_on='hold', gru=dict(seql_sha1=f'oracle-{v}'), buckets={})
        for b in range(3):
            mu, sd, w = H.fit_logit(X_[B_ == b], Y_[B_ == b])
            out['buckets'][str(b)] = dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist())
        fuse_path(v).write_text(json.dumps(out, indent=1), encoding='utf-8')
        print(v, {b: np.round(out['buckets'][b]['w'], 3).tolist() for b in out['buckets']}, flush=True)


def orc_job(i):
    from diagnostics.flowsim import pbc_erd as PE
    from diagnostics.flowsim import pbc_stats as PS
    PE.setup()
    z3 = np.load(HERE / 'data/routes_v3.npz')
    r, pc, plen = z3['val3'][i][:T], z3['val3_prompt'][i].astype(np.int64), int(z3['val3_plen'][i])
    base = PE.pi_table('erd-pbce', r, pc, plen)
    y = PS.masks(r).reshape(T, P)
    ent = dict(i=i, base_sha1=sha1(base), tables={})
    for v in ORACLES:
        if v in ('P1d', 'P12d'):
            tab = base.copy()
            for an in range(0, T):
                y1, y2 = orc_feats(y, an)
                if v == 'P12d':
                    tab[an + 1, (y2 > 0) & (y1 == 0)] = 0.5
                tab[an + 1, y1 > 0] = 0.99
        else:
            register(v)
            g = np.zeros((T, P, 2))
            for an in range(T):
                y1, y2 = orc_feats(y, an)
                g[an, :, 0] = y1
                if v != 'P1f':
                    g[an, :, 1] = y2
            tab = PE.pi_table('erd-pbchd', r, pc, plen, gru=g)
        tab = np.asarray(tab, np.float32)
        f = OUT / 'tabs' / f'val3_{i}_{v}.npy'
        np.save(f, tab)
        ent['tables'][v] = dict(file=f.name, sha1=sha1(tab))
    return ent


def cmd_oracles(a):
    (OUT / 'tabs').mkdir(parents=True, exist_ok=True)
    orc_fit()
    from multiprocessing import get_context
    with get_context('forkserver').Pool(a.workers) as pool:
        res = pool.map(orc_job, range(128), chunksize=1)
    res.sort(key=lambda e: e['i'])
    man = dict(split='val3', tokens=T, variants=list(ORACLES), reqs={str(e['i']): e for e in res})
    p = OUT / 'manifest_orc.json'
    p.write_text(json.dumps(man, indent=1), encoding='utf-8')
    print('oracle manifest', hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)


def dist_scores(src, s, i):
    if src == 'GRU':
        g = np.load(HERE / 'data/gruc_grul1' / f'{s}_{i}.npy')
        return g.reshape(g.shape[0], P, 2).astype(np.float64)
    import torch
    from diagnostics.flowsim import hist_diag as H
    r, p = H.split_inputs(s, i)
    with torch.no_grad():
        lg = model('N16000_full').logits(torch.tensor(H.multihot_u8(r[None])), torch.tensor(p[None]), None)
        return np.stack([torch.log_softmax(lg[w][0], -1).numpy().reshape(T, P) for w in (1, 2)], -1).astype(np.float64)


def dist_fit(src):
    """per bucket: (q1 params, q2 params) on hold, X = [z_pbcE, g1, g2]"""
    from diagnostics.flowsim import hist_diag as H
    Xs, Y1, Y2, Bs = [], [], [], []
    for i in range(48):
        zt, bk, y = H.load_cache('hold', i)
        g = dist_scores(src, 'hold', i)
        for an in range(1, T - 5 + 1):
            sel = np.flatnonzero(bk[an] <= 2)
            Xs.append(np.column_stack([zt[an + 1, sel], g[an, sel, 0], g[an, sel, 1]]))
            Y1.append(y[an + 1, sel])
            Y2.append(y[an + 2, sel] & ~y[an + 1, sel])
            Bs.append(bk[an, sel])
    X_, y1, y2, B_ = (np.concatenate(v) for v in (Xs, Y1, Y2, Bs))
    par = {}
    for b in range(3):
        m = B_ == b
        par[b] = (H.fit_logit(X_[m], y1[m].astype(np.float64)), H.fit_logit(X_[m], y2[m].astype(np.float64)),
                  float(y1[m].mean()), float(y2[m].mean()))
    return par


def dist_apply(par, base, bk, zt, g, one):
    tab = base.astype(np.float64).copy()
    lin = lambda p_, X_: 1 / (1 + np.exp(-np.clip(((X_ - p_[0]) / p_[1]) @ p_[2][:-1] + p_[2][-1], -30, 30)))
    for an in range(T):
        pb = np.clip(base[an + 1].astype(np.float64), 1e-6, 1 - 1e-6)
        for b in range(3):
            sel = np.flatnonzero(bk[an] == b)
            if sel.size == 0:
                continue
            X_ = np.column_stack([zt[an + 1, sel], g[an, sel, 0], g[an, sel, 1]])
            q1 = lin(par[b][0], X_)
            q2 = (1 - q1) * pb[sel] if one else np.minimum(lin(par[b][1], X_), 1 - q1)
            gap = q2 + (1 - q1 - q2) * (2 + (1 - pb[sel]) / pb[sel])
            tab[an + 1, sel] = 1 / (1 + gap)
    return tab.astype(np.float32)


def dist_job(arg):
    i, pars = arg
    import torch
    torch.set_num_threads(2)
    from diagnostics.flowsim import pbc_erd as PE
    from diagnostics.flowsim import hist_diag as H
    PE.setup()
    z3 = np.load(HERE / 'data/routes_v3.npz')
    r, pc, plen = z3['val3'][i][:T], z3['val3_prompt'][i].astype(np.int64), int(z3['val3_plen'][i])
    base = PE.pi_table('erd-pbce', r, pc, plen)
    zt, bk, _ = H.load_cache('val3', i)
    ent = dict(i=i, base_sha1=sha1(base), tables={})
    for src, vs in (('N16000_full', ('D16k', 'D16k_1')), ('GRU', ('DGRU', 'DGRU_1'))):
        g = dist_scores(src, 'val3', i)
        for v in vs:
            tab = dist_apply(pars[src], base, bk, zt, g, v.endswith('_1'))
            f = OUT / 'tabs' / f'val3_{i}_{v}.npy'
            np.save(f, tab)
            ent['tables'][v] = dict(file=f.name, sha1=sha1(tab))
    return ent


def cmd_dist(a):
    import torch
    torch.set_num_threads(28)
    (OUT / 'tabs').mkdir(parents=True, exist_ok=True)
    pars = {src: dist_fit(src) for src in ('N16000_full', 'GRU')}
    for src, p in pars.items():
        print(src, {b: dict(w1=np.round(p[b][0][2], 3).tolist(), w2=np.round(p[b][1][2], 3).tolist(), y1=round(p[b][2], 4),
                           y2=round(p[b][3], 4)) for b in p}, flush=True)
    from multiprocessing import get_context
    with get_context('forkserver').Pool(a.workers) as pool:
        res = pool.map(dist_job, [(i, pars) for i in range(128)], chunksize=1)
    res.sort(key=lambda e: e['i'])
    man = dict(split='val3', tokens=T, variants=list(DIST), reqs={str(e['i']): e for e in res})
    p = OUT / 'manifest_dist.json'
    p.write_text(json.dumps(man, indent=1), encoding='utf-8')
    print('dist manifest', hashlib.sha256(p.read_bytes()).hexdigest(), flush=True)


def swap(stats, spec, cfg, i):
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim import run as R
    if [k for k in spec if k not in SPEC_KEYS] or spec.get('variant') not in VARIANTS + ORACLES + DIST:
        raise ValueError(f'hdsim spec: {spec}')
    if not isinstance(stats, PassStats) or stats.mode != 'erd-pbce' or cfg.get('stats') != 'erd-pbce':
        raise ValueError('hdsim: BASE (stats erd-pbce PassStats) only')
    if any(k in cfg for k in ('pi_affine', 'jsel', 'xact', 'hzn', 'jmh', 'tsim', 'ctxs', 'ctxr', 'tokx', 'batch')):
        raise ValueError('hdsim: BASE + hdsim only')
    if R.SPLITS[cfg.get('split', 'validation')] != 'val3' or cfg.get('tokens', T) != T:
        raise ValueError('hdsim: val3, 128 tokens')
    mp = Path(spec['manifest'])
    raw = mp.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec['manifest_sha256']:
        raise RuntimeError('hdsim: manifest changed')
    ent = json.loads(raw.decode('utf-8'))['reqs'][str(i)]
    if sha1(stats.tab) != ent['base_sha1']:
        raise RuntimeError(f'hdsim: BASE table of request {i} is not the offline one')
    t = ent['tables'][spec['variant']]
    new = np.load(mp.parent / 'tabs' / t['file'])
    if new.dtype != np.float32 or new.shape != stats.tab.shape or sha1(new) != t['sha1']:
        raise RuntimeError(f'hdsim: stored table {t["file"]} is not the offline one')
    stats.tab = np.ascontiguousarray(new)
    stats.hdsim_prov = dict(variant=spec['variant'], req=int(i), sha1=t['sha1'])
    return stats


def provenance(stats):
    p = dict(getattr(stats, 'hdsim_prov', None) or {})
    p['reached'] = bool(p) and sha1(stats.tab) == p.get('sha1')
    return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('tables', 'oracles', 'dist'))
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    dict(tables=cmd_tables, oracles=cmd_oracles, dist=cmd_dist)[a.cmd](a)
