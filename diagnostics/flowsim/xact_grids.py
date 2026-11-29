# -*- coding: utf-8 -*-
"""xact grids (2026-11-09). Additive wrapper of run.grid (as jsel_grids.py).
Every row = BASE's config (lsfix 'LF 4090 C{cap} erd-pbce pv +P1') + 'split' (+ the row's overrides and its 'xact'
or 'jsel' key). Rows are named '<prefix> 4090 C{cap} <label>' with the NOMINAL cap (R3 / R4 run at cap C - 2).

grid       set (registered request arguments)                       rows per cap
xactconf3  validation3 --first 0 --reqs 128 (val3, PRIMARY)          13 (ROWS)
xactconf   validation --first 0 --reqs 64 --stride 2 (val even)     13
xactref3   DRY ONLY: 'JS3 4090 C{cap} BASE' / 'ORACLE' built as jsel_grids builds them (the G2 reference of a dry run)
xactref    DRY ONLY: 'JSC ...' (as above, val even)
DRY run (env XACT_DRY=1; independent of JSEL_DRY): tokens 16 set HERE (asserted), val3 16 / 17 (--first 16 --reqs 2),
val even 16 / 18 (--first 16 --reqs 2 --stride 2). The dry grid has exactly the rows of the real grid.
  python -m diagnostics.flowsim.xact_grids --grid xactconf3 --out OUT/xactconf3.jsonl --first 0 --reqs 128 --workers 54
  python -m diagnostics.flowsim.xact_grids envcheck
"""
import argparse
import copy
import os
import sys
from pathlib import Path

from diagnostics.flowsim import extra_grids  # noqa: F401  (registers lsfix with run.grid)
from diagnostics.flowsim import run as R

HERE = Path(__file__).resolve().parent
CAPS = (636, 821)
BASE_SRC = ('lsfix', 'LF 4090 C{cap} erd-pbce pv +P1')
B = 2                                      # staging slots of R3 / R4 (smallest b with no 'staging full' on the probe)
SETS = {'xactconf3': ('validation3', [(0, 128, 1)]), 'xactconf': ('validation', [(0, 64, 2)]),
        'xactref3': ('validation3', None), 'xactref': ('validation', None)}
DRY_SETS = {'xactconf3': [(16, 2, 1)], 'xactconf': [(16, 2, 2)], 'xactref3': [(16, 2, 1)], 'xactref': [(16, 2, 2)]}
PRE = {'xactconf3': 'XA3', 'xactconf': 'XAC', 'xactref3': 'JS3', 'xactref': 'JSC'}
REF_OF = {'xactconf3': 'xactref3', 'xactconf': 'xactref'}
DRY_TOKENS = 16
A = dict(M='all', mask=False, phase='decode', tie='formula', bp=False, pf=None)
PRIMARY = ('BASE', 'R1', 'R2', 'R3', 'R4')
DIAG = ('R2m', 'R2t', 'R2pf', 'R3+')
REFR = ('R3-P0', 'R4-PF1', 'R4-PF8', 'ENG-BEL')
LABELS = PRIMARY + DIAG + REFR


def dry():
    return os.environ.get('XACT_DRY', '0') == '1'


def base(cap, split):
    by = {c['name']: c for c in R.grid(BASE_SRC[0])}
    c = copy.deepcopy(by[BASE_SRC[1].format(cap=cap)])
    assert c['stats'] == 'erd-pbce' and c['pf_victim'] == 'policy' and 'split' not in c and 'tokens' not in c \
        and 'jsel' not in c and 'xact' not in c and 'bypass' not in c and 'pf_guard' not in c, c
    c['split'] = split
    if dry():
        c['tokens'] = DRY_TOKENS
    return c


def row_defs(cap):
    """(label, cfg overrides, xact spec or None); overrides 'p1': None removes P1. Bypass b and cache C of every row
    are explicit (prereg 'Rows')."""
    p1 = by_p1(cap)
    pf1 = dict(p1, r1=1.0, early=1.0)                                   # perfect next-layer names (= P1(1.0))
    pf8 = dict(D=8, r1=1.0, dec=0., early=1.0, early_layers=2, rank=p1['rank'], rank_kappa=p1['rank_kappa'])
    bp = dict(A, bp=True)
    return [('BASE', {}, None),                                          # b 0, C
            ('R1', dict(jsel=dict(scorer='oracle')), None),              # b 0, C
            ('R2', {}, dict(A)),                                         # b 0, C
            ('R3', dict(bypass=B, cap=cap - B), bp),                     # b 2, C - 2
            ('R4', dict(bypass=B, cap=cap - B), dict(bp, pf='oracle')),  # b 2, C - 2
            ('R2m', {}, dict(A, mask=True)),                             # b 0, C
            ('R2t', {}, dict(A, tie='stamp')),                           # b 0, C
            ('R2pf', {}, dict(A, pf='oracle')),                          # b 0, C
            ('R3+', dict(bypass=B), bp),                                 # b 2, C (engine semantics: 2 extra slots)
            ('R3-P0', dict(bypass=B, cap=cap - B, p1=None), bp),         # b 2, C - 2, no P1
            ('R4-PF1', dict(bypass=B, cap=cap - B, p1=pf1), dict(bp, pf='oracle')),   # b 2, C - 2
            ('R4-PF8', dict(bypass=B, cap=cap - B, p1=pf8), dict(bp, pf='oracle')),   # b 2, C - 2
            ('ENG-BEL', dict(stats='belady'), None)]                     # b 0, C, engine Belady (prefill too)


def by_p1(cap):
    return copy.deepcopy({c['name']: c for c in R.grid(BASE_SRC[0])}[BASE_SRC[1].format(cap=cap)]['p1'])


def make_row(grid, cap, label, ov, xs):
    c = base(cap, SETS[grid][0])
    c['name'] = f'{PRE[grid]} 4090 C{cap} {label}'
    for k, v in copy.deepcopy(ov).items():
        if k == 'p1' and v is None:
            c.pop('p1', None)
        else:
            c[k] = v
    if xs is not None:
        c['xact'] = copy.deepcopy(xs)
    return c


def rows(grid):
    if grid in ('xactref3', 'xactref'):
        if not dry():
            raise SystemExit(f'{grid}: dry run only (the real G2 reference is the stored jsel jsonl)')
        out = []
        for cap in CAPS:
            for lab, ov in (('BASE', {}), ('ORACLE', dict(jsel=dict(scorer='oracle')))):
                out.append(make_row(grid, cap, lab, ov, None))
        return out
    out = [make_row(grid, cap, lab, ov, xs) for cap in CAPS for lab, ov, xs in row_defs(cap)]
    names = [c['name'] for c in out]
    assert len(names) == len(set(names)) == len(CAPS) * len(LABELS), 'row names'
    if dry():
        assert all(c['tokens'] == DRY_TOKENS for c in out), 'dry: tokens'
    else:
        assert all('tokens' not in c for c in out), 'real: 128 tokens (default)'
    return out


_grid0 = R.grid


def grid(name):
    return rows(name) if name in SETS else _grid0(name)


R.grid = grid


def registered(name):
    if name not in SETS:
        return None
    if dry():
        return DRY_SETS[name]
    if SETS[name][1] is None:
        raise SystemExit(f'{name}: dry run only')
    return SETS[name][1]


def reqs(name):
    out = []
    for first, n, stride in registered(name):
        out += list(range(first, first + n * stride, stride))
    return out


def _check(ns):
    want = registered(getattr(ns, 'grid', None))
    if want is not None and (ns.first, ns.reqs, ns.stride) not in [tuple(w) for w in want]:
        raise SystemExit(f'{ns.grid}: registered --first/--reqs/--stride {want} (got {ns.first} {ns.reqs} {ns.stride})'
                         + (' [XACT_DRY]' if dry() else ''))
    if getattr(ns, 'only', None):
        raise SystemExit(f'{ns.grid}: --only is not allowed for the xact grids')


def install_guard():
    orig = argparse.ArgumentParser.parse_args

    def parse_args(self, *a, **k):
        ns = orig(self, *a, **k)
        _check(ns)
        return ns
    argparse.ArgumentParser.parse_args = parse_args
    return lambda: setattr(argparse.ArgumentParser, 'parse_args', orig)


def envcheck():
    """every registered request of both sets loads (as run.run_one builds it)"""
    R.init()
    n = 0
    for g in ('xactconf3', 'xactconf'):
        split = SETS[g][0]
        for i in reqs(g):
            R.make_request(i, 128, DRY_TOKENS if dry() else 128, split)
            n += 1
    print(f'envcheck: {n} requests load (dry {dry()})')


def _cost_job(job):
    import time
    t0 = time.perf_counter()
    r = R.run_safe(job)
    return dict(name=job[1]['name'], sec=time.perf_counter() - t0, decode_ms=r.get('decode_ms'), error=r.get('error'))


def cost(argv):
    """per-row cost: every row of the real grid at both caps on CALIBRATION request --req (never val3 / val even),
    --tokens decode tokens, all rows in parallel (the contention of the real grid)"""
    import json
    import time
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--req', type=int, default=0)
    ap.add_argument('--workers', type=int, default=54)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    jobs = []
    for c in rows('xactconf3'):
        c = dict(c, split='calibration', tokens=a.tokens, name=c['name'].replace('XA3', 'XCOST'))
        jobs.append((a.req, c))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=R.MP, initializer=R.init) as pool:
        res = list(pool.map(_cost_job, jobs, chunksize=1))
    err = [r for r in res if r['error']]
    a.out.write_text(json.dumps(dict(tokens=a.tokens, req=a.req, wall=time.perf_counter() - t0, rows=res), indent=1),
                     encoding='utf-8')
    for r in res:
        print(f"cost {r['name']:<28} {r['sec']:7.1f} s  decode {r['decode_ms']}")
    print(f'cost: {len(res)} jobs, wall {time.perf_counter() - t0:.0f} s, errors {len(err)}')
    if err:
        print(err[0]['error'])
        raise SystemExit(1)


if __name__ == '__main__':
    if sys.argv[1:2] == ['envcheck']:
        envcheck()
    elif sys.argv[1:2] == ['cost']:
        cost(sys.argv[2:])
    else:
        install_guard()
        R.main()
