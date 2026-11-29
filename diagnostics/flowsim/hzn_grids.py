# -*- coding: utf-8 -*-
"""hzn grids (2026-11-09). Additive wrapper of run.grid (as xact_grids.py).
Every row = BASE's config (lsfix 'LF 4090 C{cap} erd-pbce pv +P1', built exactly as xact_grids.base builds it) + 'split'
+ 'step_log' True (per-step decode ms; reporting only) + the row's overrides. Names '<prefix> 4090 C{cap} <label>'.

grid       set (registered request arguments)                       rows per cap
hznconf3   validation3 --first 0 --reqs 128 (val3, PRIMARY)          12 (LABELS)
hznconf    validation --first 0 --reqs 64 --stride 2 (val even)     12
hznref3    DRY ONLY: 'XA3 4090 C{cap} BASE' / 'R2' as xact_grids builds them (the G2 reference of a dry run)
hznref     DRY ONLY: 'XAC ...' (as above, val even)
DRY run (env HZN_DRY=1): tokens 16 and end 12 set HERE (asserted), val3 16 / 17 (--first 16 --reqs 2), val even 16 / 18
(--first 16 --reqs 2 --stride 2). The dry grid has exactly the rows of the real grid.
  python -m diagnostics.flowsim.hzn_grids --grid hznconf3 --out OUT/hzn_conf3.jsonl --first 0 --reqs 128 --workers 54
  python -m diagnostics.flowsim.hzn_grids envcheck | cost --tokens 128 --reqs 0 1 --out F
"""
import argparse
import copy
import os
import sys
from pathlib import Path

from diagnostics.flowsim import extra_grids  # noqa: F401  (registers lsfix with run.grid)
from diagnostics.flowsim import xact_grids as XG
from diagnostics.flowsim import run as R

HERE = Path(__file__).resolve().parent
CAPS = (636, 821)
BASE_SRC = XG.BASE_SRC
SETS = {'hznconf3': ('validation3', [(0, 128, 1)]), 'hznconf': ('validation', [(0, 64, 2)]),
        'hznref3': ('validation3', None), 'hznref': ('validation', None)}
DRY_SETS = {'hznconf3': [(16, 2, 1)], 'hznconf': [(16, 2, 2)], 'hznref3': [(16, 2, 1)], 'hznref': [(16, 2, 2)]}
PRE = {'hznconf3': 'HZ3', 'hznconf': 'HZC', 'hznref3': 'XA3', 'hznref': 'XAC'}
DRY_TOKENS, DRY_END = 16, 12
REAL_END = 96
DINF = 10 ** 9                              # 'Hinf': every use known (D >= any distance in a 128-token request)
HD = (0, 47, 94, 188, 282, 376, 752)        # finite horizons (layers; 94 layers = 1 token)
HLABELS = tuple(f'H{d}' for d in HD) + ('Hinf',)
LABELS = ('BASE', 'EB0') + HLABELS + ('FULL', 'FULL-E')
FULL_SPEC = dict(XG.A)                      # = xact R2: M all, mask False, phase decode, tie formula, no bp / pf


def dry():
    return os.environ.get('HZN_DRY', '0') == '1'


def end_k():
    return DRY_END if dry() else REAL_END


def base(cap, split):
    """BASE exactly as xact_grids.base (without its XACT_DRY switch) + step_log; tokens 16 in a dry run"""
    by = {c['name']: c for c in R.grid(BASE_SRC[0])}
    c = copy.deepcopy(by[BASE_SRC[1].format(cap=cap)])
    assert c['stats'] == 'erd-pbce' and c['pf_victim'] == 'policy' and 'split' not in c and 'tokens' not in c \
        and 'jsel' not in c and 'xact' not in c and 'hzn' not in c and 'bypass' not in c and 'pf_guard' not in c \
        and 'step_log' not in c and 'pi' not in c, c
    c['split'] = split
    c['step_log'] = True
    if dry():
        c['tokens'] = DRY_TOKENS
    return c


def row_defs():
    """(label, cfg overrides): every row at cache C, bypass 0, BASE's P1"""
    out = [('BASE', {}),
           ('EB0', dict(stats='erdbel_h0', pi='erd-pbce'))]           # engine erdbel_h0: BASE without the P1 tier
    out += [(f'H{d}', dict(hzn=dict(D=d, end=None))) for d in HD]
    out += [('Hinf', dict(hzn=dict(D=DINF, end=None))),
            ('FULL', dict(xact=dict(FULL_SPEC))),
            ('FULL-E', dict(hzn=dict(D=DINF, end=end_k())))]
    return out


def make_row(grid, cap, label, ov):
    c = base(cap, SETS[grid][0])
    c['name'] = f'{PRE[grid]} 4090 C{cap} {label}'
    c.update(copy.deepcopy(ov))
    return c


def rows(grid):
    if grid in ('hznref3', 'hznref'):
        if not dry():
            raise SystemExit(f'{grid}: dry run only (the real G2 reference is the stored xact jsonl)')
        out = []
        for cap in CAPS:                    # xact_grids' BASE / R2 rows (no step_log), 16 tokens
            for lab, ov, xs in XG.row_defs(cap):
                if lab in ('BASE', 'R2'):
                    c = XG.make_row({'hznref3': 'xactconf3', 'hznref': 'xactconf'}[grid], cap, lab, ov, xs)
                    c['tokens'] = DRY_TOKENS
                    out.append(c)
        return out
    out = [make_row(grid, cap, lab, ov) for cap in CAPS for lab, ov in row_defs()]
    names = [c['name'] for c in out]
    assert len(names) == len(set(names)) == len(CAPS) * len(LABELS), 'row names'
    if dry():
        assert all(c['tokens'] == DRY_TOKENS for c in out), 'dry: tokens'
        assert all(c['hzn']['end'] == DRY_END for c in out if c['name'].endswith('FULL-E')), 'dry: end'
    else:
        assert all('tokens' not in c for c in out), 'real: 128 tokens (default)'
        assert all(c['hzn']['end'] == REAL_END for c in out if c['name'].endswith('FULL-E')), 'real: end'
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
                         + (' [HZN_DRY]' if dry() else ''))
    if getattr(ns, 'only', None):
        raise SystemExit(f'{ns.grid}: --only is not allowed for the hzn grids')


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
    for g in ('hznconf3', 'hznconf'):
        split = SETS[g][0]
        for i in reqs(g):
            R.make_request(i, 128, DRY_TOKENS if dry() else 128, split)
            n += 1
    print(f'envcheck: {n} requests load (dry {dry()})')


def _cost_job(job):
    import time
    t0 = time.perf_counter()
    r = R.run_safe(job)
    return dict(name=job[1]['name'], req=job[0], sec=time.perf_counter() - t0, error=r.get('error'))


def cost(argv):
    """per-row cost: every row of the real grid at both caps on CALIBRATION requests --reqs (never val3 / val even),
    --tokens decode tokens, all jobs in parallel (the contention of the real grid). Prints seconds only."""
    import json
    import time
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--reqs', type=int, nargs='+', default=[0])
    ap.add_argument('--workers', type=int, default=54)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(argv)
    jobs = []
    for i in a.reqs:
        for c in rows('hznconf3'):
            c = dict(c, split='calibration', tokens=a.tokens, name=c['name'].replace('HZ3', 'HZCOST'))
            if 'hzn' in c and c['hzn']['end'] is not None:
                c['hzn'] = dict(c['hzn'], end=min(c['hzn']['end'], a.tokens - 1))
            jobs.append((i, c))
    t0 = time.perf_counter()
    with ProcessPoolExecutor(min(a.workers, len(jobs)), mp_context=R.MP, initializer=R.init) as pool:
        res = list(pool.map(_cost_job, jobs, chunksize=1))
    err = [r for r in res if r['error']]
    wall = time.perf_counter() - t0
    a.out.write_text(json.dumps(dict(tokens=a.tokens, reqs=a.reqs, wall=wall, rows=res), indent=1), encoding='utf-8')
    for r in res:
        print(f"cost {r['name']:<28} req {r['req']} {r['sec']:7.1f} s")
    print(f'cost: {len(res)} jobs, wall {wall:.0f} s, mean {sum(r["sec"] for r in res) / len(res):.1f} s/job, '
          f'errors {len(err)}')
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
