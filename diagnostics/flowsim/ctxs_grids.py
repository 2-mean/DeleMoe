# -*- coding: utf-8 -*-
"""ctxs grid (2026-11-14). Additive wrapper of run.grid (as tsim_grids.py).
Every row = BASE's config (lsfix 'LF 4090 C{cap} erd-pbce pv +P1') + split 'ctxs' (+ tokens 16 in a dry run) + the
key 'ctxs' = dict(role, manifest, manifest_sha256) (ctxs.swap; the sha256 is that of CTXS_OUT/ctxs_sources.json when
the grid is built, and swap refuses another file). Names 'CX 4090 C{cap} <role>', role in EXIST OWN POOL WRONG.
Requests = every request of the split file (--first 0 --reqs <n> --stride 1, n = 4 x requests per type); run.py loads
the split from env CTXS_ROUTES, which must name CTXS_OUT/ctxs_routes.npz.
  python -m diagnostics.flowsim.ctxs_grids --grid ctxs --out OUT/ctxs_sim.jsonl --first 0 --reqs 256 --workers 54
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from diagnostics.flowsim import extra_grids  # noqa: F401,E402  (registers lsfix with run.grid)
from diagnostics.flowsim import run as R  # noqa: E402
from diagnostics.flowsim import ctxs as CX  # noqa: E402

CAPS = (636, 821)
BASE_SRC = ('lsfix', 'LF 4090 C{cap} erd-pbce pv +P1')
GRID = 'ctxs'
PRE = 'CX'


def base(cap):
    by = {c['name']: c for c in R.grid(BASE_SRC[0])}
    c = copy.deepcopy(by[BASE_SRC[1].format(cap=cap)])
    assert c['stats'] == 'erd-pbce' and c['pf_victim'] == 'policy' and 'split' not in c and 'tokens' not in c \
        and not any(k in c for k in CX.OTHER_HOOKS + ('ctxs', 'bypass', 'pf_guard', 'prompt')), c
    c['split'] = 'ctxs'
    if CX.dry():
        c['tokens'] = CX.DRY_TOKENS
    return c


def spec(role, d=None):
    m = Path(d or CX.odir()) / 'ctxs_sources.json'
    if not m.exists():
        raise SystemExit(f'ctxs manifest missing: {m} (stage split)')
    return dict(role=role, manifest=str(m), manifest_sha256=CX.sha256_file(m))


def name(cap, role):
    return f'{PRE} 4090 C{cap} {role}'


def rows(spec_dir=None):
    out = []
    for cap in CAPS:
        for role in CX.ROLES:
            c = base(cap)
            c['name'] = name(cap, role)
            c['ctxs'] = spec(role, spec_dir)
            out.append(c)
    assert len({c['name'] for c in out}) == len(CAPS) * len(CX.ROLES)
    return out


_grid0 = R.grid


def grid(nm):
    return rows() if nm == GRID else _grid0(nm)


R.grid = grid


def n_requests(d=None):
    m = Path(d or CX.odir()) / 'ctxs_sources.json'
    return json.loads(m.read_text(encoding='utf-8'))['n']


def install_guard():
    orig = argparse.ArgumentParser.parse_args

    def parse_args(self, *a, **k):
        ns = orig(self, *a, **k)
        if getattr(ns, 'grid', None) == GRID:
            want = (0, n_requests(), 1)
            if (ns.first, ns.reqs, ns.stride) != want:
                raise SystemExit(f'{GRID}: registered --first/--reqs/--stride {want} (got {ns.first} {ns.reqs} {ns.stride})')
            if getattr(ns, 'only', None):
                raise SystemExit(f'{GRID}: --only is not allowed')
            rf = CX.odir() / 'ctxs_routes.npz'
            if os.environ.get('CTXS_ROUTES') != str(rf):
                raise SystemExit(f'{GRID}: CTXS_ROUTES must be {rf} (got {os.environ.get("CTXS_ROUTES")})')
            man = json.loads((CX.odir() / 'ctxs_sources.json').read_text(encoding='utf-8'))
            if CX.sha256_file(rf) != man['routes_file_sha256']:
                raise SystemExit(f'{GRID}: {rf} is not the manifest\'s split file')
        return ns
    argparse.ArgumentParser.parse_args = parse_args


if __name__ == '__main__':
    install_guard()
    R.main()
