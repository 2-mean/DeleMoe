"""grids pbcg / pbcgv3 (2026-10-16): erd-pbceg = pbc-E's pi fused with the layer-wise GRU grul1 (pbc_erd.FUSE_OF).
Additive wrapper of run.grid on top of extra_grids (lsfix / lsfixv3 are the twins).
  pbcg      : val even (--reqs 64 --stride 2), 4090 C188 / C376 / C636 / C821:
              'PG 4090 C{cap} erd-pbceg pv +P1' (candidate) = lsfix's 'LF 4090 C{cap} erd-pbce pv +P1' with stats
              erd-pbceg, and 'PG 4090 C{cap} erd-pbce pv +P1' (comparator) = that lsfix row (V-R twin). 8 rows.
  pbcgv3    : val3 (--reqs 128 --stride 1): the same 8 rows as 'V3 PG 4090 ...' from lsfixv3's 'V3 LF 4090 C{cap}
              erd-pbce pv +P1' (its public rows are read from lsfixv3, not rerun). 8 rows.
  pbcgr     : REPORTED only, val even (--reqs 64 --stride 2): 'PG 4090 C{cap} erd-pbcer pv +P1' = the comparator with
              stats erd-pbcer (pbc-E refit per bucket on hold without the GRU; splits D into refit and GRU). 4 rows.
  pbcgsmoke : LOCAL code smoke only, never a decision set: the C821 rows (candidate, comparator, erd-pbcer), paper1's
              four C821 public rows and its Belady row as 'PSc 4090 C821 ...' on the calibration split (cal requests
              are outside F and every decision set);
  pbcgsmokev: the same rows as 'PSv 4090 C821 ...' on the validation split, odd requests only (--first odd, --stride
              even; __main__ checks the arguments run.main parsed and refuses anything else).
  python -m diagnostics.flowsim.pbcg_grids --grid pbcg --out diagnostics/flowsim/out/pbcg.jsonl --reqs 64 --stride 2 --workers 54
"""
import argparse
import copy

from diagnostics.flowsim import extra_grids  # noqa: F401  (registers lsfix / lsfixv3 with run.grid)
from diagnostics.flowsim import run as R

CAPS = (188, 376, 636, 821)
CAND, COMP, RECAL = 'erd-pbceg pv +P1', 'erd-pbce pv +P1', 'erd-pbcer pv +P1'
SMOKE_PUB = ('sys hobbit', 'sys moeinf', 'sys moeinf part', 'sys promoe part', 'belady')


def _from(by, spre, cap, st, pre, k):
    t = by[f'{spre} C{cap} {COMP}']
    d = copy.deepcopy(t)
    assert d['stats'] == 'erd-pbce' and d['pf_victim'] == 'policy', d
    d['stats'] = st
    d['name'] = f'{pre} C{cap} {k}'
    return d


def _by(src):
    return {c['name']: c for c in R.grid(src)}


def _pair(src, pre, spre):
    by = _by(src)
    return [_from(by, spre, cap, st, pre, k) for cap in CAPS for k, st in ((CAND, 'erd-pbceg'), (COMP, 'erd-pbce'))]


def pbcg():
    return _pair('lsfix', 'PG 4090', 'LF 4090')


def pbcgv3():
    out = _pair('lsfixv3', 'V3 PG 4090', 'V3 LF 4090')
    assert all(c['split'] == 'validation3' for c in out)
    return out


def pbcgr():
    by = _by('lsfix')
    return [_from(by, 'LF 4090', cap, 'erd-pbcer', 'PG 4090', RECAL) for cap in CAPS]


def _smoke(split, tag):
    out = [c for c in pbcg() + pbcgr() if ' C821 ' in c['name']]
    pp = {c['name']: c for c in R.grid('paper1')}
    out += [copy.deepcopy(pp[f'PP 4090 C821 {k}']) for k in SMOKE_PUB]
    for c in out:
        c['name'] = f'{tag} 4090 C821 ' + c['name'].split(' C821 ', 1)[1]
        assert 'split' not in c
        if split != 'validation':
            c['split'] = split
    return out


def pbcgsmoke():
    return _smoke('calibration', 'PSc')


def pbcgsmokev():
    return _smoke('validation', 'PSv')


def _smoke_check(ns):
    """pbcgsmokev may only run odd validation requests (val even is a decision set): ns = run.main's parsed arguments"""
    if getattr(ns, 'grid', None) == 'pbcgsmokev' and (ns.first % 2 == 0 or ns.stride % 2 != 0):
        raise SystemExit(f'pbcgsmokev: odd validation requests only (--first odd --stride even; got --first {ns.first} '
                         f'--stride {ns.stride})')


def install_guard():
    """check the arguments run.main parses (whatever spelling argparse accepted: '--grid=x', '--gr x', ...) before it
    builds a grid; returns the undo"""
    orig = argparse.ArgumentParser.parse_args

    def parse_args(self, *a, **k):
        ns = orig(self, *a, **k)
        _smoke_check(ns)
        return ns
    argparse.ArgumentParser.parse_args = parse_args
    return lambda: setattr(argparse.ArgumentParser, 'parse_args', orig)


G = {'pbcg': pbcg, 'pbcgv3': pbcgv3, 'pbcgr': pbcgr, 'pbcgsmoke': pbcgsmoke, 'pbcgsmokev': pbcgsmokev}
_grid0 = R.grid


def grid(name):
    return G[name]() if name in G else _grid0(name)


R.grid = grid

if __name__ == '__main__':
    install_guard()
    R.main()
