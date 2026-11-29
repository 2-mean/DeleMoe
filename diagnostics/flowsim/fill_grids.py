"""fill grids (2026-10-15): fair references for the synthesis (not new directions). Additive wrapper of run.grid.
  belp1   : Belady eviction WITH the same P1 prefetch (r 0.75 = pub's, r 0.85 = ours) -> fair eviction headroom
  fairpub : erdL part +P1 where missing (big GPUs, 4090 C821/C636 at link 100/200) -> a fair public-design baseline
  h100c821: H100 hardware with a 4090-sized cache (C821) -> separates cache size from GPU speed for the pattern gain
  belp1v3 : belp1's C821/C636 r0.85 rows on validation3
"""
import copy
from diagnostics.flowsim import run as R


def _pb(name):
    return copy.deepcopy(next(c for c in R.grid('pbc2') if c['name'] == name))


def _p1(r):
    return dict(_pb('PB 4090 C821 erd +P1')['p1'], r1=r)


def belp1():
    out = []
    def add(tag, base, cap, gpu='4090', link=None, r=.85, split=None):
        d = _pb(base); d['cap'], d['gpu'] = cap, gpu
        d['p1'] = _p1(r)
        if link: d['hw'] = dict(d.get('hw') or {}, link_gbs=link)
        if split: d['split'] = split
        d['name'] = f'BL {tag} {gpu} C{cap} {base.split()[-1]} +P1r{r}'
        out.append(d)
    for cap in (376, 636, 821, 1000, 1500, 2015):
        for r in (.75, .85):
            add('L23.9', 'PB 4090 C821 belady', cap, link=23.9, r=r)
    for cap in (636, 821):
        for link in (100.0, 200.0):
            for r in (.75, .85):
                add(f'L{link:g}', 'PB 4090 C821 belady', cap, link=link, r=r)
        for r in (.75, .85):
            add('L23.9', 'PB 4090 C821 belady part', cap, link=23.9, r=r)
    for gpu, cap in (('l40s', 2015), ('h100', 3987), ('pro6000', 4894)):
        for r in (.75, .85):
            add('def', 'PB 4090 C821 belady', cap, gpu=gpu, r=r)
    return out


def belp1v3():
    out = []
    for c in belp1():
        if c['gpu'] == '4090' and c['cap'] in (636, 821) and c['name'].startswith('BL L23.9') and c['p1']['r1'] == .85:
            d = copy.deepcopy(c); d['split'] = 'validation3'; d['name'] = 'V3 ' + c['name']; out.append(d)
    return out


def fairpub():
    out = []
    base = _pb('PB 4090 C821 erdL part +P1')
    for gpu, cap in (('l40s', 2015), ('h100', 3987), ('pro6000', 4894)):
        d = copy.deepcopy(base); d['gpu'], d['cap'] = gpu, cap; d['name'] = f'FP {gpu} C{cap} erdL part +P1'; out.append(d)
    for cap in (636, 821):
        b = _pb(f'PB 4090 C{cap} erdL part +P1')
        for link in (100.0, 200.0):
            d = copy.deepcopy(b); d['hw'] = dict(d.get('hw') or {}, link_gbs=link)
            d['name'] = f'FP L{link:g} 4090 C{cap} erdL part +P1'; out.append(d)
    return out


def h100c821():
    out = []
    for row in ('erdL +P1', 'erd-pbcp +P1', 'erd +P1', 'sys moeinf', 'sys moeinf part', 'belady'):
        d = _pb(f'PB 4090 C821 {row}'); d['gpu'] = 'h100'; d['name'] = f'HC h100 C821 {row}'; out.append(d)
    return out


def _pv(stats):
    d = _pb('PB 4090 C821 erd-pbce +P1'); d['stats'] = stats; d['pf_victim'] = 'policy'; return d


def pbcewide():
    # the USEFUL statistic (erd-pbce pv, lsfix R1) and erd-pbcp pv in every condition the synthesis uses
    out = []
    def add(name, d): d['name'] = name; out.append(d)
    for st, tag in (('erd-pbce', 'erd-pbce pv +P1'), ('erd-pbcp', 'erd-pbcp pv +P1')):
        add(f'PW twin 4090 C821 {tag}', _pv(st))                      # = lsfix 'LF 4090 C821 ...' (reproduction check)
        for cap in (1000, 1500, 2015):
            d = _pv(st); d['cap'] = cap; add(f'PW 4090 C{cap} {tag}', d)
        for gpu, cap in (('l40s', 2015), ('h100', 3987), ('pro6000', 4894)):
            d = _pv(st); d['gpu'], d['cap'] = gpu, cap; add(f'PW {gpu} C{cap} {tag}', d)
        d = _pv(st); d['gpu'] = 'h100'; add(f'PW h100hw C821 {tag}', d)
        for cap in (636, 821):
            for link in (100.0, 200.0):
                d = _pv(st); d['cap'] = cap; d['hw'] = dict(d.get('hw') or {}, link_gbs=link)
                add(f'PW L{link:g} 4090 C{cap} {tag}', d)
    return out


def pbcewidev3():
    # val3 replication at the caps where it was missing (C1000, C1500): public rows, Belady, erdL, erd-pbcp, erd-pbce pv
    out = []
    for cap in (1000, 1500):
        for row in ('sys moeinf', 'sys moeinf part', 'belady', 'erdL +P1', 'erd-pbcp +P1'):
            d = _pb(f'PB 4090 C821 {row}'); d['cap'] = cap; d['split'] = 'validation3'
            d['name'] = f'V3 PW 4090 C{cap} {row}'; out.append(d)
        d = _pv('erd-pbce'); d['cap'] = cap; d['split'] = 'validation3'; d['name'] = f'V3 PW 4090 C{cap} erd-pbce pv +P1'
        out.append(d)
    return out


G = {'pbcewide': pbcewide, 'pbcewidev3': pbcewidev3, 'belp1': belp1, 'belp1v3': belp1v3, 'fairpub': fairpub, 'h100c821': h100c821}
_grid0 = R.grid


def grid(name):
    return G[name]() if name in G else _grid0(name)


R.grid = grid

if __name__ == '__main__':
    R.main()
