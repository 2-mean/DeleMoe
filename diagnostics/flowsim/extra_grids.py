"""extra grids (2026-10-14, queued for unattended run). Additive wrapper of run.grid (like spec_grid.py).
  capx    : 4090 cache-size sweep (pbc2's 4090 C821 rows without grul1) at caps 376, 1000, 1500, 2015
            -> how the eviction share and the statistics' gain change with cache size (small cache = little room?)
  linkbig : L40S / H100 eviction-only rows of pbc2 at link 12, 100, 200 GB/s (defaults 25 / 55 are pbc2 itself)
  python -m diagnostics.flowsim.extra_grids --grid capx --out diagnostics/flowsim/out/capx.jsonl --reqs 64 --stride 2 --workers 54
  lsfix   : (2026-10-15) what survives of LS + the PbC statistics: erd-pbce pv (R1), hazard-E erd-pbch pv (R2), the
            per-layer-pass LS class (engine lsf_pl) with erd's E, references; val even --reqs 64 --stride 2
            (2026-10-16 amendment, reported rows: lsf_pl with a constant pi, P1 without the T3 tier, cold big GPUs)
  lsfixv3 : lsfix's 4090 decision rows + val even's fastest public row per cap on val3, --reqs 128 --stride 1
            (requires the corresponding v3 routing data)
"""
import copy
from diagnostics.flowsim import run as R

CAPS = (376, 1000, 1500, 2015)
LINKS_BIG = (12.0, 100.0, 200.0)


def capx():
    base = [c for c in R.grid('pbc2') if c['name'].startswith('PB 4090 C821 ') and 'grul1' not in c['name']]
    out = []
    for cap in CAPS:
        for c in base:
            d = copy.deepcopy(c)
            d['name'] = c['name'].replace('PB 4090 C821', f'CX 4090 C{cap}', 1)
            d['cap'] = cap
            if d.get('lcap') is not None and not isinstance(d['lcap'], str):
                d['lcap'] = [max(1, cap // R.L)] * R.L
            out.append(d)
    return out


def linkbig():
    base = [c for c in R.grid('pbc2') if c['name'].startswith(('PB l40s', 'PB h100'))]
    out = []
    for g in LINKS_BIG:
        for c in base:
            d = copy.deepcopy(c)
            d['name'] = c['name'].replace('PB ', f'LB{g:g} ', 1)
            d['hw'] = dict(c.get('hw') or {}, link_gbs=g)
            out.append(d)
    return out


def gruk2():
    out = []
    for c in R.grid('pbc2'):
        if c['name'].endswith('grul1 D376') and c['name'].startswith('PB 4090 '):
            for nm in ('grulk2',):
                d = copy.deepcopy(c)
                d['name'] = c['name'].replace('PB ', 'GK ', 1).replace('grul1', nm)
                d['p3'] = dict(c['p3'], ext=nm, ext_cal=nm)
                out.append(d)
    return out


def p1x():
    # prefetch-quality sweep on pbc2's 4090 rows (not the public systems, which carry their own P1):
    # no prefetch / P1 recall 0.5 / 1.0 (pbc2 itself is 0.85) -> does the eviction gain survive weak or perfect prefetch?
    base = [c for c in R.grid('pbc2') if c['name'].startswith('PB 4090 ') and ' sys ' not in c['name']]
    out = []
    for tag, r1 in (('P0', None), ('P0.5', .5), ('P1.0', 1.)):
        for c in base:
            d = copy.deepcopy(c)
            d['name'] = c['name'].replace('PB 4090', f'PX{tag} 4090', 1)
            if d.get('p1'):
                if r1 is None:
                    d.pop('p1'); d.pop('pf_victim', None)
                else:
                    d['p1'] = dict(d['p1'], r1=r1)
            out.append(d)
    return out


ROWS_X = ('lru +P1', 'sys moeinf', 'sys moeinf part', 'belady', 'belady part', 'erd +P1', 'erdL +P1', 'erd-pbcp +P1',
          'erd-pbce +P1')


def _base821(rows):
    return [c for c in R.grid('pbc2') if c['name'].startswith('PB 4090 C821 ') and c['name'][len('PB 4090 C821 '):] in rows]


def capxlink():
    # cache size x link speed on 4090 (does the eviction share and the statistics' gain move with both?)
    out = []
    for cap in (376, 636, 821, 1000, 1500, 2015):
        for g in (6.0, 12.0, 23.9, 50.0, 100.0):
            for c in _base821(ROWS_X):
                d = copy.deepcopy(c)
                d['name'] = c['name'].replace('PB 4090 C821', f'XL{g:g} 4090 C{cap}', 1)
                d['cap'] = cap
                d['hw'] = dict(c.get('hw') or {}, link_gbs=g)
                out.append(d)
    return out


def bigp1():
    # big GPUs WITH the same P1 prefetch as the 4090 rows (pbc2 ran them eviction-only)
    rows = ROWS_X + ('erd part +P1', 'erd-pbcp part +P1', 'lru part +P1')
    out = []
    for gpu, cap in (('l40s', 2015), ('h100', 3987), ('pro6000', 4894)):
        for c in _base821(rows):
            d = copy.deepcopy(c)
            d['name'] = c['name'].replace('PB 4090 C821', f'BP {gpu} C{cap}', 1)
            d['cap'], d['gpu'] = cap, gpu
            out.append(d)
    return out


def v3x():
    # the link and cache sweeps' key rows again on val3 (128 fresh requests)
    rows = ('sys moeinf', 'sys moeinf part', 'belady', 'erdL +P1', 'erd-pbcp +P1', 'lru +P1')
    out = []
    for cap, g in [(821, 6.0), (821, 23.9), (821, 100.0), (636, 6.0), (636, 23.9), (636, 100.0), (376, 23.9), (2015, 23.9)]:
        for c in _base821(rows):
            d = copy.deepcopy(c)
            d['name'] = c['name'].replace('PB 4090 C821', f'V3X{g:g} 4090 C{cap}', 1)
            d['cap'], d['split'] = cap, 'validation3'
            d['hw'] = dict(c.get('hw') or {}, link_gbs=g)
            out.append(d)
    return out


# ── lsfix grids ──
# Least-Stale variants using PbC statistics:
#   R1 erd-pbce pv  : erd with pbc-E's pi (existing hook name; pv = pf_victim 'policy': the key picks every victim)
#   R2 erd-pbch pv  : hazard-E (pbc_erd.HAZ_OF): erd's d0 + L sum_k S_k with S_k from pbcP's window models instead of
#                     (1 - pi)^k; run only when the trace gate (lsfix_report gate0, cal 0-63) passes
#   lsf+<src>-E     : engine lsf_pl = LS's class on a per-layer pass + erd's E inside (the repaired LS combination;
#                     reported, with pre-registered predictions), <src> = pbcp (PbC hook) / erd (shipped Stats model)
# 2026-10-16 amendment (design / code reviews; reported rows, no decision reads them):
#   lsf+const       : lsf_pl with pi 'const' (run.ConstPi) = SpecMD's ls_cyc with only its class bit made per-layer
#   lru / ls_cyc unprot +P1 : paper1's P1 with p1 protect False (engine p1_tier): no T3 tier for P1-named pages, i.e.
#                     SpecMD's own mechanism (LS protects named / prefetched experts through its class) against LRU;
#                     'lru +P1' = paper1's row (twin)
#   <row> cold      : L40S / H100 from a cold start (prompt 0: no prefill) for lru part, ls_cyc, lsf+const
# References identical in config to earlier rows (lsfix_report's reproduction gate): erd-pbcp / erd-pbcp pv / ls_cyc /
# ls_age (+P1) = lsx2 'LX ...' (ls_cyc / ls_age also paper1 'PP ...'; erd-pbcp at C636 / C821 and erd-pbce also pbc2
# 'PB ...'); big GPUs lru part / ls_cyc / ls_age / erd-pbcp = lsx2, erd-pbce = pbc2. 4090: paper1's P1 (0.85, rank
# score kappa 0.7), shared pool; L40S C2015 / H100 C3987: eviction only. Decision rows of every cap first.
LF_CAPS = (188, 376, 636, 821)
LF_BIG = (('l40s', 2015), ('h100', 3987))
LF_V3_PUB = {188: 'sys moeinf', 376: 'sys moeinf', 636: 'sys moeinf', 821: 'sys moeinf part'}   # val even's fastest


def _lf_rows():
    p1 = dict(R.P1(.85), rank='score', rank_kappa=.7)
    pv = dict(pf_victim='policy', p1=p1)
    dec = (('erd-pbcp +P1', dict(stats='erd-pbcp', pf_victim='fld', p1=p1)),
           ('erd-pbcp pv +P1', dict(stats='erd-pbcp', **pv)),
           ('erd-pbce pv +P1', dict(stats='erd-pbce', **pv)),
           ('erd-pbch pv +P1', dict(stats='erd-pbch', **pv)),
           ('ls_cyc +P1', dict(stats='ls_cyc', **pv)),
           ('ls_age +P1', dict(stats='ls_age', **pv)))
    unprot = dict(pf_victim='policy', p1=dict(p1, protect=False))
    rep = (('erd-pbce +P1', dict(stats='erd-pbce', pf_victim='fld', p1=p1)),
           ('lsf+pbcp-E +P1', dict(stats='lsf_pl', pi='erd-pbcp', **pv)),
           ('lsf+erd-E +P1', dict(stats='lsf_pl', pi='erd', **pv)),
           ('lsf+const +P1', dict(stats='lsf_pl', pi='const', **pv)),                  # 2026-10-16 amendment
           ('lru +P1', dict(pf_victim='policy', p1=p1)),                                 # = paper1 (no 'stats' key)
           ('lru unprot +P1', copy.deepcopy(unprot)),
           ('ls_cyc unprot +P1', dict(stats='ls_cyc', **copy.deepcopy(unprot))))
    big = (('lru part', dict(stats='lru', partition=True)), ('ls_cyc', dict(stats='ls_cyc')),
           ('ls_age', dict(stats='ls_age')), ('erd-pbcp', dict(stats='erd-pbcp')), ('erd-pbce', dict(stats='erd-pbce')),
           ('erd-pbch', dict(stats='erd-pbch')), ('lsf+pbcp-E', dict(stats='lsf_pl', pi='erd-pbcp')),
           ('lsf+erd-E', dict(stats='lsf_pl', pi='erd')),
           ('lsf+const', dict(stats='lsf_pl', pi='const')),                               # 2026-10-16 amendment
           ('lru part cold', dict(stats='lru', partition=True, prompt=0)),
           ('ls_cyc cold', dict(stats='ls_cyc', prompt=0)),
           ('lsf+const cold', dict(stats='lsf_pl', pi='const', prompt=0)))
    return dec, rep, big


def lsfix():
    dec, rep, big = _lf_rows()
    out = []
    for part in (dec, rep):
        for cap in LF_CAPS:
            for k, kw in part:
                out.append(dict(name=f'LF 4090 C{cap} {k}', cap=cap, gpu='4090', **copy.deepcopy(kw)))
    for gpu, cap in LF_BIG:
        for k, kw in big:
            out.append(dict(name=f'LF {gpu} C{cap} {k}', cap=cap, gpu=gpu, **copy.deepcopy(kw)))
    return out


def lsfixv3():
    """the 4090 decision rows on val3 (run_lsfix.sh: always erd-pbcp / erd-pbcp pv / erd-pbce pv / ls_cyc and the pub row;
    erd-pbch pv only when R2 passed on val even), pub = val even's fastest public config of each cap (paper1's row)"""
    dec, _, _ = _lf_rows()
    keep = ('erd-pbcp +P1', 'erd-pbcp pv +P1', 'erd-pbce pv +P1', 'erd-pbch pv +P1', 'ls_cyc +P1')
    pp = {c['name']: c for c in R.grid('paper1')}
    v3 = dict(split='validation3')
    out = []
    for cap in LF_CAPS:
        for k, kw in dec:
            if k in keep:
                out.append(dict(name=f'V3 LF 4090 C{cap} {k}', cap=cap, gpu='4090', **copy.deepcopy(kw), **v3))
        c = copy.deepcopy(pp[f'PP 4090 C{cap} {LF_V3_PUB[cap]}'])
        c.update(name=f'V3 PP 4090 C{cap} {LF_V3_PUB[cap]}', **v3)
        out.append(c)
    return out


_GX = {'capx': capx, 'linkbig': linkbig, 'gruk2': gruk2, 'p1x': p1x, 'capxlink': capxlink, 'bigp1': bigp1, 'v3x': v3x,
       'lsfix': lsfix, 'lsfixv3': lsfixv3}
_grid0 = R.grid


def grid(name):
    return _GX[name]() if name in _GX else _grid0(name)


R.grid = grid

if __name__ == '__main__':
    R.main()
