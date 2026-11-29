# -*- coding: utf-8 -*-
"""Qwen3-30B-A3B grids (module m30_grids) (2026-10-17).

Run only with FLOWSIM_MODEL=qwen30b set in the shell (every row carries model 'qwen30b'; run.run_one refuses a row whose
model is not the process's). Rows are deep copies of the gapq templates (gapq_grids._templates(), the 235B rows at 4090
C821) with only these changed: name, cap, gpu (a GPU change drops the template's own link_gbs, as gapq _set), model,
the GRU / perfect rows' p3 (run.PLXL(4 x L = 192, name, 8, (8, 32, 47, 96, 144), K = run.k_for_m30(cap))), and for the
eviction-only rows p1 / pf_victim removed. Unchanged: prefetch (P1 0.85, layers 0-1 0.65, rank_kappa 0.7), hz_cls 4,
pf_victim rules. gapq_grids' own grids are not touched.

Settings (M30_DESIGN 6.2-6.3, minimum reservation, 4K context; 325 / 419 = the tokens' worth of the 235B 4090 caches
636 / 821, on the 4090 link and compute):
  4090 C325, 4090 C419, 4060 C1105, 4070 C2015, 4060ti16 C2925, 4080 C2925, 4090 C4744

Grids (rows 'M30 <gpu> C<cap> <method>'):
  m30base   the three methods that need no 30B training: per-layer LRU, SpecMD Least-Stale, Belady (with the same
            prefetch / eviction only) = 6 rows x 7 settings = 42 rows; evaluation set val 0-63 (--reqs 64 --stride 1)
  m30       all 19 rows x 7 settings = 133 rows (M30_DESIGN 7.1); the statistics / GRU / fusion rows need the 30B
            stats, GRU, names and fusion stages first (until then run.make_stats / ext_names stop them)
  m30smoke  'M30S ...': the m30base rows on calibration request 0 (--reqs 1; never the evaluation set)
  m30conv   'M30G ...': conversion checks (M30_DESIGN 8.2 G4 / G5) on calibration and hold requests
            (--only the cal rows --reqs 160, --only the hold rows --reqs 32)

  FLOWSIM_MODEL=qwen30b python -m diagnostics.flowsim.m30_grids --grid m30base --out diagnostics/flowsim/out/m30_base.jsonl --reqs 64 --stride 1 --workers 54
"""
import copy

from diagnostics.flowsim import model_cfg as MC
from diagnostics.flowsim import gapq_grids as Q          # registers the 235B grids; its templates are copied, not changed
from diagnostics.flowsim import run as R

MODEL = 'qwen30b'
CONFIGS = ((325, '4090'), (419, '4090'), (1105, '4060'), (2015, '4070'), (2925, '4060ti16'), (2925, '4080'),
           (4744, '4090'))
D30 = 192                              # GRU / perfect names horizon: 4 tokens x 48 layers (235B: 376 = 4 x 94)
EDGES30 = (8, 32, 47, 96, 144)         # distance classes of their calibration (235B: 8, 32, 93, 188, 282)
# method key of the 30B row -> template key (gapq_grids._templates)
WITH_P1 = (('lru part +P1', 'lru part +P1'), ('ls_cyc +P1', 'ls_cyc +P1'), ('erdL +P1', 'erdL +P1'),
           ('erdL pv +P1', 'erdL pv +P1'), ('erd-pbcp pv +P1', 'erd-pbcp pv +P1'),
           ('erd-pbce pv +P1', 'erd-pbce pv +P1'), ('erd-pbceg pv +P1', 'erd-pbceg pv +P1'),
           ('belady +P1r0.85', 'belady +P1r0.85'), (f'grul1 D{D30}', 'grul1 D376'),
           (f'syn_o_cache D{D30}', 'syn_o_cache D376'))
# eviction only: erdL's two P1-victim rules coincide without P1, so one row (M30_DESIGN 7.1)
NO_P1 = (('lru part noP1', 'lru part +P1'), ('ls_cyc noP1', 'ls_cyc +P1'), ('erdL noP1', 'erdL +P1'),
         ('erd-pbcp pv noP1', 'erd-pbcp pv +P1'), ('erd-pbce pv noP1', 'erd-pbce pv +P1'),
         ('erd-pbceg pv noP1', 'erd-pbceg pv +P1'), ('belady noP1', 'belady +P1r0.85'),
         (f'grul1 D{D30} noP1', 'grul1 D376'), (f'syn_o_cache D{D30} noP1', 'syn_o_cache D376'))
BASE = ('lru part +P1', 'ls_cyc +P1', 'belady +P1r0.85', 'lru part noP1', 'ls_cyc noP1', 'belady noP1')
P1_KEYS = ('p1', 'pf_victim')


def _row(tmpl, name, cap, gpu, p1=True):
    d = copy.deepcopy(tmpl)
    d['name'] = name
    d['cap'] = cap
    if d.get('lcap') is not None and not isinstance(d['lcap'], str):
        d['lcap'] = [max(1, cap // R.L)] * R.L
    if gpu != d.get('gpu', '4090'):
        d['gpu'] = gpu
        hw = dict(d.get('hw') or {})
        hw.pop('link_gbs', None)                       # the GPU's own link
        if hw:
            d['hw'] = hw
        else:
            d.pop('hw', None)
    p3 = d.get('p3') or {}
    if p3.get('src') == 'ext':                         # GRU / perfect names: the 30B horizon, classes and K
        d['p3'] = R.PLXL(D30, p3['ext'], p3['ext_G'], EDGES30, cal=p3['ext_cal'], origin=p3['ext_origin'],
                         K=R.k_for_m30(cap))
    if not p1:
        for k in P1_KEYS:
            d.pop(k, None)
    d['model'] = MODEL
    return d


def rows(methods=None, pre='M30', split=None, configs=CONFIGS):
    T = Q._templates()
    out = []
    for cap, gpu in configs:
        for key, tk in WITH_P1 + NO_P1:
            if methods is not None and key not in methods:
                continue
            r = _row(T[tk], f'{pre} {gpu} C{cap} {key}', cap, gpu, p1=not key.endswith('noP1'))
            if split:
                r['split'] = split
            out.append(r)
    return out


def m30():
    return rows()


def m30base():
    return rows(BASE)


def m30smoke():
    return rows(BASE, pre='M30S', split='calibration')


def m30smokeall():
    """2026-10-17 (stage 2, chain stage 'smoke'): every row of grid m30 (133) as 'M30T ...' on the calibration split
    (--reqs 1: calibration request 0; never the evaluation set), after the statistics / GRU / names / fusion stages"""
    return rows(pre='M30T', split='calibration')


def m30conv():
    """M30_DESIGN 8.2: G4 cold start, 8 slots per layer (only the previous token's 8 stay), no prompt, eviction only;
    G5 every page fits (6,144 shared slots) with the prefill. Calibration and hold requests only."""
    T = Q._templates()
    out = []
    for split, tag in (('calibration', 'cal'), ('hold', 'hold')):
        a = _row(T['lru part +P1'], f'M30G {tag} cold C384 lru part noP1', 384, '4090', p1=False)
        a['prompt'] = 0
        b = _row(T['lru part +P1'], f'M30G {tag} all C6144 lru noP1', 6144, '4090', p1=False)
        b.pop('partition')
        for r in (a, b):
            r['split'] = split
            out.append(r)
    return out


def check_m30():
    """every row = its template with only the allowed keys changed; 133 distinct names; 30B p3 / K; noP1 rows without
    p1 / pf_victim; every row carries model qwen30b"""
    T = Q._templates()
    tk = dict(WITH_P1 + NO_P1)
    rs = m30()
    names = [r['name'] for r in rs]
    assert len(rs) == 7 * 19 == len(set(names)), (len(rs), len(set(names)))
    for r in rs:
        key = r['name'].split(' ', 3)[3]
        t = T[tk[key]]
        assert r['model'] == MODEL
        diff = {k for k in set(r) | set(t) if r.get(k) != t.get(k)}
        assert diff <= {'name', 'cap', 'gpu', 'hw', 'model', 'p3', 'p1', 'pf_victim'}, (r['name'], diff)
        if 'hw' in diff:
            assert r.get('gpu') != '4090' and {k: v for k, v in (t.get('hw') or {}).items() if k != 'link_gbs'} == \
                (r.get('hw') or {}), r['name']
        if key.endswith('noP1'):
            assert 'p1' not in r and 'pf_victim' not in r, r['name']
        else:
            assert r['p1'] == t['p1'] and r.get('pf_victim') == t.get('pf_victim'), r['name']
        if 'p3' in diff:
            p, q = r['p3'], t['p3']
            assert {k for k in set(p) | set(q) if p.get(k) != q.get(k)} <= {'D', 'K', 'kap_d', 'ext_edges'}, r['name']
            assert p['D'] == D30 and p['ext_edges'] == list(EDGES30) and p['K'] == R.k_for_m30(r['cap']), r['name']
            assert len(p['kap_d']) == D30
    base = m30base()
    assert len(base) == 42 and all(r in rs for r in base)
    sm = m30smoke()
    assert all(r['split'] == 'calibration' and r['name'].startswith('M30S ') for r in sm) and len(sm) == 42
    return len(rs)


# the chain (stage_m30/run_m30.sh) runs grid m30 in three parts, one file each (out/m30_grid_{base,stats,pred}.jsonl,
# read together by m30_report); each part's rows are the m30 rows themselves (same names and configs: run.main's
# skip-done resumes a part, and the parts cover m30 exactly once, m30_parts_check)
PART = dict(base=('lru part', 'ls_cyc', 'belady'), stats=('erdL', 'erd-pbcp', 'erd-pbce', 'erd-pbceg'),
            pred=(f'grul1 D{D30}', f'syn_o_cache D{D30}'))


def _part(p, base=None):
    keep = lambda key: any(key == k or key.startswith(f'{k} ') for k in PART[p])
    return [r for r in (base or m30)() if keep(r['name'].split(' ', 3)[3])]


def m30_parts_check():
    """the three parts cover grid m30 exactly once"""
    names = [r['name'] for p in PART for r in _part(p)]
    assert sorted(names) == sorted(r['name'] for r in m30()) and len(names) == len(set(names)) == 133, len(names)
    return {p: len(_part(p)) for p in PART}


# ── 2026-10-17 axes (additive): one variable at a time on the 4090 compute; cache in tokens' worth (30B token = 384 experts)
AX_CAPS = (96, 192, 325, 419, 512, 768, 1037, 1920, 3840)      # 0.25 0.5 0.85 1.09 1.33 2 2.7 5 10 tokens
AX_LINKS = (6.0, 12.0, 50.0, 100.0, 200.0)                       # 23.9 = the M30 4090 rows
P1_ONLY = tuple(k for k, _ in WITH_P1)


def m30cap():
    return rows(pre='M30C', configs=tuple((c, '4090') for c in AX_CAPS))


def m30link():
    out = []
    for g in AX_LINKS:
        for r in rows(P1_ONLY, pre=f'M30L{g:g}', configs=((325, '4090'), (419, '4090'))):
            r['hw'] = dict(r.get('hw') or {}, link_gbs=g)
            out.append(r)
    return out


def m30p1():
    out = []
    for r1 in (.5, 1.):
        for r in rows(P1_ONLY, pre=f'M30P{r1:g}', configs=((325, '4090'), (419, '4090'))):
            r['p1'] = dict(r['p1'], r1=r1)
            out.append(r)
    return out


def m30axsmoke():
    want = ('M30C 4090 C419 erd-pbceg pv +P1', 'M30C 4090 C3840 grul1 D192', 'M30C 4090 C96 lru part noP1',
            'M30L200 4090 C419 belady +P1r0.85', 'M30P0.5 4090 C325 erd-pbce pv +P1')
    allr = m30cap() + m30link() + m30p1()
    return [r for r in allr if r['name'] in want]


_GX = dict(m30cap=m30cap, m30link=m30link, m30p1=m30p1, m30axsmoke=m30axsmoke)
_GX.update(m30=m30, m30base=m30base, m30smoke=m30smoke, m30conv=m30conv, m30smokeall=m30smokeall,
           m30_base=lambda: _part('base'), m30_stats=lambda: _part('stats'), m30_pred=lambda: _part('pred'),
           # the chain's dry run (M30_SMOKE=1): the same parts of m30smokeall (calibration request 0, never val)
           m30smoke_base=lambda: _part('base', m30smokeall), m30smoke_stats=lambda: _part('stats', m30smokeall),
           m30smoke_pred=lambda: _part('pred', m30smokeall))
_grid0 = R.grid


def grid(name):
    if name in _GX:
        assert MC.MODEL == MODEL, f'grid {name}: set FLOWSIM_MODEL={MODEL} in the shell (process model {MC.MODEL})'
        return _GX[name]()
    return _grid0(name)


R.grid = grid

if __name__ == '__main__':
    R.main()
