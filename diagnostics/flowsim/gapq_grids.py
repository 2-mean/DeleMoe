"""GPU and cache configuration grids for the simulator.

Wrapper of run.grid on top of extra_grids / pbcg_grids / fill_grids. Each row copies an existing configuration with
only cap / gpu / split / p1 / pf_victim / step_log changed.

Methods (template = existing row at 4090 C821):
  lru part +P1      per-layer LRU                       = paper1 'PP 4090 C821 lru part +P1'
  ls_cyc +P1        SpecMD Least-Stale                  = lsfix  'LF 4090 C821 ls_cyc +P1' (pv)
  erdL +P1          refit frequency statistics          = pbc2   'PB 4090 C821 erdL +P1' (its own P1-victim rule)
  erdL pv +P1       the same, P1 victims by the key     (new: uniform rule with the statistics rows below)
  erd-pbcp pv +P1   pattern statistics                  = lsfix  'LF 4090 C821 erd-pbcp pv +P1'
  erd-pbce pv +P1   age and pair-repeat statistics      = lsfix  'LF 4090 C821 erd-pbce pv +P1'
  erd-pbceg pv +P1  statistics + GRU combination        = pbcg   'PG 4090 C821 erd-pbceg pv +P1'
  belady +P1r0.85   Belady with the same prefetch       = belp1  'BL L23.9 4090 C821 belady +P1r0.85'
  grul1 D376        GRU predictor (val even only: names exist for cal / val)        = paper1 'PP 4090 C821 grul1 D376'
  syn_o_cache D376  perfect reuse prediction, hypothetical (val even only)          = paper1 'PP 4090 C821 syn_o_cache D376'
Eviction-only variant ('... noP1'): the same row without p1 / pf_victim.

Grids (prefix, request set, run flags):
  gapmain   'GM 4090 C{188,376,636,821}'  10 rows, P1           val even  --reqs 64 --stride 2
  gapmainv3 'V3 GM 4090 C{...}'            8 rows, P1           val3      --reqs 128 --stride 1
  gapgpu    'GG {gpu} C{own cache}'        10 rows x {P1, noP1} val even  --reqs 64 --stride 2
  gapbig    'GB 4090 C{1000,1500,2015}'    10 rows x {P1, noP1} val even  --reqs 64 --stride 2
  gaptok    'V3 GT 4090 C{636,821}'         8 rows, P1, step_log val3      --reqs 128 --stride 1
  gapgpuv3  'V3 GG {gpu} C{own cache}'      8 rows x {P1, noP1} val3      --reqs 128 --stride 1
  gapsmoke  twins for the smoke test (--reqs 1)
  gaphw     'HS slow 4090 C{636,821}'     10 rows, P1, hbm 300 GB/s  val even (compute-constant sensitivity)
  gaplink   'LK L{12,50,100,200} 4090 C{636,821}' 10 rows, P1      val even (link axis with every method)
  gapp1     'PA r{0.5,1} / none 4090 C{636,821}'  10 rows           val even (prefetch-accuracy axis with every method)
  GRU / perfect rows take p3 K = max(run.k_for(cap), 4) (4 on every 4090 cap, 16 from 2015 up) - added before any
  big-cache GRU row ran.
  gapv3pred 'V3 GM 4090 C{...}' + 'V3 GG {gpu} C{own cache}' (x {P1, noP1}): grul1 D376, syn_o_cache D376 on val3
            (2026-10-17, additive; val3 names made by stage_v3pred), --reqs 128 --stride 1; gapv3predsmoke: 4 of them
GPUs with their own cache (run.C_REAL, 4K context, minimum reservation): 4090 821, 5090 1268, L40S 2015, H100 3987,
RTX PRO 6000 4894.
  python -m diagnostics.flowsim.gapq_grids --grid gapmain --out diagnostics/flowsim/out/gapmain.jsonl --reqs 64 --stride 2 --workers 54
"""
import copy

from diagnostics.flowsim import extra_grids  # noqa: F401  (registers capx .. lsfixv3)
from diagnostics.flowsim import pbcg_grids   # noqa: F401  (registers pbcg ..)
from diagnostics.flowsim import fill_grids   # noqa: F401  (registers belp1 ..)
from diagnostics.flowsim import run as R

MAIN_CAPS = (188, 376, 636, 821)
BIG_CAPS = (1000, 1500, 2015)
GPUS = (('4090', 821), ('5090', 1268), ('l40s', 2015), ('h100', 3987), ('pro6000', 4894))
VAL_ONLY = ('grul1 D376', 'syn_o_cache D376')


def _templates():
    pp = {c['name']: c for c in R.grid('paper1')}
    pb = {c['name']: c for c in R.grid('pbc2')}
    lf = {c['name']: c for c in R.grid('lsfix')}
    pg = {c['name']: c for c in R.grid('pbcg')}
    bl = {c['name']: c for c in R.grid('belp1')}
    erdl_pv = copy.deepcopy(pb['PB 4090 C821 erdL +P1'])
    erdl_pv['pf_victim'] = 'policy'
    T = {
        'lru part +P1': pp['PP 4090 C821 lru part +P1'],
        'ls_cyc +P1': lf['LF 4090 C821 ls_cyc +P1'],
        'erdL +P1': pb['PB 4090 C821 erdL +P1'],
        'erdL pv +P1': erdl_pv,
        'erd-pbcp pv +P1': lf['LF 4090 C821 erd-pbcp pv +P1'],
        'erd-pbce pv +P1': lf['LF 4090 C821 erd-pbce pv +P1'],
        'erd-pbceg pv +P1': pg['PG 4090 C821 erd-pbceg pv +P1'],
        'belady +P1r0.85': bl['BL L23.9 4090 C821 belady +P1r0.85'],
        'grul1 D376': pp['PP 4090 C821 grul1 D376'],
        'syn_o_cache D376': pp['PP 4090 C821 syn_o_cache D376'],
    }
    return {k: copy.deepcopy(v) for k, v in T.items()}


def _noP1(k):
    if k.endswith(' +P1'):
        return k[:-len(' +P1')] + ' noP1'
    if k.endswith(' +P1r0.85'):
        return k[:-len(' +P1r0.85')] + ' noP1'
    return k + ' noP1'


def _set(c, name, cap=None, gpu=None, split=None, p1=True, step_log=False):
    d = copy.deepcopy(c)
    d['name'] = name
    if cap is not None and cap != d.get('cap'):
        d['cap'] = cap
        if d.get('lcap') is not None and not isinstance(d['lcap'], str):    # as extra_grids.capx
            d['lcap'] = [max(1, cap // R.L)] * R.L
    if (d.get('p3') or {}).get('src') == 'ext' and 'K' in d['p3']:
        d['p3'] = dict(d['p3'], K=max(R.k_for(d['cap']), 4))               # GRU / perfect: horizon K per cache (4090 caps: 4)
    if gpu is not None and gpu != d.get('gpu', '4090'):
        d['gpu'] = gpu
        hw = dict(d.get('hw') or {})
        hw.pop('link_gbs', None)                                            # the GPU's own link
        if hw:
            d['hw'] = hw
        else:
            d.pop('hw', None)
    if split:
        d['split'] = split
    if not p1:
        d.pop('p1', None)
        d.pop('pf_victim', None)
    if step_log:
        d['step_log'] = True
    return d


def _rows(keys, pre, cap, gpu=None, split=None, both=False, step_log=False):
    T = _templates()
    out = []
    for k in keys:
        out.append(_set(T[k], f'{pre} {k}', cap=cap, gpu=gpu, split=split, step_log=step_log))
        if both:
            out.append(_set(T[k], f'{pre} {_noP1(k)}', cap=cap, gpu=gpu, split=split, p1=False, step_log=step_log))
    return out


ALL = ('lru part +P1', 'ls_cyc +P1', 'erdL +P1', 'erdL pv +P1', 'erd-pbcp pv +P1', 'erd-pbce pv +P1',
       'erd-pbceg pv +P1', 'belady +P1r0.85', 'grul1 D376', 'syn_o_cache D376')
V3 = tuple(k for k in ALL if k not in VAL_ONLY)


def gapmain():
    return [r for cap in MAIN_CAPS for r in _rows(ALL, f'GM 4090 C{cap}', cap)]


def gapmainv3():
    return [r for cap in MAIN_CAPS for r in _rows(V3, f'V3 GM 4090 C{cap}', cap, split='validation3')]


def gapgpu():
    return [r for gpu, cap in GPUS for r in _rows(ALL, f'GG {gpu} C{cap}', cap, gpu=gpu, both=True)]


def gapgpuv3():
    return [r for gpu, cap in GPUS for r in _rows(V3, f'V3 GG {gpu} C{cap}', cap, gpu=gpu, split='validation3', both=True)]


def gapbig():
    return [r for cap in BIG_CAPS for r in _rows(ALL, f'GB 4090 C{cap}', cap, both=True)]


def gaplink6():
    """the 6 GB/s point of the link axis (gaplink has 12 / 50 / 100 / 200), every method, 12 / 15.5 GB, prefetch on"""
    out = []
    for cap in (636, 821):
        for r in _rows(ALL, f'LK L6 4090 C{cap}', cap):
            r['hw'] = dict(r.get('hw') or {}, link_gbs=6.0)
            out.append(r)
    return out


def gapbig2():
    """cache axis beyond 2.7 tokens on the 4090 link: 5 and 10 tokens' worth (3760 / 7520 experts), both modes"""
    return [r for cap in (3760, 7520) for r in _rows(ALL, f'GB 4090 C{cap}', cap, both=True)]


def gaptok():
    return [r for cap in (636, 821) for r in _rows(V3, f'V3 GT 4090 C{cap}', cap, split='validation3', step_log=True)]


def gaphw():
    """compute-constant sensitivity: GPU memory bandwidth 300 GB/s (about 3.4x slower compute), 4090 link, 12 / 15.5 GB"""
    out = []
    for cap in (636, 821):
        for r in _rows(ALL, f'HS slow 4090 C{cap}', cap):
            r['hw'] = dict(r.get('hw') or {}, hbm_gbs=300.0)
            out.append(r)
    return out


def gaplink():
    """link-speed axis with every method: 12 / 50 / 100 / 200 GB/s, 4090 compute, 12 / 15.5 GB, prefetch on"""
    out = []
    for g in (12.0, 50.0, 100.0, 200.0):
        for cap in (636, 821):
            for r in _rows(ALL, f'LK L{g:g} 4090 C{cap}', cap):
                r['hw'] = dict(r.get('hw') or {}, link_gbs=g)
                out.append(r)
    return out


def gapp1():
    """prefetch-accuracy axis with every method: r1 0.5 / 1.0 (0.85 = gapmain) and no prefetch, 12 / 15.5 GB"""
    out = []
    for r1 in (.5, 1.):
        for cap in (636, 821):
            for r in _rows(ALL, f'PA r{r1:g} 4090 C{cap}', cap):
                r['p1'] = dict(r['p1'], r1=r1)
                if r['name'].endswith('belady +P1r0.85'):
                    r['name'] = r['name'][:-len('0.85')] + f'{r1:g}'
                out.append(r)
    for cap in (636, 821):
        out += [x for x in _rows(ALL, f'PA none 4090 C{cap}', cap, both=True) if x['name'].endswith('noP1')]
    return out


# smoke twins: (new row, existing file, existing row) -> the new row on request 0 must equal the stored value
TWINS = (
    ('GM 4090 C821 lru part +P1', 'paper1.jsonl', 'PP 4090 C821 lru part +P1'),
    ('GM 4090 C821 ls_cyc +P1', 'lsfix.jsonl', 'LF 4090 C821 ls_cyc +P1'),
    ('GM 4090 C821 erdL +P1', 'pbc2.jsonl', 'PB 4090 C821 erdL +P1'),
    ('GM 4090 C821 erd-pbce pv +P1', 'lsfix.jsonl', 'LF 4090 C821 erd-pbce pv +P1'),
    ('GM 4090 C821 erd-pbceg pv +P1', 'pbcg.jsonl', 'PG 4090 C821 erd-pbceg pv +P1'),
    ('GM 4090 C821 belady +P1r0.85', 'belp1.jsonl', 'BL L23.9 4090 C821 belady +P1r0.85'),
    ('GM 4090 C821 grul1 D376', 'paper1.jsonl', 'PP 4090 C821 grul1 D376'),
    ('GG h100 C3987 belady +P1r0.85', 'belp1.jsonl', 'BL def h100 C3987 belady +P1r0.85'),
    ('GG l40s C2015 lru part noP1', 'lsfix.jsonl', 'LF l40s C2015 lru part'),
    ('GG l40s C2015 erd-pbce pv noP1', 'lsfix.jsonl', 'LF l40s C2015 erd-pbce'),
)


def gapsmoke():
    want = {t[0] for t in TWINS}
    allr = gapmain() + gapgpu()
    out = [c for c in allr if c['name'] in want]
    assert len(out) == len(want), sorted(want - {c['name'] for c in out})
    return out


_GX = {'gapmain': gapmain, 'gapmainv3': gapmainv3, 'gapgpu': gapgpu, 'gapgpuv3': gapgpuv3, 'gapbig': gapbig,
       'gaptok': gaptok, 'gapsmoke': gapsmoke, 'gaphw': gaphw, 'gaplink': gaplink, 'gapp1': gapp1, 'gapbig2': gapbig2, 'gaplink6': gaplink6, 'gapsmoke2': lambda: gapsmoke2()}


TWINS2 = (
    ('GG l40s C2015 grul1 D376', None, None),                                   # K 16 runs (no twin: new)
    ('HS slow 4090 C821 erd-pbce pv +P1', None, None),
    ('LK L100 4090 C821 belady +P1r0.85', 'belp1.jsonl', 'BL L100 4090 C821 belady +P1r0.85'),
    ('LK L100 4090 C821 erd-pbce pv +P1', 'pbcewide.jsonl', 'PW L100 4090 C821 erd-pbce pv +P1'),
    ('PA r0.5 4090 C821 erdL +P1', 'p1x.jsonl', 'PXP0.5 4090 C821 erdL +P1'),
    ('PA none 4090 C821 erdL noP1', 'p1x.jsonl', 'PXP0 4090 C821 erdL +P1'),
)


def gapsmoke2():
    want = {t[0] for t in TWINS2}
    out = [c for c in gapgpu() + gaphw() + gaplink() + gapp1() if c['name'] in want]
    assert len(out) == len(want), sorted(want - {c['name'] for c in out})
    return out


# ── 2026-10-17 (additive, queue 27 stage_v3pred): the two rows gapmainv3 / gapgpuv3 left out (VAL_ONLY), on val3 ──
# names data/extl_{grul1,syn_o_cache}/val3_<i>.npy (predictor_seq namesl_split / synth_names names_split); calibration
# = the cal-made table both val rows use (out/p3cal.json, keyed without the split). Same templates and _set rules
# as gapmain / gapgpu; check_v3pred: every row = its val-even twin in gapmain / gapgpu with only name and split changed.
def gapv3pred():
    out = [r for cap in MAIN_CAPS for r in _rows(VAL_ONLY, f'V3 GM 4090 C{cap}', cap, split='validation3')]
    out += [r for gpu, cap in GPUS for r in _rows(VAL_ONLY, f'V3 GG {gpu} C{cap}', cap, gpu=gpu, split='validation3',
                                                  both=True)]
    return out


def check_v3pred():
    """every gapv3pred row equals the gapmain / gapgpu row of the same name without 'V3 ', except split; names unique"""
    base = {c['name']: c for c in gapmain() + gapgpu()}
    rows = gapv3pred()
    names = [c['name'] for c in rows]
    assert len(names) == len(set(names)), 'duplicate row names'
    for c in rows:
        assert c['name'].startswith('V3 ') and c.get('split') == 'validation3', c['name']
        t = copy.deepcopy(c)
        t['name'] = t['name'][len('V3 '):]
        t.pop('split')
        assert t == base[t['name']], c['name']
    return len(rows)


V3PRED_SMOKE = ('V3 GM 4090 C821 grul1 D376', 'V3 GM 4090 C188 syn_o_cache D376', 'V3 GG l40s C2015 grul1 D376 noP1',
                'V3 GG pro6000 C4894 syn_o_cache D376')


def gapv3predsmoke():
    """1-request plumbing test of gapv3pred (val3 names read by the engine; GRU K 16 on a big cache, eviction-only)"""
    out = [c for c in gapv3pred() if c['name'] in V3PRED_SMOKE]
    assert len(out) == len(V3PRED_SMOKE)
    return out


_GX.update(gapv3pred=gapv3pred, gapv3predsmoke=gapv3predsmoke)
_grid0 = R.grid


def grid(name):
    return _GX[name]() if name in _GX else _grid0(name)


R.grid = grid

if __name__ == '__main__':
    R.main()
