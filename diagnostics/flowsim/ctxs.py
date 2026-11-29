# -*- coding: utf-8 -*-
"""ctxs (2026-11-14, job 70). Upper bound of "know the request's type, use its
own statistic": how much faster is decoding in the simulator when BASE's pbc-E pi table is computed with the statistic
fitted on the request's own type (pbct T<t>) instead of the pooled one (pbct P)?

BASE = 'LF 4090 C{cap} erd-pbce pv +P1' (lsfix): erd key E = d0 + L (1 - pi) / pi, pi = pbc-E's per-layer-pass table
(pbc_erd.pi_table('erd-pbce') -> stats.PassStats). A ctxs row = BASE + split 'ctxs' + cfg key 'ctxs' = dict(role,
manifest, manifest_sha256): right after run.py builds BASE's PassStats, swap() replaces its whole table by
src_table(source) = exactly pbc_erd.pi_table's computation (same anchors a = -1 .. T - 1, same pbc_stats walk /
anchor_feats / bagged within-1 logit sigmoid((logit M_A(feat_A) + logit M_B(feat_B)) / 2), float32) with the source's
fold tables (pbct work/tab_<src>A, tab_<src>B) and weights (pbct work/models_<src>.json, window 0, buckets 0-4).
Nothing else of the row changes.
Sources (pbct job 68, pbc-E per type; 240 fit requests each, row cap 4M; X = the production fit, row cap 20M):
  request of type t (T0 mmlu, T1 mmlu_ZH_CN, T2 Chinese-SimpleQA, T3 livecodebench):
  EXIST = X   OWN = T<t>   POOL = P (60 per type)   WRONG = T3 for the three text types, T0 for livecodebench
Requests: pbct's test role (225 per type, disjoint from every flowsim set and every pbct fit set), the first NPT of
each type in the stored order (split index i = type index x NPT + position). DRY: positions 200, 201 (outside the
decision set), 16 tokens.

  python -m diagnostics.flowsim.ctxs split  --out DIR                 (ctxs_routes.npz, ctxs_split.json, ctxs_sources.json)
  python -m diagnostics.flowsim.ctxs pitab  --out DIR --workers W     (offline tables from pbct's own routes file: sha1
                                                                       per request and role, gate GX, next-token log loss)
  python -m diagnostics.flowsim.ctxs probe  --out DIR --workers W     (timing on positions 150.. only; not in the chain)
Env: CTXS_DRY=1, CTXS_OUT (artifact dir), CTXS_PBCT (pbct out dir, default out/pbct), CTXS_ROUTES (run.py loads the
'ctxs' split from it; the chain sets it to <out>/ctxs_routes.npz).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from diagnostics.flowsim.engine import L, X, K, P  # noqa: E402
from diagnostics.flowsim import pbc_stats as PS  # noqa: E402

HERE = Path(__file__).resolve().parent
TYPES = ('mmlu', 'mmlu_ZH_CN', 'Chinese-SimpleQA', 'livecodebench')      # = pbct.TYPES (T0..T3)
ROLES = ('EXIST', 'OWN', 'POOL', 'WRONG')
SOURCES = ('X', 'T0', 'T1', 'T2', 'T3', 'P')
WI = 0                                    # = pbc_erd.WI (window k1: within 1)
MN = 'pbcE'
NPT = 64                                  # requests per type (real run)
DRY_POS = (200, 201)                      # dry run: test positions outside the decision set
PROBE_POS = tuple(range(150, 164))        # timing probe: outside decision and dry sets
DRY_TOKENS = 16
T_DEC = 128


def dry():
    return os.environ.get('CTXS_DRY', '0') == '1'


def tokens():
    return DRY_TOKENS if dry() else T_DEC


def positions():
    return list(DRY_POS) if dry() else list(range(NPT))


def odir():
    return Path(os.environ.get('CTXS_OUT', HERE / ('out/ctxs_dry' if dry() else 'out/ctxs')))


def pbct_dir():
    e = os.environ.get('CTXS_PBCT')
    return Path(os.path.abspath(e)) if e else HERE / 'out/pbct'


def source_of(role, ti):
    if role == 'EXIST':
        return 'X'
    if role == 'OWN':
        return f'T{ti}'
    if role == 'POOL':
        return 'P'
    if role == 'WRONG':
        return 'T3' if ti < 3 else 'T0'
    raise ValueError(role)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def jdump(o, p):
    p = Path(p)
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, p)


def rel(p):
    """path relative to HERE when under it (the manifest survives a new queue snapshot), else absolute"""
    p = Path(p)
    try:
        return str(p.relative_to(HERE)).replace('\\', '/')
    except ValueError:
        return str(p)


def res(p):
    p = Path(p)
    return p if p.is_absolute() else HERE / p


def table_sha1(t):
    return hashlib.sha1(np.ascontiguousarray(t, np.float32).tobytes()).hexdigest()[:16]


def route_sig(r, pc, plen):
    from diagnostics.flowsim import pbc_erd
    return pbc_erd.route_sig(r, pc, plen)


# ───────────────────────── split + manifest ─────────────────────────
def pick(meta, pos):
    """[(split index, type index, position, pbct index)] = the test role of each type in the stored order, at pos"""
    out = []
    for ti, t in enumerate(TYPES):
        idx = [i for i, m in enumerate(meta) if m['type'] == t and m['role'] == 'test']
        if len(idx) <= max(pos):
            raise SystemExit(f'{t}: {len(idx)} test requests, need position {max(pos)}')
        for p in pos:
            out.append((len(out), ti, p, idx[p]))
    return out


def source_entry(name, pdir):
    """manifest entry of one source (paths relative to HERE when possible); verifies the tables are the fitted ones"""
    wdir = pdir / 'work'
    mf = wdir / f'models_{name}.json'
    z = json.loads(mf.read_text(encoding='utf-8'))
    meta = z['meta']
    if name == 'X':
        from diagnostics.flowsim import pbc_erd
        work = Path(os.environ.get('PBC_WORK', HERE / pbc_erd.PBC_WORK))
        tab = {f: work / f'tab_{f}' for f in 'AB'}
    else:
        tab = {f: wdir / f'tab_{name}{f}' for f in 'AB'}
    sig = {f: PS.tab_sig(tab[f]) for f in 'AB'}
    if sig != meta['tabsig']:
        raise SystemExit(f'{name}: tables {sig} differ from the fit {meta["tabsig"]}')
    keys = [PS.wkey(name, f, b, WI, MN) for f in 'AB' for b in range(5)]
    miss = [k for k in keys if k not in z['models']]
    if miss:
        raise SystemExit(f'{name}: models missing {miss}')
    return dict(tag=name, models=rel(mf), models_sha256=sha256_file(mf), tab={f: rel(tab[f]) for f in 'AB'}, tabsig=sig,
                kind=meta.get('kind'), type=meta.get('type'), n=meta.get('n'), cap=meta.get('cap'),
                not_converged=[k for k in meta.get('not_converged', []) if f'|{WI}|' in k])


def check_x_equals_production(entry):
    """models_X.json (window 0) must hold pbc_models.json 'main' pbcE values (what pbc_erd.pi_table('erd-pbce') reads)"""
    from diagnostics.flowsim import pbc_erd
    pm = Path(os.environ.get('PBC_MODELS', HERE / pbc_erd.PBC_MODELS))
    main = json.loads(pm.read_text(encoding='utf-8'))
    xm = json.loads(res(entry['models']).read_text(encoding='utf-8'))['models']
    bad = [(f, b) for f in 'AB' for b in range(5)
           if xm[PS.wkey('X', f, b, WI, MN)] != main[PS.wkey('main', f, b, WI, MN)]]
    if bad:
        raise SystemExit(f'models_X.json differs from {pm} main pbcE at {bad}')
    return dict(pbc_models=rel(pm), pbc_models_sha256=sha256_file(pm))


def check_no_leak(info, meta, reqs, dig, pdir):
    """(A1, 2026-11-14) the decision requests are disjoint from every fit: pbct's recorded overlaps with the flowsim sets
    and the production fit X are 0, and no selected request (pbct index or canonical hash) is a fit key of T0..T3 / P"""
    if info.get('overlap_flowsim') != {'hash': 0, 'request_id': 0} or info.get('overlap_existing_fit_F') != 0 \
            or info.get('unique_hashes') is not True:
        raise SystemExit(f'pbct_sets.json overlaps: flowsim {info.get("overlap_flowsim")}, production fit '
                         f'{info.get("overlap_existing_fit_F")}, unique {info.get("unique_hashes")}')
    pre = f'p{dig[:8]}'
    sel_i = {q['pbct_idx'] for q in reqs}
    sel_h = {q['canonical_hash'] for q in reqs}
    if len(sel_h) != len(reqs):
        raise SystemExit('selected requests: duplicate canonical hash')
    hits = {}
    for s in SOURCES:
        if s == 'X':
            continue
        keys = json.loads((pdir / 'work' / f'models_{s}.json').read_text(encoding='utf-8'))['meta']['keys']
        bad = [k for k in keys if not k.startswith(pre + ':')]
        if bad:
            raise SystemExit(f'{s}: fit keys not from this routes file ({pre}): {bad[:3]}')
        ki = {int(k.split(':', 1)[1]) for k in keys}
        hits[s] = len(ki & sel_i) + len({meta[i]['canonical_hash'] for i in ki} & sel_h)
    if any(hits.values()):
        raise SystemExit(f'decision requests found among fit keys: {hits}')
    return dict(ok=True, overlap_flowsim=info['overlap_flowsim'], overlap_existing_fit_F=info['overlap_existing_fit_F'],
                fit_key_hits=hits)


def make_split(out, pos, pdir=None):
    """writes out/ctxs_routes.npz (the run.py split), out/ctxs_split.json and the source manifest out/ctxs_sources.json"""
    from diagnostics.flowsim import pbct
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pdir = Path(pdir or pbct_dir())
    rf = pdir / 'pbct_routes.npz'
    info = json.loads((pdir / 'pbct_sets.json').read_text(encoding='utf-8'))
    dig = pbct.routes_digest(rf)
    if dig != info['routes_sha256']:
        raise SystemExit(f'{rf}: content {dig[:16]} != pbct_sets.json {info["routes_sha256"][:16]}')
    with np.load(rf) as z:
        meta = json.loads(str(z['meta']))
        sel = pick(meta, pos)
        pi = np.array([s[3] for s in sel])
        R = np.ascontiguousarray(z['r'][pi])
        PC = z['pc'][pi].astype(np.int64)
        PL = z['plen'][pi].astype(np.int64)
    if R.shape[1:] != (T_DEC, L, 8):
        raise SystemExit(f'routing shape {R.shape}')
    reqs = []
    for j, (i, ti, p, k) in enumerate(sel):
        if int(PL[j]) != int(PC[j][0].sum() // K):
            raise SystemExit(f'pbct {k}: stored plen {PL[j]} != prompt counts / 8 {PC[j][0].sum() // K}')
        m = meta[k]
        reqs.append(dict(i=i, ti=ti, type=TYPES[ti], pos=p, pbct_idx=int(k), plen=int(PL[j]),
                         request_id=m['request_id'], canonical_hash=m['canonical_hash'],
                         route_sig=route_sig(R[j], PC[j], PL[j])))
    f = out / 'ctxs_routes.npz'
    tmp = out / f'ctxs_routes.tmp{os.getpid()}.npz'
    np.savez(tmp, ctxs=R, ctxs_prompt=PC, ctxs_plen=PL, ctxs_meta=json.dumps(reqs, ensure_ascii=False))
    os.replace(tmp, f)
    src = {s: source_entry(s, pdir) for s in SOURCES}
    xprod = check_x_equals_production(src['X'])
    leak = check_no_leak(info, meta, reqs, dig, pdir)
    man = dict(roles={r: [source_of(r, ti) for ti in range(len(TYPES))] for r in ROLES}, types=list(TYPES),
               sources=src, x_production=xprod, leak=leak, reqs=reqs, positions=list(pos), npt=len(pos), n=len(reqs),
               pbct=rel(pdir), pbct_routes_sha256=dig, routes_file=rel(f), routes_file_sha256=sha256_file(f),
               window=WI, model=MN, dry=dry())
    jdump(man, out / 'ctxs_sources.json')
    jdump(dict(n=len(reqs), positions=list(pos), routes_file_sha256=man['routes_file_sha256'],
               pbct_routes_sha256=dig, reqs=reqs), out / 'ctxs_split.json')
    return man


def cmd_split(a):
    t0 = time.time()
    man = make_split(a.out, positions())
    srcs = ', '.join(f'{k} n={v["n"]} cap={v["cap"]}' for k, v in man['sources'].items())
    print(f'split: {man["n"]} requests ({man["npt"]} per type, positions {man["positions"][:3]}..), '
          f'routes {man["routes_file_sha256"][:16]}, pbct {man["pbct_routes_sha256"][:16]}, sources {srcs}, '
          f'{time.time() - t0:.0f} s')


# ───────────────────────── per-source table (= pbc_erd.pi_table with another source) ─────────────────────────
_MAN = {}
_SRC = {}


def load_manifest(path, sha=None):
    path = Path(path)
    e = _MAN.get(str(path))
    if e is None:
        raw = path.read_bytes()
        e = dict(sha256=hashlib.sha256(raw).hexdigest(), doc=json.loads(raw.decode('utf-8')))
        _MAN.clear()
        _MAN[str(path)] = e
    if sha is not None and e['sha256'] != sha:
        raise RuntimeError(f'{path}: sha256 {e["sha256"][:16]} != the row\'s {sha[:16]}')
    return e


def load_source(man, name, verify=True):
    """{name, mods {(fold, b): model}, dirs (A, B)} of one manifest source, once per process; the weights file must
    have the manifest's sha256 and the tables its tabsig"""
    e = man['sources'][name]
    key = (name, e['models_sha256'], e['tabsig']['A'], e['tabsig']['B'], e['models'])
    if key in _SRC:
        return _SRC[key]
    mp = res(e['models'])
    raw = mp.read_bytes()
    if hashlib.sha256(raw).hexdigest() != e['models_sha256']:
        raise RuntimeError(f'{mp}: sha256 differs from the manifest')
    d = json.loads(raw.decode('utf-8'))['models']
    mods = {}
    for f in 'AB':
        for b in range(5):
            k = PS.wkey(e['tag'], f, b, WI, MN)
            if k not in d:
                raise RuntimeError(f'{mp}: model {k} missing')
            m = d[k]
            mods[(f, b)] = dict(idx=np.asarray(m['idx'], np.int64), mu=np.asarray(m['mu']), sd=np.asarray(m['sd']),
                                w=np.asarray(m['w']))
    dirs = (str(res(e['tab']['A'])), str(res(e['tab']['B'])))
    if verify:
        for f, dd in zip('AB', dirs):
            if PS.tab_sig(dd) != e['tabsig'][f]:
                raise RuntimeError(f'{dd}: tables differ from the manifest (tabsig)')
    _SRC[key] = dict(name=name, mods=mods, dirs=dirs)
    return _SRC[key]


def bag(S, FA, FB, bk):
    """= pbc_stats.bag_logit(tag, 'pbcE', 0, FA, FB, bk) with the source's own weights"""
    out = np.full(len(bk), np.nan)
    for b in np.unique(bk):
        sel = np.flatnonzero(bk == b)
        la = PS.apply_model(S['mods'][('A', int(b))], FA[sel], None, b)
        lb = PS.apply_model(S['mods'][('B', int(b))], FB[sel], None, b)
        out[sel] = .5 * (la + lb)
    return out


def src_table(S, r, pc, plen):
    """float32 [T + 1, P]: pbc_erd.pi_table('erd-pbce', r, pc, plen) computed with source S's tables and weights"""
    tabA, tabB = PS.load_tab(S['dirs'][0]), PS.load_tab(S['dirs'][1])
    pc = np.asarray(pc, np.int64)
    pfA, pfB = PS.pf0_of(pc, plen, tabA), PS.pf0_of(pc, plen, tabB)
    M = PS.masks(r)
    T = M.shape[0]
    out = np.empty((T + 1, P), np.float32)

    def row(a, H, sa):
        FA, bk = PS.anchor_feats(a, H, sa, tabA, pfA, True, False)
        FB, _ = PS.anchor_feats(a, H, sa, tabB, pfB, True, False)
        z = bag(S, FA, FB, bk)
        if np.isnan(z).any():
            raise RuntimeError(f'{S["name"]}: no model for buckets {np.unique(bk[np.isnan(z)]).tolist()}')
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    out[0] = row(-1, PS.Hist(), None)
    for a, H, sa, _, _, _ in PS.walk(M, r, T - 1):
        out[a + 1] = row(a, H, sa)
    return out


def losses(t, r):
    """offline next-token log loss of table t on routing r: rows a + 1, anchors a = 0 .. T - 2, label = page used at
    token a + 1; buckets at anchor a (pbc_stats.buckets_all). Sums (nats) and counts for buckets 0-2 and all"""
    M = PS.masks(r)
    T = M.shape[0]
    y = M[1:T].reshape(T - 1, P)
    near = PS.buckets_all(M)[:T - 1] <= 2
    p = np.clip(np.asarray(t[1:T], np.float64), 1e-7, 1 - 1e-7)
    nl = -np.where(y, np.log(p), np.log(1 - p))
    return dict(near=float(nl[near].sum()), n_near=int(near.sum()), all=float(nl.sum()), n_all=int(nl.size))


# ───────────────────────── stage: pitab ─────────────────────────
def _pitab_job(args):
    rq, r, pc, plen, T, mpath, msha = args
    from diagnostics.flowsim import pbc_erd
    t0 = time.perf_counter()
    man = load_manifest(mpath, msha)['doc']
    if route_sig(r, pc, plen) != rq['route_sig']:
        raise RuntimeError(f'pitab {rq["i"]}: pbct routing differs from the split')
    r = np.asarray(r[:T])
    base = pbc_erd.pi_table('erd-pbce', r, np.asarray(pc, np.int64), int(plen))
    res_ = dict(i=rq['i'], ti=rq['ti'], type=rq['type'], pbct_idx=rq['pbct_idx'], sha1={'BASE': table_sha1(base)},
                src={}, loss={'BASE': losses(base, r)}, nchanged={})
    for role in ROLES:
        s = source_of(role, rq['ti'])
        t = src_table(load_source(man, s), r, pc, int(plen))
        res_['src'][role] = s
        res_['sha1'][role] = table_sha1(t)
        res_['loss'][role] = losses(t, r)
        res_['nchanged'][role] = int((t != base).sum())
        if role == 'EXIST':
            res_['gx_ndiff'] = int((t.view(np.uint32) != base.view(np.uint32)).sum())
    res_['sec'] = round(time.perf_counter() - t0, 2)
    return res_


def pool(workers):
    from concurrent.futures import ProcessPoolExecutor
    from diagnostics.flowsim import run as R
    return ProcessPoolExecutor(workers, mp_context=R.MP)


def run_pitab(out, workers, T=None):
    out = Path(out)
    mpath = out / 'ctxs_sources.json'
    man = load_manifest(mpath)
    T = T or tokens()
    rf = res(man['doc']['pbct']) / 'pbct_routes.npz'
    with np.load(rf) as z:                                       # pbct's own file (not the split): sha1 = sim proves it
        R_, PC, PL = z['r'], z['pc'], z['plen']
        jobs = [(rq, np.array(R_[rq['pbct_idx']]), np.array(PC[rq['pbct_idx']]).astype(np.int64),
                 int(PL[rq['pbct_idx']]), T, str(mpath), man['sha256']) for rq in man['doc']['reqs']]
        del R_
    t0 = time.time()
    with pool(workers) as ex:
        rr = list(ex.map(_pitab_job, jobs, chunksize=1))
    bad = [(r['i'], r['gx_ndiff']) for r in rr if r['gx_ndiff']]
    doc = dict(manifest_sha256=man['sha256'], tokens=T, dry=dry(), gx_bad=bad, reqs=rr,
               sec=round(time.time() - t0, 1), sec_per_request=float(np.mean([r['sec'] for r in rr])), workers=workers)
    jdump(doc, out / 'ctxs_pitab.json')
    return doc


def cmd_pitab(a):
    doc = run_pitab(a.out, a.workers)
    print(f'pitab: {len(doc["reqs"])} requests x (BASE + {len(ROLES)} roles), {doc["sec"]} s, '
          f'{doc["sec_per_request"]:.1f} s per request per worker; GX (EXIST = pbc_erd erd-pbce bit for bit) '
          f'mismatches in {len(doc["gx_bad"])} requests')
    if doc['gx_bad']:
        raise SystemExit(f'GX FAILED: {doc["gx_bad"][:5]}')


# ───────────────────────── simulator hook (run.py: cfg key 'ctxs') ─────────────────────────
SPEC_KEYS = ('role', 'manifest', 'manifest_sha256')
OTHER_HOOKS = ('pi_affine', 'jsel', 'xact', 'hzn', 'jmh', 'tsim', 'p3', 'pi', 'batch', 'warm_prev', 'pfseed',
               'prompt_extra', 'prompt_corr')


def swap(stats, spec, cfg, i):
    """replace BASE's PassStats table by the role's source table for request i of split 'ctxs' (in place)"""
    from diagnostics.flowsim.stats import PassStats
    from diagnostics.flowsim import run as R
    bad = [k for k in spec if k not in SPEC_KEYS]
    if bad or spec.get('role') not in ROLES:
        raise ValueError(f'ctxs spec: {spec}')
    if not isinstance(stats, PassStats) or stats.mode != 'erd-pbce' or cfg.get('stats') != 'erd-pbce':
        raise ValueError(f'ctxs: BASE (stats erd-pbce PassStats) only, got {type(stats).__name__} {getattr(stats, "mode", None)}')
    if any(k in cfg for k in OTHER_HOOKS) or cfg.get('prompt', 128) != 128:
        raise ValueError('ctxs: BASE + ctxs only')
    if cfg.get('split') != 'ctxs':
        raise ValueError(f'ctxs: split ctxs only, got {cfg.get("split")}')
    man = load_manifest(spec['manifest'], spec['manifest_sha256'])
    doc = man['doc']
    mm = doc['reqs'][i]
    gm = R.G['ctxs_meta'][i]
    if mm['i'] != i or gm['pbct_idx'] != mm['pbct_idx'] or gm['route_sig'] != mm['route_sig']:
        raise RuntimeError(f'ctxs: request {i} of the loaded split is not the manifest\'s')
    full = R.G['ctxs'][i]
    pc = np.asarray(R.G['ctxs_prompt'][i]).astype(np.int64)
    plen = int(pc[0].sum() // K)
    if plen != mm['plen'] or route_sig(full, pc, plen) != mm['route_sig']:
        raise RuntimeError(f'ctxs: routing / prompt of request {i} is not pbct request {mm["pbct_idx"]}')
    T = cfg.get('tokens', 128)
    r = stats.routes
    if r is None or not np.array_equal(r, full[:T]):
        raise RuntimeError(f'ctxs: the PassStats routing is not request {i}\'s')
    src = source_of(spec['role'], mm['ti'])
    S = load_source(doc, src)
    base = stats.tab.copy()
    t0 = time.perf_counter()
    new = src_table(S, r, pc, plen)
    stats.tab = new
    stats.ctxs_prov = dict(role=spec['role'], src=src, req=int(i), pbct_idx=mm['pbct_idx'], type=mm['type'],
                           sha1=table_sha1(new), base_sha1=table_sha1(base), nchanged=int((new != base).sum()),
                           sec=round(time.perf_counter() - t0, 3), manifest=man['sha256'][:16],
                           models=doc['sources'][src]['models_sha256'][:16])
    return stats


def provenance(stats):
    p = dict(getattr(stats, 'ctxs_prov', None) or {})
    p['reached'] = bool(p) and table_sha1(stats.tab) == p.get('sha1')    # the table the engine read at the end
    return p


# ───────────────────────── timing probe (manual; positions outside every decision / dry set) ─────────────────────────
def _probe_sim(job):
    from diagnostics.flowsim import run as R
    if not R.G:
        R.init()
    t0 = time.perf_counter()
    o = R.run_one(job)
    return dict(name=job[1]['name'], req=job[0], sec=time.perf_counter() - t0, swap=o.get('ctxs', {}).get('sec'))


def cmd_probe(a):
    from diagnostics.flowsim import pbc_erd
    out = Path(a.out)
    os.environ['CTXS_ROUTES'] = str(out / 'ctxs_routes.npz')
    man = make_split(out, list(PROBE_POS))
    msha = sha256_file(out / 'ctxs_sources.json')
    from diagnostics.flowsim import run as R
    R.init()
    # single process: table seconds at 128 tokens
    tt = dict(base=[], src=[])
    for rq in man['reqs'][:2]:
        r, pc = R.G['ctxs'][rq['i']], R.G['ctxs_prompt'][rq['i']].astype(np.int64)
        t0 = time.perf_counter()
        pbc_erd.pi_table('erd-pbce', r, pc, rq['plen'])
        tt['base'].append(time.perf_counter() - t0)
        S = load_source(man, source_of('OWN', rq['ti']))
        src_table(S, r, pc, rq['plen'])
        t0 = time.perf_counter()
        src_table(S, r, pc, rq['plen'])
        tt['src'].append(time.perf_counter() - t0)
    # parallel: a.workers sim rows (role OWN / POOL alternating, cap 636 / 821) at 128 tokens
    from diagnostics.flowsim import ctxs_grids as CG
    cf = {c['name']: c for c in CG.rows(spec_dir=out)}
    names = sorted(cf)
    jobs = [(rq['i'], cf[names[k % len(names)]]) for k, rq in enumerate(man['reqs'] * 2)][:a.workers]
    t0 = time.time()
    with pool(a.workers) as ex:
        rr = list(ex.map(_probe_sim, jobs, chunksize=1))
    wall = time.time() - t0
    res_ = dict(table_sec=tt, sims=rr, sim_sec_mean=float(np.mean([r['sec'] for r in rr])),
                sim_sec_max=float(np.max([r['sec'] for r in rr])), wall=wall, workers=a.workers, n_jobs=len(jobs),
                load=os.getloadavg() if hasattr(os, 'getloadavg') else None)
    jdump(res_, out / 'ctxs_probe.json')
    print(json.dumps({k: v for k, v in res_.items() if k != 'sims'}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['split', 'pitab', 'probe'])
    ap.add_argument('--out', default=None)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    a.out = str(a.out or odir())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dict(split=cmd_split, pitab=cmd_pitab, probe=cmd_probe)[a.cmd](a)


if __name__ == '__main__':
    main()
