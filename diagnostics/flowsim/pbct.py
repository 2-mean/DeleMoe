# -*- coding: utf-8 -*-
"""pbct (2026-11-10): do the PbC (pbc-E) regression weights transfer across request types, and how much data do they
need? Checked without the simulator.

A "fit" here is exactly the pbc-E estimate behind BASE 'erd-pbce' (pbc_stats, unchanged, only wrapped): count tables
from fold A -> IRLS logistic per (bucket, window) on the rows of fold B, and back (cross-fit A/B, natural class rate,
buckets >= 2 uniformly subsampled to a cap); at test pi = sigmoid((logit M_A(feat_A) + logit M_B(feat_B)) / 2).

Stages (each resumable; outputs under <out>, default diagnostics/flowsim/out/pbct):
  python -m diagnostics.flowsim.pbct sample --corpus data/corpus      (sets + routes file)
  python -m diagnostics.flowsim.pbct fit    --workers 54                                (every fit source)
  python -m diagnostics.flowsim.pbct eval   --workers 54                                (held-out test rows)
  python -m diagnostics.flowsim.pbct_report report                                     (tables + verdicts)
  --dry (or PBCT_DRY=1): 2 types, 8 fit / 4 test requests, N in {4, 8}, cap 200k, out <out>_dry.
Sets: every request of the trace pool (splits.json train + validation + test, decode_length 128, valid events, prompt
counts recoverable, no repeated expert) EXCEPT the flowsim sets (routes_v2 cal / val / val2 / hold, routes_v3 val3;
by canonical_hash and request_id) and duplicated hashes; per type a seeded permutation; fit = first 240 valid, test =
next N_test valid, N_test = min(239, valid livecodebench - 240) for every type. HuggingFaceH4: test only (report only).
numpy only.
"""
import os

for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from diagnostics.flowsim import pbc_stats as PS
from diagnostics.flowsim.build_routes import prompt_counts
from diagnostics.flowsim.synth_names import masks

HERE = Path(__file__).resolve().parent
SEED = 20261110
TYPES = ['mmlu', 'mmlu_ZH_CN', 'Chinese-SimpleQA', 'livecodebench']
REPORT_ONLY = ['HuggingFaceH4']
T_DEC = PS.T_DEC
AMAX = T_DEC - 2                                   # training anchors [1, 126] (pbc_stats amax_train); per window
                                                   # a <= 127 - span (fit_job's rule), the same at test
PLAN = [(b, wi, ['pbcE']) for b in range(5) for wi in range(6)] + \
       [(b, wi, ['pbcE']) for b in range(3) for wi in (6, 7)]   # = every pbcE cell of pbc_stats fit_plan('main')
CELLS = [(b, wi) for b, wi, _ in PLAN]
NC = len(CELLS)
NBT = 2048                                         # test logit histogram over [-16, 16] (pooled AUC)
NE = 64                                            # ECE bins: logit width 0.5 over [-16, 16]
# amendment A1 (2026-11-10): rep_types get a disjoint replicate fit set of n_fit
# (the next n_fit valid requests of the same seeded order, after fit + test; appended to the routes file, the A0
# selection stays its prefix); halves = two disjoint n_fit/2 halves of each type's fit set (fit-noise floor)
CFG_REAL = dict(types=TYPES, report_only=REPORT_ONLY, n_fit=240, n_test_max=239, ns=(16, 32, 64, 128, 240),
                draws={16: 3, 32: 3, 64: 3, 128: 1, 240: 1}, cap=4_000_000, n_x=True,
                rep_types=['mmlu', 'mmlu_ZH_CN', 'Chinese-SimpleQA'], halves=True, n_report_max=None)
CFG_DRY = dict(types=list(TYPES), report_only=list(REPORT_ONLY), n_fit=8, n_test_max=2, ns=(4, 8),
               draws={4: 2, 8: 1}, cap=200_000, n_x=True,
               rep_types=['mmlu', 'mmlu_ZH_CN', 'Chinese-SimpleQA'], halves=True, n_report_max=2)


def cfg(dry):
    return dict(CFG_DRY if dry else CFG_REAL, dry=bool(dry))


def default_out(dry):
    return HERE / ('out/pbct_dry' if dry else 'out/pbct')


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


def log(*a):
    PS.log(*a)


def routes_digest(path, n=None):
    """content sha256 of a pbct_routes.npz (arrays r, pc, plen and the meta string; npz zip bytes carry timestamps).
    n: the digest of its first n requests only, exactly as if the file held only those (A1: the A0 selection is the
    prefix of the A1 routes file)"""
    h = hashlib.sha256()
    with np.load(path) as z:
        for k in ('r', 'pc', 'plen'):
            a = np.ascontiguousarray(z[k] if n is None else z[k][:n])
            h.update(f'{k}|{a.dtype.str}|{a.shape}|'.encode())
            h.update(a.tobytes())
        ms = str(z['meta'])
        if n is not None:
            ms = json.dumps(json.loads(ms)[:n], ensure_ascii=False)
        h.update(ms.encode('utf-8'))
    return h.hexdigest()


# ───────────────────────────── sampler ─────────────────────────────
def flowsim_exclusions(data_dir):
    """hashes / request_ids of every flowsim request set (routes_v2 cal, val, val2, hold; routes_v3 val3) and the
    key -> hash map of the existing full fit's training set F (cal 64-255, val2, val odd)"""
    eh, ei, per = set(), set(), {}
    z = np.load(Path(data_dir) / 'routes_v2.npz')
    m2 = json.loads(str(z['meta']))
    for k in ('cal', 'val', 'val2', 'hold'):
        if k not in m2:
            raise SystemExit(f'routes_v2.npz meta lacks {k}')
        per[k] = len(m2[k])
        eh |= {m['canonical_hash'] for m in m2[k]}
        ei |= {m['request_id'] for m in m2[k]}
    p3 = Path(data_dir) / 'routes_v3.npz'
    if not p3.exists():
        raise SystemExit(f'{p3} missing: val3 must be excluded too')
    m3 = json.loads(str(np.load(p3)['meta']))['val3']
    per['val3'] = len(m3)
    eh |= {m['canonical_hash'] for m in m3}
    ei |= {m['request_id'] for m in m3}
    F = [m2['cal'][i] for i in range(64, 256)] + list(m2['val2']) + [m2['val'][i] for i in range(1, 128, 2)]
    return eh, ei, per, {m['canonical_hash'] for m in F}


def candidate_pool(splits_rows, ex_hash, ex_id, types):
    """{type: rows sorted by canonical_hash}: decode_length 128, not a flowsim request, hash not duplicated"""
    cnt = Counter(r['canonical_hash'] for r in splits_rows)
    pool = defaultdict(list)
    drop = Counter()
    for r in splits_rows:
        if r['benchmark'] not in types:
            continue
        if r['decode_length'] != T_DEC:
            drop['decode_length'] += 1
        elif r['canonical_hash'] in ex_hash or r['request_id'] in ex_id:
            drop['flowsim_set'] += 1
        elif cnt[r['canonical_hash']] > 1:
            drop['duplicate_hash'] += 1
        else:
            pool[r['benchmark']].append(r)
    for t in pool:
        pool[t].sort(key=lambda r: r['canonical_hash'])
    return dict(pool), dict(drop)


def permuted(rows, t_index):
    """the seeded order of one type's candidates (deterministic: SEED, type index)"""
    perm = np.random.default_rng([SEED, t_index]).permutation(len(rows))
    return [rows[j] for j in perm]


def check_row(s, j, h):
    """None if request j of loaded shard s is usable, else the reason"""
    a, b = int(s['token_offsets'][j]), int(s['token_offsets'][j + 1])
    if b - a != T_DEC:
        return 'length'
    if not s['valid_event_mask'][a:b].all():
        return 'invalid_events'
    if json.loads(str(s['metadata'][j]))['canonical_hash'] != h:
        return 'hash_mismatch'
    d = np.sort(np.asarray(s['decode_topk'][a:b]), axis=-1)
    if not (d[..., 1:] != d[..., :-1]).all():
        return 'repeated_expert'
    try:
        prompt_counts(s['prefill_frequency'][j])
    except (ValueError, AssertionError):
        return 'prompt'
    return None


class ShardCache:
    def __init__(self, corpus):
        self.corpus = Path(corpus)
        self.name, self.s = None, None

    def get(self, shard):
        if shard != self.name:
            with np.load(self.corpus / 'compact' / shard) as z:
                self.s = {k: z[k] for k in ('token_offsets', 'decode_topk', 'valid_event_mask', 'metadata',
                                            'prefill_frequency')}
            self.name = shard
        return self.s


def validate(rows, corpus, cache=None):
    """{canonical_hash: None | reason} for rows (read shard by shard)"""
    cache = cache or ShardCache(corpus)
    out = {}
    for r in sorted(rows, key=lambda r: (r['shard'], int(r['shard_index']))):
        out[r['canonical_hash']] = check_row(cache.get(r['shard']), int(r['shard_index']), r['canonical_hash'])
    return out


def draw_sets(pool, c, validator):
    """{type: dict(fit=[rows], test=[rows], rep=[rows])}: the seeded order, validity checked lazily (validator(rows) ->
    {hash: reason}); N_test = min(n_test_max, valid livecodebench (or the last type) - n_fit); rep (A1, rep_types
    only) = the next n_fit valid rows after fit + test"""
    alltypes = c['types'] + c['report_only']
    order = {t: permuted(pool.get(t, []), (TYPES + REPORT_ONLY).index(t)) for t in alltypes}
    checked = {}

    def first_valid(t, need):
        """the first `need` valid rows of the seeded order (validated in blocks; order kept)"""
        rows, got, k = order[t], [], 0
        while len(got) < need and k < len(rows):
            blk = rows[k:k + max(need - len(got), 16) + 8]
            k += len(blk)
            checked.update(validator([r for r in blk if r['canonical_hash'] not in checked]))
            for r in blk:
                if checked[r['canonical_hash']] is None and len(got) < need:
                    got.append(r)
        return got
    # the binding type: every candidate checked
    lim = 'livecodebench' if 'livecodebench' in c['types'] else c['types'][-1]
    allv = first_valid(lim, len(order[lim]))
    n_test = min(c['n_test_max'], len(allv) - c['n_fit'])
    if n_test < 1:
        raise SystemExit(f'{lim}: only {len(allv)} valid requests (< n_fit + 1)')
    sets = {}
    reps = set(c.get('rep_types') or [])
    for t in c['types']:
        need = c['n_fit'] + n_test + (c['n_fit'] if t in reps else 0)
        v = allv if t == lim else first_valid(t, need)
        if len(v) < need:
            raise SystemExit(f'{t}: {len(v)} valid < {need}')
        sets[t] = dict(fit=v[:c['n_fit']], test=v[c['n_fit']:c['n_fit'] + n_test],
                       rep=v[c['n_fit'] + n_test:c['n_fit'] + n_test + c['n_fit']] if t in reps else [])
    for t in c['report_only']:
        v = first_valid(t, min(len(order[t]), c.get('n_report_max') or len(order[t])))
        sets[t] = dict(fit=[], test=v, rep=[])
    return sets, n_test, Counter(v for v in checked.values() if v is not None)


def sample(a):
    c = cfg(a.dry)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = Path(a.corpus)
    sp = json.loads((corpus / 'splits.json').read_text(encoding='utf-8'))['splits']
    rows = []
    for k in sorted(sp):
        for r in sp[k]:
            rows.append(dict(r, split=k))
    eh, ei, per, fh = flowsim_exclusions(HERE / 'data')
    pool, drop = candidate_pool(rows, eh, ei, c['types'] + c['report_only'])
    cache = ShardCache(corpus)
    sets, n_test, bad = draw_sets(pool, c, lambda rr: validate(rr, corpus, cache))
    # load the chosen requests (shard by shard), in the registered order: types, fit then test
    items = []
    for t in c['types'] + c['report_only']:
        for role in ('fit', 'test'):
            for j, r in enumerate(sets[t][role]):
                items.append((t, role, j, r))
    n_prefix = len(items)                          # the A0 selection (pre-amendment) = this prefix
    for t in c['types']:                           # A1: replicate fit sets appended after it
        for j, r in enumerate(sets[t].get('rep', [])):
            items.append((t, 'rep', j, r))
    n = len(items)
    R = np.zeros((n, T_DEC, PS.L, 8), np.int16)
    PC = np.zeros((n, PS.L, PS.X), np.int32)
    PL = np.zeros(n, np.int32)
    for i in sorted(range(n), key=lambda i: (items[i][3]['shard'], int(items[i][3]['shard_index']))):
        r = items[i][3]
        s = cache.get(r['shard'])
        j = int(r['shard_index'])
        o = int(s['token_offsets'][j])
        R[i] = s['decode_topk'][o:o + T_DEC]
        PC[i], PL[i] = prompt_counts(s['prefill_frequency'][j])
    meta = [dict(type=t, role=role, j=j, request_id=r['request_id'], canonical_hash=r['canonical_hash'],
                 shard=r['shard'], shard_index=int(r['shard_index']), split=r['split'], subject=r.get('subject'))
            for t, role, j, r in items]
    tmp = out / 'pbct_routes.tmp.npz'
    np.savez(tmp, r=R, pc=PC, plen=PL, meta=json.dumps(meta, ensure_ascii=False))
    os.replace(tmp, out / 'pbct_routes.npz')
    allh = [m['canonical_hash'] for m in meta]
    info = dict(seed=SEED, config=c, n_test=n_test, n_fit=c['n_fit'], n_requests=n,
                counts={t: dict(fit=len(sets[t]['fit']), test=len(sets[t]['test']), rep=len(sets[t].get('rep', [])),
                                pool=len(pool.get(t, []))) for t in sets},
                n_prefix_a0=n_prefix,
                dropped_before_draw=drop, invalid_in_draw=dict(bad), flowsim_sets=per,
                overlap_flowsim=dict(hash=len(set(allh) & eh), request_id=len({m['request_id'] for m in meta} & ei)),
                overlap_existing_fit_F=len(set(allh) & fh), unique_hashes=len(set(allh)) == n,
                routes_sha256=routes_digest(out / 'pbct_routes.npz'),
                routes_sha256_a0_prefix=routes_digest(out / 'pbct_routes.npz', n_prefix),
                meta=meta)
    (out / 'pbct_sets.json').write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding='utf-8')
    log(f'sample: n_test {n_test}, counts {info["counts"]}, invalid {dict(bad)}, overlap {info["overlap_flowsim"]}')
    if info['overlap_flowsim']['hash'] or info['overlap_flowsim']['request_id'] or not info['unique_hashes']:
        raise SystemExit('sample: overlap with the flowsim sets or duplicate requests')
    return info


# ───────────────────────────── data and sources ─────────────────────────────
class PbctData:
    """D.req / D.bench interface of pbc_stats over pbct_routes.npz; keys (tag, i), tag = 'p' + 8 hex of the routes
    file (pbc_stats caches tables / rows by key string, so another routes file never reuses them)"""

    def __init__(self, out):
        info = json.loads((Path(out) / 'pbct_sets.json').read_text(encoding='utf-8'))
        z = np.load(Path(out) / 'pbct_routes.npz')
        self.R, self.PC, self.PL = z['r'], z['pc'], z['plen']
        self.meta = json.loads(str(z['meta']))
        self.tag = 'p' + info['routes_sha256'][:8]
        self.info = info
        self.bench = {(self.tag, i): m['type'] for i, m in enumerate(self.meta)}
        self.keys = defaultdict(list)
        for i, m in enumerate(self.meta):
            self.keys[(m['type'], m['role'])].append((self.tag, i))

    def req(self, key):
        i = key[1]
        return self.R[i], self.PC[i], int(self.PL[i])


def src_name(kind, ti=None, n=None, d=None, full=False):
    base = f'T{ti}' if kind == 'T' else 'P'
    return base if full else f'{base}_n{n}_d{d}'


def sources(D, c):
    """{name: dict(kind, type, n, draw, keys)}: per type T<i> (all n_fit), pooled P (n_fit / ntypes from each type),
    and the data-size curve T<i>_n<N>_d<d> / P_n<N>_d<d> (N < n_fit) as seeded subsets of the n_fit list"""
    out = {}
    nt = len(c['types'])
    fit = {t: D.keys[(t, 'fit')] for t in c['types']}
    for ti, t in enumerate(c['types']):
        for n in c['ns']:
            for d in range(c['draws'][n]):
                full = n == c['n_fit']
                if full:
                    ks = list(fit[t])
                else:
                    idx = np.random.default_rng([SEED, 1, ti, n, d]).choice(c['n_fit'], n, replace=False)
                    ks = [fit[t][j] for j in sorted(idx)]
                out[src_name('T', ti, n, d, full)] = dict(kind='T', type=t, n=n, draw=d, keys=ks)
    for n in c['ns']:
        for d in range(c['draws'][n]):
            ks = []
            for ti, t in enumerate(c['types']):
                idx = np.random.default_rng([SEED, 2, ti, n, d]).choice(c['n_fit'], n // nt, replace=False)
                ks += [fit[t][j] for j in sorted(idx)]
            ks.sort(key=lambda k: k[1])
            out[src_name('P', None, n, d, n == c['n_fit'])] = dict(kind='P', type='pooled', n=n, draw=d, keys=ks)
    # A1 fit-noise floors: R<i> = the disjoint replicate set of n_fit (rep_types); H<i>a / H<i>b = two disjoint halves
    # of T<i>'s n_fit (seeded)
    for ti, t in enumerate(c['types']):
        rk = list(D.keys.get((t, 'rep'), []))
        if t in (c.get('rep_types') or []):
            if len(rk) != c['n_fit']:
                raise SystemExit(f'{t}: {len(rk)} replicate requests (need {c["n_fit"]})')
            out[f'R{ti}'] = dict(kind='R', type=t, n=c['n_fit'], draw=0, keys=rk)
        if c.get('halves'):
            perm = np.random.default_rng([SEED, 3, ti]).permutation(c['n_fit'])
            h = c['n_fit'] // 2
            for d, part in enumerate((perm[:h], perm[h:2 * h])):
                out[f'H{ti}{"ab"[d]}'] = dict(kind='H', type=t, n=h, draw=d, keys=[fit[t][j] for j in sorted(part)])
    return out


def swap_name(w, tab):
    """A1 evaluation-only source: the weights of fit source w applied to the count tables of fit source tab"""
    return f'{w}@{tab}'


def swap_parts(name):
    """(weights source, tables source) of a source name (a plain source: both itself)"""
    return tuple(name.split('@')) if '@' in name else (name, name)


def eval_plan(D, c, srcs, with_x):
    """{test type: [source names]}: cross set (T<i>, P, X) on every type; each type's own curve; the pooled curve on
    the fitted types; A1: the type's own replicate R<i> and halves H<i>a/b, and the swap sources (weights of W with
    the tables of T<i>: W in the cross set, own curve, R, H; weights of P_n.. with the tables of P)"""
    cross = [f'T{ti}' for ti in range(len(c['types']))] + ['P'] + (['X'] if with_x else [])
    plan = {}
    for ti, t in enumerate(c['types']):
        own = [s for s, v in srcs.items() if v['kind'] == 'T' and v['type'] == t and s != f'T{ti}']
        pooled = [s for s, v in srcs.items() if v['kind'] == 'P' and s != 'P']
        floor = [s for s, v in srcs.items() if v['kind'] in ('R', 'H') and v['type'] == t]
        sw = [swap_name(w, f'T{ti}') for w in [x for x in cross if x != f'T{ti}'] + own + floor] + \
             [swap_name(w, 'P') for w in pooled]
        plan[t] = cross + own + pooled + floor + sw
    for t in c['report_only']:
        plan[t] = list(cross)
    return plan


def src_sig(v, c, D):
    return hashlib.sha1(json.dumps([PS.key_str(k) for k in v['keys']] + [c['cap'], AMAX, [list(map(str, p)) for p in PLAN],
                                    PS.code_sig(), D.info['routes_sha256']]).encode()).hexdigest()[:16]


# ───────────────────────────── fit ─────────────────────────────
def fit_source(name, v, D, c, wdir, workers):
    """the pbc_stats cross-fit of one source; returns the model dict {wkey: model} (+ meta), cached in
    wdir/models_<name>.json (signature = keys, cap, plan, pbc_stats code signature, routes file)"""
    mf = wdir / f'models_{name}.json'
    sig = src_sig(v, c, D)
    if mf.exists():
        z = json.loads(mf.read_text(encoding='utf-8'))
        if z['meta']['sig'] == sig:
            log(f'fit {name}: cached')
            return z
    t0 = time.time()
    A, B = PS.split_folds(v['keys'], D.bench)
    S = dict(A=A, B=B)
    tm = {}
    accA, perA, sA = PS.run_tables(f'{name}A', A, D, workers, wdir, AMAX)
    accB, perB, sB = PS.run_tables(f'{name}B', B, D, workers, wdir, AMAX)
    accA = accB = None
    tm['tables'] = time.time() - t0
    per = {**perA, **perB}
    models, meta = {}, dict(sig=sig, name=name, kind=v['kind'], type=v['type'], n=v['n'], draw=v['draw'],
                            keys=[PS.key_str(k) for k in v['keys']], A=len(A), B=len(B), cap=c['cap'], folds={})
    for fold, tabset, half in (('A', 'A', 'B'), ('B', 'B', 'A')):
        t1 = time.time()
        rates, nb = PS.rates_for(S[half], per, c['cap'])
        nr = PS.build_rows(f'{name}_{fold}', S[half], D, wdir / f'tab_{name}{tabset}', rates, AMAX, workers, wdir,
                           ext=True, b3=False)
        t2 = time.time()
        models.update(PS.fit_rows(name, fold, f'{name}_{fold}', PLAN, nr, workers, wdir))
        t3 = time.time()
        shutil.rmtree(wdir / f'feat_{name}_{fold}', ignore_errors=True)
        meta['folds'][fold] = dict(rates=rates.tolist(), bucket_counts=nb.tolist(), rows=nr,
                                   rows_s=t2 - t1, fit_s=t3 - t2)
    for ts in 'AB':
        for f in ('acc.npz', 'N1.npy', 'nrow1.npy'):        # not read by the test pass (load_tab)
            (wdir / f'tab_{name}{ts}' / f).unlink(missing_ok=True)
    meta['tables'] = dict(A=sA, B=sB)
    meta['tabsig'] = {ts: PS.tab_sig(wdir / f'tab_{name}{ts}') for ts in 'AB'}
    meta['seconds'] = dict(tables=tm['tables'], total=time.time() - t0)
    meta['missing_cells'] = [list(cl) for cl in CELLS for f in 'AB' if PS.wkey(name, f, cl[0], cl[1], 'pbcE') not in models]
    meta['not_converged'] = [k for k, m in models.items() if not m['converged']]
    res = dict(meta=meta, models=models)
    tmp = mf.with_suffix('.tmp')
    tmp.write_text(json.dumps(res), encoding='utf-8')
    os.replace(tmp, mf)
    log(f'fit {name}: {v["n"]} requests ({len(A)}/{len(B)}), {len(models)} models, {meta["seconds"]["total"]:.0f}s '
        f'(rows {[meta["folds"][f]["rows"] for f in "AB"]})')
    return res


def existing_source(pbc_work, pbc_models, wdir):
    """the existing 235B full fit (pbc_models.json 'main' pbcE with out/pbc_work tab_A / tab_B) as source 'X'"""
    m = json.loads(Path(pbc_models).read_text(encoding='utf-8'))
    models = {}
    for k, v in m.items():
        tag, fold, b, wi, mn = k.split('|')
        if tag == 'main' and mn == 'pbcE':
            models[PS.wkey('X', fold, int(b), int(wi), 'pbcE')] = v
    meta = dict(name='X', kind='X', type='existing', n=384, draw=0, pbc_models=str(pbc_models),
                pbc_models_sha256=sha256_file(pbc_models), tab_dirs={ts: str(Path(pbc_work) / f'tab_{ts}') for ts in 'AB'},
                tabsig={ts: PS.tab_sig(Path(pbc_work) / f'tab_{ts}') for ts in 'AB'})
    for ts in 'AB':
        mj = json.loads((Path(pbc_work) / f'tab_{ts}' / 'meta.json').read_text())
        meta[f'tab_{ts}_meta_tabsig'] = mj.get('tabsig')
        meta[f'tab_{ts}_keys'] = len(mj.get('keys', []))
    meta['missing_cells'] = [list(cl) for cl in CELLS for f in 'AB' if PS.wkey('X', f, cl[0], cl[1], 'pbcE') not in models]
    res = dict(meta=meta, models=models)
    (wdir / 'models_X.json').write_text(json.dumps(res), encoding='utf-8')
    return res


def fit_all(a):
    c = cfg(a.dry)
    out = Path(a.out)
    wdir = out / 'work'
    wdir.mkdir(parents=True, exist_ok=True)
    PS.Log.path = out / 'pbct.log'
    D = PbctData(out)
    srcs = sources(D, c)
    order = sorted(srcs, key=lambda s: (-srcs[s]['n'], s))
    if a.only:
        order = [s for s in order if s in a.only.split(',')]
    tt = {}
    for s in order:
        t0 = time.time()
        fit_source(s, srcs[s], D, c, wdir, a.workers)
        tt[s] = time.time() - t0
    if c['n_x'] and not a.only:
        pw, pm = Path(a.pbc_work), Path(a.pbc_models)
        if (pw / 'tab_A' / 'p.npy').exists() and (pw / 'tab_B' / 'p.npy').exists() and pm.exists():
            existing_source(pw, pm, wdir)
        elif not a.dry:
            raise SystemExit(f'existing fit missing ({pw}, {pm})')
        else:
            log('dry: existing fit X not available here, skipped')
    (out / 'pbct_fit_timing.json').write_text(json.dumps(tt, indent=1), encoding='utf-8')
    log(f'fit: {len(order)} sources in {sum(tt.values()):.0f}s')


# ───────────────────────────── evaluation ─────────────────────────────
MODELS = {}


def model_np(m):
    return dict(idx=np.asarray(m['idx'], np.int64), mu=np.asarray(m['mu']), sd=np.asarray(m['sd']), w=np.asarray(m['w']))


def eval_init(models):
    MODELS.clear()
    for k, m in models.items():
        MODELS[k] = model_np(m)


def page_bucket(a, H):
    used = H.last >= 0
    delta = np.where(used, a - H.last, a + 1)
    return np.where(used, PS.LUT[np.minimum(delta, 8)], 4).astype(np.int8)


def eval_request(r, pc, plen, srcs, amax=AMAX):
    """test rows of one request (every page, anchors [1, amax], window wi only while a <= 127 - span): per source s
    and cell (b, wi): summed log loss, the bagged logit's histogram (pos / neg) and ECE bins; per cell n and sum y.
    srcs = [(name, tab dir A, tab dir B)]"""
    M = masks(r)
    T = M.shape[0]
    # A1: features once per distinct (tab A, tab B) pair (swap sources share their table source's features)
    gkey = list(dict.fromkeys((str(da), str(db)) for _, da, db in srcs))
    gof = [gkey.index((str(da), str(db))) for _, da, db in srcs]
    tabs = [(PS.load_tab(da), PS.load_tab(db)) for da, db in gkey]
    pfs = [(PS.pf0_of(pc, plen, ta), PS.pf0_of(pc, plen, tb)) for ta, tb in tabs]
    ns = len(srcs)
    L_ = np.zeros((ns, NC))
    n = np.zeros(NC)
    sy = np.zeros(NC)
    miss = np.zeros((ns, NC), np.int64)
    hp = np.zeros((ns, NC, NBT), np.int64)
    hn = np.zeros((ns, NC, NBT), np.int64)
    ec = np.zeros((ns, NC, NE, 3))
    mods = [[(MODELS.get(PS.wkey(s, 'A', b, wi, 'pbcE')), MODELS.get(PS.wkey(s, 'B', b, wi, 'pbcE'))) for b, wi in CELLS]
            for s, _, _ in srcs]
    for a, H, sa, _, _, _ in PS.walk(M, r, min(amax, T - 2)):
        if a < 1:
            continue
        lab = PS.pack_labels(M, a, T)
        bk = page_bucket(a, H)
        rows = [np.flatnonzero(bk == b) for b in range(5)]
        ok = [ci for ci, (b, wi) in enumerate(CELLS) if a <= T - 1 - PS.SPAN[wi] and len(rows[b])]
        ys = {}
        for ci in ok:
            b, wi = CELLS[ci]
            y = ((lab[rows[b]] >> wi) & 1).astype(np.float64)
            ys[ci] = y
            n[ci] += len(y)
            sy[ci] += y.sum()
        gc = None
        for si in sorted(range(ns), key=lambda q: gof[q]):     # grouped: features of one table pair at a time
            if gc != gof[si]:
                gc = gof[si]
                ta, tb = tabs[gc]
                FA, bka = PS.anchor_feats(a, H, sa, ta, pfs[gc][0], ext=True, b3=False)
                FB, _ = PS.anchor_feats(a, H, sa, tb, pfs[gc][1], ext=True, b3=False)
                if not np.array_equal(bka, bk):
                    raise RuntimeError('bucket mismatch with anchor_feats')
            for ci in ok:
                b, wi = CELLS[ci]
                mA, mB = mods[si][ci]
                y = ys[ci]
                if mA is None or mB is None:
                    miss[si, ci] += len(y)
                    continue
                sel = rows[b]
                z = .5 * (PS.apply_model(mA, FA[sel], None, b) + PS.apply_model(mB, FB[sel], None, b))
                L_[si, ci] += (np.logaddexp(0., z) - y * z).sum()
                yb = y > 0
                bi = np.clip(((z + 16.) * (NBT / 32.)).astype(np.int64), 0, NBT - 1)
                hp[si, ci] += np.bincount(bi[yb], minlength=NBT)
                hn[si, ci] += np.bincount(bi[~yb], minlength=NBT)
                q = 1. / (1. + np.exp(-np.clip(z, -30, 30)))
                eb = np.clip(((z + 16.) * (NE / 32.)).astype(np.int64), 0, NE - 1)
                ec[si, ci, :, 0] += np.bincount(eb, minlength=NE)
                ec[si, ci, :, 1] += np.bincount(eb, weights=q, minlength=NE)
                ec[si, ci, :, 2] += np.bincount(eb, weights=y, minlength=NE)
    return dict(L=L_, n=n, sy=sy, miss=miss, hp=hp, hn=hn, ec=ec)


def eval_job(args):
    reqs, srcs = args
    acc = None
    per = []
    t0 = time.time()
    for key, r, pc, plen in reqs:
        e = eval_request(r, pc, plen, srcs)
        per.append((key, e['L'], e['n'], e['sy'], e['miss']))
        if acc is None:
            acc = dict(hp=e['hp'].astype(np.int64), hn=e['hn'].astype(np.int64), ec=e['ec'])
        else:
            acc['hp'] += e['hp']
            acc['hn'] += e['hn']
            acc['ec'] += e['ec']
    return per, acc, time.time() - t0


def eval_all(a):
    c = cfg(a.dry)
    out = Path(a.out)
    wdir = out / 'work'
    PS.Log.path = out / 'pbct.log'
    D = PbctData(out)
    srcs = sources(D, c)
    with_x = (wdir / 'models_X.json').exists()
    if not with_x and not a.dry:
        raise SystemExit('models_X.json missing (fit stage)')
    allm, smeta, tdirs = {}, {}, {}
    for s in list(srcs) + (['X'] if with_x else []):
        z = json.loads((wdir / f'models_{s}.json').read_text(encoding='utf-8'))
        if s != 'X' and z['meta']['sig'] != src_sig(srcs[s], c, D):
            raise SystemExit(f'models_{s}.json is stale (signature)')
        allm.update(z['models'])
        smeta[s] = z['meta']
        tdirs[s] = (z['meta']['tab_dirs']['A'], z['meta']['tab_dirs']['B']) if s == 'X' else \
            (str(wdir / f'tab_{s}A'), str(wdir / f'tab_{s}B'))
        for ts, d in zip('AB', tdirs[s]):              # A1: the tables still are the ones the models were fitted on
            if PS.tab_sig(d) != z['meta']['tabsig'][ts]:
                raise SystemExit(f'{s}: tables {d} differ from the fit (tabsig)')
    plan = eval_plan(D, c, srcs, with_x)
    snames = list(dict.fromkeys(s for t in plan for s in plan[t]))
    for s in snames:                                   # A1 swap sources: weights of w, tables of tab
        if '@' in s:
            w, tb = swap_parts(s)
            for b, wi in CELLS:
                for f in 'AB':
                    k = PS.wkey(w, f, b, wi, 'pbcE')
                    if k in allm:
                        allm[PS.wkey(s, f, b, wi, 'pbcE')] = allm[k]
            tdirs[s] = tdirs[tb]
            smeta[s] = dict(name=s, kind='swap', weights=w, tables=tb)
    sidx = {s: j for j, s in enumerate(snames)}
    ttypes = c['types'] + c['report_only']
    jobs = []
    for t in ttypes:
        keys = D.keys[(t, 'test')]
        sl = [(s, *tdirs[s]) for s in plan[t]]
        ch = max(1, min(a.chunk, -(-len(keys) // max(1, a.workers))))
        for j in range(0, len(keys), ch):
            jobs.append((t, [(k, *D.req(k)) for k in keys[j:j + ch]], sl))
    nreq = sum(len(D.keys[(t, 'test')]) for t in ttypes)
    ridx = {k: j for j, k in enumerate(k for t in ttypes for k in D.keys[(t, 'test')])}
    Lr = np.full((nreq, len(snames), NC), np.nan)
    nr = np.zeros((nreq, NC))
    syr = np.zeros((nreq, NC))
    missr = np.zeros((len(ttypes), len(snames), NC), np.int64)
    HP = np.zeros((len(ttypes), len(snames), NC, NBT), np.int64)
    HN = np.zeros_like(HP)
    EC = np.zeros((len(ttypes), len(snames), NC, NE, 3))
    t0 = time.time()
    tt = []
    with PS.ctx().Pool(max(1, min(a.workers, len(jobs))), initializer=eval_init, initargs=(allm,)) as pool:
        for j, ((t, _, sl), (per, acc, dt)) in enumerate(zip(jobs, pool.imap(eval_job, [(rq, sl) for _, rq, sl in jobs]))):
            ti = ttypes.index(t)
            cols = [sidx[s] for s, _, _ in sl]
            for key, L_, n, sy, miss in per:
                i = ridx[key]
                Lr[i, cols] = L_
                nr[i], syr[i] = n, sy
                missr[ti, cols] += miss
            HP[ti, cols] += acc['hp']
            HN[ti, cols] += acc['hn']
            EC[ti, cols] += acc['ec']
            tt.append(dt / len(per))
            if (j + 1) % max(1, len(jobs) // 10) == 0:
                log(f'eval: {j + 1}/{len(jobs)} jobs, {np.mean(tt):.1f}s per request per worker')
    keys = [k for t in ttypes for k in D.keys[(t, 'test')]]
    np.savez_compressed(out / 'pbct_eval.npz', L=Lr, n=nr, sy=syr, miss=missr, hp=HP, hn=HN, ec=EC,
                        req_type=np.array([D.bench[k] for k in keys]), req_key=np.array([PS.key_str(k) for k in keys]),
                        sources=np.array(snames), types=np.array(ttypes), cells=np.array(CELLS))
    info = dict(config=c, sources={s: {k: v for k, v in smeta[s].items() if k != 'keys'} for s in snames},
                plan=plan, eval_seconds=time.time() - t0, s_per_request_per_worker=float(np.mean(tt)) if tt else None,
                with_x=with_x, n_test={t: len(D.keys[(t, 'test')]) for t in ttypes}, dry=bool(a.dry),
                n_rep={t: len(D.keys.get((t, 'rep'), [])) for t in c['types']},
                routes_sha256=D.info['routes_sha256'])
    (out / 'pbct_eval_meta.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    log(f'eval: {nreq} requests, {len(snames)} sources, {time.time() - t0:.0f}s')


def probe(a):
    """timing probe: one source of a type with N requests at the real cap (fit stage times) and the eval cost of one
    request against k sources; writes <out>/pbct_probe.json"""
    c = cfg(False)
    out = Path(a.out)
    wdir = out / 'work_probe'
    wdir.mkdir(parents=True, exist_ok=True)
    PS.Log.path = out / 'pbct_probe.log'
    D = PbctData(out)
    t = a.probe_type
    ks = D.keys[(t, 'fit')][:a.probe_n]
    v = dict(kind='T', type=t, n=len(ks), draw=0, keys=ks)
    c['cap'] = a.probe_cap or c['cap']
    t0 = time.time()
    z = fit_source('probe', v, D, c, wdir, a.workers)
    fit_s = time.time() - t0
    eval_init(z['models'])
    r, pc, pl = D.req(D.keys[(t, 'test')][0] if D.keys[(t, 'test')] else ks[0])
    sl = [('probe', str(wdir / 'tab_probeA'), str(wdir / 'tab_probeB'))] * a.probe_k
    t1 = time.time()
    eval_request(r, pc, pl, sl)
    ev = (time.time() - t1) / a.probe_k
    res = dict(type=t, n=len(ks), cap=c['cap'], fit_s=fit_s, meta=z['meta'], eval_s_per_source_request=ev,
               workers=a.workers, load=os.getloadavg() if hasattr(os, 'getloadavg') else None)
    (out / 'pbct_probe.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    log(f'probe: fit {fit_s:.0f}s, eval {ev:.2f}s per source-request')
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=['sample', 'fit', 'eval', 'probe'])
    ap.add_argument('--dry', action='store_true', default=os.environ.get('PBCT_DRY') == '1')
    ap.add_argument('--out', default=None)
    ap.add_argument('--corpus', default='data/corpus')
    ap.add_argument('--workers', type=int, default=54)
    ap.add_argument('--chunk', type=int, default=4)
    ap.add_argument('--only', default=None, help='fit: comma-separated source names')
    ap.add_argument('--pbc_work', default=str(HERE / 'out/pbc_work'))
    ap.add_argument('--pbc_models', default=str(HERE / 'out/pbc_models.json'))
    ap.add_argument('--probe_type', default='mmlu')
    ap.add_argument('--probe_n', type=int, default=32)
    ap.add_argument('--probe_k', type=int, default=4)
    ap.add_argument('--probe_cap', type=int, default=0)
    a = ap.parse_args()
    a.out = str(Path(a.out) if a.out else default_out(a.dry))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    PS.Log.path = Path(a.out) / 'pbct.log'
    log(f'pbct {a.cmd} dry={a.dry} out={a.out} workers={a.workers}')
    {'sample': sample, 'fit': fit_all, 'eval': eval_all, 'probe': probe}[a.cmd](a)


if __name__ == '__main__':
    main()
