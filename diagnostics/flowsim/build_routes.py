# -*- coding: utf-8 -*-
"""Stratified request sets from the local Qwen3-235B-A22B-FP8 routing corpus, with real prompts.

  python -m diagnostics.flowsim.build_routes      -> diagnostics/flowsim/data/routes_v2.npz

Sources (read-only): data/corpus/{splits.json, compact/trace_shard_*.npz}.
Sets:
  val   n=128 from the 'validation' split  - evaluation
  cal   n=256 from the 'train' split       - hazard tables, predictor likelihoods, statistics
  hold  n=48  from the 'train' split       - choices (K, thresholds), disjoint from cal
  val2  n=128 from the 'validation' split  - independent replication, disjoint from val (drawn last,
                                             so val/cal/hold are the same as before it was added)

  python -m diagnostics.flowsim.build_routes --v3 -> diagnostics/flowsim/data/routes_v3.npz (only val3)
  val3  n=128 from the 'validation' split  - confirmatory replication, disjoint from val and val2;
                                             drawn after val/cal/hold/val2 on the same generator, which
                                             first re-draws those four and asserts they equal routes_v2.npz
                                             (meta and arrays); routes_v2.npz is only read
Strata = benchmark, allocated in proportion to the split (largest remainder), at least 1 per
benchmark present; only requests with the full 128 decode tokens. The prompt is stored as the
per-layer expert token counts (prefill_frequency x prompt length), which is all the prefill step
uses (the union to load and the tokens per expert for compute).
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q = ROOT / 'data/corpus'
OUT = HERE / 'data/routes_v2.npz'
L, X, T = 94, 128, 128
SEED = 20260927


def prompt_counts(pf):
    """(L, X) frequencies = counts / n -> integer counts and n (smallest n making all integral)."""
    for n in range(1, 8193):
        c = pf * n
        if np.abs(c - np.rint(c)).max() < 2e-3 * max(1., n / 256):
            c = np.rint(c).astype(np.int32)
            assert (c.sum(1) == 8 * n).all(), n
            return c, n
    raise ValueError('prompt length not recoverable')


def allocate(strata, n):
    tot = sum(len(v) for v in strata.values())
    raw = {k: n * len(v) / tot for k, v in strata.items()}
    got = {k: max(1, int(np.floor(r))) for k, r in raw.items()}
    rest = n - sum(got.values())
    for k in sorted(raw, key=lambda k: -(raw[k] - np.floor(raw[k])))[:max(rest, 0)]:
        got[k] += 1
    while sum(got.values()) > n:
        k = max(got, key=lambda k: got[k])
        got[k] -= 1
    return got


def pick(rows, n, rng, exclude=()):
    ex = {r['canonical_hash'] for r in exclude}
    strata = defaultdict(list)
    for r in rows:
        if r['decode_length'] == T and r['canonical_hash'] not in ex:
            strata[r['benchmark']].append(r)
    alloc = allocate(strata, n)
    out = []
    for k in sorted(strata):
        idx = rng.choice(len(strata[k]), alloc[k], replace=False)
        out += [strata[k][i] for i in sorted(idx)]
    return out


def load(rows):
    shards = {}
    dec = np.zeros((len(rows), T, L, 8), np.int16)
    pc = np.zeros((len(rows), L, X), np.int32)
    plen = np.zeros(len(rows), np.int32)
    for i, r in enumerate(rows):
        if r['shard'] not in shards:
            shards[r['shard']] = np.load(Q / 'compact' / r['shard'])
        s = shards[r['shard']]
        j = r['shard_index']
        a, b = s['token_offsets'][j], s['token_offsets'][j + 1]
        assert b - a == T, (r['request_id'], b - a)
        dec[i] = s['decode_topk'][a:b]
        assert s['valid_event_mask'][a:b].all()
        md = json.loads(str(s['metadata'][j]))
        assert md['canonical_hash'] == r['canonical_hash']
        pc[i], plen[i] = prompt_counts(s['prefill_frequency'][j])
    assert (np.sort(dec, axis=-1)[..., 1:] != np.sort(dec, axis=-1)[..., :-1]).all(), 'repeated expert in a row'
    return dec, pc, plen


def main():
    sp = json.loads((Q / 'splits.json').read_text(encoding='utf-8'))['splits']
    rng = np.random.default_rng(SEED)
    sets = {}
    sets['val'] = pick(sp['validation'], 128, rng)
    sets['cal'] = pick(sp['train'], 256, rng)
    sets['hold'] = pick(sp['train'], 48, rng, exclude=sets['cal'])
    sets['val2'] = pick(sp['validation'], 128, rng, exclude=sets['val'])
    arrays, meta = {}, {}
    for k, rows in sets.items():
        dec, pc, plen = load(rows)
        arrays[k], arrays[k + '_prompt'], arrays[k + '_plen'] = dec, pc, plen
        meta[k] = [dict(request_id=r['request_id'], benchmark=r['benchmark'], canonical_hash=r['canonical_hash'],
                        shard=r['shard'], shard_index=r['shard_index']) for r in rows]
        bm = defaultdict(int)
        for r in rows:
            bm[r['benchmark']] += 1
        print(k, len(rows), dict(bm), 'prompt tokens median', int(np.median(plen)), 'max', int(plen.max()))
    hs = [{r['canonical_hash'] for r in v} for v in sets.values()]
    assert all(not (hs[a] & hs[b]) for a in range(len(hs)) for b in range(a + 1, len(hs)))
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **arrays, meta=json.dumps(meta, ensure_ascii=False))
    print('written', OUT)


# ---------------------------------------------------------------------------------------------
# val3 (additive): a separate file, routes_v2.npz untouched.
OUT3 = HERE / 'data/routes_v3.npz'


def draw_v2(sp, rng):
    """The draws of main(), in its order (val, cal, hold, val2), on the caller's generator."""
    sets = {}
    sets['val'] = pick(sp['validation'], 128, rng)
    sets['cal'] = pick(sp['train'], 256, rng)
    sets['hold'] = pick(sp['train'], 48, rng, exclude=sets['cal'])
    sets['val2'] = pick(sp['validation'], 128, rng, exclude=sets['val'])
    return sets


def meta_rows(rows):
    return [dict(request_id=r['request_id'], benchmark=r['benchmark'], canonical_hash=r['canonical_hash'],
                 shard=r['shard'], shard_index=r['shard_index']) for r in rows]


def bench_counts(rows):
    bm = defaultdict(int)
    for r in rows:
        bm[r['benchmark']] += 1
    return dict(sorted(bm.items()))


def main_v3(check_arrays=True):
    """val3 = pick(validation, 128) excluding val and val2 hashes, drawn after the routes_v2 sets."""
    sp = json.loads((Q / 'splits.json').read_text(encoding='utf-8'))['splits']
    rng = np.random.default_rng(SEED)
    sets = draw_v2(sp, rng)
    ex = sets['val'] + sets['val2']
    exh = {r['canonical_hash'] for r in ex}
    pool = [r for r in sp['validation'] if r['decode_length'] == T and r['canonical_hash'] not in exh]
    print('validation split', len(sp['validation']), 'full-128', sum(r['decode_length'] == T for r in sp['validation']),
          'pool after excluding val+val2', len(pool))
    print('pool benchmarks', bench_counts(pool))
    sets['val3'] = pick(sp['validation'], 128, rng, exclude=ex)

    # 1. the re-drawn routes_v2 sets are routes_v2.npz, bit for bit
    with np.load(OUT) as z:
        m2 = json.loads(str(z['meta']))
        assert sorted(m2) == ['cal', 'hold', 'val', 'val2'], sorted(m2)
        for k in ('val', 'cal', 'hold', 'val2'):
            assert meta_rows(sets[k]) == m2[k], f'{k}: re-drawn rows differ from routes_v2 meta'
            if check_arrays:
                dec, pc, plen = load(sets[k])
                for suf, a in (('', dec), ('_prompt', pc), ('_plen', plen)):
                    b = z[k + suf]
                    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), f'{k}{suf} differs'
                print(f'verify {k}: meta equal ({len(sets[k])} rows); arrays equal: {k} {dec.shape} {dec.dtype}, '
                      f'{k}_prompt {pc.shape} {pc.dtype}, {k}_plen {plen.shape} {plen.dtype}')
            else:
                print(f'verify {k}: meta equal ({len(sets[k])} rows); arrays not checked')

    # 2. val3 is disjoint from every other set (hash and request_id)
    h3 = {r['canonical_hash'] for r in sets['val3']}
    i3 = {r['request_id'] for r in sets['val3']}
    assert len(h3) == len(i3) == 128, (len(h3), len(i3))
    for k in ('val', 'cal', 'hold', 'val2'):
        nh = len(h3 & {r['canonical_hash'] for r in sets[k]})
        ni = len(i3 & {r['request_id'] for r in sets[k]})
        assert nh == 0 and ni == 0, (k, nh, ni)
        print(f'disjoint val3 vs {k}: shared hashes {nh}, shared request_ids {ni}')
    assert all(r['decode_length'] == T for r in sets['val3'])
    for k in ('val', 'val2', 'val3'):
        print(k, 'benchmarks', bench_counts(sets[k]))

    # 3. write and read back
    dec, pc, plen = load(sets['val3'])
    print('val3', len(sets['val3']), 'prompt tokens median', int(np.median(plen)), 'max', int(plen.max()))
    OUT3.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT3, val3=dec, val3_prompt=pc, val3_plen=plen,
                        meta=json.dumps(dict(val3=meta_rows(sets['val3'])), ensure_ascii=False))
    with np.load(OUT3) as z:
        assert sorted(z.files) == ['meta', 'val3', 'val3_plen', 'val3_prompt'], z.files
        assert z['val3'].dtype == np.int16 and z['val3'].shape == (128, T, L, 8)
        assert z['val3_prompt'].dtype == np.int32 and z['val3_prompt'].shape == (128, L, X)
        assert z['val3_plen'].dtype == np.int32 and z['val3_plen'].shape == (128,)
        assert np.array_equal(z['val3'], dec) and np.array_equal(z['val3_prompt'], pc)
        assert np.array_equal(z['val3_plen'], plen)
        assert json.loads(str(z['meta'])) == dict(val3=meta_rows(sets['val3']))
    print('written', OUT3, OUT3.stat().st_size, 'bytes')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--v3', action='store_true', help='draw val3 into data/routes_v3.npz (routes_v2.npz is only read)')
    ap.add_argument('--meta-only', action='store_true', help='with --v3: verify the routes_v2 sets by meta only')
    a = ap.parse_args()
    if a.v3:
        main_v3(check_arrays=not a.meta_only)
    else:
        main()
