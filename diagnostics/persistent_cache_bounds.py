"""Persistent expert cache and round-fair token-batch scheduling, without RL.

All 94 layers share one physical cache. Every token round serves every request
once, in fixed-size batches. Routing is revealed only inside the chosen batch.
Equal-size experts execute in canonical ID order within each layer. One scratch
slot permits cache-admission bypass. DMA and compute are serialized: the exact
oracle is exact only for this declared model and the enumerated schedule family.
"""
from __future__ import annotations
import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import heapq
import itertools
import json
import os
from pathlib import Path
import time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

L, EXPERTS, K = 94, 128, 8
P = L * EXPERTS
E, KV = 18_878_976, 192_512
LINK, HBM = 23.9e6, 1008e6
COPY = E / LINK


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def batch_pages(routes, ids, token):
    # Each layer's gate has revealed these IDs when its work is performed.
    a = routes[list(ids), token].transpose(1, 0, 2).reshape(L, -1)
    return tuple(int(l * EXPERTS + e) for l, row in enumerate(a) for e in np.unique(row))


def compute_ms(pages, batch_size):
    # Same declared analytic cost as the previous three-axis study.
    return L * .0823 + len(pages) * (E / HBM + .003) + batch_size * L * K * .001 + .05


class Cache:
    """Causal admission/replacement with identical C slots and one scratch slot."""
    def __init__(self, capacity, kind='lru', initial=(), counts=None, scores=None):
        self.capacity, self.kind = int(capacity), kind
        self.order = OrderedDict((int(p), None) for p in initial)
        assert len(self.order) <= capacity
        self.resident = np.zeros(P, dtype=bool)
        self.resident[list(self.order)] = True
        self.counts = np.zeros(P, dtype=np.int64) if counts is None else counts.copy()
        self.scores = np.zeros(P, dtype=np.int64) if scores is None else scores
        self.stamp = np.zeros(P, dtype=np.int64)
        self.clock, self.heap = 0, []
        self.layer_orders = [OrderedDict() for _ in range(L)]
        if kind == 'partitioned_lru':
            for p in tuple(self.order):
                layer = p // EXPERTS
                self.layer_orders[layer][p] = None
            for layer, order in enumerate(self.layer_orders):
                quota = capacity // L + int(layer < capacity % L)
                while len(order) > quota:
                    victim, _ = order.popitem(last=False)
                    del self.order[victim]
                    self.resident[victim] = False
        for p in self.order:
            self.clock += 1
            self.stamp[p] = self.clock
            if kind in ('lfu', 'static'):
                heapq.heappush(self.heap, self.key(p))

    def key(self, p):
        score = self.counts[p] if self.kind == 'lfu' else self.scores[p]
        return int(score), int(self.stamp[p]), int(p)

    def touch(self, p):
        self.clock += 1
        self.counts[p] += 1
        self.stamp[p] = self.clock
        hit = bool(self.resident[p])
        if self.kind == 'partitioned_lru':
            layer = p // EXPERTS
            order = self.layer_orders[layer]
            quota = self.capacity // L + int(layer < self.capacity % L)
            if hit:
                order.move_to_end(p)
            elif quota:
                if len(order) == quota:
                    victim, _ = order.popitem(last=False)
                    del self.order[victim]
                    self.resident[victim] = False
                order[p] = None
                self.order[p] = None
                self.resident[p] = True
            return int(not hit)
        if self.kind == 'lru':
            if hit:
                self.order.move_to_end(p)
            elif self.capacity:
                if len(self.order) == self.capacity:
                    victim, _ = self.order.popitem(last=False)
                    self.resident[victim] = False
                self.order[p] = None
                self.resident[p] = True
            return int(not hit)
        if not hit and self.capacity:
            if len(self.order) == self.capacity:
                while self.heap and (not self.resident[self.heap[0][2]] or self.heap[0] != self.key(self.heap[0][2])):
                    heapq.heappop(self.heap)
                victim_key = self.heap[0]
                if self.key(p) < victim_key:
                    return 1  # Serve from scratch without evicting a valuable resident.
                heapq.heappop(self.heap)
                victim = victim_key[2]
                del self.order[victim]
                self.resident[victim] = False
            self.order[p] = None
            self.resident[p] = True
        if self.resident[p]:
            heapq.heappush(self.heap, self.key(p))
        if len(self.heap) > 4 * self.capacity + 1024:
            self.heap = [self.key(x) for x in self.order]
            heapq.heapify(self.heap)
        return int(not hit)

    def access(self, pages):
        return sum(self.touch(p) for p in pages)


def belady(pages, capacity, initial=(), ends=None):
    """Exact minimum misses for this fixed sequence, including admission bypass."""
    size = len(pages)
    nxt = [size + 1] * size
    upcoming = [size + 1] * P
    for i in range(size - 1, -1, -1):
        p = pages[i]
        nxt[i], upcoming[p] = upcoming[p], i
    resident = set(initial)
    assert len(resident) <= capacity
    heap = [(-upcoming[p], p) for p in resident]
    heapq.heapify(heap)
    misses, cumulative = 0, []
    boundaries = set(ends or (size,))
    for i, p in enumerate(pages):
        hit = p in resident
        upcoming[p] = nxt[i]
        if not hit:
            misses += 1
            if capacity:
                if len(resident) == capacity:
                    while heap and (heap[0][1] not in resident or -heap[0][0] != upcoming[heap[0][1]]):
                        heapq.heappop(heap)
                    far, victim = heap[0]
                    if nxt[i] < -far:
                        heapq.heappop(heap)
                        resident.remove(victim)
                        resident.add(p)
                else:
                    resident.add(p)
        if p in resident:
            heapq.heappush(heap, (-nxt[i], p))
        if len(heap) > 4 * capacity + 1024:
            heap = [(-upcoming[x], x) for x in resident]
            heapq.heapify(heap)
        if i + 1 in boundaries:
            cumulative.append(misses)
    return misses, cumulative, sorted(resident)


def round_orders(ids, batch):
    """All ordered partitions into equal batches, no within-batch permutations."""
    ids = tuple(ids)
    if not ids:
        yield ()
        return
    for group in itertools.combinations(ids, batch):
        rest = tuple(x for x in ids if x not in group)
        for suffix in round_orders(rest, batch):
            yield (group,) + suffix


def rr_groups(n, batch):
    return tuple(tuple(range(i, i + batch)) for i in range(0, n, batch))


def predicted_group(routes, remaining, token, batch, cache, scheduler, history):
    """Uses only each request's last completed token, never next routing."""
    if scheduler == 'rr':
        return tuple(sorted(remaining)[:batch])
    if len(remaining) == batch:
        return tuple(sorted(remaining))
    views = {r: np.fromiter(history[r], dtype=np.int32) for r in remaining}
    def page_price(pages):
        return int(np.count_nonzero(~cache.resident[pages])) * COPY + len(pages) * (E / HBM + .003)
    seeds = sorted(remaining, key=lambda r: (page_price(views[r]), r))[:4]
    if batch == 1:
        return (seeds[0],)
    # Up to four seeds, then greedy marginal union cost; bounded causal rule.
    candidates = {}
    for seed in seeds:
        group = [seed]
        union = np.zeros(P, dtype=bool)
        union[views[seed]] = True
        while len(group) < batch:
            best = min((r for r in remaining if r not in group), key=lambda r: (
                page_price(views[r][~union[views[r]]]), r))
            group.append(best)
            union[views[best]] = True
        candidates[tuple(sorted(group))] = page_price(np.flatnonzero(union))
    return min(candidates, key=lambda g: (candidates[g], g))


def warm_state(routes, capacity, batch, warm):
    cache = Cache(capacity)
    for t in range(warm):
        for group in rr_groups(len(routes), batch):
            cache.access(batch_pages(routes, group, t))
    return tuple(cache.order), cache.counts.copy()


def simulate(routes, capacity, batch, warm, stop, kind, scheduler, scores,
             initial=None, counts=None, fixed=None, record=False):
    if initial is None:
        initial, counts = warm_state(routes, capacity, batch, warm)
    cache = Cache(capacity, kind, initial, counts, scores)
    history = {r: set(batch_pages(routes, (r,), warm - 1)) for r in range(len(routes))}
    events, page_stream, ends, round_misses, last = [], [], [], [], [0.] * len(routes)
    time_ms, miss_total, compute_total, max_gap, gaps = 0., 0, 0., 0., []
    for t in range(warm, stop):
        remaining = list(range(len(routes)))
        rm = 0
        groups = iter(fixed[t - warm]) if fixed is not None else None
        while remaining:
            group = next(groups) if groups is not None else predicted_group(routes, remaining, t, batch, cache, scheduler, history)
            assert len(group) == batch and set(group) <= set(remaining)
            pages = batch_pages(routes, group, t)
            misses = cache.access(pages)
            comp = compute_ms(pages, batch)
            dt = comp + misses * COPY
            time_ms += dt
            compute_total += comp
            miss_total += misses
            rm += misses
            page_stream.extend(pages)
            ends.append(len(page_stream))
            for r in group:
                gap = time_ms - last[r]
                gaps.append(gap)
                max_gap = max(max_gap, gap)
                last[r] = time_ms
                history[r] = set(batch_pages(routes, (r,), t))
                remaining.remove(r)
            if record:
                events.append(dict(token=t, group=list(group), misses=misses, compute_ms=comp,
                                   end_ms=time_ms, resident_count=len(cache.order)))
        round_misses.append(rm)
    oracle_misses, oracle_cumulative, _ = belady(page_stream, capacity, initial, ends)
    return dict(ms=time_ms, misses=miss_total, compute_ms=compute_total,
                oracle_same_sequence_ms=compute_total + oracle_misses * COPY,
                oracle_same_sequence_misses=oracle_misses,
                round_misses=round_misses, mean_gap_ms=float(np.mean(gaps)), max_gap_ms=max_gap,
                final_cache_sha256=hashlib.sha256(np.flatnonzero(cache.resident).astype('<i4').tobytes()).hexdigest(),
                events=events, _pages=page_stream, _ends=ends, _oracle_cumulative=oracle_cumulative)


def clean(result):
    return {k: v for k, v in result.items() if not k.startswith('_')}


BANK, SCORES = None, None


def init(path):
    global BANK, SCORES
    with np.load(path) as z:
        BANK = {k: z[k] for k in z.files}
    counts = np.zeros((L, EXPERTS), dtype=np.int64)
    for l in range(L):
        counts[l] = np.bincount(BANK['calibration'][:, :16, l].ravel(), minlength=EXPERTS)
    SCORES = counts.ravel()


def exact_case(job):
    split, cohort, n, batch, horizon, cap_equiv = job
    routes = BANK[split][cohort * n:(cohort + 1) * n]
    cap, warm, tail = cap_equiv * L, 16, 4
    initial, counts = warm_state(routes, cap, batch, warm)
    orders = tuple(round_orders(range(n), batch))
    rr = rr_groups(n, batch)
    pieces = {(t, g): batch_pages(routes, g, t)
              for t in range(warm, warm + horizon + tail)
              for g in itertools.combinations(range(n), batch)}
    best = {'lru': None, 'belady': None}
    fixed_result = None
    all_costs = []
    for order_indices in itertools.product(range(len(orders)), repeat=horizon):
        schedule = tuple(orders[i] for i in order_indices) + (rr,) * tail
        stream, ends, comps = [], [], []
        cache = Cache(cap, 'lru', initial, counts)
        lru_misses = 0
        for t, groups in enumerate(schedule, warm):
            for group in groups:
                pages = pieces[t, group]
                lru_misses += cache.access(pages)
                stream.extend(pages)
                ends.append(len(stream))
                comps.append(compute_ms(pages, batch))
        om, cumulative, final = belady(stream, cap, initial, ends)
        comp = sum(comps)
        costs = dict(lru=comp + lru_misses * COPY, belady=comp + om * COPY)
        all_costs.append((costs['lru'], costs['belady']))
        row = dict(order_indices=list(order_indices), ms=costs, misses=dict(lru=lru_misses, belady=om),
                   compute_ms=comp, schedule=schedule)
        if all(orders[i] == rr for i in order_indices):
            fixed_result = row
        for kind in best:
            if best[kind] is None or costs[kind] < best[kind]['ms'][kind]:
                best[kind] = row
    causal = {}
    for kind, scheduler in itertools.product(('lru', 'partitioned_lru', 'lfu', 'static'), ('rr', 'affinity')):
        # Scheduling freedom is identical: only the first H rounds may change.
        prefix = simulate(routes, cap, batch, warm, warm + horizon, kind, scheduler, SCORES,
                          initial, counts, record=True)
        selected = []
        for t in range(warm, warm + horizon):
            selected.append(tuple(tuple(e['group']) for e in prefix['events'] if e['token'] == t))
        fixed = tuple(selected) + (rr,) * tail
        result = simulate(routes, cap, batch, warm, warm + horizon + tail, kind, scheduler,
                          SCORES, initial, counts, fixed=fixed, record=True)
        causal[kind + '/' + scheduler] = clean(result)
    assert fixed_result is not None
    assert best['belady']['ms']['belady'] <= best['lru']['ms']['lru'] + 1e-7
    assert best['belady']['ms']['belady'] <= min(x['ms'] for x in causal.values()) + 1e-7
    return dict(split=split, cohort=cohort, n=n, batch=batch, horizon=horizon, tail=tail,
                cap_equiv=cap_equiv, capacity=cap, warm=warm, schedules=len(all_costs),
                fixed=fixed_result, best=best, causal=causal,
                min_max_schedule_ms={k: [min(x[i] for x in all_costs), max(x[i] for x in all_costs)]
                                     for i, k in enumerate(('lru', 'belady'))})


def long_case(job):
    split, cohort, n, batch, cap_equiv = job
    routes = BANK[split][cohort * n:(cohort + 1) * n]
    cap, warm, stop = cap_equiv * L, 16, 128
    initial, counts = warm_state(routes, cap, batch, warm)
    causal = {}
    for kind, scheduler in itertools.product(('lru', 'partitioned_lru', 'lfu', 'static'), ('rr', 'affinity')):
        result = simulate(routes, cap, batch, warm, stop, kind, scheduler, SCORES,
                          initial, counts, record=False)
        causal[kind + '/' + scheduler] = clean(result)
    return dict(split=split, cohort=cohort, n=n, batch=batch, cap_equiv=cap_equiv,
                capacity=cap, warm=warm, stop=stop, causal=causal)


def prepare(args):
    provenance = json.loads(args.provenance.read_text(encoding='utf-8'))
    selected = provenance['selected']
    assert not ({x['request_id'] for x in selected['calibration']} &
                {x['request_id'] for x in selected['validation']})
    shards = defaultdict(list)
    arrays = {s: [None] * len(rows) for s, rows in selected.items()}
    for split, rows in selected.items():
        for i, row in enumerate(rows):
            shards[row['shard']].append((split, i, row))
    for shard, items in shards.items():
        with np.load(args.data_root / shard, allow_pickle=False) as z:
            for split, i, row in items:
                idx = row['shard_index']
                start, end = map(int, z['token_offsets'][idx:idx + 2])
                assert end - start >= 128 and z['valid_event_mask'][start:start + 128].all()
                meta = json.loads(str(z['metadata'][idx]))
                assert meta['request_id'] == row['request_id'] and meta['canonical_hash'] == row['canonical_hash']
                a = z['decode_topk'][start:start + 128].copy()
                assert a.shape == (128, L, K) and ((a >= 0) & (a < EXPERTS)).all()
                assert np.all(np.diff(np.sort(a, axis=-1), axis=-1) > 0)
                arrays[split][i] = a
    path = args.output / 'routes.npz'
    np.savez_compressed(path, **{s: np.stack(a) for s, a in arrays.items()})
    save(args.output / 'provenance.json', dict(selected=selected, tokens=128,
         input_sha256=digest(path), note='Existing 32 calibration + 32 validation requests, reused validation.'))


def run(args):
    if args.stage == 'exact':
        shapes = ((2, 1, 4), (4, 1, 2), (4, 2, 3))
        jobs = [(s, c, n, b, h, cap) for s in ('calibration', 'validation')
                for c in range(4) for n, b, h in shapes for cap in (4, 8, 16, 32, 64)]
        function = exact_case
    else:
        shapes = ((1, 1), (4, 1), (4, 4), (8, 4), (16, 4), (32, 4))
        jobs = [(s, c, n, b, cap) for s in ('calibration', 'validation')
                for n, b in shapes for c in range(min(4, 32 // n)) for cap in (0, 4, 8, 16, 32, 64, 128)]
        function = long_case
    if args.pilot:
        jobs = [('validation', 0, 4, 2, 3, 8)] if args.stage == 'exact' else [('validation', 0, 8, 4, 8)]
    out = args.output / (args.stage + ('_pilot' if args.pilot else '') + '.jsonl')
    with out.open('w', encoding='utf-8') as f, ProcessPoolExecutor(
            max_workers=args.workers, initializer=init, initargs=(str(args.output / 'routes.npz'),)) as pool:
        for i, result in enumerate(pool.map(function, jobs, chunksize=1), 1):
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
            f.flush()
            if i % 4 == 0 or i == 1:
                print(args.stage, i, '/', len(jobs), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare', 'exact', 'long'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--provenance', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    (prepare if args.stage == 'prepare' else run)(args)
    save(args.output / (args.stage + ('_pilot' if args.pilot else '') + '_run.json'),
         dict(seconds=time.perf_counter() - start, source_sha256=digest(__file__),
              input_sha256=digest(args.output / 'routes.npz'), status='complete'))
    print('done', time.perf_counter() - start, flush=True)


if __name__ == '__main__':
    main()
