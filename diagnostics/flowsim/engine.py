# -*- coding: utf-8 -*-
"""Decode/prefill flow simulator for Qwen3-235B-A22B expert offloading on one GPU.

This is a model of the timeline, not a GPU measurement. Every constant is in HW
and is declared with its source in SPEC.md.

One request, batch 1. A request is a prefill step (step 0, optional) followed by
decode tokens (step s = decode token s-1). Position of (step s, layer l) = s*L + l.

Per step s, layer l (same order as transformers Qwen3MoeDecoderLayer):

  ATTN(s,l)    GPU  t_ne            needs MOE_DONE(s,l-1); l=0 needs STEP_END(s-1)
  GATE(s,l)    routing of layer l exists in GPU memory
  SEES(s,l)    = GATE + d_rev       host reads routing (and the P1 prediction made
                                    from the same hidden state); GPU is idle for d_rev
               host: lock needed experts, enqueue demand for missing ones, drop
               stale prefetch, enqueue P1 prefetch for layers l+1..l+D (same step)
  EXPERTS      GPU runs the needed experts; one expert needs its weights resident
               executor 'ready_first' | 'id_order' | 'fused'
  MOE_DONE(s,l)
  STEP_END(s)  = MOE_DONE(s,L-1) + t_head (final norm + lm_head + sampling)
               P3 (cross-token) predictions and token statistics for step s+1
               become available at the start of t_head.

H2D: one lane. A transfer is `chunks` commands; a command is not preemptible.
Between commands the lane picks by priority: demand > P1 prefetch (nearest
target first) > P3 prefetch. A slot is reserved when the first command starts;
if the cache is full the victim is evicted then.

Cache: C identical slots, one global pool over all layers. Locked (not
evictable): experts needed by the current layer from SEES until they execute.
Eviction victim = argmin key, key = (prim << 24) | stamp, prim from the policy.
"""
from collections import deque
import heapq
import re
import numpy as np
try:
    from .model_cfg import SPEC as _MS
except ImportError:                  # engine imported as a top-level module
    from model_cfg import SPEC as _MS

# Model selection: the model constants come from model_cfg (env FLOWSIM_MODEL). Unset = Qwen3-235B:
# the values these lines held as literals (94, 128, 8, 18_878_976, 72_386_048, 151_936 * 4096 * 2; prefill FLOP 2 * 70e6
# and 2 * 3 * 4096 * 1536), so every 235B result is unchanged.
L, X, K = _MS['L'], _MS['X'], _MS['K']
P = L * X
E_BYTES = _MS['E_BYTES']             # 235B: FP8 3x4096x1536 + F32 block scales (checked)
NE_BYTES = _MS['NE_BYTES']           # 235B: non-expert bytes per layer (FP8 + F32 gate)
HEAD_BYTES = _MS['HEAD_BYTES']       # lm_head in BF16
NE_FLOP, E_FLOP = _MS['NE_FLOP'], _MS['E_FLOP']     # prefill: FLOP per token per layer (non-expert), per token per expert
INF = np.iinfo(np.int64).max
MAXPOS = 1 << 20
NEVER = MAXPOS - 1
SHIFT = 24
T2 = 2 << 34                         # P3-predicted tier
T3 = 3 << 34                         # P1-protected tier
BASE_MAX = (1 << 33) - 1
INF_T = float('inf')
BELADY = ('belady', 'belady_tok', 'belady_tokr')
# SpecMD Least-Stale (2026-10-12): stale (last used / prefetched in an earlier pass) before current; inside each
# queue an order by layer position, whose direction the paper does not give: ls_lo = layer 0 first, ls_hi = last
# layer first, ls_cyc = the layer whose turn comes round last first (just-passed layer first, then the farthest
# upcoming one); ls_t = by time (LRU) inside each queue, i.e. the literal FIFO reading, which equals LRU;
# ls_age (added after the 2026-10-12 check) = stale queue FIFO by pass (oldest pass first), ls_cyc's layer order
# inside one pass.
LS_POL = ('ls_lo', 'ls_hi', 'ls_cyc', 'ls_t', 'ls_age')
# belady_h<D> (2026-10-13): Belady that knows next uses only up to D layers ahead of the current position; pages
# whose next use is farther tie (LRU decides). The horizon an eviction oracle needs, independent of a predictor.
LS_CUR = 1 << 17                    # current-queue tier (above every stale key)
# lsx uses the token axis from statistics and the layer axis from Least-Stale. LS's class
# first (stale = not used, prefetched or P1-predicted in the current pass, below current: the same ls_pass bit as
# LS_POL), erd's statistics inside the class. lsx_pi = erd's base with d0 = L for every page (the token axis only:
# larger (1 - pi) / pi first); lsx_e = erd's base E = d0 + L (1 - pi) / pi (the layer distance included). pi exactly
# as erd (stats.Stats.pi at token start, pi_post at a use; a per_layer hook via layer_pass). P1-protected pages keep
# T3 as in LS and erd. No P3. Opt-in: nothing of it runs for any other policy.
# Added after review (same day): lsx_lex = LS's whole layer axis (class, then ls_cyc's layer order w) with pi in place
# of the LRU stamp among pages of one layer (LS picks the layer, the statistics pick the expert; with a constant pi it
# is ls_cyc bit for bit); lsx_tok = the statistics alone (lsx_pi without the class: erd's base with d0 = L; with a
# constant pi it is lru). Every LSX_POL policy needs pf_victim 'policy' (its key picks every victim, as for LS).
LSX_POL = ('lsx_pi', 'lsx_e', 'lsx_lex', 'lsx_tok')
LSX_CLS = ('lsx_pi', 'lsx_e', 'lsx_lex')         # with LS's class bit
LSX_D0L = ('lsx_pi', 'lsx_lex', 'lsx_tok')       # erd's base with d0 = L for every page (no layer distance)
# lsf aligns the Least-Stale class with the layer axis. lsf_pl = lsx_e with LS's per-token pass replaced by a
# per-layer pass: a page is current iff it was used at
# its layer's most recent run (this step's run once its layer has been gated in this step, else the previous step's;
# prefill = step 0). The previous token's experts at layers still to come in this pass stay current until their layer
# runs (LS's per-token bit makes them stale: the inversion measured in lsinv). LS's 'prefetched / P1-named = current'
# rule is not used: a P1-named page is T3 until its layer's gate in every policy, and a prefetched page its layer ran
# past without using it is stale. erd's E = d0 + L (1 - pi) / pi inside the class (as lsx_e), LRU stamp on ties,
# pf_victim 'policy' only. With per-layer pools and no P1 it equals lsx_e bit for bit (inside one layer's pool both bits
# read 'used in this step' whenever that pool picks a victim). Opt-in: nothing of it runs for any other policy.
LSF_POL = ('lsf_pl',)
LSF_NEVER = -(1 << 40)               # lsf_upos of a page never used (stale at every layer run)
ERD_FAM = ('erd',) + LSX_POL + LSF_POL   # policies keyed by erd's pi (stats.pi / pi_post, the per-layer hook)
# 2026-10-17 (external review, experiment E1; opt-in, nothing of it runs for any other policy):
# erdbel_h<D> = Belady within a horizon, refit statistics beyond it. A page whose next use lies at most D layers ahead of
# the current position (D > 0) is in the known tier and ordered as Belady (the farthest next use is evicted first); a
# page whose next use is farther than D, or never, is below the known tier and ordered by erd's key E = d0 + L(1-pi)/pi
# (the per-layer statistics hook, e.g. pi 'erdL'), LRU stamp on ties. Such a policy is run as engine policy 'erd' (every
# erd mechanism: pi, the hook, the layer-start E) with eb_h = D; P1-named pages get no protection tier (as Belady:
# within D the oracle knows whether a named page is used). D = 0: no page is known, so erdbel_h0 is erd with p1
# protect False bit for bit (test_review). pf_victim 'policy' only (the key picks every victim).
# 2026-10-18 (review 2, experiment E2; opt-in, only for policy names with a scope suffix): erdbel_h<D>r3 = the same, but
# the known tier holds only pages used in this decode token or one of the last 3 (the old perfect-reuse-prediction row's
# scope); erdbel_h<D>x3 = only the other pages. Pages outside the scope take erd's key, exactly like pages beyond D.
EB_SCOPE = ('r3', 'x3')
EB_KNOWN = 1 << 33                  # known tier: above every erd base (<= BASE_MAX), below the T2 / T3 tiers
# lfu / lfu1 (2026-10-17, external review E3a; opt-in): least frequently used within the request. base = use count of the
# page in this request; a decode use adds 1; the prefill adds the number of prompt tokens routed to the expert (lfu) or 1
# (lfu1). Evicted: the smallest count (never used = 0 first), LRU stamp on ties; the P1 protection tier as for lru.
# Per-layer pools come from the row (partition True), not from the policy.
LFU_POL = ('lfu', 'lfu1')
LSX_CUR = 1 << 33                   # lsx current class: above every erd base (<= BASE_MAX), below the T2 / T3 tiers
LEX_SHIFT = 25                      # lsx_lex: w (<= 2L) << 25 + the pi score (< 2**25): < 2**33 = LSX_CUR
LEX_PI = (1 << LEX_SHIFT) - 1       # pi score = base - (BASE_MAX - LEX_PI) (E * 100 <= 94 * 1000 * 100 < LEX_PI)
TOKR_BITS = 14                      # belady_tokr: random tie rank per page, P < 2**14
TOKR_RANK = np.random.default_rng(20261012).permutation(P).astype(np.int64)
PRI = {'p1': 0, 'p2': 0, 'p3': 1, 'admit': 2}
AGE_MAX = 64                         # opportunity-age cap; never used in decode = AGE_MAX
_B = np.arange(1 << 16)
POPCNT = np.array([bin(v).count('1') for v in range(1 << 16)], dtype=np.int64)
LOWBIT = np.where(_B > 0, np.log2(np.maximum(_B & -_B, 1)).astype(np.int64), 0)
P3_MODES = ('hard', 'near', 'vote', 'conf', 'age', 'age_first', 'hazard', 'bayes', 'bayes1', 'seqscore')
P3_DIST = ('hazard', 'bayes', 'bayes1', 'seqscore')   # keys that need the hazard table
LW_REPORT = (1, 2, 4, 8, 16, 47, 94, 188, 376, 752, 1504, 3008)         # layer distances whose realized recall unit 'layer' reports


def score_names(base, truth, noise, kap, sig, k=K):
    """P3 src 'score': the k best of base + kap * 1[used at the target] + sig * noise per layer.
    base = the history predictor's score (EWMA of past routing), so errors lean to recent experts
    and persist; kap = 0 is the realizable ID-only predictor, kap -> inf the oracle."""
    sc = base + kap * truth + sig * noise
    top = np.argpartition(-sc, k - 1, axis=1)[:, :k]
    pred = np.zeros(sc.shape, dtype=bool)
    np.put_along_axis(pred, top, True, axis=1)
    return pred


class HW:
    """Time constants in ms. Defaults are the literature-mid set of SPEC.md."""

    def __init__(self, link_gbs=23.9, hbm_gbs=1008.0, hbm_eff=0.8, t_ne=None, t_e=None,
                 t_head=None, d_rev=0.010, cmd_ms=0.002, chunks=1, gpu_flops=150e12,
                 legacy=False, floor=False, real_lane=False, issue_gap_ms=0.0, e_bytes=None):
        bw = hbm_gbs * 1e6 * (1.0 if legacy else hbm_eff)          # bytes per ms
        self.link_gbs, self.hbm_gbs = link_gbs, hbm_gbs
        # e_bytes: bytes of one expert as stored and moved (FP8 default; INT4 ~10.6 MB, BF16 ~37.7 MB)
        self.e_bytes = E_BYTES if e_bytes is None else int(e_bytes)
        self.tau = self.e_bytes / (link_gbs * 1e6)                   # one expert over PCIe
        if legacy:   # the constants of cache_timed_replay.py, for comparison only
            t_ne, t_e, t_head, d_rev, cmd_ms = .0823, E_BYTES / bw + .003 + .001, .05, 0., 0.
        # floor: the 8-10 small kernels of a layer (norms, rope, attention, gate, top-k) each have a
        # minimum GPU time of a few us; the router indices sync + D2H is ~30 us (audit, timeline-1)
        self.floor = bool(floor)
        self.t_ne = (NE_BYTES / bw + (.040 if floor else .010)) if t_ne is None else t_ne
        self.t_e = (self.e_bytes / bw + (.010 if floor else .003)) if t_e is None else t_e
        self.t_head = (HEAD_BYTES / bw + (.110 if floor else .060)) if t_head is None else t_head
        if floor:
            d_rev = max(d_rev, .030)
        self.d_rev, self.cmd, self.chunks = d_rev, cmd_ms, int(chunks)
        # real_lane: a demand copy is submitted whole (one command for all its chunks); a speculative
        # chunk is submitted by the host one at a time (so it can be aborted): command + reaction gap
        self.real_lane, self.issue_gap = bool(real_lane), float(issue_gap_ms)
        self.chunk_ms = self.tau / self.chunks + cmd_ms
        self.xfer_ms = self.chunk_ms * self.chunks
        # prefill: compute grows with prompt tokens (FLOP-bound part), weights read once
        self.ne_tok = NE_FLOP / gpu_flops * 1e3                     # ms per token per layer (235B: 2 * 70e6)
        self.e_tok = E_FLOP / gpu_flops * 1e3                       # ms per token per expert (235B: 2 * 3 * 4096 * 1536)

    def as_dict(self):
        return dict(tau=self.tau, t_ne=self.t_ne, t_e=self.t_e, t_head=self.t_head,
                    d_rev=self.d_rev, cmd=self.cmd, chunks=self.chunks, xfer_ms=self.xfer_ms,
                    link_gbs=self.link_gbs, hbm_gbs=self.hbm_gbs, floor=self.floor,
                    real_lane=self.real_lane, issue_gap=self.issue_gap, e_bytes=self.e_bytes)


# GPU presets: host link (effective pinned H2D GB/s) and memory bandwidth (GB/s). Slot counts per
# memory budget.
GPUS = {
    '4090': dict(link_gbs=23.9, hbm_gbs=1008.0),
    '5090': dict(link_gbs=50.0, hbm_gbs=1792.0),
    'l40s': dict(link_gbs=25.0, hbm_gbs=864.0),
    '6000ada': dict(link_gbs=25.0, hbm_gbs=960.0),
    'a100': dict(link_gbs=25.0, hbm_gbs=1935.0),
    'h100': dict(link_gbs=55.0, hbm_gbs=2000.0),
    'pro6000': dict(link_gbs=53.0, hbm_gbs=1792.0),
    # GH200 (96 GB HBM3): the Grace CPU memory is reached over NVLink-C2C (450 GB/s per direction;
    # ~375 assumed for host-to-device copies)
    'gh200': dict(link_gbs=375.0, hbm_gbs=4000.0),
    # 2026-10-17 (M30_DESIGN 6.1, additive keys for the second model's grid): consumer Ada cards. PCIe 4.0 x16 = the
    # 4090 preset's 23.9; x8 cards = half (11.95). Memory bandwidth = the card's spec.
    '4060': dict(link_gbs=11.95, hbm_gbs=272.0),          # RTX 4060 8 GB, x8, GDDR6 128-bit
    '4070': dict(link_gbs=23.9, hbm_gbs=504.2),           # RTX 4070 12 GB, x16, GDDR6X 192-bit
    '4060ti16': dict(link_gbs=11.95, hbm_gbs=288.0),      # RTX 4060 Ti 16 GB, x8, GDDR6 128-bit
    '4080': dict(link_gbs=23.9, hbm_gbs=716.8),           # RTX 4080 16 GB, x16, GDDR6X 256-bit
}


def hw_for(gpu='4090', **kw):
    return HW(**{**GPUS[gpu], **kw})


class Xfer:
    __slots__ = ('id', 'p', 'cls', 'tpos', 'rank', 'state', 'done', 't_enq', 't_start',
                 't_end', 'used', 'cause', 'cur_pos', 'q', 'stale', 'start_q', 'lane', 'after')

    def __init__(self, i, p, cls, tpos, rank, t):
        self.id, self.p, self.cls, self.tpos, self.rank = i, p, cls, tpos, rank
        self.state, self.done, self.t_enq, self.t_start, self.t_end = 'queued', 0, t, None, None
        self.used, self.cause, self.cur_pos, self.q, self.stale = False, None, -1, cls, False
        self.start_q = None
        self.lane, self.after = None, None


class Lane:
    """A transfer queue and its engine: the H2D copy engine of GPU `dev`, or the NVMe read queue."""
    __slots__ = ('i', 'kind', 'dev', 'active', 'chunk_end', 'demand', 'pf', 'fq', 'actq')

    def __init__(self, i, kind='h2d', dev=0):
        self.i, self.kind, self.dev = i, kind, dev
        self.active, self.chunk_end = None, None
        self.demand, self.pf, self.fq, self.actq = deque(), [], deque(), deque()


class Request:
    """needed[s][l]: sorted expert ids of step s, layer l. rank[s][l]: trace order."""

    def __init__(self, decode, prompt=None, prompt_counts=None):
        """prompt: (n, L, 8) routing of the prompt tokens, or prompt_counts: (L, X) tokens per expert
        (the real prompt as the corpus stores it; the prefill step needs only the union and counts)."""
        decode = np.asarray(decode)
        self.T = decode.shape[0]
        self.needed, self.ntok, self.order = [], [], []
        self.has_prefill = prompt is not None or prompt_counts is not None
        if prompt_counts is not None:
            pc = np.asarray(prompt_counts, dtype=np.int64)
            self.needed.append([np.flatnonzero(pc[l]).astype(np.int64) for l in range(L)])
            self.order.append(self.needed[0])
            self.ntok.append([pc[l] for l in range(L)])
            self.prompt_len = int(pc[0].sum() // K)
        elif prompt is not None:
            prompt = np.asarray(prompt)
            self.needed.append([np.unique(prompt[:, l]).astype(np.int64) for l in range(L)])
            self.order.append(self.needed[0])
            self.ntok.append([np.bincount(prompt[:, l].ravel(), minlength=X) for l in range(L)])
            self.prompt_len = prompt.shape[0]
        else:
            self.needed.append([np.zeros(0, np.int64) for _ in range(L)])
            self.order.append(self.needed[0])
            self.ntok.append(None)
            self.prompt_len = 0
        for t in range(self.T):
            self.needed.append([np.unique(decode[t, l]).astype(np.int64) for l in range(L)])
            # trace row order (monotone next-token reuse by position: likely router rank)
            self.order.append([decode[t, l].astype(np.int64) for l in range(L)])
            self.ntok.append(None)
        self._index()

    def _index(self):
        self.S = len(self.needed)
        # boolean (S, L, X) and per-page sorted use positions (for Belady / P3 labels)
        self.mask = np.zeros((self.S, L, X), dtype=bool)
        for s in range(self.S):
            for l in range(L):
                self.mask[s, l, self.needed[s][l]] = True
        pos_of = []
        for s in range(self.S):
            for l in range(L):
                for e in self.needed[s][l]:
                    pos_of.append((l * X + int(e), s * L + l))
        pos_of.sort()
        pages = np.array([a for a, _ in pos_of], dtype=np.int64)
        self.use_pos = np.array([b for _, b in pos_of], dtype=np.int64)
        self.use_start = np.searchsorted(pages, np.arange(P), side='left')
        self.use_end = np.searchsorted(pages, np.arange(P), side='right')

    def flat(self, start_step=0):
        """Canonical access order (layer by layer, ID order) for Belady bounds."""
        return [l * X + int(e) for s in range(start_step, self.S) for l in range(L) for e in self.needed[s][l]]


class BatchRequest(Request):
    """B requests decoded in lockstep (2026-10-13): at step t every layer needs the union of the B tokens' experts.
    ntok holds the extra tokens per expert beyond the first (count - 1), so an expert's compute is t_e + e_tok x
    (count - 1) and B = 1 is exactly a Request. Prefill: the B prompts' summed counts."""

    def __init__(self, decodes, prompt_counts=None):
        decodes = [np.asarray(d) for d in decodes]
        self.batch = len(decodes)
        self.T = min(d.shape[0] for d in decodes)
        self.needed, self.ntok, self.order = [], [], []
        self.has_prefill = prompt_counts is not None
        if prompt_counts is not None:
            pc = np.sum([np.asarray(c, dtype=np.int64) for c in prompt_counts], 0)
            self.needed.append([np.flatnonzero(pc[l]).astype(np.int64) for l in range(L)])
            self.order.append(self.needed[0])
            self.ntok.append([pc[l] for l in range(L)])
            self.prompt_len = int(pc[0].sum() // K)
        else:
            self.needed.append([np.zeros(0, np.int64) for _ in range(L)])
            self.order.append(self.needed[0])
            self.ntok.append(None)
            self.prompt_len = 0
        for t in range(self.T):
            need, order, nt = [], [], []
            for l in range(L):
                ids = np.concatenate([d[t, l].astype(np.int64) for d in decodes])
                cnt = np.bincount(ids, minlength=X)
                u = np.flatnonzero(cnt)
                need.append(u)
                order.append(u[np.argsort(-cnt[u], kind='stable')] if self.batch > 1 else decodes[0][t, l].astype(np.int64))
                nt.append(np.maximum(cnt - 1, 0))
            self.needed.append(need)
            self.order.append(order)
            self.ntok.append(nt)
        self._index()


class Sim:
    # lane 0 (the only H2D lane with one GPU) under the old attribute names
    active = property(lambda s: s.lanes[0].active, lambda s, v: setattr(s.lanes[0], 'active', v))
    chunk_end = property(lambda s: s.lanes[0].chunk_end, lambda s, v: setattr(s.lanes[0], 'chunk_end', v))
    demand = property(lambda s: s.lanes[0].demand)
    pf = property(lambda s: s.lanes[0].pf, lambda s, v: setattr(s.lanes[0], 'pf', v))
    fq = property(lambda s: s.lanes[0].fq)
    actq = property(lambda s: s.lanes[0].actq)

    def __init__(self, req, hw, cap, policy='lru', p1=None, p3=None, executor='ready_first',
                 stats=None, pop=None, seed=0, trace_steps=(), initial=(), bypass=0,
                 p2=None, fifo=False, pf_victim='policy', hybrid=None, pf_buffer=0, partition=False,
                 hz=None, p3lr=None, lcap=None, pf_guard=0, devices=None, nvme=None, pf_track=False,
                 step_log=False, pi_src=None):
        self.eb_h = None                 # 2026-10-17 (E1): erdbel_h<D> runs as erd with the known horizon eb_h = D
        self.eb_scope = None             # 2026-10-18 (review 2, E2): erdbel_h<D>r3 / erdbel_h<D>x3 (EB_SCOPE)
        if policy.startswith('erdbel_h'):
            mt = re.fullmatch(r'(\d+)(r3|x3)?', policy[len('erdbel_h'):])
            assert mt, ('erdbel policy', policy)
            self.eb_h, self.eb_scope = int(mt.group(1)), mt.group(2)
            assert self.eb_scope is None or self.eb_h > 0, 'erdbel scope needs D > 0'
            assert self.eb_h >= 0 and stats is not None and not p3 and pi_src is None and pf_victim == 'policy', \
                'erdbel: erd pi, no P3, pf_victim policy'
            policy = 'erd'
        self.r, self.hw, self.cap, self.policy, self.exe = req, hw, int(cap), policy, executor
        # step_log (2026-10-14, reporting only, no effect on the timeline): every step row also carries the step's
        # hits, misses, evictions and copy commands, and the survival of the cache decode started with: res0 = pages
        # resident at the start of decode token 0 (step 1) and not evicted since, use0 = those of them used in the step
        self.step_log, self.r0_pages, self.r0_ids = bool(step_log), None, None
        self.bel_h = int(policy[8:]) if policy.startswith('belady_h') else 0
        self.p1, self.p3, self.stats_model = p1, p3, stats
        # prefetch flow: p2 = pre-attention predictor of the current layer (issued at ATTN start);
        # fifo = transfers are real copy commands in issue order (no reorder, no cancel);
        # pf_victim = which expert a prefetch evicts: 'policy' | 'window' (not from the layers about
        # to be gated) | 'fld' (farthest layer distance first, HOBBIT)
        self.p2, self.fifo, self.pf_victim = p2, bool(fifo), pf_victim
        # devices: several GPUs, layers split in contiguous blocks (pipeline parallel, batch 1: one GPU
        # computes at a time). Each GPU has its own H2D lane (own PCIe link) and its own cache pool.
        #   devices=dict(n, caps=[per-GPU slots], layers=[first layer after each block], hop_ms)
        dv = devices or {}
        self.ndev = int(dv.get('n', 1))
        self.lanes = [Lane(d, 'h2d', d) for d in range(self.ndev)]
        self.all_lanes = list(self.lanes)
        self.nvme_lane = None
        self.cur_gated = False          # has the host seen the current layer's routing yet?
        # hybrid CPU/GPU execution. mode:
        #   'cpu_all'  every routed expert on the CPU, GPU runs attention/gate only (llama.cpp -ot exps=CPU)
        #   'static'   `initial` experts pinned on the GPU, every other expert on the CPU (Fiddler, KTransformers)
        #   'dynamic'  GPU cache managed by `policy`; a miss runs on the CPU at once, and the idle link
        #              brings missed / predicted experts in the background (admit rule)
        #   'split'    per missing expert, whichever finishes first: CPU, or transfer + GPU (HybriMoE)
        # CPU expert time = fixed + bytes / rate; rate = B, minus `steal` while a weight copy is on the
        # link (the DMA reads the same host DRAM). Activations: D2H t_act before the CPU starts, and the
        # result comes back as a t_act copy on the H2D lane (so it can wait behind a weight copy).
        self.hyb = hybrid
        self.mode = hybrid['mode'] if hybrid else 'gpu'
        if hybrid:
            self.cpu_B = hybrid.get('B', 60.) * 1e6
            # a weight copy on the link takes kappa x link rate of the CPU's DRAM bandwidth (kappa = 1:
            # FreeToken's assumed B_R = B_H - B_P, not measured); 'steal' (GB/s) overrides
            self.cpu_steal = (hybrid['steal'] if 'steal' in hybrid else hybrid.get('kappa', 1.) * hw.link_gbs) * 1e6
            # B_peak (GB/s): total host DRAM bandwidth; during a weight copy the CPU keeps
            # min(B, B_peak - link) (overrides kappa/steal). No B_peak: the kappa model above
            if hybrid.get('B_peak') is not None:
                self.cpu_steal = max(0., hybrid.get('B', 60.) + hw.link_gbs - float(hybrid['B_peak'])) * 1e6
            # act_path: 'lane' = the CPU result is an H2D copy on the weight lane (can wait behind a
            # weight copy); 'zero_copy' = the GPU reads it from mapped host memory, t_ret after the CPU
            self.act_path = hybrid.get('act_path', 'lane')
            self.t_ret = hybrid.get('t_ret', .005)
            self.cpu_bytes = hybrid.get('bytes', hw.e_bytes)
            self.cpu_fixed = hybrid.get('fixed', .005)
            self.cpu_dispatch = hybrid.get('dispatch', .02)
            self.t_act = hybrid.get('t_act', .01)
            self.admit_rule = hybrid.get('admit', 'all')
            self.cpu_flops = hybrid.get('cpu_tflops', 2.0) * 1e9     # FLOP per ms
        self.cpu_q, self.cpu_job, self.cpu_t, self.cpu_log = deque(), None, 0., []
        self.fix_admit = bool(hybrid.get('fix_admit', False)) if hybrid else False
        if not hybrid:
            self.act_path = 'lane'
        self.cpu_job_t0, self.cpu_pending, self.cpu_ready = 0., 0, -1
        self.gpu_now = []
        # pf_buffer = b: prefetched experts land in b temporary buffers and enter the cache only when
        # used (then they evict the victim); an unused one is discarded when its layer has passed.
        # partition: C is split into per-layer pools (C//L each); a new expert evicts within its layer.
        self.pf_buf, self.buf_used = int(pf_buffer), 0
        # pf_track: sample, at every decode SEES, the slots holding a prefetched expert not used yet (plus a
        # speculative copy in flight): how much of C prefetch itself occupies (reporting only)
        self.pf_track, self.pfo, self.pfo_n = bool(pf_track), np.zeros(P, dtype=bool), []
        self.inbuf = np.zeros(P, dtype=bool)
        self.partition = bool(partition)
        self.lcap = np.array([cap // L + (l < cap % L) for l in range(L)])
        if lcap is not None:             # non-uniform per-layer pools (partition only)
            self.lcap = np.asarray(lcap, dtype=np.int64)
            assert self.lcap.shape == (L,) and self.lcap.sum() <= cap and (self.lcap >= 1).all()
        if self.ndev > 1:
            assert not hybrid, 'CPU/GPU hybrid with several GPUs is not modelled'
            cut = list(dv.get('layers') or [round(L * (d + 1) / self.ndev) for d in range(self.ndev)])
            assert len(cut) == self.ndev and cut[-1] == L
            self.dev_of_layer = np.searchsorted(np.array(cut), np.arange(L), side='right').astype(np.int64)
            dc = dv.get('caps') or [cap // self.ndev + (d < cap % self.ndev) for d in range(self.ndev)]
            self.dev_cap = np.asarray(dc, dtype=np.int64)
            assert self.dev_cap.sum() == cap, (dc, cap)
            self.hop_ms = float(dv.get('hop_ms', .02))
        else:
            self.dev_of_layer = np.zeros(L, dtype=np.int64)
            self.dev_cap = np.array([cap], dtype=np.int64)
            self.hop_ms = 0.
        if self.partition and self.ndev > 1:
            if lcap is None:
                for d in range(self.ndev):
                    ls = np.flatnonzero(self.dev_of_layer == d)
                    c0 = int(self.dev_cap[d])
                    self.lcap[ls] = [c0 // len(ls) + (k < c0 % len(ls)) for k in range(len(ls))]
            for d in range(self.ndev):
                assert self.lcap[self.dev_of_layer == d].sum() <= self.dev_cap[d], 'per-layer pools exceed a GPU'
        self.dev_of_page = np.repeat(self.dev_of_layer, X)
        self.dev_mask = np.stack([self.dev_of_page == d for d in range(self.ndev)])
        self.dev_slots = np.zeros(self.ndev, dtype=np.int64)
        # pf_guard g: a speculative copy that would evict a page used within the last g opportunities
        # (opportunity age a0 <= g) is not started
        self.pf_guard = int(pf_guard)
        self.lslots = np.zeros(L, dtype=np.int64)
        # admission control: a demand expert whose post-use key is below the victim's streams
        # through one of `bypass` staging slots (outside C) and is dropped after it executes
        self.bypass, self.stage_used = int(bypass), 0
        self.staged = np.zeros(P, dtype=bool)
        # positional policies: expected reuse distance in layers from the current layer
        self.positional = policy in ('erd', 'layerdist') + LSX_POL + LSF_POL or policy.startswith('pwin')
        self.win = int(policy[4:]) if policy.startswith('pwin') else 0
        self.pi = np.full(P, .5)
        self.pi_post = np.full(P, .5)
        # erd hook: a stats model with per_layer = True (stats.PassStats)
        # gets layer_pass(t, l, used) when decode layer l of token t is gated (its routing known); the returned pi_post
        # is what a used page of the layer takes at its use (as the shipped erd), the returned pi is set for every page
        # of the layer at the layer pass, which re-keys them (the shipped erd keeps the token-start pi until the next
        # token). pi_src: the same per-layer pi as the prior of the layer-wise bayes key instead of the hazard table
        # (p3 lw_prior; grid pbc2's combined row). Neither given: nothing of the hook runs (default unchanged).
        self.pi_src = pi_src
        hs = pi_src if pi_src is not None else (stats if policy in ERD_FAM else None)
        assert policy not in LSX_POL or (stats is not None and not p3 and pi_src is None), 'lsx: erd pi, no P3'
        assert policy not in LSX_POL or pf_victim == 'policy', 'lsx: the key picks every victim (pf_victim policy)'
        assert policy not in LSF_POL or (stats is not None and not p3 and pi_src is None), 'lsf: erd pi, no P3'
        assert policy not in LSF_POL or pf_victim == 'policy', 'lsf: the key picks every victim (pf_victim policy)'
        self.hook = hs if hs is not None and getattr(hs, 'per_layer', False) else None
        self.hook_pi = None
        self.layer_of = np.arange(P) // X
        self.pf_window = 0
        if p1:
            self.pf_window = max(self.pf_window, int(p1.get('D', 1)))
        # 2026-10-16 (grid lsfix, design review 7): p1 'protect' False = P1-named pages get no T3 tier, in every policy
        # (LS still counts them as current through ls_pass, its own protection; LRU / erd then protect them by nothing
        # but their key): SpecMD's collision-miss mechanism measured against LRU. Default True: the T3 tier as before.
        self.p1_tier = bool((p1 or {}).get('protect', True))
        if p3 and p3.get('window'):
            self.pf_window = max(self.pf_window, int(p3['window']))
        if p3 and p3.get('prefetch'):
            self.pf_window = max(self.pf_window, int(p3['prefetch']))
        self.trace_steps = set(trace_steps)
        self.gtrace, self.ltrace = [], []
        # predictor randomness is fixed per request so policies see identical predictions
        pop = np.full((L, X), 1.0 / X) if pop is None else pop
        logpop = np.log(np.maximum(pop, 1e-9)).astype(np.float32)
        S = req.S
        if p1:
            rng = np.random.default_rng([int(seed), 1])
            self.u1 = rng.random((S, L, X), dtype=np.float32)
            self.g1 = (logpop[None] + rng.gumbel(size=(S, L, X)).astype(np.float32))
            if p1.get('rank') in ('random', 'score'):
                self.v1 = np.random.default_rng([int(seed), 11]).random((S, L, X), dtype=np.float32)
        if p2:
            rng = np.random.default_rng([int(seed), 2])
            self.u2 = rng.random((S, L, X), dtype=np.float32)
            self.g2 = (logpop[None] + rng.gumbel(size=(S, L, X)).astype(np.float32))
        if p3:
            rng = np.random.default_rng([int(seed), 3])
            self.u3 = rng.random((S, L, X), dtype=np.float32)
            self.g3 = (logpop[None] + rng.gumbel(size=(S, L, X)).astype(np.float32))
            corr = float(p3.get('corr', 0.))
            if corr > 0:   # the same experts are missed again: with prob corr use a per-expert draw
                rc = np.random.default_rng([int(seed), 33])
                fixed = rc.random((L, X), dtype=np.float32)
                pick = rc.random((S, L, X)) < corr
                self.u3 = np.where(pick, fixed[None], self.u3).astype(np.float32)
        # How P3 enters the victim key (see _soft_prim). 'hard' = the tiers of _prim_of.
        # Accuracy at distance j: rho_j list, or floor + (rho - floor) * gamma^j, or rho * gamma^j.
        self.p3mode = p3.get('mode', 'hard') if p3 else None
        self.prompt_age = bool(p3.get('prompt_age', False)) if p3 else False
        assert self.p3mode in (None,) + P3_MODES, self.p3mode
        if p3:
            h3 = int(p3['h'])
            g3 = p3.get('gamma', 1.)
            if p3.get('rho_j') is not None:
                rj = [float(v) for v in p3['rho_j']]
                rj = (rj + [rj[-1]] * h3)[:h3]
            elif p3.get('floor') is not None:
                f0 = float(p3['floor'])
                rj = [f0 + (p3['rho'] - f0) * g3 ** j for j in range(h3)]
            else:
                rj = [p3['rho'] * g3 ** j for j in range(h3)]
            self.rho_j = rj
            self.ew = np.zeros((L, X))             # src 'ewma': the realizable ID-only predictor
            self.ew_tie = pop * 1e-6
            if p3.get('src') == 'score':
                g5 = np.random.default_rng([int(seed), 5]).gumbel(size=(S, L, X)).astype(np.float32)
                fix = float(p3.get('fix', 0.))     # share of the noise fixed per (request, expert)
                if fix > 0:
                    gf = np.random.default_rng([int(seed), 55]).gumbel(size=(L, X)).astype(np.float32)
                    g5 = (np.sqrt(1 - fix) * g5 + np.sqrt(fix) * gf[None]).astype(np.float32)
                self.g5 = g5
        # calibrated evidence for the Bayesian key: lr1/lr0[j, age] = P(named | used) / P(named | unused)
        # and the same for 'not named', at distance j and opportunity age (measured on calibration)
        self.p3lr = p3lr
        if p3lr is not None:
            self.p3lr1 = np.asarray(p3lr['lr1'], dtype=np.float64)
            self.p3lr0 = np.asarray(p3lr['lr0'], dtype=np.float64)
        # unit 'layer': a rolling layer-wise predictor instead of the token-level one. At the start of layer l
        # of step s the newest prediction is the one made from layer l-1's hidden state (origin o = s*L+l-1);
        # it names the top-8 of every layer o+d, d = 1..D (score model, strength kap_d[d-1]; may run into the
        # next tokens). Each layer's names replace the older ones. The key is the 'bayes' arithmetic; the
        # evidence of a target at distance d uses the likelihood tables calibrated for kap_d[d-1]
        # (p3lr['lr1'][c, j, a], c = index of that kappa in p3lr['kaps'], j = target step - s).
        # A row (target step, layer) is renamed only when its strength changes (ew is fixed within a step), and
        # only the pages of renamed layers are re-keyed; lw_full=True recomputes everything every layer (reference).
        # lw_pf_k / lw_pf_win: also prefetch the lw_pf_k best-scored names of every target 1..lw_pf_win layers
        # ahead (lowest priority, like P3 prefetch): the layer-wise form of SeqMoE's next-token prefetch.
        # src 'ext' (unit 'layer' only): the names come from an external predictor computed offline:
        # p3['ext_idx'][r, j-1] = the 8 names per layer for the token j steps after the history end, where row r =
        # history end + 1 (decode tokens 0 .. r-1 known; r = 0: none). At step s the history ends at step s-1, so a
        # target step sj reads row s-1 and staleness sj - s + 1 (beyond the stored stalenesses: the last one).
        # p3['ext_G'] = G (layer-wise offline predictor): ext_idx[u, g, w] = the names for decode token u + w made when
        # the first g*G layers of token u are known (and every earlier token); at layer l of step s (token u = s - 1,
        # l layers known) group g = l // G is read, and every row is renamed when the group changes.
        self.lw = bool(p3 and p3.get('unit') == 'layer')
        assert pi_src is None or (self.lw and p3.get('lw_prior') and not p3.get('tail') and policy not in ERD_FAM), \
            'pi_src: layer-wise bayes key (no tail) only'
        self.lw_ext, self.lw_extG, self.lw_g0 = None, 0, None
        self.lw_grp_origin = False
        if self.lw:
            assert self.p3mode == 'bayes' and p3.get('src') in ('score', 'ext') and p3lr is not None
            if p3.get('src') == 'ext':
                self.lw_ext = np.asarray(p3['ext_idx'])
                self.lw_extG = int(p3.get('ext_G', 0))
                # 2026-10-12: 'group' measures the layer distance of a target from the layer the names were made at
                # (the group start, as p3cal.calibrate_ext_layer counts it) instead of from the current layer; with
                # 'layer' (old default) the layers passed since the group start fall into distance classes whose
                # tables were learned on layers the names already knew
                self.lw_grp_origin = p3.get('ext_origin', 'layer') == 'group'
                nd = 5 if self.lw_extG else 4
                assert self.lw_ext.ndim == nd and self.lw_ext.shape[-2:] == (L, K) and not p3.get('lw_pf_k')
            self.lw_D = int(p3['D'])
            kd = [float(v) for v in p3['kap_d']]
            kd = (kd + [kd[-1]] * self.lw_D)[:self.lw_D]
            self.lw_kap = np.asarray(kd)
            kaps = [float(v) for v in p3lr['kaps']]
            self.lw_cls = np.array([kaps.index(v) for v in kd], dtype=np.int64)
            self.lw_W = self.lw_D // L + 2                     # target steps s .. s+W-1 can be in reach
            assert self.p3lr1.ndim == 3 and self.p3lr1.shape[1] >= self.lw_W, self.p3lr1.shape
            self.lw_named = np.zeros((self.lw_W, L, X), dtype=bool)
            self.lw_s0, self.lw_o = 0, -1
            self.lw_sig, self.lw_k = float(p3.get('sigma', .15)), int(p3.get('k', K))
            self.lw_full = bool(p3.get('lw_full', False))
            self.lw_kc = np.full((self.lw_W, L), np.nan)          # strength each row was named with (nan: none)
            self.lw_pfk, self.lw_pfw = int(p3.get('lw_pf_k', 0)), int(p3.get('lw_pf_win', 0))
            if self.lw_pfk:
                self.lw_rank = np.zeros((self.lw_W, L, self.lw_pfk), dtype=np.int64)
                self.lw_rc = np.full((self.lw_W, L), np.nan)      # strength each row was ranked with
                self.pf_window = max(self.pf_window, self.lw_pfw)
        self.p3_bits = np.zeros(P, dtype=np.int64)  # bit j: named for step p3_s + j
        self.p3_s = 0
        self.p3_pf, self.p3_pf_s = None, -1         # pf_k: ranked prefetch names of step p3_pf_s (score order)
        self.last_tok = np.full(P, -1, dtype=np.int64)   # last decode step that used the page
        self.ls_pass = np.full(P, -2, dtype=np.int64)    # last pass (step; prefill = 0) that used or prefetched it
        self.lsf_upos = np.full(P, LSF_NEVER, dtype=np.int64)   # lsf: position s * L + layer of the last use
        self.passed_upto = L - 1                    # layers of cur_step already gated
        self.cur_step = -1
        if self.p3mode in ('conf',) + P3_DIST:
            assert hz is not None, 'hazard table needed'
        if hz is not None:
            self.hz_tab = np.asarray(hz['table'], dtype=np.float64)
            self.hz_cls = np.asarray(hz['cls'], dtype=np.int64)
        # cache state
        self.resident = np.zeros(P, dtype=bool)
        self.reserved = np.zeros(P, dtype=bool)
        self.locked = np.zeros(P, dtype=bool)
        self.stamp = np.zeros(P, dtype=np.int64)
        self.base = np.zeros(P, dtype=np.int64)
        self.base_post = np.zeros(P, dtype=np.int64)
        self.p1prot = np.zeros(P, dtype=bool)
        self.p3pos = np.full(P, NEVER, dtype=np.int64)
        self.p3_j0 = np.full(P, NEVER, dtype=np.int64)
        self.p3_j1 = np.full(P, NEVER, dtype=np.int64)
        self.ptr = req.use_start.copy()
        self.prim = np.zeros(P, dtype=np.int64)
        self.evkey = np.full(P, INF, dtype=np.int64)
        self.slots = 0
        self.clock = 0
        self.ever = np.zeros(P, dtype=bool)
        self.evict_cause = [None] * P
        self.copy_x = [None] * P
        self.inq = [None] * P
        # lanes and clocks
        self.now = 0.
        self.xid = 0
        self.xfers = []
        self.links = []          # (start, end, xfer)
        self.stalls = []         # (start, end, pos)
        self.acc = dict(ne=0., exp=0., head=0., host=0., stall=0.)
        self.cnt = dict(hit=0, hit_prefetched=0, late_prefetch=0, miss_cold=0, miss_ev_demand=0, guarded=0,
                        miss_ev_p1=0, miss_ev_p2=0, miss_ev_p3=0, miss_ev_admit=0, miss_ev_bypass=0, evictions=0, dropped=0, aborted=0,
                        bypassed=0, admitted=0, cpu=0, admit_rejected=0, chose_wait=0, chose_xfer=0,
                        nvme_reads=0, host_evict=0, host_miss=0,
                        buf_full=0, buf_discard=0, buf_admit=0,
                        p3_true0=0, p3_hit0=0, p3_nov_true0=0, p3_nov_hit0=0, p3_named_h=0, p3_preds=0)
        if self.lw:
            for dd in LW_REPORT:
                if dd <= self.lw_D:
                    self.cnt[f'lw_true_d{dd}'] = self.cnt[f'lw_hit_d{dd}'] = 0
        self.step_rows = []
        self.layer_stall = np.zeros(L)
        self.cur_pos = -1
        self.step_used = np.zeros(P, dtype=bool)
        init = np.asarray(list(initial), dtype=np.int64)
        assert init.size <= self.cap
        self.resident[init] = True
        self.reserved[init] = True
        self.ever[init] = True
        self.slots = int(init.size)
        np.add.at(self.lslots, init // X, 1)
        np.add.at(self.dev_slots, self.dev_of_page[init], 1)
        assert self.ndev == 1 or (self.dev_slots <= self.dev_cap).all(), 'initial set exceeds a GPU pool'
        # NVMe tier: host RAM holds host_cap experts (LRU page cache, inclusive of the GPU copies); an
        # expert not in RAM is first read from NVMe (own lane, e_bytes / gbs + cmd each), then copied.
        #   nvme=dict(host_cap, gbs=6.5, cmd_ms=.01, init='pop' (most popular first) | 'empty')
        self.nv = nvme
        self.waiting = {}
        self.nvid = 1 << 40
        if nvme:
            assert not hybrid, 'CPU/GPU hybrid with an NVMe tier is not modelled'
            self.nvme_lane = Lane(self.ndev, 'nvme', -1)
            self.all_lanes.append(self.nvme_lane)
            self.host_cap = int(nvme['host_cap'])
            self.nvme_tau = hw.e_bytes / (float(nvme.get('gbs', 6.5)) * 1e6) + float(nvme.get('cmd_ms', .01))
            self.host_res = np.zeros(P, dtype=bool)
            self.host_stamp = np.zeros(P, dtype=np.int64)
            self.host_pin = np.zeros(P, dtype=np.int64)
            self.nvq = [None] * P
            self.nvme_links = []
            n = 0
            if nvme.get('init', 'pop') == 'pop':
                order = np.argsort(-pop.ravel(), kind='stable')[:self.host_cap]
                n = len(order)
                self.host_res[order] = True
                self.host_stamp[order] = np.arange(n, 0, -1)       # most popular = most recent
            self.host_used, self.host_clock = n, n
        self.stamp[init] = np.arange(1, init.size + 1)
        self.clock = int(init.size)
        self._refresh_all()

    # ───────────────────────── keys ─────────────────────────
    def _prim_of(self, idx):
        if self.eb_h is not None:           # 2026-10-17 (E1) erdbel_h<D>: Belady within D layers, erd's key beyond
            if self.eb_h == 0:
                return self.base[idx].copy()
            ptr = self.ptr[idx]
            nu = np.where(ptr < self.r.use_end[idx], self.r.use_pos[np.minimum(ptr, len(self.r.use_pos) - 1)], NEVER)
            known = (nu < NEVER) & (nu - self.cur_pos <= self.eb_h)
            if self.eb_scope is not None:   # 2026-10-18 (review 2, E2): exact knowledge only inside the scope
                known &= self._eb_in_scope(self.last_tok[idx])
            return np.where(known, EB_KNOWN + (MAXPOS - nu), self.base[idx])
        if self.policy in BELADY or self.bel_h:
            ptr = self.ptr[idx]
            nu = np.where(ptr < self.r.use_end[idx], self.r.use_pos[np.minimum(ptr, len(self.r.use_pos) - 1)], NEVER)
            if self.bel_h:
                nu = np.where(nu - self.cur_pos > self.bel_h, NEVER, nu)
            if self.policy == 'belady_tok':
                # oracle that knows WHICH token reuses a page but not where in it: the position inside the token
                # is dropped, so pages next used in the same token tie and the stamp (LRU) decides
                nu = np.where(nu < NEVER, (nu // L) * L, NEVER)
            if self.policy == 'belady_tokr':
                # the same, ties broken by a fixed random rank per page (independent of its layer) instead of LRU,
                # which inside one token orders pages by layer
                nu = np.where(nu < NEVER, (nu // L) * L, NEVER)
                return ((MAXPOS - nu) << TOKR_BITS) | TOKR_RANK[idx]
            return MAXPOS - nu
        if self.policy in LS_POL:
            pr = self._ls_prim(idx, self.ls_pass[idx] >= self.cur_step)
            if self.p1 and self.p1_tier:
                pr = np.where(self.p1prot[idx], T3, pr)
            return pr
        if self.policy in LSX_POL:          # LS's class bit (as _ls_prim's cur), erd's base inside the class
            pr = self.base[idx]
            if self.policy == 'lsx_lex':    # ls_cyc's layer order, then pi (base with d0 = L) inside one layer
                pr = (self._cyc_w(idx) << LEX_SHIFT) + np.clip(pr - (BASE_MAX - LEX_PI), 0, LEX_PI)
            if self.policy in LSX_CLS:
                pr = np.where(self.ls_pass[idx] >= self.cur_step, LSX_CUR, 0) + pr
            if self.p1 and self.p1_tier:
                pr = np.where(self.p1prot[idx], T3, pr)
            return pr
        if self.policy in LSF_POL:          # per-layer-pass class (_lsf_cur), erd's base (E, d0 included) inside it
            pr = np.where(self._lsf_cur(idx), LSX_CUR, 0) + self.base[idx]
            if self.p1 and self.p1_tier:
                pr = np.where(self.p1prot[idx], T3, pr)
            return pr
        if self.p3 and self.p3mode != 'hard':
            pr = self._soft_prim(idx)
        else:
            pr = self.base[idx].copy()
            if self.p3:
                q = self.p3pos[idx]
                pr = np.where(q < NEVER, T2 + (MAXPOS - q), pr)
        if self.p1 and self.p1_tier:
            pr = np.where(self.p1prot[idx], T3, pr)
        return pr

    def _eb_in_scope(self, lt):
        """2026-10-18 (review 2, E2): which pages an erdbel scope gives exact knowledge. lt = last decode step that used
        the page (engine last_tok: -1 never in decode, prefill not counted). r3 = used in this decode token or one of
        the last 3 (lt >= 1 and lt >= cur_step - 3: the scope of synth_names o_cache's rec3 | current token, without its
        8-layer refresh delay); x3 = every other page (the complement)."""
        rec = (lt >= 1) & (lt >= self.cur_step - 3)
        return rec if self.eb_scope == 'r3' else ~rec

    def _soft_prim(self, idx):
        """Victim key for the P3 integration modes other than 'hard'.

        For page p: n0 = its next opportunity (this step if its layer is not gated yet, else the
        next), a0 = opportunities since its last decode use (AGE_MAX if none), bit k of b = named by
        P3 for opportunity k (only within the P3 horizon).
          near      tier only if named for the next opportunity; the rest LRU
          vote      tier only if named in >= `votes` of the opportunities in the horizon; rest LRU
          conf      tier only if named for the next opportunity AND the posterior of that use
                    (hazard prior x predictor likelihood) >= tau; rest LRU
          age       opportunity-age first (fewer missed opportunities = keep), stamp second
          age_first opportunity-age first, then named sooner, then stamp (prediction breaks ties only)
          hazard    expected layers to the next use, from the calibration hazard h(a0 + k) alone,
                    over the next K opportunities (beyond K: counted as K, or a tail if 'tail')
          bayes     the same with every opportunity's hazard updated by the P3 evidence
                    (P(named | used) = rho_j, P(named | unused) = 8 (1 - rho_j) / 120)
          bayes1    evidence of the next opportunity only (robust to errors repeated over tokens)
          seqscore  SeqMoE's CacheScore (arXiv 2609.12978): sum over the next K opportunities of
                    lam^k x P(used at opportunity k), normalised by sum lam^k; the probability is the
                    same per-opportunity posterior bayes uses (prior x evidence), without chaining the
                    opportunities into a first-use distance and without the within-token position;
                    skip = s leaves out the first s opportunities (SeqMoE feeds its next-step forecast to
                    prefetch and scores steps i+1..i+c: skip=1, K=c+1)
        """
        if self.lw:
            idx = np.asarray(idx, dtype=np.int64)
            if idx.size <= 8:            # per-page arithmetic is identical; the scalar path is cheaper here
                return np.array([self._lw_prim1(int(p)) for p in idx], dtype=np.int64)
            return self._lw_prim(idx)
        if idx.size <= 2:
            return np.array([self._soft_prim1(int(p)) for p in idx], dtype=np.int64)
        c, mode = self.p3, self.p3mode
        h = int(c['h'])
        m = self.layer_of[idx]
        n0 = np.where(m > self.passed_upto, self.cur_step, self.cur_step + 1)
        lt = self.last_tok[idx]
        amax = AGE_MAX - 2 if self.prompt_age else AGE_MAX      # AGE_MAX-1: prompt only, AGE_MAX: never
        a0 = np.where(lt >= 0, np.clip(n0 - lt, 1, amax), np.where(lt == -2, AGE_MAX - 1, AGE_MAX))
        off = n0 - self.p3_s
        nb = np.clip(h - off, 0, h)
        b = np.where(off >= 0, self.p3_bits[idx] >> np.maximum(off, 0), 0) & ((1 << nb) - 1)
        pos0 = n0 * L + m
        if mode == 'age':
            return (AGE_MAX - a0) << 20
        if mode == 'age_first':
            fp = pos0 + LOWBIT[b] * L
            return ((AGE_MAX - a0) << 20) + np.where(b > 0, (1 << 20) - 1 - fp, 0)
        if mode == 'near':
            return np.where(b & 1, T2 + (MAXPOS - pos0), 0)
        if mode == 'vote':
            fp = pos0 + LOWBIT[b] * L
            return np.where(POPCNT[b] >= int(c.get('votes', 2)), T2 + (MAXPOS - fp), 0)
        rho = np.asarray(self.rho_j, dtype=np.float64)
        fpr = K * (1 - rho) / (X - K)
        lr1, lr0 = rho / np.maximum(fpr, 1e-9), (1 - rho) / (1 - fpr)
        cls = self.hz_cls[idx]
        tab = self.hz_tab
        # E[layers to the next use] = (pos0 - cur_pos) + L * A, A = expected opportunities skipped
        # (truncated at K, or with a geometric tail at the hazard of age a0 + K). cur_pos is common
        # to every page, so the key is pos0 + L * A and does not change as layers pass.
        Kh = int(c.get('K', 8))
        surv = np.ones(idx.size)
        A = np.zeros(idx.size)
        lam, Sq, Wq, sk = float(c.get('lam', .5)), np.zeros(idx.size), 0., int(c.get('skip', 0))
        live = self.p3_s >= 1                   # no prediction exists before the first one (prefill)
        for k in range(Kh):
            ag = np.where(lt >= 0, np.minimum(a0 + k, amax), a0)
            hk = tab[cls, ag]
            if mode in ('bayes', 'seqscore') or (k == 0 and mode in ('bayes1', 'conf')):
                j = np.clip(off + k, 0, h - 1)
                has = (off + k >= 0) & (off + k < h) & live & (n0 + k < self.r.S)
                if self.p3lr is not None:
                    lr = np.where(has, np.where((b >> k) & 1, self.p3lr1[j, ag], self.p3lr0[j, ag]), 1.)
                else:
                    lr = np.where(has, np.where((b >> k) & 1, lr1[j], lr0[j]), 1.)
                hk = hk * lr / (hk * lr + 1 - hk)
            if mode == 'conf':
                return np.where((b & 1) & (hk >= float(c.get('tau', .5))), T2 + (MAXPOS - pos0), 0)
            if mode == 'seqscore':
                if k >= sk:
                    wk = lam ** (k - sk)
                    Sq += wk * hk
                    Wq += wk
                continue
            A += surv * hk * k
            surv *= 1 - hk
        if mode == 'seqscore':
            return (np.clip(Sq / Wq, 0., 1.) * BASE_MAX).astype(np.int64)
        A += surv * Kh
        if c.get('tail'):
            hf = np.maximum(tab[cls, np.where(lt >= 0, np.minimum(a0 + Kh, amax), a0)], 1e-4)
            A += surv * (1 - hf) / hf
        return BASE_MAX - np.minimum((pos0 + L * A) * 100, BASE_MAX).astype(np.int64)

    def _soft_prim1(self, p):
        """Scalar _soft_prim for one page (the refresh after every expert use); same arithmetic."""
        if self.lw:
            return self._lw_prim1(p)
        c, mode = self.p3, self.p3mode
        h = int(c['h'])
        m = p // X
        n0 = self.cur_step if m > self.passed_upto else self.cur_step + 1
        lt = int(self.last_tok[p])
        amax = AGE_MAX - 2 if self.prompt_age else AGE_MAX
        a0 = min(max(n0 - lt, 1), amax) if lt >= 0 else (AGE_MAX - 1 if lt == -2 else AGE_MAX)
        off = n0 - self.p3_s
        nb = min(max(h - off, 0), h)
        b = (int(self.p3_bits[p]) >> max(off, 0) if off >= 0 else 0) & ((1 << nb) - 1)
        pos0 = n0 * L + m
        if mode == 'age':
            return (AGE_MAX - a0) << 20
        if mode == 'age_first':
            return ((AGE_MAX - a0) << 20) + ((1 << 20) - 1 - (pos0 + int(LOWBIT[b]) * L) if b > 0 else 0)
        if mode == 'near':
            return T2 + (MAXPOS - pos0) if b & 1 else 0
        if mode == 'vote':
            return T2 + (MAXPOS - (pos0 + int(LOWBIT[b]) * L)) if POPCNT[b] >= int(c.get('votes', 2)) else 0
        rho = self.rho_j
        tab = self.hz_tab
        cls = int(self.hz_cls[p])
        Kh = int(c.get('K', 8))
        surv, A = 1., 0.
        lam, Sq, Wq, sk = float(c.get('lam', .5)), 0., 0., int(c.get('skip', 0))
        live = self.p3_s >= 1
        for k in range(Kh):
            ag = min(a0 + k, amax) if lt >= 0 else a0
            hk = float(tab[cls, ag])
            if mode in ('bayes', 'seqscore') or (k == 0 and mode in ('bayes1', 'conf')):
                if 0 <= off + k < h and live and n0 + k < self.r.S:
                    if self.p3lr is not None:
                        lr = float(self.p3lr1[off + k, ag] if (b >> k) & 1 else self.p3lr0[off + k, ag])
                    else:
                        r = float(rho[off + k])
                        f = K * (1 - r) / (X - K)
                        lr = r / max(f, 1e-9) if (b >> k) & 1 else (1 - r) / (1 - f)
                    hk = hk * lr / (hk * lr + 1 - hk)
            if mode == 'conf':
                return T2 + (MAXPOS - pos0) if (b & 1) and hk >= float(c.get('tau', .5)) else 0
            if mode == 'seqscore':
                if k >= sk:
                    wk = lam ** (k - sk)
                    Sq += wk * hk
                    Wq += wk
                continue
            A += surv * hk * k
            surv *= 1 - hk
        if mode == 'seqscore':
            return int(np.int64(min(max(Sq / Wq, 0.), 1.) * BASE_MAX))
        A += surv * Kh
        if c.get('tail'):
            hf = max(float(tab[cls, min(a0 + Kh, amax) if lt >= 0 else a0]), 1e-4)
            A += surv * (1 - hf) / hf
        return BASE_MAX - int(min((pos0 + L * A) * 100, BASE_MAX))

    def _lw_update(self, s, l):
        """unit 'layer': the names of the predictor made from layer l-1 (origin o = s*L+l-1), at layer l's start."""
        o = s * L + l - 1
        if self.lw_extG and self.lw_grp_origin:
            o = s * L + (l // self.lw_extG) * self.lw_extG - 1
        new_step = s != self.lw_s0 or self.lw_o < 0 or self.lw_full
        if self.lw_extG:                      # layer-wise offline names: a new origin group renames every row
            grp = (s, l // self.lw_extG)
            new_step = new_step or grp != self.lw_g0
            self.lw_g0 = grp
        self.lw_s0, self.lw_o = s, o
        base = self.ew + self.ew_tie
        lay = np.arange(L)
        dirty = np.zeros(L, dtype=bool)
        for w in range(self.lw_W):
            sj = s + w
            d = sj * L + lay - o
            ok = (d >= 1) & (d <= self.lw_D) & (sj < self.r.S)
            kap = np.where(ok, self.lw_kap[np.clip(d, 1, self.lw_D) - 1], np.nan)
            cur = self.lw_kc[w]
            ch = np.ones(L, dtype=bool) if new_step else ~((cur == kap) | (np.isnan(cur) & np.isnan(kap)))
            if ch.any():
                self.lw_kc[w] = np.where(ch, kap, cur)
                self.lw_named[w, ch] = False
                ms = np.flatnonzero(ch & ok)
                if ms.size and self.lw_ext is not None:
                    ex = self.lw_ext
                    u = min(max(s - 1, 0), ex.shape[0] - 1)
                    if self.lw_extG:
                        top = ex[u, min(l // self.lw_extG, ex.shape[1] - 1), min(w, ex.shape[2] - 1)][ms].astype(np.int64)
                    else:
                        top = ex[u, min(w + 1, ex.shape[1]) - 1][ms].astype(np.int64)
                    nm = np.zeros((ms.size, X), dtype=bool)
                    np.put_along_axis(nm, top, True, axis=1)
                    self.lw_named[w, ms] = nm
                elif ms.size:
                    self.lw_named[w, ms] = score_names(base[ms], self.r.mask[sj][ms], self.g5[sj][ms],
                                                       kap[ms, None], self.lw_sig, self.lw_k)
                # a page of layer m reads row (w, m) only if that target is one of its next K opportunities:
                # target step s + w >= n0 (n0 = s for layers not gated yet, s + 1 for the rest) and w <= K
                if w <= int(self.p3.get('K', 8)):
                    dirty |= ch if w >= 1 else ch & (lay > self.passed_upto)
            if self.lw_pfk:                  # ranked names for the targets inside the prefetch window
                inw = ok & (d <= self.lw_pfw + 1)          # _lw_window runs after SEES: pos = o + 1
                rc = self.lw_rc[w]
                need = inw & (new_step | ~(rc == kap))
                ms = np.flatnonzero(need)
                if ms.size:
                    sc = base[ms] + kap[ms, None] * self.r.mask[sj][ms] + self.lw_sig * self.g5[sj][ms]
                    self.lw_rank[w, ms] = np.argsort(-sc, axis=1, kind='stable')[:, :self.lw_pfk]
                    self.lw_rc[w, ms] = kap[ms]
                if new_step:
                    self.lw_rc[w, ~inw] = np.nan
            if sj < self.r.S:
                for dd in LW_REPORT:          # realized recall at a few distances (reporting only)
                    if dd <= self.lw_D and d[0] <= dd <= d[-1]:
                        m = int(dd - d[0])
                        tr = self.r.mask[sj][m]
                        self.cnt[f'lw_true_d{dd}'] += int(tr.sum())
                        self.cnt[f'lw_hit_d{dd}'] += int((self.lw_named[w, m] & tr).sum())
        if new_step:
            self._refresh_all()
        elif dirty.any():
            self._refresh((np.flatnonzero(dirty)[:, None] * X + np.arange(X)[None, :]).ravel())

    def _lw_window(self, s, l):
        """Prefetch the lw_pf_k best names of every target pos+1 .. pos+lw_pf_win (unit 'layer')."""
        pos = s * L + l
        for tp in range(pos + 1, pos + self.lw_pfw + 1):
            w, m = tp // L - self.lw_s0, tp % L
            if w >= self.lw_W or tp // L >= self.r.S:
                break
            if w < 0 or not (self.lw_rc[w, m] == self.lw_rc[w, m]):      # nan: no ranking for this row
                continue
            pages = m * X + self.lw_rank[w, m]
            for rank, p in enumerate(pages.tolist()):
                if not self.resident[p] and self.inq[p] is None:
                    self._enqueue(p, 'p3', tp, rank)

    def _lw_prim(self, idx):
        """The 'bayes' key with the rolling layer-wise evidence: the target (n0+k, m) of opportunity k is
        named or not by the newest prediction if its distance from the origin is 1..D, else prior only."""
        c = self.p3
        m = self.layer_of[idx]
        n0 = np.where(m > self.passed_upto, self.cur_step, self.cur_step + 1)
        lt = self.last_tok[idx]
        amax = AGE_MAX - 2 if self.prompt_age else AGE_MAX
        a0 = np.where(lt >= 0, np.minimum(np.maximum(n0 - lt, 1), amax), np.where(lt == -2, AGE_MAX - 1, AGE_MAX))
        pos0 = n0 * L + m
        cls = self.hz_cls[idx]
        tab = self.hz_tab
        x = idx % X
        Kh = int(c.get('K', 8))
        live = self.lw_o >= 0 and self.cur_step >= 1
        # all K opportunities at once (rows k); the survival product and the sum are accumulated in k order,
        # so every page gets exactly the floats of the k-by-k loop in _lw_prim1
        ks = np.arange(Kh)[:, None]
        ag = np.where(lt >= 0, np.minimum(a0 + ks, amax), a0)
        hk = tab[cls, ag]
        if self.pi_src is not None:          # lw_prior: the page's per-layer pi at every opportunity (erd's geometric)
            hk = np.broadcast_to(np.clip(self.pi[idx], 1e-3, 1 - 1e-3), hk.shape)
        if live:
            nk = n0 + ks
            w = nk - self.lw_s0
            d = nk * L + m - self.lw_o
            has = (w >= 0) & (w < self.lw_W) & (d >= 1) & (d <= self.lw_D) & (nk < self.r.S)
            if has.any():
                wc = np.minimum(np.maximum(w, 0), self.lw_W - 1)
                ci = self.lw_cls[np.minimum(np.maximum(d, 1), self.lw_D) - 1]
                nm = self.lw_named[wc, m, x]
                lr = np.where(nm, self.p3lr1[ci, wc, ag], self.p3lr0[ci, wc, ag])
                # only where there is evidence, so a page's key does not depend on the batch it is keyed in
                hk = np.where(has, hk * lr / (hk * lr + 1 - hk), hk)
        q = 1 - hk
        sp = np.empty_like(hk)               # survival before opportunity k
        sp[0] = 1.
        if Kh > 1:
            sp[1:] = np.multiply.accumulate(q[:-1], axis=0)
        A = np.add.accumulate(sp * hk * ks, axis=0)[-1]
        surv = sp[-1] * q[-1]
        A += surv * Kh
        if c.get('tail'):
            hf = np.maximum(tab[cls, np.where(lt >= 0, np.minimum(a0 + Kh, amax), a0)], 1e-4)
            A += surv * (1 - hf) / hf
        return BASE_MAX - np.minimum((pos0 + L * A) * 100, BASE_MAX).astype(np.int64)

    def _lw_prim1(self, p):
        """Scalar _lw_prim (the refresh after every expert use); same arithmetic."""
        c = self.p3
        m = p // X
        x = p % X
        n0 = self.cur_step if m > self.passed_upto else self.cur_step + 1
        lt = int(self.last_tok[p])
        amax = AGE_MAX - 2 if self.prompt_age else AGE_MAX
        a0 = min(max(n0 - lt, 1), amax) if lt >= 0 else (AGE_MAX - 1 if lt == -2 else AGE_MAX)
        pos0 = n0 * L + m
        cls = int(self.hz_cls[p])
        tab = self.hz_tab
        Kh = int(c.get('K', 8))
        live = self.lw_o >= 0 and self.cur_step >= 1
        surv, A = 1., 0.
        for k in range(Kh):
            ag = min(a0 + k, amax) if lt >= 0 else a0
            hk = float(tab[cls, ag])
            if self.pi_src is not None:      # lw_prior (as _lw_prim)
                hk = min(max(float(self.pi[p]), 1e-3), 1 - 1e-3)
            if live:
                w = n0 + k - self.lw_s0
                d = (n0 + k) * L + m - self.lw_o
                if 0 <= w < self.lw_W and 1 <= d <= self.lw_D and n0 + k < self.r.S:
                    ci = int(self.lw_cls[d - 1])
                    lr = float(self.p3lr1[ci, w, ag] if self.lw_named[w, m, x] else self.p3lr0[ci, w, ag])
                    hk = hk * lr / (hk * lr + 1 - hk)
            A += surv * hk * k
            surv *= 1 - hk
        A += surv * Kh
        if c.get('tail'):
            hf = max(float(tab[cls, min(a0 + Kh, amax) if lt >= 0 else a0]), 1e-4)
            A += surv * (1 - hf) / hf
        return BASE_MAX - int(min((pos0 + L * A) * 100, BASE_MAX))

    def _ls_prim(self, idx, cur):
        """Least-Stale key (lower = evicted first): stale below current, then the order inside the queue."""
        m = self.layer_of[idx]
        if self.policy == 'ls_lo':
            w = m
        elif self.policy == 'ls_hi':
            w = L - 1 - m
        elif self.policy in ('ls_cyc', 'ls_age'):
            d0 = (m - self.cur_pos % L) % L
            d0 = np.where((d0 == 0) & self.cur_gated, L, d0)      # the current layer once gated: next token
            w = 2 * L - d0
            if self.policy == 'ls_age':                          # older passes first among stale experts
                age = np.clip(self.cur_step - self.ls_pass[idx], 0, 255)
                w = np.where(cur, w, (255 - age) * 256 + w)
        else:
            w = np.zeros_like(m)
        return np.where(cur, LS_CUR, 0) + w

    def _lsf_cur(self, idx):
        """lsf: used at its layer's most recent run. Layer m has run in this step once m < the current layer, or m is the
        current layer and its routing has been seen (gated); otherwise its most recent run is the previous step's."""
        m = self.layer_of[idx]
        l = self.cur_pos % L
        ran = (m < l) | ((m == l) & self.cur_gated)
        return self.lsf_upos[idx] >= np.where(ran, self.cur_step, self.cur_step - 1) * L + m

    def _cyc_w(self, idx):
        """lsx_lex: ls_cyc's order inside a queue (as _ls_prim), w = 2L - d0 <= 2L"""
        d0 = (self.layer_of[idx] - self.cur_pos % L) % L
        d0 = np.where((d0 == 0) & self.cur_gated, L, d0)
        return 2 * L - d0

    def _refresh(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return
        self.prim[idx] = self._prim_of(idx)
        ok = self.resident[idx] & ~self.locked[idx]
        self.evkey[idx] = np.where(ok, (self.prim[idx] << SHIFT) | self.stamp[idx], INF)

    def _refresh_all(self):
        self._refresh(np.arange(P))

    def _post_key(self, p):
        """Key p would have right after this use (fresh stamp): the admission question."""
        if self.policy in LS_POL:
            return (int(self._ls_prim(np.array([p]), np.array([True]))[0]) << SHIFT) | (self.clock + 1)
        if self.policy in LSX_POL:          # current class, erd's post-use base (d0 = L), as _use sets it
            pi = max(self.pi_post[p], 1e-3)
            b = BASE_MAX - int(min((L + L * (1 - pi) / pi) * 100, BASE_MAX))
            if self.policy == 'lsx_lex':    # its layer is the current one, gated: w = 2L - L
                b = (L << LEX_SHIFT) + min(max(b - (BASE_MAX - LEX_PI), 0), LEX_PI)
            if self.policy in LSX_CLS:
                b += LSX_CUR
            return (b << SHIFT) | (self.clock + 1)
        if self.policy in LSF_POL:          # used at its layer's current run: current class, erd's post-use base (d0 = L)
            pi = max(self.pi_post[p], 1e-3)
            b = BASE_MAX - int(min((L + L * (1 - pi) / pi) * 100, BASE_MAX)) + LSX_CUR
            return (b << SHIFT) | (self.clock + 1)
        if self.eb_h:                       # 2026-10-17 (E1) erdbel_h<D>, D > 0: known tier if the next use is within D
            nx = self.ptr[p] + 1
            nu = int(self.r.use_pos[nx]) if nx < self.r.use_end[p] else NEVER
            sc = True
            if self.eb_scope is not None:   # 2026-10-18 (review 2, E2): its last_tok right after this use (as _use)
                lt = self.cur_step if self.cur_step > 0 else int(self.last_tok[p])
                sc = bool(self._eb_in_scope(np.array([lt]))[0])
            if sc and nu < NEVER and nu - self.cur_pos <= self.eb_h:
                return ((EB_KNOWN + MAXPOS - nu) << SHIFT) | (self.clock + 1)
        if self.policy in BELADY or self.bel_h:
            nx = self.ptr[p] + 1
            nu = int(self.r.use_pos[nx]) if nx < self.r.use_end[p] else NEVER
            if self.bel_h and nu - self.cur_pos > self.bel_h:
                nu = NEVER
            if self.policy in ('belady_tok', 'belady_tokr') and nu < NEVER:
                nu = (nu // L) * L
            if self.policy == 'belady_tokr':
                return ((((MAXPOS - int(nu)) << TOKR_BITS) | int(TOKR_RANK[p])) << SHIFT) | (self.clock + 1)
            return ((MAXPOS - int(nu)) << SHIFT) | (self.clock + 1)
        if self.p3 and self.p3mode == 'hard' and self.p3_j1[p] < NEVER:
            return ((T2 + MAXPOS - int(self.p3_j1[p])) << SHIFT) | (self.clock + 1)
        if self.p3 and self.p3mode != 'hard':      # the soft key it would hold right after this use
            lt = self.last_tok[p]
            if self.cur_step > 0:
                self.last_tok[p] = self.cur_step
            try:
                return (int(self._soft_prim1(int(p))) << SHIFT) | (self.clock + 1)
            finally:
                self.last_tok[p] = lt
        if self.positional:
            if self.win:
                n = (self.win - 1 - L) // L + 1 if L < self.win else 0
                pr = 1 - (1 - min(max(self.pi_post[p], 0.), 1.)) ** n
                b = int(pr * 1e9)
            else:
                pi = max(self.pi_post[p], 1e-3)
                b = BASE_MAX - int(min((L + L * (1 - pi) / pi) * 100, BASE_MAX))
        elif self.stats_model is not None:
            b = int(self.base_post[p])
        else:
            b = 0
        return (b << SHIFT) | (self.clock + 1)

    def _admit_key(self, p):
        """Key p would hold if it were resident now, with a fresh stamp (background admission)."""
        return (int(self._prim_of(np.array([p]))[0]) << SHIFT) | (self.clock + 1)

    def _key1(self, p):
        if self.resident[p] and not self.locked[p]:
            self.evkey[p] = (int(self.prim[p]) << SHIFT) | int(self.stamp[p])
        else:
            self.evkey[p] = INF

    # ───────────────────────── CPU lane ─────────────────────────
    def _cpu_rate(self):
        r = self.cpu_B
        if self.active is not None and self.active.cls != 'act':
            r -= self.cpu_steal
        return max(r, .05 * self.cpu_B)

    def _cpu_update(self, t):
        if t <= self.cpu_t:
            return
        j = self.cpu_job
        if j is not None:
            dt = t - self.cpu_t
            f = min(dt, j[2])
            j[2] -= f
            dt -= f
            if dt > 0:
                j[1] = max(0., j[1] - dt * self._cpu_rate())
        self.cpu_t = t

    def _cpu_eta(self):
        j = self.cpu_job
        return self.cpu_t + j[2] + j[1] / self._cpu_rate()

    def _cpu_start(self, t):
        if self.cpu_job is None and self.cpu_q:
            self.cpu_t = max(self.cpu_t, t)
            self.cpu_job = self.cpu_q.popleft()
            self.cpu_job_t0 = self.cpu_t

    def _cpu_finish(self, t):
        j = self.cpu_job
        self.cpu_job = None
        self.cpu_log.append((self.cpu_job_t0, t, j[3]))
        self.cpu_pending -= 1
        if self.cpu_pending == 0 and self.act_path == 'zero_copy':
            self.cpu_ready = j[3]            # t_ret is in the last job's time
        elif self.cpu_pending == 0:          # the layer's CPU part is done: copy the result back
            x = Xfer(self.xid, -1, 'act', j[3], 0, t)
            self.xid += 1
            self.xfers.append(x)
            x.cur_pos, x.cause = j[3], 'act'
            (self.fq if self.fifo else self.actq).append(x)
        self._cpu_start(t)

    # ───────────────────────── H2D lane ─────────────────────────
    def _dma_advance(self, T):
        while True:
            t_d, ln = INF_T, None
            for q in self.all_lanes:
                if q.active is not None and q.chunk_end < t_d:
                    t_d, ln = q.chunk_end, q
            t_c = self._cpu_eta() if self.cpu_job is not None else INF_T
            t = min(t_d, t_c)
            if t > T + 1e-12:
                break
            self._cpu_update(t)
            if t_d <= t_c:
                self._chunk_done(t_d, ln)
                self._start_next(t_d, ln)
            else:
                self._cpu_finish(t_c)
                self._start_next(t_c)
        self._cpu_update(T)

    def _next_xfer(self, ln=None):
        ln = self.lanes[0] if ln is None else ln
        if self.fifo and ln.kind == 'h2d':
            while ln.fq:
                x = ln.fq[0]
                if x.state in ('queued', 'paused'):
                    return ln.fq.popleft()
                ln.fq.popleft()
            return None
        while ln.actq:
            x = ln.actq.popleft()
            if x.state == 'queued':
                return x
        while ln.demand:
            x = ln.demand[0]
            if x.state in ('queued', 'paused') and x.q == 'demand':
                return ln.demand.popleft()
            ln.demand.popleft()
        while ln.pf:
            x = ln.pf[0][-1]
            if x.state in ('queued', 'paused') and x.q != 'demand':
                heapq.heappop(ln.pf)
                return x
            heapq.heappop(ln.pf)
        return None

    def _start_next(self, t, ln=None):
        ln = self.lanes[0] if ln is None else ln
        if ln.active is not None:
            return
        if ln.kind == 'nvme':
            return self._start_nvme(t, ln)
        self._cpu_update(t)
        while True:
            x = self._next_xfer(ln)
            if x is None:
                return
            if x.cls == 'act':               # activation result: tiny, no cache slot
                x.state, x.t_start, x.start_q = 'active', t, 'act'
                ln.active, ln.chunk_end = x, t + self.t_act
                self.links.append((t, ln.chunk_end, x))
                if self._tracing():
                    self.ltrace.append((t, ln.chunk_end, -1, 'act', x.tpos))
                return
            if (x.cls == 'admit' and x.q != 'demand' and x.state == 'queued' and self._full_for(x.p)
                    and self.admit_rule == 'better'):
                v = self._victim(x)
                if self.evkey[v] == INF or self._admit_key(x.p) < self.evkey[v]:
                    x.state = 'dropped'
                    self.inq[x.p] = None
                    self._unpin(x)
                    self.cnt['admit_rejected'] += 1
                    continue
            break
        if x.state == 'queued' and self.pf_buf and x.q != 'demand' and x.cls in ('p1', 'p2', 'p3'):
            if self.buf_used >= self.pf_buf:       # no free buffer: this guess is not fetched
                x.state = 'dropped'
                self.inq[x.p] = None
                self._unpin(x)
                self.cnt['buf_full'] += 1
                return self._start_next(t, ln)
            self.inbuf[x.p] = True
            self.buf_used += 1
            x.t_start, x.start_q = t, x.q
            self.ever[x.p] = True
        elif x.state == 'queued':
            staged = False
            if self._full_for(x.p):
                v = self._victim(x)
                if (self.pf_guard and x.q != 'demand' and x.cls in ('p1', 'p2', 'p3') and self.evkey[v] != INF
                        and self._age_of(v) <= self.pf_guard):
                    x.state = 'dropped'
                    self.inq[x.p] = None
                    self._unpin(x)
                    self.cnt['guarded'] += 1
                    return self._start_next(t, ln)
                if self.evkey[v] == INF:
                    if self.partition or self.ndev > 1:   # every expert of this pool is in use:
                        (ln.demand.appendleft(x) if x.q == 'demand' and not self.fifo
                         else ln.fq.appendleft(x) if self.fifo else
                         heapq.heappush(ln.pf, (PRI[x.cls], x.tpos, x.rank, x.id, x)))
                        return                   # wait until one of them has executed
                    raise AssertionError('no evictable slot')
                if (self.bypass and x.q == 'demand' and self.stage_used < self.bypass
                        and self._post_key(x.p) < self.evkey[v]):
                    staged = True
                else:
                    self._evict(v, x)
            if staged:
                self.staged[x.p] = True
                self.stage_used += 1
                self.cnt['bypassed'] += 1
            else:
                self._take_slot(x.p)
                self.cnt['admitted'] += 1
            x.t_start = t
            x.start_q = x.q
            self.ever[x.p] = True
        if self.nvme_lane is not None and x.state == 'queued':     # read from host RAM: LRU touch (pinned since queued)
            self.host_clock += 1
            self.host_stamp[x.p] = self.host_clock
        x.state = 'active'
        ln.active, ln.chunk_end = x, t + self._chunk_dur(x)
        self.links.append((t, ln.chunk_end, x))
        if self._tracing():
            self.ltrace.append((t, ln.chunk_end, x.p, x.cls, x.tpos))

    def _chunk_dur(self, x):
        hw = self.hw
        if not hw.real_lane:
            return hw.chunk_ms
        if x.q == 'demand':
            return hw.tau / hw.chunks + (hw.cmd if x.done == 0 else 0.)
        return hw.tau / hw.chunks + hw.cmd + hw.issue_gap

    def _start_nvme(self, t, ln):
        while True:
            y = self._next_xfer(ln)
            if y is None:
                return
            if y.after is None or y.after.state != 'wait_host':   # nobody waits for it any more
                y.state = 'dropped'
                self.nvq[y.p] = None
                continue
            break
        if self.host_used >= self.host_cap:
            cand = self.host_res & (self.host_pin == 0)
            v = int(np.argmin(np.where(cand, self.host_stamp, INF)))
            assert cand[v], 'host RAM: every expert is pinned'
            self.host_res[v] = False
            self.host_used -= 1
            self.cnt['host_evict'] += 1
        self.host_used += 1                  # reserved for y
        y.state, y.t_start, y.start_q = 'active', t, y.q
        ln.active, ln.chunk_end = y, t + self.nvme_tau
        self.nvme_links.append((t, ln.chunk_end, y))

    def _nvme_done(self, t, y):
        y.state, y.t_end, y.done = 'done', t, 1
        p = y.p
        self.nvq[p] = None
        self.host_res[p] = True
        self.host_clock += 1
        self.host_stamp[p] = self.host_clock
        self.cnt['nvme_reads'] += 1
        x = y.after
        if x is not None and x.state == 'wait_host':
            x.state = 'queued'
            self.waiting.pop(x.id, None)
            self._pin(p)
            self._push(x.lane, x)
            if x.lane.active is None:
                self._start_next(t, x.lane)

    def _chunk_done(self, t, ln=None):
        ln = self.lanes[0] if ln is None else ln
        x = ln.active
        ln.active = None
        if ln.kind == 'nvme':
            return self._nvme_done(t, x)
        if x.cls == 'act':
            x.state, x.t_end, x.done = 'done', t, 1
            self.cpu_ready = x.tpos
            return
        x.done += 1
        if x.done == self.hw.chunks:
            x.state, x.t_end = 'done', t
            p = x.p
            self.inq[p] = None
            self._unpin(x)
            self.resident[p] = True
            self.copy_x[p] = x
            if x.q != 'demand':                    # Least-Stale: selected by prefetching = current (its target pass)
                self.ls_pass[p] = max(int(self.ls_pass[p]), int(x.tpos) // L, self.cur_step, 0)
            if self.pf_track:
                self.pfo[p] = x.q != 'demand'
            self.clock += 1
            self.stamp[p] = self.clock
            if self.staged[p]:
                self.evkey[p] = INF
            elif self.inbuf[p]:
                if x.q == 'demand':
                    self._admit_from_buffer(p, x)
                    self._refresh([p])
                elif x.tpos < self.cur_pos or (x.tpos == self.cur_pos and self.cur_gated):
                    self.inbuf[p] = False            # its layer already went by without it
                    self.resident[p] = False
                    self.buf_used -= 1
                    self.copy_x[p] = None
                    self.cnt['buf_discard'] += 1
                else:
                    self.evkey[p] = INF
            else:
                self._refresh([p])
            return
        if x.stale:                 # chunk boundary: a prefetch nobody needs any more
            x.state = 'aborted'
            self.inq[x.p] = None
            self._free_reservation(x.p)
            self._unpin(x)
            self.cnt['aborted'] += 1
            return
        x.state = 'paused'
        if self.fifo:
            ln.fq.appendleft(x)
        elif x.q == 'demand':
            ln.demand.appendleft(x)
        else:
            heapq.heappush(ln.pf, (PRI[x.cls], x.tpos, x.rank, x.id, x))

    def _victim(self, x):
        if self.partition:
            lp = x.p // X
            seg = self.evkey[lp * X:(lp + 1) * X]
            return lp * X + int(np.argmin(seg))
        ek = self.evkey if self.ndev == 1 else np.where(self.dev_mask[self.dev_of_page[x.p]], self.evkey, INF)
        v = int(np.argmin(ek))
        if x.q == 'demand' or self.pf_victim == 'policy' or self.policy in BELADY or self.policy in LS_POL or self.bel_h:
            return v
        cand = ek < INF
        if not cand.any():
            return v
        # respect prediction tiers: only look among the least-protected experts present
        tier = self.prim >> 34
        cand = cand & (tier == tier[cand].min())
        cl = self.cur_pos % L
        d0 = (self.layer_of - cl) % L
        # the current layer is still ahead of us until its routing has been seen
        lo = 1 if self.cur_gated else 0
        if self.pf_victim == 'window':         # not from the layers whose gate is about to come
            m = cand & ~((d0 >= lo) & (d0 <= self.pf_window + 1))
        else:                                  # fld: farthest layer distance first (HOBBIT)
            if self.cur_gated:
                d0 = np.where(d0 == 0, L, d0)
            m = cand & (d0 == d0[cand].max())
        if not m.any():
            return v
        return int(np.argmin(np.where(m, ek, INF)))

    def _age_of(self, v):
        n0 = self.cur_step if v // X > self.passed_upto else self.cur_step + 1
        lt = int(self.last_tok[v])
        return n0 - lt if lt >= 0 else AGE_MAX

    def _full_for(self, p):
        if self.partition:
            return self.lslots[p // X] >= self.lcap[p // X]
        if self.ndev > 1:
            d = self.dev_of_page[p]
            return self.dev_slots[d] >= self.dev_cap[d]
        return self.slots >= self.cap

    def _take_slot(self, p):
        self.reserved[p] = True
        self.slots += 1
        self.lslots[p // X] += 1
        self.dev_slots[self.dev_of_page[p]] += 1

    def _admit_from_buffer(self, p, by):
        """A buffered prefetch is used: it takes a real cache slot now."""
        if self._full_for(p):
            v = self._victim(by)
            if self.evkey[v] < INF:
                self._evict(v, by)
        self.inbuf[p] = False
        self.buf_used -= 1
        self._take_slot(p)
        self.cnt['buf_admit'] += 1

    def _evict(self, v, by):
        self.resident[v] = False
        self.reserved[v] = False
        self.slots -= 1
        self.lslots[v // X] -= 1
        self.dev_slots[self.dev_of_page[v]] -= 1
        self.evkey[v] = INF
        self.evict_cause[v] = 'demand' if by.q == 'demand' else by.cls
        self.copy_x[v] = None
        self.cnt['evictions'] += 1

    def _enqueue(self, p, cls, tpos, rank):
        assert cls == 'demand' or tpos > self.cur_pos or (cls == 'p2' and tpos == self.cur_pos), \
            ('prefetch for a reached layer', cls, tpos, self.cur_pos)
        x = Xfer(self.xid, p, cls, tpos, rank, self.now)
        self.xid += 1
        self.xfers.append(x)
        self.inq[p] = x
        x.lane = self.lanes[self.dev_of_page[p]]
        if self.nvme_lane is not None and not self.host_res[p]:
            # not in host RAM: read it from NVMe first; the copy joins its GPU's lane when it lands
            self.cnt['host_miss'] += 1
            x.state = 'wait_host'
            self.waiting[x.id] = x
            y = self.nvq[p]
            if y is None:
                y = Xfer(self.nvid, p, cls, tpos, rank, self.now)
                self.nvid += 1
                y.lane = self.nvme_lane
                self.nvq[p] = y
                self._push(self.nvme_lane, y)
            elif cls == 'demand' and y.q != 'demand' and y.state == 'queued':
                y.q = 'demand'
                self.nvme_lane.demand.append(y)
            y.after = x
            return x
        if self.nvme_lane is not None:
            self._pin(p)
        self._push(x.lane, x)
        return x

    def _pin(self, p):
        self.host_clock += 1
        self.host_stamp[p] = self.host_clock
        self.host_pin[p] += 1

    def _unpin(self, x):
        if self.nvme_lane is not None and x.cls != 'act':
            self.host_pin[x.p] -= 1

    def _push(self, ln, x):
        if self.fifo and ln.kind == 'h2d':
            ln.fq.append(x)
        elif x.q == 'demand':
            ln.demand.append(x)
        else:
            heapq.heappush(ln.pf, (PRI[x.cls], x.tpos, x.rank, x.id, x))

    def _free_reservation(self, p):
        if self.inbuf[p]:
            self.inbuf[p] = False
            self.buf_used -= 1
        else:
            self.reserved[p] = False
            self.slots -= 1
            self.lslots[p // X] -= 1
            self.dev_slots[self.dev_of_page[p]] -= 1

    def _kick(self):
        for ln in self.all_lanes:
            if ln.active is None:
                self._start_next(self.now, ln)

    def _drop(self, x):
        if x.state == 'wait_host':   # still waiting for NVMe: no copy command issued yet
            x.state = 'dropped'
            self.inq[x.p] = None
            self.waiting.pop(x.id, None)
            self.cnt['dropped'] += 1
            y = self.nvq[x.p]
            if y is not None and y.state == 'queued':
                y.state = 'dropped'
                self.nvq[x.p] = None
            return
        if self.fifo:                # an issued copy command cannot be withdrawn
            return
        if x.state == 'queued':
            x.state = 'dropped'
            self.inq[x.p] = None
            self._unpin(x)
            self.cnt['dropped'] += 1
        elif x.state == 'paused' and x.q != 'demand':
            x.state = 'aborted'      # between commands: stop now and free the slot
            self.inq[x.p] = None
            self._free_reservation(x.p)
            self._unpin(x)
            self.cnt['aborted'] += 1
        elif x.state == 'active' and x.q != 'demand':
            x.stale = True           # takes effect at the next chunk boundary (never if chunks=1)

    # ───────────────────────── GPU ─────────────────────────
    def _tracing(self):
        return self.cur_step in self.trace_steps

    def _busy(self, dur, kind, tag=None):
        self._dma_advance(self.now)
        t0 = self.now
        self.now += dur
        self.acc[kind] += dur
        self._dma_advance(self.now)
        if self._tracing():
            self.gtrace.append((t0, self.now, kind, tag))

    def _host_wait(self):
        if self.hw.d_rev > 0:
            self._busy(self.hw.d_rev, 'host')

    def _stall_until_next(self, pos, kind='w'):
        if kind == 'w' and self.nvme_lane is not None:
            s_, l_ = divmod(pos, L)
            miss = [q for q in (l_ * X + self.r.needed[s_][l_]).tolist() if not self.resident[q]]
            if miss and all(self.inq[q] is not None and self.inq[q].state == 'wait_host' for q in miss):
                kind = 'n'                   # every missing expert still waits for its NVMe read
        t1 = min([q.chunk_end for q in self.all_lanes if q.active is not None]
                 + [self._cpu_eta() if self.cpu_job is not None else INF_T])
        if t1 == INF_T:
            raise AssertionError('GPU waits but neither the H2D lane nor the CPU is busy')
        t0 = self.now
        t1 = max(t1, t0)
        self.now = t1
        self.acc['stall'] += t1 - t0
        self.stalls.append((t0, t1, pos, kind))
        self.layer_stall[pos % L] += t1 - t0
        if self._tracing():
            self.gtrace.append((t0, t1, 'stall' if kind in ('w', 'n') else 'cpu_wait', None))
        self._dma_advance(self.now)

    def _use(self, s, p):
        self.ptr[p] += 1
        self.ls_pass[p] = max(s, 0)
        if self.policy in LSF_POL:
            self.lsf_upos[p] = max(s, 0) * L + p // X
        if s > 0:
            self.last_tok[p] = s
        elif self.prompt_age and self.last_tok[p] == -1:
            self.last_tok[p] = -2                # used by the prompt only (so far)
        if self.stats_model is not None and s > 0 and not self.positional:
            self.base[p] = self.base_post[p]
        self.step_used[p] = True
        if self.policy in LFU_POL:       # 2026-10-17 (E3a): use count of the request (prefill: tokens routed, or 1)
            nt = self.r.ntok[s]
            add = 1
            if s == 0 and self.policy == 'lfu' and nt is not None:
                add = max(1, int(nt[p // X][p % X]))
            self.base[p] = min(int(self.base[p]) + add, BASE_MAX)
        if (self.policy in ERD_FAM or self.win) and s > 0:
            self.pi[p] = self.pi_post[p]
            if self.policy in ERD_FAM:   # the key it holds until the next layer start = _post_key's (lsx: + class)
                pi = max(float(self.pi_post[p]), 1e-3)
                self.base[p] = BASE_MAX - int(min((L + L * (1 - pi) / pi) * 100, BASE_MAX))
        elif self.pi_src is not None and s > 0:      # lw_prior: a used page's prior is its new pi (from SEES)
            self.pi[p] = self.pi_post[p]

    def _execute(self, s, l, e):
        p = l * X + int(e)
        self._dma_advance(self.now)
        self.clock += 1
        self.stamp[p] = self.clock
        x = self.copy_x[p]
        if x is not None:
            x.used = True
        if self.pf_track:
            self.pfo[p] = False
        self._use(s, p)
        dur = self.hw.t_e
        nt = self.r.ntok[s]
        if nt is not None:
            dur += self.hw.e_tok * float(nt[l][e])
        self._busy(dur, 'exp', p)
        self.locked[p] = False
        if self.p1:
            self.p1prot[p] = False
        if self.staged[p]:
            self.staged[p] = False
            self.stage_used -= 1
            self.resident[p] = False
            self.evict_cause[p] = 'bypass'
            self.copy_x[p] = None
            self.evkey[p] = INF
            return
        self._refresh([p])
        if (self.partition or self.ndev > 1) and any(q.active is None for q in self.lanes):
            self._kick()                 # a transfer may have been waiting for this slot

    def _run_hybrid(self, s, l):
        pos = s * L + l
        todo = list(self.gpu_now)
        while todo:
            ready = [p for p in todo if self.resident[p]]
            if not ready:
                self._stall_until_next(pos, 'w')
                continue
            p = ready[0]
            self._execute(s, l, p - l * X)
            todo.remove(p)
        if self.cpu_now:
            while self.cpu_ready != pos:
                self._stall_until_next(pos, 'c')

    def _link_free_est(self):
        t = self.now
        if self.active is not None:
            t = self.chunk_end
            if self.active.cls != 'act':
                t += (self.hw.chunks - self.active.done - 1) * self.hw.chunk_ms
        t += sum(1 for x in self.demand if x.state in ('queued', 'paused') and x.q == 'demand') * self.hw.xfer_ms
        return t

    def _assign(self, s, l, pages):
        """Hybrid: which needed experts run on the GPU and which on the CPU."""
        pos = s * L + l
        gpu, cpu = [], []
        link_free = self._link_free_est()
        busy_link = self.active is not None or self.mode == 'split'
        t_cpu = self.cpu_fixed + self.cpu_bytes / max(self.cpu_B - (self.cpu_steal if busy_link else 0.), .05 * self.cpu_B)
        cpu_end = self.now + self.t_act + self.cpu_dispatch
        for p in pages.tolist():
            if self.resident[p]:
                gpu.append(p)
                self.cnt['hit'] += 1
                continue
            x = self.inq[p]
            if self.mode in ('dynamic', 'split') and x is not None:
                if x.state == 'active':
                    eta = self.chunk_end + (self.hw.chunks - x.done - 1) * self.hw.chunk_ms
                elif x.state == 'paused':
                    eta = link_free + (self.hw.chunks - x.done) * self.hw.chunk_ms
                else:
                    eta = link_free + self.hw.xfer_ms
                if eta + self.hw.t_e <= cpu_end + t_cpu + self.t_act:
                    self.cnt['late_prefetch'] += 1
                    self.cnt['chose_wait'] += 1
                    x.cause = 'late_inflight' if x.state in ('active', 'paused') else 'late_unstarted'
                    x.cur_pos, x.stale = pos, False
                    if x.q != 'demand':
                        x.q = 'demand'
                        if x.state in ('queued', 'paused') and not self.fifo:
                            self.demand.append(x)
                    if x.state == 'queued':
                        link_free += self.hw.xfer_ms
                    gpu.append(p)
                    continue
            if self.mode == 'split' and x is None:
                if link_free + self.hw.xfer_ms + self.hw.t_e < cpu_end + t_cpu + self.t_act:
                    c = self.evict_cause[p]
                    cause = 'cold' if c is None else 'ev_' + c
                    self.cnt['miss_' + cause] += 1
                    self.cnt['chose_xfer'] += 1
                    x = self._enqueue(p, 'demand', pos, 0)
                    x.cause, x.cur_pos = cause, pos
                    link_free += self.hw.xfer_ms
                    gpu.append(p)
                    continue
            c = self.evict_cause[p]
            self.cnt['miss_' + ('cold' if c is None else 'ev_' + c)] += 1
            cpu.append(p)
            cpu_end += t_cpu
        return gpu, cpu

    def _dispatch_cpu(self, s, l, cpu):
        pos = s * L + l
        nt = self.r.ntok[s]
        for i, p in enumerate(cpu):
            self._use(s, p)
            self.cnt['cpu'] += 1
            fixed = self.cpu_fixed + ((self.t_act + self.cpu_dispatch) if i == 0 else 0.)
            if i == len(cpu) - 1 and self.act_path == 'zero_copy':
                fixed += self.t_ret
            if nt is not None:           # prefill: many tokens per expert -> FLOP-bound on the CPU
                flop = float(nt[l][p - l * X]) * E_FLOP      # 235B: * 2 * 3 * 4096 * 1536 (exact integers: same float)
                fixed += max(0., flop / (self.cpu_flops) - self.cpu_bytes / self.cpu_B)
            self.cpu_q.append([p, float(self.cpu_bytes), fixed, pos])
        self.cpu_pending += len(cpu)
        self._cpu_start(self.now)
        if self.mode == 'dynamic' and self.admit_rule != 'none':
            for p in cpu:
                x = self.inq[p]
                if (self.fix_admit and x is not None and x.cls == 'admit' and x.q != 'demand'
                        and x.tpos <= pos and x.state == 'queued'):
                    self._drop(x)            # a stale admit from the last token would swallow this one
                if self.inq[p] is None and not self.resident[p]:
                    self._enqueue(p, 'admit', pos + L, 0)

    def _run_experts(self, s, l):
        if self.hyb:
            return self._run_hybrid(s, l)
        pos = s * L + l
        need = [int(e) for e in self.r.needed[s][l]]
        done = set()
        if self.exe == 'fused':
            while not all(self.resident[l * X + e] for e in need):
                self._stall_until_next(pos)
            for e in need:
                self._execute(s, l, e)
            return
        if self.exe == 'id_order':
            for e in need:
                while not self.resident[l * X + e]:
                    self._stall_until_next(pos)
                self._execute(s, l, e)
            return
        while len(done) < len(need):
            ready = [e for e in need if e not in done and self.resident[l * X + e]]
            if not ready:
                self._stall_until_next(pos)
                continue
            e = ready[0]
            self._execute(s, l, e)
            done.add(e)

    # ───────────────────────── host decisions ─────────────────────────
    def _sees(self, s, l):
        pos = s * L + l
        self._dma_advance(self.now)
        if self.pf_track and s >= 1:
            fly = sum(1 for ln in self.lanes if ln.active is not None and ln.active.q != 'demand' and ln.active.cls != 'act')
            self.pfo_n.append(int(np.count_nonzero(self.pfo & self.resident)) + fly)
        self.cur_gated = True
        base_page = l * X
        self.passed_upto = l
        if self.hook is not None and s > 0:   # erd hook: this layer's routing is known now
            self.hook_pi, post = self.hook.layer_pass(s - 1, l, self.r.mask[s][l])
            self.pi_post[base_page:base_page + X] = post
        if self.policy in ('ls_cyc', 'lsx_lex'):
            self._refresh(np.arange(base_page, base_page + X))
        if self.policy in LSF_POL:          # this layer has run now: its pages not used in this step turn stale
            self._refresh(np.arange(base_page, base_page + X))
        if self.p3 and self.p3mode != 'hard':
            self._refresh(np.arange(base_page, base_page + X))
        elif self.p3:        # hard tiers: this layer's step-s predictions are spent once its routing is known
            idx = np.arange(base_page, base_page + X)
            self.p3pos[idx] = self.p3_j1[idx]
            self._refresh(idx)
        need = self.r.needed[s][l]
        pages = base_page + need
        self.locked[pages] = True
        self._refresh(pages)
        self.cpu_now = []
        if self.hyb:
            self.gpu_now, self.cpu_now = self._assign(s, l, pages)
            if self.cpu_now:
                cp = np.asarray(self.cpu_now, dtype=np.int64)
                self.locked[cp] = False           # not on the GPU: nothing to hold
                self._refresh(cp)
                self._dispatch_cpu(s, l, self.cpu_now)
        if self.pf_buf:
            for p in pages.tolist():
                if self.resident[p] and self.inbuf[p]:
                    self._admit_from_buffer(p, Xfer(-1, p, 'demand', pos, 0, self.now))
            for q in (np.flatnonzero(self.inbuf[base_page:base_page + X]) + base_page).tolist():
                if not self.locked[q] and self.inq[q] is None:
                    self.inbuf[q] = False
                    self.resident[q] = False
                    self.buf_used -= 1
                    self.copy_x[q] = None
                    self.cnt['buf_discard'] += 1
        for p in ([] if self.hyb else pages.tolist()):
            if self.resident[p]:
                self.cnt['hit'] += 1
                x = self.copy_x[p]
                if x is not None and x.cls != 'demand' and not x.used:
                    self.cnt['hit_prefetched'] += 1
                continue
            x = self.inq[p]
            if x is not None:        # prefetch queued or in flight: now it is demand
                self.cnt['late_prefetch'] += 1
                x.cause = ('late_inflight' if x.state in ('active', 'paused') else
                           'late_nvme' if x.state == 'wait_host' else 'late_unstarted')
                x.cur_pos, x.stale = pos, False
                if x.q != 'demand':
                    x.q = 'demand'
                    if x.state in ('queued', 'paused') and not self.fifo:
                        x.lane.demand.append(x)
                    elif x.state == 'wait_host':      # its NVMe read becomes demand too
                        y = self.nvq[p]
                        if y is not None and y.state == 'queued' and y.q != 'demand':
                            y.q = 'demand'
                            self.nvme_lane.demand.append(y)
                continue
            c = self.evict_cause[p]
            cause = 'cold' if c is None else 'ev_' + c
            self.cnt['miss_' + cause] += 1
            x = self._enqueue(p, 'demand', pos, 0)
            x.cause, x.cur_pos = cause, pos
        for ln in self.all_lanes:
            if len(ln.pf) > 64:
                ln.pf = [it for it in ln.pf if it[-1].state in ('queued', 'paused') and it[-1].q != 'demand']
                heapq.heapify(ln.pf)
        # stale prefetch: target already reached and not needed
        for x in list(self._pending_pf()):
            if x.tpos <= pos and x.q != 'demand':
                self._drop(x)
        if self.mode in ('cpu_all', 'static'):
            self._kick()
            return
        if self.p1:
            prot = np.flatnonzero(self.p1prot[base_page:base_page + X]) + base_page
            if prot.size:
                self.p1prot[prot] = False
                self._refresh(prot)
            self._p1_predict(s, l)
        if self.p3 and self.p3.get('window') and s > 0:
            self._p3_window(s, l)
        if self.lw and self.lw_pfk and s > 0:
            self._lw_window(s, l)
        self._kick()

    def _pending_pf(self):
        for ln in self.lanes:
            for item in ln.pf:
                x = item[-1]
                if x.state in ('queued', 'paused', 'active') and x.q != 'demand':
                    yield x
            if ln.active is not None and ln.active.q != 'demand':
                yield ln.active
        for x in list(self.waiting.values()):
            if x.state == 'wait_host' and x.q != 'demand':
                yield x

    def _p1_predict(self, s, l):
        c = self.p1
        targets = []
        for d in range(1, c['D'] + 1):
            if l + d >= L:
                break
            r = c['r1'] - c.get('dec', .05) * (d - 1)
            if l + d < c.get('early_layers', 2):
                r = min(r, c.get('early', .65))
            targets.append((s, l + d, r))
        if c.get('cross') and l == L - 1 and s + 1 < self.r.S and s >= 1:
            for lt in range(int(c['cross'])):
                targets.append((s + 1, lt, c.get('r_cross', .6)))
        for s_t, lt, r in targets:
            tpos = s_t * L + lt
            true = self.r.needed[s_t][lt]
            row = self.r.order[s_t][lt]
            # r_miss: recall on the experts that are NOT resident (the ones a prefetch would fetch);
            # real predictors miss rare experts more often than repeats (default: same as r)
            rm = r - c.get('miss_gap', 0.)
            thr = np.where(self.resident[lt * X + row], r, rm)
            kept = row[self.u1[s_t, lt, row] < thr]          # confidence order = trace rank
            if s_t == 0 and self.r.has_prefill:
                order = kept                                 # prefill: union, no false fill
            else:
                nfill = max(0, K - len(kept))
                sc = self.g1[s_t, lt].copy()
                sc[true] = -np.inf
                fill = np.argpartition(-sc, nfill)[:nfill] if nfill else np.zeros(0, np.int64)
                fill = fill[np.argsort(-sc[fill], kind='stable')]
                # optimistic: every correct prediction ranks above every false one;
                # 'random': the predictor's confidence does not separate right from wrong
                order = np.concatenate([kept, fill])
                if c.get('rank') == 'random' and len(order) > 1:
                    order = order[np.argsort(self.v1[s_t, lt, order], kind='stable')]
                elif c.get('rank') == 'score' and len(order) > 1:
                    # imperfect confidence: rank by rank_kappa x 1[right] + U(0,1); a wrong name outranks a
                    # given right one with probability (1 - rank_kappa)^2 / 2 (0.045 at the default 0.7)
                    conf = np.isin(order, true) * float(c.get('rank_kappa', .7)) + self.v1[s_t, lt, order]
                    order = order[np.argsort(-conf, kind='stable')]
                order = order[:int(c.get('k', K))]      # the k most confident names
            pages = lt * X + order
            # the newer prediction supersedes older ones for the same target layer
            newset = set(pages.tolist())
            old = np.flatnonzero(self.p1prot[lt * X:(lt + 1) * X]) + lt * X
            gone = [q for q in old.tolist() if q not in newset]
            if gone:
                self.p1prot[gone] = False
                self._refresh(gone)
            for x in list(self._pending_pf()):
                if x.cls == 'p1' and x.tpos == tpos and x.p not in newset:
                    self._drop(x)
            self.p1prot[pages] = True
            self.ls_pass[pages] = np.maximum(self.ls_pass[pages], s_t)      # Least-Stale: selected = current
            self._refresh(pages)
            budget = c.get('issue')              # None: every predicted miss; 0: protect only
            n = 0
            for rank, p in enumerate(pages.tolist()):
                if budget is not None and n >= budget:
                    break
                if not self.resident[p] and self.inq[p] is None:
                    self._enqueue(p, 'p1', tpos, rank)
                    n += 1

    def _p2_predict(self, s, l):
        """Pre-attention predictor: layer l's experts from layer l's input, available at ATTN(s,l)."""
        c = self.p2
        row = self.r.order[s][l]
        true = self.r.needed[s][l]
        kept = row[self.u2[s, l, row] < c['r']]
        nfill = max(0, c.get('k', K) - len(kept))
        sc = self.g2[s, l].copy()
        sc[true] = -np.inf
        fill = np.argpartition(-sc, nfill)[:nfill] if nfill else np.zeros(0, np.int64)
        fill = fill[np.argsort(-sc[fill], kind='stable')]
        pages = l * X + np.concatenate([kept, fill])
        if self.p1:                      # protected until SEES like a P1 prediction
            self.p1prot[pages] = True
            self._refresh(pages)
        budget, n = c.get('issue'), 0
        for rank, p in enumerate(pages.tolist()):
            if budget is not None and n >= budget:
                break
            if not self.resident[p] and self.inq[p] is None:
                self._enqueue(p, 'p2', s * L + l, rank)
                n += 1

    def _p3_window(self, s, l):
        """Long-range prefetch: P3's current-token predictions for layers l+1..l+W, lowest priority."""
        W = int(self.p3.get('window', 0))
        for lt in range(l + 1, min(L, l + 1 + W)):
            tp = s * L + lt
            pages = self._p3_pf_pages(s, lt)
            if pages is None:
                pages = np.flatnonzero(self.p3_j0[lt * X:(lt + 1) * X] == tp) + lt * X
            for rank, p in enumerate(pages.tolist()):
                if not self.resident[p] and self.inq[p] is None:
                    self._enqueue(p, 'p3', tp, rank)

    def _p3_pf_pages(self, s, lt):
        """pf_k: layer lt's ranked prefetch names for step s, else None. pf_n = copy budget: walk the names in
        confidence order and keep the first pf_n that are not resident (already requested ones count)."""
        if self.p3_pf is None or self.p3_pf_s != s:
            return None
        pages = self.p3_pf[lt] + lt * X
        if self.p3.get('pf_n') is None:
            return pages
        n, out = int(self.p3['pf_n']), []
        for p in pages.tolist():
            if len(out) >= n:
                break
            if not self.resident[p]:
                out.append(p)
        return np.asarray(out, dtype=np.int64)

    def _pass_layer(self, s, l):
        if self.p3:
            idx = np.arange(l * X, (l + 1) * X)
            self.p3pos[idx] = self.p3_j1[idx]
            self._refresh(idx)
        if self.hook is not None and s > 0:   # erd hook: every page of the passed layer takes its new pi
            idx = np.arange(l * X, (l + 1) * X)
            self.pi[idx] = self.hook_pi
            self.hook_pi = None
            if self.policy in ERD_FAM:        # _layer_start's key with d0 = L (this layer), as _use sets it
                pi = np.maximum(self.pi[idx], 1e-3)
                e = L + L * (1 - pi) / pi
                self.base[idx] = BASE_MAX - np.minimum(e * 100, BASE_MAX).astype(np.int64)
            self._refresh(idx)

    def _p3_predict(self, s):
        """Predictions for steps s..s+h-1, available at the start of step s-1's t_head."""
        c = self.p3
        h, k3 = c['h'], c.get('k', K)
        j0 = np.full((L, X), NEVER, dtype=np.int64)
        bits = np.zeros((L, X), dtype=np.int64)
        if c.get('src') == 'ewma':      # the same 8 per layer for every target token
            top = np.argsort(-(self.ew + self.ew_tie), axis=1, kind='stable')[:, :k3]
            fixed = np.zeros((L, X), dtype=bool)
            np.put_along_axis(fixed, top, True, axis=1)
        j1 = np.full((L, X), NEVER, dtype=np.int64)
        lay = np.arange(L)[:, None]
        for j in range(h - 1, -1, -1):
            sj = s + j
            if sj >= self.r.S:
                continue
            if c.get('src') == 'ewma':
                pred = fixed
            elif c.get('src') == 'score':
                kj = float(c['kappa']) * float(c.get('gamma_k', 1.)) ** j
                pred = score_names(self.ew + self.ew_tie, self.r.mask[sj], self.g5[sj], kj, float(c.get('sigma', .15)), k3)
                if j == 0 and c.get('pf_k'):
                    # the same scores, ranked: prefetch takes the top pf_k (SeqMoE: k' = k + 3) in confidence order
                    sc = self.ew + self.ew_tie + kj * self.r.mask[sj] + float(c.get('sigma', .15)) * self.g5[sj]
                    self.p3_pf, self.p3_pf_s = np.argsort(-sc, axis=1, kind='stable')[:, :int(c['pf_k'])], sj
            else:
                true = self.r.mask[sj]
                kept = true & (self.u3[sj] < self.rho_j[j])
                nfill = np.maximum(0, k3 - kept.sum(1))
                sc = np.where(true, -np.inf, self.g3[sj])
                order = np.argsort(-sc, axis=1)
                rank = np.empty_like(order)
                np.put_along_axis(rank, order, np.arange(X)[None, :].repeat(L, 0), axis=1)
                pred = kept | (rank < nfill[:, None])
            bits |= pred.astype(np.int64) << j
            if j == 0 and s >= 1:     # realized accuracy, for reporting only (no decision reads it)
                tr = self.r.mask[sj]
                self.cnt['p3_true0'] += int(tr.sum())
                self.cnt['p3_hit0'] += int((pred & tr).sum())
                if s >= 2:
                    nv = tr & ~self.r.mask[s - 1]
                    self.cnt['p3_nov_true0'] += int(nv.sum())
                    self.cnt['p3_nov_hit0'] += int((pred & nv).sum())
            posj = sj * L + lay
            j0 = np.where(pred, posj, j0)
            if j >= 1:
                j1 = np.where(pred, posj, j1)
        self.p3_j0[:] = j0.ravel()
        self.p3_j1[:] = j1.ravel()
        self.p3_bits[:] = bits.ravel()
        self.p3_s = s
        if s < self.r.S:
            self.cnt['p3_named_h'] += int((bits > 0).sum())
            self.cnt['p3_preds'] += 1
        self.p3pos[:] = self.p3_j0
        if c.get('prefetch', 0) and s < self.r.S:
            nl = int(c['prefetch'])
            for lt in range(nl):
                pages = self._p3_pf_pages(s, lt)
                if pages is None:
                    pages = np.flatnonzero(self.p3_j0[lt * X:(lt + 1) * X] == s * L + lt) + lt * X
                for rank, p in enumerate(pages.tolist()):
                    if not self.resident[p] and self.inq[p] is None:
                        self._enqueue(p, 'p3', s * L + lt, rank)

    # ───────────────────────── steps ─────────────────────────
    def _layer_start(self, l):
        """erd: E[next use] = d0 + L*(1-pi)/pi layers, d0 = layers until this page's layer
        comes round again (L for the current layer). layerdist: the same with pi fixed.
        lsx_e: erd's E inside LS's class (_prim_of); lsx_pi: the same with d0 = L for every page; lsx_lex / lsx_tok:
        d0 = L as lsx_pi (lsx_lex takes its layer order from ls_cyc's w in _prim_of; lsx_tok has none)."""
        d0 = (self.layer_of - l) % L
        d0[d0 == 0] = L
        if self.win:     # P(used at least once within the next `win` layers); outside: 0 -> LRU
            n = np.where(d0 < self.win, (self.win - 1 - d0) // L + 1, 0)
            pr = 1 - (1 - np.clip(self.pi, 0, 1)) ** n
            self.base[:] = (pr * 1e9).astype(np.int64)
            self._refresh_all()
            return
        if self.policy in LSX_D0L:      # lsx_pi: the token axis only (d0 = L for every page; LS gives the layer axis)
            d0[:] = L
        pi = np.maximum(self.pi, 1e-3)
        e = d0 + L * (1 - pi) / pi
        self.base[:] = BASE_MAX - np.minimum(e * 100, BASE_MAX).astype(np.int64)
        self._refresh_all()

    def _new_step_state(self, s):
        """Statistics and P3 predictions for step s (called at the start of s-1's t_head)."""
        if (self.policy in ERD_FAM or self.win) and s >= 1:
            self.pi[:], self.pi_post[:] = self.stats_model.pi(s - 1)
        elif self.pi_src is not None and s >= 1:     # lw_prior (keys refreshed at the next layer start's renaming)
            self.pi[:], self.pi_post[:] = self.pi_src.pi(s - 1)
        changed = False
        if self.stats_model is not None and s >= 1 and not self.positional:
            self.base[:], self.base_post[:] = self.stats_model.scores(s - 1)
            changed = True
        if self.p3 and s >= 1 and not self.lw:
            self._p3_predict(s)
            changed = True
        if changed:
            self._refresh_all()

    def _step(self, s):
        self.cur_step = s
        t0 = self.now
        acc0 = dict(self.acc)
        n_x0 = self.xid
        if self.step_log:
            if s == 1:
                self._snap_r0()
            cnt0, nl0 = dict(self.cnt), len(self.links)
        prefill = s == 0
        ntok = self.r.prompt_len if prefill else 1
        for l in range(L):
            self.cur_pos = s * L + l
            self.cur_gated = False
            self.passed_upto = l - 1
            if self.ndev > 1 and (l > 0 or s > 0) and \
                    self.dev_of_layer[l] != self.dev_of_layer[l - 1 if l > 0 else L - 1]:
                self._busy(self.hop_ms, 'host')       # activations to the next GPU (P2P / via host)
            if self.positional:
                self._layer_start(l)
            elif self.policy in LS_POL or self.bel_h:
                self._refresh_all()                # new pass / new position (belady_h: the horizon moves)
            if self.lw and not prefill:
                self._lw_update(s, l)
            dur = self.hw.t_ne + (self.hw.ne_tok * ntok if prefill else self.hw.ne_tok * (getattr(self.r, 'batch', 1) - 1))
            if self.p2 and not prefill:
                self._p2_predict(s, l)
                self._kick()
            self._busy(dur, 'ne', l)
            self._host_wait()
            self._sees(s, l)
            self._run_experts(s, l)
            self._pass_layer(s, l)
        if self.stats_model is not None and s >= 1:
            self.stats_model.touch(s - 1, self.step_used)
        if self.p3 and self.p3.get('src') in ('ewma', 'score') and s >= 1:
            self.ew = float(self.p3.get('ew_a', .7)) * self.ew + self.step_used.reshape(L, X)
        self.step_used[:] = False
        self._new_step_state(s + 1)
        self._kick()
        self._busy(self.hw.t_head, 'head')
        row = dict(step=s, ms=self.now - t0, stall=self.acc['stall'] - acc0['stall'], issued=self.xid - n_x0)
        if self.step_log:
            row.update(self._step_extra(s, cnt0, nl0))
        self.step_rows.append(row)

    def _snap_r0(self):
        """step_log: the cache decode starts with (start of step 1) and the copy that brought each page in."""
        self.r0_pages = np.flatnonzero(self.resident & ~self.staged & ~self.inbuf)
        self.r0_ids = [id(self.copy_x[p]) for p in self.r0_pages.tolist()]

    def _step_extra(self, s, cnt0, nl0):
        """step_log: counters of step s (reads state only)."""
        d = dict(hit=self.cnt['hit'] - cnt0['hit'], evictions=self.cnt['evictions'] - cnt0['evictions'],
                 miss=sum(self.cnt[k] - cnt0[k] for k in self.cnt if k.startswith('miss_')),
                 late=self.cnt['late_prefetch'] - cnt0['late_prefetch'],
                 copies=sum(1 for z in self.links[nl0:] if z[2].cls != 'act'))
        if self.r0_pages is not None:
            p0 = self.r0_pages
            # still the copy decode started with (an evicted page loses its copy_x; a reload is a new Xfer)
            alive = np.fromiter((bool(self.resident[p]) and id(self.copy_x[p]) == i
                                 for p, i in zip(p0.tolist(), self.r0_ids)), dtype=bool, count=p0.size)
            d['res0'] = int(alive.sum())
            # pages of that cache used in step s and still that copy at the step end (a page used and then evicted
            # inside the same step is not counted)
            d['use0'] = int((alive & self.r.mask[s].ravel()[p0]).sum())
        return d

    def run(self):
        self.cur_step = -1
        if self.policy in ERD_FAM or self.win:
            self.pi[:], self.pi_post[:] = self.stats_model.pi(-1)
        elif self.stats_model is not None:
            self.base[:], self.base_post[:] = self.stats_model.scores(-1)
            self._refresh_all()
        if self.pi_src is not None:
            self.pi[:], self.pi_post[:] = self.pi_src.pi(-1)
            self._refresh_all()
        if self.r.has_prefill:
            self._step(0)
        else:
            self._new_step_state(1)
            self._kick()
        t_prefill = self.now
        acc_pre = dict(self.acc)
        cnt_pre = dict(self.cnt)
        n_links_pre = len(self.links)
        self.layer_stall_pre = self.layer_stall.copy()
        for s in range(1, self.r.S):
            self._step(s)
        # a queued prefetch at the end is never issued; an active one does not delay the request
        return self._report(t_prefill, acc_pre, cnt_pre, n_links_pre)

    # ───────────────────────── accounting ─────────────────────────
    def _report(self, t_pre, acc_pre, cnt_pre, n_links_pre):
        end = self.now
        tot = sum(self.acc.values())
        assert abs(end - tot) < 1e-6 * max(1., end), (end, tot)
        # outcome of each prefetch copy: used before eviction / end, or not
        dec = {k: self.acc[k] - acc_pre[k] for k in self.acc}
        cnt = {k: self.cnt[k] - cnt_pre[k] for k in self.cnt}
        # stall decomposition by what the H2D lane was carrying during the stall
        cats = {}
        links = sorted(self.links, key=lambda z: z[0])
        stalls = [z for z in self.stalls if z[0] >= t_pre - 1e-9]
        cpu_log = sorted(self.cpu_log)
        acts = [z for z in links if z[2].cls == 'act']          # already sorted by start
        ci = ai = 0
        for a, b, pos, kind in stalls:                          # stalls are in time order
            if kind != 'c':
                continue
            # waiting for the CPU part: CPU computing, then the result copy (maybe behind a weight copy)
            while ci < len(cpu_log) and cpu_log[ci][1] <= a + 1e-12:
                ci += 1
            cov, k = 0., ci
            while k < len(cpu_log) and cpu_log[k][0] < b - 1e-12:
                cov += max(0., min(b, cpu_log[k][1]) - max(a, cpu_log[k][0]))
                k += 1
            while ai < len(acts) and acts[ai][1] <= a + 1e-12:
                ai += 1
            own, k = 0., ai
            while k < len(acts) and acts[k][0] < b - 1e-12:
                if acts[k][2].tpos == pos:
                    own += max(0., min(b, acts[k][1]) - max(a, acts[k][0]))
                k += 1
            cats['cpu_compute'] = cats.get('cpu_compute', 0.) + cov
            cats['act_return'] = cats.get('act_return', 0.) + own
            rest = (b - a) - cov - own
            if rest > 1e-12:
                cats['act_behind_copy'] = cats.get('act_behind_copy', 0.) + rest
        j = 0
        single = self.ndev == 1 and self.nvme_lane is None
        for a, b, pos, kind in (stalls if single else ()):
            if kind == 'c':
                continue
            while j < len(links) and links[j][1] <= a + 1e-12:
                j += 1
            k = j
            covered = 0.
            while k < len(links) and links[k][0] < b - 1e-12:
                s0, s1, x = links[k]
                ov = min(b, s1) - max(a, s0)
                if ov > 0:
                    if x.cur_pos == pos:
                        c = 'on_miss_' + (x.cause or 'unknown')
                    else:
                        c = 'behind_' + x.cls + ('_used' if x.used else '_wasted')
                    cats[c] = cats.get(c, 0.) + ov
                    covered += ov
                k += 1
            if b - a - covered > 1e-9:
                cats['link_idle'] = cats.get('link_idle', 0.) + (b - a - covered)
        if not single:     # several lanes: what the stalled layer's own GPU lane (and NVMe) was doing
            per = {d: [z for z in links if z[2].lane is not None and z[2].lane.dev == d] for d in range(self.ndev)}
            ptr = dict.fromkeys(range(self.ndev), 0)
            nvl = sorted(self.nvme_links, key=lambda z: z[0]) if self.nvme_lane is not None else []
            nj = 0
            for a, b, pos, kind in stalls:        # stalls and each lane's links are in time order
                if kind == 'n':
                    cats['nvme_wait'] = cats.get('nvme_wait', 0.) + (b - a)
                    continue
                d = int(self.dev_of_layer[pos % L])
                lk = per[d]
                j = ptr[d]
                while j < len(lk) and lk[j][1] <= a + 1e-12:
                    j += 1
                ptr[d] = j
                covered, k = 0., j
                while k < len(lk) and lk[k][0] < b - 1e-12:
                    s0, s1, x = lk[k]
                    ov = min(b, s1) - max(a, s0)
                    if ov > 0:
                        c = ('on_miss_' + (x.cause or 'unknown')) if x.cur_pos == pos else                             ('behind_' + x.cls + ('_used' if x.used else '_wasted'))
                        cats[c] = cats.get(c, 0.) + ov
                        covered += ov
                    k += 1
                rest = (b - a) - covered
                if rest > 1e-9:
                    while nj < len(nvl) and nvl[nj][1] <= a + 1e-12:
                        nj += 1
                    nv, k = 0., nj
                    while k < len(nvl) and nvl[k][0] < b - 1e-12:
                        nv += max(0., min(b, nvl[k][1]) - max(a, nvl[k][0]))
                        k += 1
                    nv = min(nv, rest)
                    if nv > 0:
                        cats['nvme_wait'] = cats.get('nvme_wait', 0.) + nv
                    if rest - nv > 1e-9:
                        cats['link_idle'] = cats.get('link_idle', 0.) + (rest - nv)
        assert abs(sum(cats.values()) - dec['stall']) < 1e-6 * max(1., dec['stall']) + 1e-6, (cats, dec['stall'])
        assert abs((self.layer_stall - self.layer_stall_pre).sum() - dec['stall']) < 1e-6 * max(1., dec['stall']) + 1e-6
        busy_dec = sum(max(0., min(s1, end) - max(s0, t_pre)) for s0, s1, _ in self.links)
        busy_pre = sum(max(0., min(s1, t_pre) - s0) for s0, s1, _ in self.links)
        busy_all = sum(max(0., min(s1, end) - s0) for s0, s1, _ in self.links)
        assert busy_all <= end * self.ndev + 1e-6
        xs = [x for x in self.xfers if x.t_start is not None and x.t_start >= t_pre - 1e-12]
        xf = dict(total=sum(x.cls != 'act' for x in xs), act=sum(x.cls == 'act' for x in xs))
        for cls in ('demand', 'p1', 'p2', 'p3', 'admit'):
            sel = [x for x in xs if x.cls == cls]
            xf[cls] = len(sel)
            if cls != 'demand':
                # speculative = still a prefetch when it took the lane; the rest had become demand
                xf[cls + '_spec'] = sum(x.start_q != 'demand' for x in sel)
                xf[cls + '_spec_used'] = sum(x.used for x in sel if x.start_q != 'demand')
                xf[cls + '_used'] = sum(x.used for x in sel)
                xf[cls + '_late'] = sum(x.cause in ('late_inflight', 'late_unstarted') for x in sel)
        T = self.r.S - 1
        comp_dec = dec['ne'] + dec['exp'] + dec['head'] + dec['host']
        nv_busy = (sum(max(0., min(s1, end) - max(s0, t_pre)) for s0, s1, _ in self.nvme_links)
                   if self.nvme_lane is not None else 0.)
        if single:
            lane_busy, hidden = [busy_dec], busy_dec - dec['stall']
        else:
            sts = [(a, b) for a, b, _, _ in stalls]
            lane_busy, hidden = [], 0.
            for d in range(self.ndev):
                lk = [(max(s0, t_pre), min(s1, end)) for s0, s1, x in links
                      if x.lane is not None and x.lane.dev == d and s1 > t_pre]
                bd = sum(b - a for a, b in lk if b > a)
                ov, i = 0., 0
                for a, b in lk:                   # busy time of this lane that overlapped a GPU stall
                    while i < len(sts) and sts[i][1] <= a:
                        i += 1
                    k = i
                    while k < len(sts) and sts[k][0] < b:
                        ov += max(0., min(b, sts[k][1]) - max(a, sts[k][0]))
                        k += 1
                lane_busy.append(bd)
                hidden += bd - ov
        floor = max(comp_dec, max(lane_busy), nv_busy)   # the busiest resource, perfectly overlapped
        return dict(
            floor_ms=floor, timing_headroom_ms=(end - t_pre) - floor, compute_decode_ms=comp_dec,
            ttft_ms=t_pre, decode_ms=end - t_pre, e2e_ms=end, tokens=T,
            tpot_ms=(end - t_pre) / max(T, 1),
            decode=dict(dec), counts=cnt, stall_by=cats, transfers=xf,
            dma_busy_decode_ms=busy_dec, dma_util_decode=busy_dec / max((end - t_pre) * self.ndev, 1e-9),
            n_gpus=self.ndev,
            nvme_busy_decode_ms=nv_busy,
            hidden_xfer_ms=hidden, dma_busy_by_lane=lane_busy,
            prefill=dict(ms=t_pre, transfers=sum(1 for x in self.xfers if x.t_start is not None and x.t_start < t_pre - 1e-12),
                         dma_busy_ms=busy_pre, **{k: acc_pre[k] for k in acc_pre}),
            layer_stall_ms=(self.layer_stall - self.layer_stall_pre).tolist(),
            cpu_busy_decode_ms=sum(max(0., min(c1, end) - max(c0, t_pre)) for c0, c1, _ in self.cpu_log),
            steps=self.step_rows, **self._pf_occ())

    def _pf_occ(self):
        if not self.pf_track or not self.pfo_n:
            return {}
        a = np.asarray(self.pfo_n)
        return dict(pf_occ=dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)), p99=float(np.percentile(a, 99)),
                                max=int(a.max()), n=int(a.size)))


def cpu_hybrid(req, hw, cap, pop_global, dram_gbs, t_act=.030, cpu_fixed=.005):
    """Static hybrid (Fiddler/KTransformers style): the `cap` most popular experts live
    on the GPU; every other expert is computed on the CPU from host DRAM. Decode only."""
    top = np.argsort(-pop_global, kind='stable')[:cap]
    on_gpu = np.zeros(P, dtype=bool)
    on_gpu[top] = True
    t_cpu = E_BYTES / (dram_gbs * 1e6) + cpu_fixed
    total, cpu_n = 0., 0
    for s in range(1, req.S):
        for l in range(L):
            pages = l * X + req.needed[s][l]
            g = on_gpu[pages]
            n_hit, n_miss = int(g.sum()), int((~g).sum())
            moe = max(n_hit * hw.t_e, (n_miss * t_cpu + t_act) if n_miss else 0.)
            total += hw.t_ne + hw.d_rev + moe
            cpu_n += n_miss
        total += hw.t_head
    T = req.S - 1
    return dict(decode_ms=total, tpot_ms=total / T, cpu_experts_per_token=cpu_n / T, t_cpu_ms=t_cpu)
