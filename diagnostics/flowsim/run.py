# -*- coding: utf-8 -*-
"""Run flowsim configurations over validation requests.

  python -m diagnostics.flowsim.run --grid main --out diagnostics/flowsim/out/main.jsonl --workers 14
"""
import argparse
import re
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from diagnostics.flowsim.engine import Sim, Request, BatchRequest, HW, hw_for, cpu_hybrid, L, X, P, AGE_MAX
from diagnostics.flowsim.engine import LSX_POL           # 2026-10-14 (grid lsx2): ('lsx_pi', 'lsx_e')
from diagnostics.flowsim.engine import LSF_POL           # 2026-10-15 (grid lsfix, extra_grids.py): ('lsf_pl',)
from diagnostics.flowsim import p3cal
from diagnostics.flowsim.stats import Stats, prior_q, load_model

SRC = Path(os.environ.get('RLMOE_SRC', ROOT / 'diagnostics/persistent-cache-20260913/routes.npz'))
# v2 (default): stratified sets with real prompts (build_routes.py); v1: the 32+32 set of the first sweeps
DATA = os.environ.get('FLOW_DATA', 'v2')
SRC2 = ROOT / 'diagnostics/flowsim/data/routes_v2.npz'
WM = Path(os.environ.get('RLMOE_WM', ROOT / 'diagnostics/flowsim/wm_causal.json'))
K_SEL = int(os.environ.get('FLOW_K', 4))     # chosen on calibration hold-out requests 24..31 (select_k)
G = {}
# worker start method: fork after the parent has run a pool (its feeder threads) can hand the children a
# held lock and blocked workers. forkserver on Linux; spawn elsewhere.
MP = multiprocessing.get_context('forkserver') if sys.platform.startswith('linux') else None
SPLITS = dict(validation='val', calibration='cal', hold='hold', validation2='val2')
# 2026-10-14: val3 (data/routes_v3.npz, build_routes --v3; the PbC confirmatory set), loaded by init() when present
SPLITS['validation3'] = 'val3'
SRC3 = ROOT / 'diagnostics/flowsim/data/routes_v3.npz'
# 2026-11-14 (ctxs.py, job 70): split 'ctxs' = pbct test requests chosen by
# `ctxs split`, loaded by init() only when env CTXS_ROUTES names that file (unset: nothing changes)
SPLITS['ctxs'] = 'ctxs'
# 2026-10-17 (model selection): a second model by env FLOWSIM_MODEL (model_cfg). Unset = Qwen3-235B and
# every line above stays as it was; the 30B branch reads data/m30/routes_m30.npz (keys cal, hold, val; no val2 / val3) and
# writes its caches under out/m30. A 30B row carries model 'qwen30b' and run_one refuses a row of the other model.
from diagnostics.flowsim import model_cfg as MC
if not MC.IS_DEFAULT:
    assert DATA == 'v2', f'{MC.MODEL}: FLOW_DATA must be v2'
    SRC2, SRC3 = MC.PATHS['routes'], MC.PATHS['routes3']
K_TOP = 8
# code-change tags: a config whose engine semantics changed gets a tag in its cfg, so skip-done (keyed on
# the whole cfg) reruns it and the new record supersedes the old one (analysis: the last record wins)
CODE_TAGS = dict(alloc_v=3, warm_v=2, age_v=2, hard_v=2, ev_v=2, p1k_v=2, pfn_v=2)
HOSTS = {   # host memory classes for CPU/GPU hybrid: B = effective CPU expert-read GB/s, B_peak = total DRAM GB/s
    'desk2dpc': dict(B=45., B_peak=70.),     # AM5 / LGA1851, 4 DIMMs (2 per channel) for 192-256 GB, DDR5 ~4800
    'deskfast': dict(B=55., B_peak=85.),     # the same with tuned 2DPC DDR5 ~5600 (upper end of a desktop)
    'hedt4ch': dict(B=100., B_peak=160.),    # Threadripper 7000 / Xeon W 4-channel DDR5
    'ws8ch': dict(B=180., B_peak=300.),      # Threadripper PRO / Xeon W / EPYC single socket, 8+ channels
    # two sockets, experts NUMA-local and each layer's CPU experts split over both sockets: modelled as one
    # CPU with 2 x node bandwidth x 0.85 (per-layer split imbalance) - an approximation, not two CPU lanes
    'dual8ch': dict(B=306., B_peak=600.),                    # NUMA-aware (KTransformers-class placement)
    'dual8ch_obl': dict(B=210., B_peak=600., dispatch=.035),  # NUMA-oblivious: remote reads, cross-socket sync
}


def init():
    MC.check_env()                  # 2026-10-17 (M30): the environment names the model this process imported
    if DATA == 'v2':
        z = np.load(SRC2)
        for k in ('val', 'cal', 'hold', 'val2'):
            if k in z.files:
                G[k], G[k + '_prompt'] = z[k], z[k + '_prompt']
        if SRC3.exists():
            z3 = np.load(SRC3)
            G['val3'], G['val3_prompt'] = z3['val3'], z3['val3_prompt']
        if os.environ.get('CTXS_ROUTES'):       # 2026-11-14 (ctxs): the 'ctxs' split, only when named
            with np.load(os.environ['CTXS_ROUTES']) as z4:
                G['ctxs'], G['ctxs_prompt'] = z4['ctxs'], z4['ctxs_prompt']
                G['ctxs_meta'] = json.loads(str(z4['ctxs_meta']))
    else:
        z = np.load(SRC)
        G['val'], G['cal'] = z['validation'], z['calibration']
    G['q'] = prior_q(G['cal'])
    pop = np.zeros((L, X))
    for l in range(L):
        pop[l] = np.bincount(G['cal'][:, :, l].ravel().astype(np.int64), minlength=X) + 1.
    G['pop'] = pop / pop.sum(1, keepdims=True)
    G['wm'] = {k: load_model(WM, k)[0] for k in (1, 2, 4, 8, 16)}
    # v1: hazard from calibration requests 0..23 (24..31 are the hold-out); v2: all of cal (hold is separate)
    hc = G['cal'] if DATA == 'v2' else G['cal'][:24]
    hf = ROOT / f'diagnostics/flowsim/out/hazard_{DATA}_v3.npz'  # cached: 4 tables take ~35 s
    if not MC.IS_DEFAULT:           # 2026-10-17 (M30): the model's own table (out/m30/hazard_v2_v3.npz); never the 235B file
        hf = MC.PATHS['hazard']
    if hf.exists():
        z = np.load(hf)
        G['hz'] = {n: dict(table=z[f'hz{n}'], cls=z[f'cls{n}']) for n in (1, 4)}
        if DATA == 'v2':
            G['hz_p'] = {n: dict(table=z[f'hzp{n}'], cls=z[f'cls{n}']) for n in (1, 4)}
    else:
        G['hz'] = {n: hazard_table(hc, prior_q(hc), n) for n in (1, 4)}
        arr = {f'hz{n}': G['hz'][n]['table'] for n in (1, 4)}
        arr.update({f'cls{n}': G['hz'][n]['cls'] for n in (1, 4)})
        if DATA == 'v2':
            G['hz_p'] = {n: hazard_table(hc, prior_q(hc), n, prompts=G['cal_prompt']) for n in (1, 4)}
            arr.update({f'hzp{n}': G['hz_p'][n]['table'] for n in (1, 4)})
        if MC.IS_DEFAULT:
            np.savez(hf, **arr)
        else:                       # 2026-10-17 (M30): written whole, then renamed (workers may start together)
            hf.parent.mkdir(parents=True, exist_ok=True)
            tmp = hf.with_name(f'{hf.stem}.tmp{os.getpid()}.npz')
            np.savez(tmp, **arr)
            os.replace(tmp, hf)
    assert all(G['hz'][n]['cls'].shape == (P,) for n in (1, 4)), ('hazard table of another model', hf)   # 2026-10-17
    G['p3cal'] = p3cal.load_cache()
    G['lcap'] = {}


CS_MISS = tuple(range(1, 25)) + tuple(range(26, 65, 2)) + tuple(range(68, 129, 4))


def _miss_job(job):
    """Per-layer decode demand loads of one calibration request with every layer given c slots."""
    c, i = job
    sim = Sim(make_request(i, 128, split='calibration'), HW(), c * L, 'lru', partition=True, lcap=[c] * L,
              pop=G['pop'], seed=i)
    sim.run()
    xs = {id(x): x for _, _, x in sim.links if x.cls != 'act' and x.tpos >= L}
    lay = np.array([x.p // X for x in xs.values()], dtype=np.int64)
    return c, np.bincount(lay, minlength=L)


def layer_miss(workers=1):
    """miss[l, c] = decode demand loads of layer l's own LRU pool with c slots, measured with the engine
    itself (16 calibration requests, uniform pools of c on a grid of c, linear in between; per-layer
    pools do not share contents, so one run gives all 94 layers). Cached: out/layer_miss_v3_<data>.npy."""
    f = ROOT / 'diagnostics/flowsim/out' / f'layer_miss_v3_{DATA}.npy'
    if not MC.IS_DEFAULT:           # 2026-10-17 (M30): the model's own table under out/m30
        f = MC.PATHS['layer_miss']
        f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        return np.load(f)
    jobs = [(c, i) for c in CS_MISS for i in range(16)]
    acc = {c: np.zeros(L) for c in CS_MISS}
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=MP, initializer=init) as pool:
            for c, v in pool.map(_miss_job, jobs, chunksize=4):
                acc[c] += v
    else:
        for j in jobs:
            c, v = _miss_job(j)
            acc[c] += v
    xs = np.array(CS_MISS, dtype=float)
    miss = np.full((L, X + 1), np.inf)
    for l in range(L):
        miss[l, 1:] = np.interp(np.arange(1, X + 1), xs, np.array([acc[c][l] for c in CS_MISS]))
    np.save(f, miss)
    return miss


def layer_alloc(cap):
    """Non-uniform per-layer pools: exact DP (knapsack, as in AdapMoE) minimizing the engine-measured
    calibration misses; every layer gets at least min(8, cap // L) slots (a token's working set)."""
    if cap in G['lcap']:
        return G['lcap'][cap]
    miss = layer_miss()
    cmin = min(K_TOP, cap // L)
    big = 1e18
    dp = np.full(cap + 1, big)
    dp[0] = 0.
    choice = np.zeros((L, cap + 1), dtype=np.int16)
    for l in range(L):
        new = np.full(cap + 1, big)
        arg = np.zeros(cap + 1, dtype=np.int16)
        for c in range(cmin, min(X, cap) + 1):
            cand = np.full(cap + 1, big)
            cand[c:] = dp[:cap + 1 - c] + miss[l, c]
            better = cand < new
            new[better] = cand[better]
            arg[better] = c
        dp, choice[l] = new, arg
    assert dp[cap] < big, cap
    lc, tot = [], cap
    for l in reversed(range(L)):
        c = int(choice[l, tot])
        lc.append(c)
        tot -= c
    lc = lc[::-1]
    uni = [cap // L + (l < cap % L) for l in range(L)]
    assert sum(lc) == cap and min(lc) >= cmin
    assert sum(miss[l, c] for l, c in enumerate(lc)) <= sum(miss[l, c] for l, c in enumerate(uni)) + 1e-6
    G['lcap'][cap] = lc
    return lc


class ConstPi:
    """2026-10-16 (grid lsfix, design review 2): pi source 'const' of engine lsf_pl (cfg pi='const'): pi = 0.5 for every
    page at every token, so erd's E = d0 + L exactly and lsf_pl orders each class by layer distance, then LRU stamp:
    SpecMD's ls_cyc with only its class bit replaced by the per-layer pass (no reuse statistics inside the class).
    Reachable only through lsf_pl rows (make_stats); nothing else changes."""
    per_layer = False
    PI = .5

    def __init__(self):
        self.mode, self.q, self.model, self.fb = 'const', None, None, None

    def pi(self, t):
        return np.full(P, self.PI), np.full(P, self.PI)

    def touch(self, t, used):
        pass


def make_stats(base, cfg, i=None, req=None):
    if not MC.IS_DEFAULT:           # 2026-10-17 (M30_DESIGN 1.3): rows this model has no fitted statistics for stop here
        assert not (base in ('erd', 'learned', 'rate') or base.startswith('pwin')), \
            (MC.MODEL, base, 'the shipped frequency weights (wm_causal.json) are fitted on Qwen3-235B')
        if base in PASS_STATS or base in PASS_STATS_X:
            from diagnostics.flowsim import pbc_erd
            assert MC.MODEL in getattr(pbc_erd, 'MODELS_READY', ()), \
                (MC.MODEL, base, "pbc_erd has no tables / models for this model yet (M30_DESIGN 5.2, stage 'stats')")
    if _is_r2(base):                # 2026-10-18 (second review E3 / E5): refit statistics (review2_stats.py)
        from diagnostics.flowsim import review2_stats
        return review2_stats.pass_stats(base, cfg, i, req)
    if base in REVIEW_PI:           # 2026-10-17 (external review E3b): SeqMoE-style score from the GRU (seq_gru.py)
        from diagnostics.flowsim import seq_gru
        return seq_gru.pass_stats(base, cfg, i, req)
    if base.startswith('erdbel_h'):  # 2026-10-17 (external review E1): engine erdbel_h<D>, erd's pi from cfg['pi']
        assert cfg.get('pi') in ('erd',) + PASS_STATS + PASS_STATS_X, ('erdbel: pi source', cfg.get('pi'))
        return make_stats(cfg['pi'], cfg, i, req)
    if base in ('lfu', 'lfu1'):      # 2026-10-17 (external review E3a): engine LFU_POL, no statistics model
        return None
    if base in LSX_POL:             # 2026-10-14 (grid lsx2): LS class + erd's pi from cfg['pi'] ('erd' or a PASS_STATS name)
        assert cfg.get('pi') in ('erd',) + PASS_STATS + REVIEW_PI, ('lsx: pi source', cfg.get('pi'))   # + REVIEW_PI 10-17
        return make_stats(cfg['pi'], cfg, i, req)
    if base in LSF_POL:             # 2026-10-15 (grid lsfix): per-layer-pass LS class + erd's pi from cfg['pi']
        assert cfg.get('pi') in ('erd', 'const') + PASS_STATS + PASS_STATS_X, ('lsf: pi source', cfg.get('pi'))
        if cfg['pi'] == 'const':    # 2026-10-16: no statistics inside the class (ConstPi)
            return ConstPi()
        return make_stats(cfg['pi'], cfg, i, req)
    if base in PASS_STATS or base in PASS_STATS_X:   # 2026-10-14: per-layer erd hook (needs the request: its pi table)
        return pass_stats(base, cfg, i, req)
    if base in ('lru', 'belady', 'belady_tok', 'belady_tokr', 'layerdist', 'ls_lo', 'ls_hi', 'ls_cyc', 'ls_t', 'ls_age') \
            or base.startswith('belady_h'):
        return None
    if base == 'erd' or base.startswith('pwin'):
        return Stats('learned', G['q'], G['wm'][1])
    return Stats(base, G['q'], G['wm'][cfg.get('k', K_SEL)] if base == 'learned' else None)


# Stats names whose erd key takes per-layer pi from the trace test's fitted
# models (pbc_erd.pi_table -> stats.PassStats; engine policy erd): erdL = B3L (erd's features refit on F at the natural
# rate), erd-b1lp = B1L+, erd-pbcp = pbc-P, erd-pbce = pbc-E. A p3 'lw_prior' names one of them as the layer-wise key's
# prior (engine pi_src) instead of the hazard table.
PASS_STATS = ('erdL', 'erd-b1lp', 'erd-pbcp', 'erd-pbce')
# 2026-10-15 (grid lsfix): hook names kept out of PASS_STATS (grids pbc1 / pbc2 / pbcv3 build rows from it, so they stay
# unchanged): erd-pbch = hazard-E (pbc_erd.HAZ_OF: pbcP's window models, pi_eff = 1 / (1 + sum_k S_k)); engine policy erd
PASS_STATS_X = ('erd-pbch',)
# 2026-10-16 (grid pbcg, pbcg_grids.py): + erd-pbceg = pbc-E's pi fused with the
# layer-wise GRU grul1 (pbc_erd.FUSE_OF; the request's GRU scores precomputed by gru_prep.py, checked by route hash);
# engine policy erd. Kept out of PASS_STATS like erd-pbch, so grids pbc1 / pbc2 / pbcv3 / lsfix build what they did.
PASS_STATS_X = PASS_STATS_X + ('erd-pbceg',)
# + erd-pbcer (reported row of pbcg): pbc-E refit per bucket on hold without the GRU (pbc_erd.FUSE_GRU_FREE; no GRU file)
PASS_STATS_X = PASS_STATS_X + ('erd-pbcer',)
# 2026-10-17 (external review E3b, seq_gru.py): pi sources usable only as cfg 'pi' of an lsx row (lsx_tok = rank by pi
# alone): 'seqgru' = SeqMoE's discounted mean of the GRU's use probabilities over the next two tokens
REVIEW_PI = ('seqgru',)


def _is_r2(base):
    """2026-10-18 (second external review, review2_stats.py): refit statistics names '<stat>-k<k>' / '<stat>-s<j>'
    (engine policy erd, a per-layer pi table as the PASS_STATS names). Nothing else matches."""
    if not isinstance(base, str) or not (base.startswith('erdL-') or base.startswith('erd-pbc')):
        return False
    from diagnostics.flowsim import review2_stats
    return review2_stats.is_r2(base)
# 2026-10-14 (grid lsx2): engine policies LS class first, erd's statistics inside the class (engine.LSX_POL): stats =
# 'lsx_pi' (token axis only) | 'lsx_e' (erd's E, d0 included), cfg 'pi' = the pi source ('erd' = the shipped Stats
# model, or a PASS_STATS name = the per-layer hook). Rows without 'pi' never reach this (defaults unchanged).


def pass_stats(base, cfg, i, req):
    from diagnostics.flowsim import pbc_erd
    from diagnostics.flowsim.stats import PassStats
    assert i is not None and req is not None and 'batch' not in cfg and not cfg.get('warm_prev') \
        and not cfg.get('pfseed'), 'pass stats: one request, cold start'
    r = G[SPLITS[cfg.get('split', 'validation')]][i, :cfg.get('tokens', 128)]
    pc = np.stack(req.ntok[0]).astype(np.int64) if req.has_prefill else np.zeros((L, X), np.int64)
    if base in pbc_erd.FUSE_OF:     # 2026-10-16 (grid pbcg): + the request's GRU scores (gru_prep.py), route hash checked
        k = SPLITS[cfg.get('split', 'validation')]
        if base in pbc_erd.FUSE_GRU_FREE:                                       # erd-pbcer: GRU weights 0, no file
            g, gp = np.zeros((len(r), P, 2), np.float16), {}
        else:
            g, gp = pbc_erd.load_gru(k, i, G[k][i], pc, int(req.prompt_len), model=base)   # covers the stored routing
        ps = PassStats(pbc_erd.pi_table(base, r, pc, int(req.prompt_len), gru=g[:len(r)]), G['q'], routes=r, name=base)
        ps.gru_prov = gp
        return ps
    return PassStats(pbc_erd.pi_table(base, r, pc, int(req.prompt_len)), G['q'], routes=r, name=base)


def p3_extras(p3, cfg):
    """hazard table and calibrated likelihoods a P3 config needs."""
    hz = (G['hz_p'] if p3 and p3.get('prompt_age') else G['hz'])[cfg.get('hz_cls', 1)]
    lr = None
    if p3 and p3.get('unit') == 'layer':
        cs = [G['p3cal'].get(p3cal.signature(q, DATA)) for q in lw_cal_p3s(p3)]
        assert all(cs), 'p3cal missing: run main() (it calibrates first)'
        return hz, dict(kaps=[q['kappa'] for q in lw_cal_p3s(p3)], lr1=[c['lr1'] for c in cs],
                        lr0=[c['lr0'] for c in cs])
    if p3 and p3.get('src') == 'score' and p3.get('mode') in ('bayes', 'bayes1', 'conf', 'seqscore'):
        c = G['p3cal'].get(p3cal.signature(p3, DATA))
        assert c is not None, 'p3cal missing: run main() (it calibrates first)'
        lr = dict(lr1=c['lr1'], lr0=c['lr0'])
    return hz, lr


def hazard_table(cal, q, ncls=4, prompts=None):
    """h[c, a] = P(page used at a decode token | a tokens since its last use there), calibration.
    c = popularity quartile of q; a = AGE_MAX for 'not used yet' and for a >= AGE_MAX.
    prompts (N, L, X) counts: pages used by the prompt but not yet in decode get a = AGE_MAX - 1."""
    cls = np.digitize(q, np.quantile(q, np.linspace(0, 1, ncls + 1)[1:-1]))
    n = np.zeros(ncls * (AGE_MAX + 1))
    u = np.zeros_like(n)
    for ri, r in enumerate(cal):
        T = r.shape[0]
        idx = (np.arange(L)[None, :, None] * X + r.astype(np.int64)).reshape(T, -1)
        last = np.full(P, -1)
        if prompts is not None:
            last[prompts[ri].ravel() > 0] = -2
        for t in range(T):
            used = np.zeros(P, bool)
            used[idx[t]] = True
            amax = AGE_MAX - 2 if prompts is not None else AGE_MAX
            k = cls * (AGE_MAX + 1) + np.where(last >= 0, np.clip(t - last, 1, amax),
                                               np.where(last == -2, AGE_MAX - 1, AGE_MAX))
            n += np.bincount(k, minlength=n.size)
            u += np.bincount(k, weights=used, minlength=n.size)
            last[used] = t
    return dict(table=((u + 1) / (n + 2)).reshape(ncls, AGE_MAX + 1), cls=cls)


def make_batch(i, B, prompt_len, tokens=128, split='validation'):
    """requests i .. i+B-1 decoded in lockstep (engine.BatchRequest; B = 1 equals make_request)"""
    k = SPLITS[split]
    pcs = [G[k + '_prompt'][j] for j in range(i, i + B)] if prompt_len else None
    return BatchRequest([G[k][j, :tokens] for j in range(i, i + B)], prompt_counts=pcs)


# pfx_gen.py outputs: correlated-prefill SCENARIO counts and the pfseed prior fitted on cal (env: smoke copies)
PFX = Path(os.environ.get('FLOW_PFX', ROOT / 'diagnostics/flowsim/data/pfx_corr_v1.npz'))
PFX_FIT = Path(os.environ.get('FLOW_PFX_FIT', ROOT / 'diagnostics/flowsim/data/pfx_fit_v1.json'))


def pfx_counts(k, i, n):
    """(L, X) tokens per expert of an n-token generated prompt for request i of set k (pfx_gen.py; a calibrated
    scenario built from the request's aggregate decode profile, not a recorded prompt)"""
    key = f'{k}_P{int(n)}'
    if key not in G:
        with np.load(PFX) as z:
            G[key] = z[key]
    return G[key][i].astype(np.int64)


def make_request(i, prompt_len, tokens=128, split='validation', extra=0, corr=0):
    """v2: the request's recorded prefill (prompt_len = 0 -> no prefill, cold start); extra = n adds n
    prompt tokens routed like calibration decode tokens (a longer, e.g. cached-prefix, prompt: the corpus
    seems to record only the uncached part of the prefill). corr = n (2026-10-14) adds n generated prompt
    tokens correlated with this request's decode (pfx_gen.py scenario). v1: proxy prompt."""
    if DATA == 'v2':
        k = SPLITS[split]
        pc = G[k + '_prompt'][i] if prompt_len else None
        if extra and prompt_len:
            flat = G['cal'].reshape(-1, L, 8)
            st = ((i * 131 + 7) * 128) % len(flat)
            rows = flat[(st + np.arange(int(extra))) % len(flat)]
            more = np.zeros((L, X), dtype=np.int64)
            for l in range(L):
                more[l] = np.bincount(rows[:, l].ravel().astype(np.int64), minlength=X)
            pc = pc + more
        if corr and prompt_len:
            assert not extra, 'prompt_extra and prompt_corr are exclusive'
            pc = pc + pfx_counts(k, i, corr)
        return Request(G[k][i, :tokens], prompt_counts=pc)
    dec = (G['val'] if split == 'validation' else G['cal'])[i, :tokens]
    prompt = None
    if prompt_len:
        # prompt proxy: routing of prompt_len tokens of a calibration request (skewed like real routing)
        j = i if split == 'validation' else (i + 8) % G['cal'].shape[0]
        flat = G['cal'].reshape(-1, L, 8)
        prompt = flat[(j * G['cal'].shape[1] + np.arange(prompt_len)) % len(flat)]
    return Request(dec, prompt=prompt)


def pfseed_prior(req, ps, cfg, i):
    """pfseed (2026-10-14): erd's P(use) for pages not used in decode yet, (m f + a q) / (m + a + decay n) at decode
    token n (stats.Stats fb), f = prompt tokens per expert / prompt tokens, m = min(prompt tokens, M).
    ps['f']: 'own' = this request's prompt; 'q' = f replaced by q (the information-free twin: same m, a, decay);
    'other' = the prompt of request i + 1 of the same set built the same way (cross-request null)."""
    q = G['q']
    src = ps.get('f', 'own')
    if src == 'other':
        n = G[SPLITS[cfg.get('split', 'validation')]].shape[0]
        req = make_request((i + 1) % n, cfg.get('prompt', 128), cfg.get('tokens', 128), cfg.get('split', 'validation'),
                           cfg.get('prompt_extra', 0), corr=cfg.get('prompt_corr', 0))
    plen = float(req.prompt_len) if req.has_prefill else 0.
    m = min(plen, float(ps['M']))
    if src == 'q' or m <= 0:
        f = q
    else:
        f = np.concatenate([np.asarray(c, dtype=np.float64) for c in req.ntok[0]]) / plen
    a = float(ps['a'])
    return m * f + a * q, m + a, float(ps.get('decay', 1))


STEP_KEYS = ('ms', 'stall', 'hit', 'miss', 'evictions', 'copies', 'res0', 'use0')


def run_one(job):
    i, cfg = job
    # 2026-10-17 (M30_DESIGN 1.6): a row runs only in a process of its model (235B rows carry no 'model' key)
    assert cfg.get('model', MC.DEFAULT) == MC.MODEL, (cfg['name'], cfg.get('model', MC.DEFAULT), 'process model', MC.MODEL)
    t0 = time.perf_counter()
    hw = hw_for(cfg['gpu'], **cfg.get('hw', {})) if 'gpu' in cfg else HW(**cfg.get('hw', {}))
    if 'batch' in cfg:
        req = make_batch(i, int(cfg['batch']), cfg.get('prompt', 128), cfg.get('tokens', 128), cfg.get('split', 'validation'))
    else:
        req = make_request(i, cfg.get('prompt', 128), cfg.get('tokens', 128), cfg.get('split', 'validation'),
                           cfg.get('prompt_extra', 0), corr=cfg.get('prompt_corr', 0))
    if cfg.get('kind') == 'cpu_hybrid':
        out = cpu_hybrid(req, hw, cfg['cap'], G['q'], cfg['dram_gbs'])
        return dict(name=cfg['name'], req=i, cfg=cfg, hw=hw.as_dict(), sec=time.perf_counter() - t0, **out)
    base = cfg.get('stats', 'lru')
    stats = make_stats(base, cfg, i, req)
    if cfg.get('pfseed'):
        # a layer's prompt counts exist once its prefill routing has run; with a cold start only such layers are
        # resident during prefill, so the prior never ranks a page by counts the system could not have yet
        assert base == 'erd' and not cfg.get('warm_prev') and not cfg.get('warm_hot') and not cfg.get('hybrid') \
            and 'batch' not in cfg, 'pfseed: erd, one request, cold start'
        stats.fb = pfseed_prior(req, cfg['pfseed'], cfg, i)
    if 'pi_affine' in cfg:      # 2026-11-05 (calx.py): pi -> sigmoid(a logit(pi) + b) on the model's outputs only
        from diagnostics.flowsim import calx
        stats = calx.wrap(stats, cfg['pi_affine'], cfg)
    if 'tsim' in cfg:           # 2026-11-11 (tsim.py): BASE's pi table -> the row model's table (pages of buckets 0-2)
        from diagnostics.flowsim import tsim
        stats = tsim.swap(stats, cfg['tsim'], cfg, i)
    if 'ctxs' in cfg:           # 2026-11-14 (ctxs.py): BASE's pi table -> a pbct source's pbc-E table (OWN / POOL / ...)
        from diagnostics.flowsim import ctxs
        stats = ctxs.swap(stats, cfg['ctxs'], cfg, i)
    if 'ctxr' in cfg:           # 2026-11-14 (ctxr.py, job 71): BASE's pi table -> a stored ctxr table (mixture / ...)
        from diagnostics.flowsim import ctxr
        stats = ctxr.swap(stats, cfg['ctxr'], cfg, i)
    if 'tokx' in cfg:           # 2026-11-23 (tokx.py): BASE's pi table -> stored text-oracle table
        from diagnostics.flowsim import tokx
        stats = tokx.swap(stats, cfg['tokx'], cfg, i)
    if 'hdsim' in cfg:          # 2026-11-23 (hdsim.py): BASE's pi table -> stored hist_diag-model fused table (val3)
        from diagnostics.flowsim import hdsim
        stats = hdsim.swap(stats, cfg['hdsim'], cfg, i)
    if 'hscale' in cfg:         # 2026-11-24 (hscale_eval.py): BASE's pi table -> table computed from a hist_scale model
        from diagnostics.flowsim import hscale_eval
        stats = hscale_eval.swap(stats, cfg['hscale'], cfg, i)
    cap, initial = cfg['cap'], ()
    hy = cfg.get('hybrid')
    if hy and hy['mode'] == 'cpu_all':
        cap = 0
    if (hy and hy['mode'] == 'static') or cfg.get('warm_hot'):   # hottest experts by calibration popularity
        initial = np.argsort(-G['q'], kind='stable')[:cap].tolist()
    hz, lr = p3_extras(cfg.get('p3'), cfg)
    lcap = layer_alloc(cap) if cfg.get('lcap') == 'alloc' else None
    p3 = cfg.get('p3')
    if p3 and p3.get('src') == 'ext':      # the offline names of this request (not part of the stored cfg)
        p3 = dict(p3, ext_idx=ext_names(p3['ext'], cfg.get('split', 'validation'), i))
    # 2026-10-14: the layer-wise key's pi prior (p3 lw_prior = a PASS_STATS name; grid pbc2's combined row)
    psrc = make_stats(p3['lw_prior'], cfg, i, req) if p3 and p3.get('lw_prior') else None

    def make(rq, sd, init, st):
        return Sim(rq, hw, cap, 'erd' if base in PASS_STATS + PASS_STATS_X or _is_r2(base) else base, p1=cfg.get('p1'), p3=p3, hybrid=hy, initial=init,
                   executor=cfg.get('executor', 'ready_first'), stats=st, pop=G['pop'], seed=sd + cfg.get('seed_off', 0),
                   trace_steps=cfg.get('trace', ()), bypass=cfg.get('bypass', 0),
                   p2=cfg.get('p2'), fifo=cfg.get('fifo', False), pf_victim=cfg.get('pf_victim', 'policy'),
                   pf_buffer=cfg.get('pf_buffer', 0), partition=cfg.get('partition', False), hz=hz, p3lr=lr,
                   lcap=lcap, pf_guard=cfg.get('pf_guard', 0), devices=cfg.get('devices'), nvme=cfg.get('nvme'),
                   pf_track=cfg.get('pf_track', False), step_log=cfg.get('step_log', False), pi_src=psrc)

    warm = {}
    if cfg.get('warm_prev'):     # start from the cache the previous request of the set left behind
        split = cfg.get('split', 'validation')
        n = G[SPLITS[split]].shape[0] if DATA == 'v2' else 32
        perm = np.random.default_rng(12345).permutation(n)      # serving order: requests arrive in random order
        j = int(perm[(int(np.flatnonzero(perm == i)[0]) - 1) % n])
        s0 = make(make_request(j, cfg.get('prompt', 128), cfg.get('tokens', 128), split, cfg.get('prompt_extra', 0),
                               corr=cfg.get('prompt_corr', 0)),
                  j, initial, make_stats(base, cfg))
        o0 = s0.run()
        res = np.flatnonzero(s0.resident & ~s0.staged & ~s0.inbuf)
        initial = res[np.argsort(s0.stamp[res], kind='stable')].tolist()
        warm = dict(warm_from=j, warm_resident=len(initial), warm_decode_ms=o0['decode_ms'])
    sim = make(req, i, initial, stats)
    if 'pi_affine' in cfg:      # 2026-11-05 (calx amendment 1): count victims' pi source (reads only)
        calx.instrument(sim, stats)
    if 'jsel' in cfg:           # 2026-11-07 (jsel.py): decode victims from a scorer + selector (hook on this instance)
        from diagnostics.flowsim import jsel
        jsel.attach(sim, cfg['jsel'], cfg, i)
    if 'xact' in cfg:           # 2026-11-09 (xact.py): widened-action oracle ladder (hook on this instance)
        from diagnostics.flowsim import xact
        xact.attach(sim, cfg['xact'], cfg, i)
    if 'hzn' in cfg:            # 2026-11-09 (hzn.py): horizon-limited whole-cache oracle (hook on this instance)
        from diagnostics.flowsim import hzn
        hzn.attach(sim, cfg['hzn'], cfg, i)
    if 'jmh' in cfg:            # 2026-11-09 (jmh.py): multi-horizon probabilities -> calibration -> selector (hook)
        from diagnostics.flowsim import jmh
        jmh.attach(sim, cfg['jmh'], cfg, i)
    out = sim.run()
    out.update(warm)
    if base in PASS_STATS or psrc is not None or cfg.get('pi') in PASS_STATS:   # which models / tables made the pi
        from diagnostics.flowsim import pbc_erd
        out['pbc_hook'] = pbc_erd.provenance()
    if base in PASS_STATS_X or cfg.get('pi') in PASS_STATS_X:      # 2026-10-15 (lsfix): + the hazard-E constants
        from diagnostics.flowsim import pbc_erd
        out['pbc_hook'] = pbc_erd.provenance()
        if base in pbc_erd.HAZ_OF or cfg.get('pi') in pbc_erd.HAZ_OF:      # 2026-10-16: hazard-E rows only (as before)
            out['pbc_haz'] = pbc_erd.haz_provenance()
        if base in pbc_erd.FUSE_OF or cfg.get('pi') in pbc_erd.FUSE_OF:    # 2026-10-16 (pbcg): fusion + GRU file
            fm = base if base in pbc_erd.FUSE_OF else cfg.get('pi')
            out['pbc_fuse'] = dict(pbc_erd.fuse_provenance(fm), **(getattr(stats, 'gru_prov', None) or {}))
    if _is_r2(base):                   # 2026-10-18 (second review): which refit weights / tables made the table
        from diagnostics.flowsim import review2_stats
        out['r2_stats'] = review2_stats.provenance(base)
    if cfg.get('pi') in REVIEW_PI:     # 2026-10-17 (E3b): which GRU score file made the table
        out['seq_gru'] = dict(getattr(stats, 'gru_prov', None) or {})
    if 'pi_affine' in cfg:      # 2026-11-05 (calx): the map applied and to what
        out['calx'] = calx.provenance(stats)
    if 'jsel' in cfg:           # 2026-11-07 (jsel): what the hook did (counts, logging, collected states)
        out['jsel'] = jsel.provenance(sim)
    if 'xact' in cfg:           # 2026-11-09 (xact): what the hook did (counters)
        out['xact'] = xact.provenance(sim)
    if 'hzn' in cfg:            # 2026-11-09 (hzn): what the hook did (counters)
        out['hzn'] = hzn.provenance(sim)
    if 'jmh' in cfg:            # 2026-11-09 (jmh): what the hook did (counters, dump / side files)
        out['jmh'] = jmh.provenance(sim)
    if 'tsim' in cfg:           # 2026-11-11 (tsim): which table the row's engine read
        out['tsim'] = tsim.provenance(stats)
    if 'ctxs' in cfg:           # 2026-11-14 (ctxs): which table the row's engine read
        out['ctxs'] = ctxs.provenance(stats)
    if 'ctxr' in cfg:           # 2026-11-14 (ctxr): which table the row's engine read
        out['ctxr'] = ctxr.provenance(stats)
    if 'tokx' in cfg:           # 2026-11-23 (tokx): which table the row's engine read
        out['tokx'] = tokx.provenance(stats)
    if 'hdsim' in cfg:          # 2026-11-23 (hdsim): which table the row's engine read
        out['hdsim'] = hdsim.provenance(stats)
    if 'hscale' in cfg:         # 2026-11-24 (hscale_eval): which table the row's engine read
        out['hscale'] = hscale_eval.provenance(stats)
    if cfg.get('step_log'):     # per step (index 0 = prefill, s = decode token s-1); kept by main(), unlike 'steps'
        out['step'] = {k: [(round(r[k], 6) if k in ('ms', 'stall') else r[k]) if k in r else None
                           for r in out['steps']] for k in STEP_KEYS}
        out['prompt_len'] = int(req.prompt_len)
        out['prompt_union'] = int(req.mask[0].sum()) if req.has_prefill else 0
    if cfg.get('trace'):
        out['gtrace'], out['ltrace'] = sim.gtrace, sim.ltrace
    return dict(name=cfg['name'], req=i, cfg=cfg, hw=hw.as_dict(), data=DATA, sec=time.perf_counter() - t0, **out)


def run_safe(job):
    """run_one for unattended runs: an exception becomes an error record instead of stopping the grid."""
    try:
        return run_one(job)
    except Exception:
        import traceback
        return dict(name=job[1]['name'], req=job[0], error=traceback.format_exc(), data=DATA)


def cal_job(p3):
    n = MC.ROLES['n_cal_a']         # 2026-10-17 (M30): the calibration requests at the front of cal (235B: 64, 30B: 32)
    return p3cal.signature(p3, DATA), p3cal.calibrate(p3, G['cal'][:n], G['pop'],
                                                      G['cal_prompt'][:n] if DATA == 'v2' else None)


def P1(r=.85, D=1):
    """layers 0-1 are predicted from little context: recall capped at 0.65, except the r = 1.0 bound"""
    return dict(D=D, r1=r, dec=.05, early=r if r >= 1. else min(r, .65), early_layers=2)


def P3(h, rho, gamma=1.0, prefetch=0, corr=0.):
    return dict(h=h, rho=rho, gamma=gamma, k=8, prefetch=prefetch, corr=corr)


def PS(kappa, mode, h=8, gamma_k=1., sigma=.15, **kw):
    """The recency-coupled synthetic P3 (engine src='score'); realized rho from p3cal."""
    return dict(h=h, rho=0., k=8, src='score', kappa=kappa, gamma_k=gamma_k, sigma=sigma, mode=mode, **kw)


LW_H = 34                 # calibration depth of the layer-wise tables (target steps s..s+33: D up to 32L = 3008)
# ProMoE-like layer decay: recall about .87 at d = 1 falling ~.05 per layer to the ID-only .47 at d = 9
# (kappa -> rho0 from p3cal: 2.0 .87, 1.5 .77, 1.0 .66, .75 .61, .5 .57, 0 .47); d >= 9: ID-only evidence
LW_DECAY = [2., 1.75, 1.5, 1.25, 1., .75, .5, .25, 0.]
# realistic cache sizes for the layer-wise check (filled from the cache-budget survey)
# 2 and 4 per layer (Mixtral-offloading style k), vLLM-style reserve (~FineMoE's 0.8 x free - 2 GiB = ~600),
# 8 per layer = SMOE's Qwen3-235B / 4090 setting (IPDPS'26)
LW_CAPS = ((188, '4090'), (376, '4090'), (636, '4090'), (752, '4090'))


def PL(D, kap_d, sigma=.15, **kw):
    """Layer-wise rolling predictor (engine p3 unit 'layer'): kap_d[d-1] = strength at layer distance d."""
    return dict(unit='layer', D=int(D), kap_d=[float(v) for v in kap_d], h=LW_H, rho=0., k=8, src='score',
                kappa=float(max(kap_d)), sigma=sigma, mode='bayes', **kw)


def PLX(D, ext, **kw):
    """Layer-wise predictor with offline names (engine src 'ext'; names from predictor_ext.py, data/ext_<ext>.npz)."""
    return dict(unit='layer', D=int(D), kap_d=[1.], h=LW_H, rho=0., k=8, src='ext', ext=ext, kappa=1., sigma=0.,
                mode='bayes', **kw)


def PLXL(D, ext, G, edges=None, cal=None, origin='group', **kw):
    """Layer-wise offline predictor (names made every G layers from the current token's known layers too;
    data/extl_<ext>/). edges: layer-distance class edges for the calibration (class c covers distances
    (edges[c-1], edges[c]]); None = one class read from p3cal entry `cal` (default: ext). origin: the layer the
    engine measures target distances from, 'group' = where the names were made (consistent with the calibration,
    default since 2026-10-12) or 'layer' = the current layer (all runs before 2026-10-12)."""
    if edges:
        kd = [float(1 + sum(d > e for e in edges)) for d in range(1, int(D) + 1)]
    else:
        kd = [1.]
    return dict(unit='layer', D=int(D), kap_d=kd, h=LW_H, rho=0., k=8, src='ext', ext=ext, ext_G=int(G),
                ext_cal=cal or ext, ext_edges=list(edges) if edges else None, kappa=1., sigma=0., mode='bayes',
                ext_origin=origin, **kw)


def lw_cal_p3s(p3):
    """The token-level calibration configs whose tables a layer-wise config reads (one per kappa)."""
    if p3.get('src') == 'ext' and p3.get('ext_edges'):      # one table per distance class (p3cal.calibrate_ext_layer)
        return [dict(h=LW_H, k=8, src='ext', ext=f"{p3['ext_cal']}#c{int(c)}", kappa=float(c))
                for c in sorted(set(p3['kap_d']))]
    if p3.get('src') == 'ext':           # calibrated by predictor_ext.py (p3cal.calibrate_ext), one table
        return [dict(h=LW_H, k=8, src='ext', ext=p3.get('ext_cal', p3['ext']), kappa=1.)]
    return [dict(h=LW_H, k=8, src='score', kappa=kv, gamma_k=1., sigma=p3.get('sigma', .15))
            for kv in sorted(set(float(v) for v in p3['kap_d']))]


EXT = {}
# synthetic recent/novel predictors of grid syn1 (written by synth_names.py)
SYN_NAMES = ['syn_g3_rec', 'syn_g3_bal', 'syn_g3_nov', 'syn_g3_novh', 'syn_k1_rec', 'syn_k1_bal', 'syn_k1_nov']
SYN_C_NAMES = ['syn_c_g3_rec', 'syn_c_g3_bal', 'syn_c_g3_nov', 'syn_c_k1_rec', 'syn_c_k1_bal', 'syn_c_k1_nov']
SYN_O_NAMES = ['syn_o_rec', 'syn_o_recew', 'syn_o_r3', 'syn_o_nov', 'syn_o_all']      # oracle compositions (syn2)
SYN_O2_NAMES = ['syn_o_rec4', 'syn_o_cache', 'syn_o_cur']                                # controls (syn3)


def ext_names(name, split, i):
    """names of the offline predictor `name` for request i of a split (data/ext_<name>.npz, key = split; or one
    file per request data/extl_<name>/<split>_<i>.npy for the larger layer-wise arrays)"""
    dl = ROOT / f'diagnostics/flowsim/data/extl_{name}'
    if not MC.IS_DEFAULT:           # 2026-10-17 (M30): the model's names only (data/m30/extl_<name>, data/m30/ext_<name>.npz)
        dl = MC.PATHS['ext_root'] / f'extl_{name}'
        if dl.is_dir():
            return np.load(dl / f'{SPLITS[split]}_{i}.npy')
        if (name, split) not in EXT:
            EXT[(name, split)] = np.load(MC.PATHS['ext_root'] / f'ext_{name}.npz')[SPLITS[split]]
        return EXT[(name, split)][i]
    if dl.is_dir():
        return np.load(dl / f'{SPLITS[split]}_{i}.npy')
    if (name, split) not in EXT:
        EXT[(name, split)] = np.load(ROOT / f'diagnostics/flowsim/data/ext_{name}.npz')[SPLITS[split]]
    return EXT[(name, split)][i]


def P3S(mode, rho, h=8, corr=1., gamma=1., floor=None, **kw):
    """P3 used through an integration mode (engine._soft_prim); 'hard' = the old tiers."""
    d = dict(h=h, rho=rho, gamma=gamma, k=8, corr=corr, mode=mode, **kw)
    if floor is not None:
        d['floor'] = floor
    return d


SOFT_MODES = (('hard', dict(mode='hard')), ('hard4', dict(mode='hard', h=4)), ('near', dict(mode='near')),
              ('vote2', dict(mode='vote', votes=2)), ('conf', dict(mode='conf', tau=.5)),
              ('age_first', dict(mode='age_first')), ('bayes', dict(mode='bayes')), ('bayes1', dict(mode='bayes1')))
# realistic cache sizes: slots, GPU preset, memory assumption
C_REAL = ((529, '4090', '4090 · 32K BF16 KV'), (636, '4090', '4090 · 4K · vLLM식 예약'),
          (752, '4090', '4090 · 토큰 1개 working set'), (821, '4090', '4090 · 4K · 최소 예약'),
          (1039, '5090', '5090 · 4K · vLLM식'), (1268, '5090', '5090 · 4K · 최소 예약'),
          (2015, 'l40s', 'L40S 48GB · 4K'), (2186, '6000ada', 'RTX 6000 Ada 48GB · 4K'),
          (3486, 'h100', 'H100 PCIe 80GB · 4K · vLLM식'), (3987, 'h100', 'H100 PCIe 80GB · 4K'),
          (4007, 'a100', 'A100 80GB PCIe · 4K'), (4894, 'pro6000', 'RTX PRO 6000 96GB · 4K'))
# the same 4090 link with a bigger cache: separates the cache effect from the link speed
C_STRUCT = (740,)      # inside the 4090 range 636..842; bigger caches only with the GPU that holds them
C_KEY = ((636, '4090'), (752, '4090'), (821, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100'), (4894, 'pro6000'))
# K of the expected-distance keys per cache size, chosen on 'hold' (grid sel2, out/sel2.md); sizes in
# between take the nearest chosen size
K2 = {}
_k2f = ROOT / 'diagnostics/flowsim/out/k2.json'       # written by pipeline_v2 after the sel2 stage
if _k2f.exists():
    K2 = {int(k): int(v) for k, v in json.loads(_k2f.read_text(encoding='utf-8')).items()}


def k_for(cap):
    if not K2:
        return 4
    return K2[min(K2, key=lambda c: abs(np.log(c / cap)))]


def k_for_m30(cap):
    """2026-10-17 (M30_DESIGN 5.6): K of a 30B cache = the 235B choice (k_for, out/k2.json) at the same tokens' worth of
    slots (cap x 752 / 384), at least 4 as in the gapq grids; not re-chosen on 30B. 325 / 419 slots -> 4, 1105 and up -> 16."""
    return max(k_for(int(round(cap * 752 / 384))), 4)


K_SOFT = {470: 2, 752: 2, 1128: 4, 1880: 8}     # argmax over K of the mean bayes gain at rho .45/.6, out/soft_sel.md
SOFT_SET = (('i', dict(corr=0.)), ('c', dict(corr=1.)), ('cf', dict(corr=1., gamma=.7, floor=.40)))


def grid(name):
    C = 752
    out = []
    add = lambda n, **kw: out.append(dict(name=n, cap=kw.pop('cap', C), **kw))
    if name in ('main', 'smoke'):
        # ── (1) eviction only: no prefetch, what informs the victim choice ──
        for st in ('lru', 'rate', 'learned', 'erd', 'pwin47', 'belady'):
            add(f'P0/{st}', stats=st)
        for fb in ('lru', 'learned'):
            for h in (1, 2, 4, 8, 16):
                for rho in (.45, .7, .9, 1.0):
                    add(f'P0+P3 h{h} r{rho}/{fb}', stats=fb, p3=P3(h, rho))
        for h in (4, 8, 16):
            for g in (.9, .8):
                add(f'P0+P3 h{h} r0.9 g{g}/lru', stats='lru', p3=P3(h, .9, g))
        # ── (2) the real-style per-layer predictor (same token, l+1..l+D) ──
        for st in ('lru', 'learned'):
            add(f'P1/{st}', stats=st, p1=P1())
            add(f'P1 protect-only/{st}', stats=st, p1=dict(P1(), issue=0))
            add(f'P1 issue1/{st}', stats=st, p1=dict(P1(), issue=1))
            add(f'P1d3/{st}', stats=st, p1=P1(D=3))
            add(f'P1r1.0/{st}', stats=st, p1=P1(1.0))
            add(f'P1r0.6/{st}', stats=st, p1=P1(.6))
        add('P1/belady', stats='belady', p1=P1())
        add('P1r1.0/belady', stats='belady', p1=P1(1.0))
        # ── (3) both, and P3 used to prefetch the first layers of the next token ──
        for h in (1, 4, 16):
            add(f'P1+P3 h{h} r0.9/lru', stats='lru', p1=P1(), p3=P3(h, .9))
        add('P1 issue1+P3 h4 r0.9/lru', stats='lru', p1=dict(P1(), issue=1), p3=P3(4, .9))
        add('P0+P3 h4 r0.9 pf4/lru', stats='lru', p3=P3(4, .9, prefetch=4))
        add('P0+P3 h4 r0.45 pf4/lru', stats='lru', p3=P3(4, .45, prefetch=4))
    if name in ('sens', 'smoke'):
        for st, p1, p3 in (('lru', None, None), ('lru', P1(), None), ('belady', None, None), ('lru', None, P3(4, .9))):
            tag = ('P1' if p1 else 'P0') + ('+P3 h4 r0.9' if p3 else '') + '/' + st
            for cap in (666, 858):
                add(f'{tag} C{cap}', stats=st, p1=p1, p3=p3, cap=cap)
            for gbs in (25.0, 12.5):
                add(f'{tag} link{gbs}', stats=st, p1=p1, p3=p3, hw=dict(link_gbs=gbs))
            for ex in ('id_order', 'fused'):
                add(f'{tag} {ex}', stats=st, p1=p1, p3=p3, executor=ex)
            add(f'{tag} chunk3', stats=st, p1=p1, p3=p3, hw=dict(chunks=3))
            add(f'{tag} legacy', stats=st, p1=p1, p3=p3, hw=dict(legacy=True))
            add(f'{tag} noprefill', stats=st, p1=p1, p3=p3, prompt=0)
            add(f'{tag} prompt512', stats=st, p1=p1, p3=p3, prompt=512)
        for gbs in (60., 90., 200.):
            add(f'cpu_hybrid dram{int(gbs)}', kind='cpu_hybrid', dram_gbs=gbs)
    if name == 'bypass':
        # admission control: a demand expert worse than the victim streams through 8 staging slots
        for st in ('rate', 'learned', 'win16', 'erd', 'pwin47', 'belady'):
            add(f'P0/{st} +bp', stats=st, bypass=8)
        add('P0/win16', stats='win16')
        for fb in ('lru', 'learned'):
            for h in (4, 8):
                for rho in (.45, .9):
                    add(f'P0+P3 h{h} r{rho}/{fb} +bp', stats=fb, p3=P3(h, rho), bypass=8)
        # error correlation across target tokens (0 = independent, 1 = the same experts always missed)
        for c in (.5, 1.0):
            for h in (2, 4, 8, 16):
                for rho in (.45, .7, .9):
                    add(f'P0+P3 h{h} r{rho} c{c}/lru', stats='lru', p3=P3(h, rho, corr=c))
        # capacity: 752 = 94 x 8 is exactly one token of experts; LRU is a cliff around it
        for cap in (666, 700, 800, 858):
            for st in ('lru', 'rate', 'learned', 'erd', 'pwin47', 'win16', 'belady'):
                add(f'P0/{st} C{cap}', stats=st, cap=cap)
            for fb in ('lru', 'learned'):
                for rho in (.45, .9):
                    add(f'P0+P3 h8 r{rho}/{fb} C{cap}', stats=fb, p3=P3(8, rho), cap=cap)
        for st in ('learned', 'belady'):
            add(f'P1/{st} +bp', stats=st, p1=P1(), bypass=8)
            add(f'P1 issue1/{st} +bp', stats=st, p1=dict(P1(), issue=1), bypass=8)
    if name == 'pilot':
        for st in ('lru', 'erd'):
            for vic in ('policy', 'window', 'fld'):
                add(f'P1 {vic}/{st}', stats=st, p1=P1(), pf_victim=vic)
                add(f'P1r1.0 {vic}/{st}', stats=st, p1=P1(1.0), pf_victim=vic)
            add(f'P1 fifo/{st}', stats=st, p1=P1(), fifo=True)
            add(f'P2r.95/{st}', stats=st, p2=dict(r=.95))
            add(f'P2r.95 fld/{st}', stats=st, p2=dict(r=.95), pf_victim='fld')
            add(f'P1+P2 fld/{st}', stats=st, p1=P1(), p2=dict(r=.95), pf_victim='fld')
            add(f'P0/{st}', stats=st)
        add('P0+P3 h4 r0.9/lru', stats='lru', p3=P3(4, .9))
        for W in (2, 8):
            add(f'P3 h4 r0.9 win{W} fld/lru', stats='lru', p3=dict(P3(4, .9), window=W), pf_victim='fld')
            add(f'P1+P3 h4 r0.9 win{W} fld/lru', stats='lru', p1=P1(), p3=dict(P3(4, .9), window=W), pf_victim='fld')
        for W in (2,):
            add(f'P3 h4 r0.9 win{W} policy/lru', stats='lru', p3=dict(P3(4, .9), window=W))
            add(f'P1+P3 h4 r0.9 win{W} policy/lru', stats='lru', p1=P1(), p3=dict(P3(4, .9), window=W))
        add('P1+P3 h4 r0.9 policy/lru', stats='lru', p1=P1(), p3=P3(4, .9))
        add('P1r1.0+P3 h4 r0.9 policy/lru', stats='lru', p1=P1(1.0), p3=P3(4, .9))
        add('P1 issue1 fld/lru', stats='lru', p1=dict(P1(), issue=1), pf_victim='fld')
        add('P1 chunk3 fld/lru', stats='lru', p1=P1(), pf_victim='fld', hw=dict(chunks=3))
        add('P0/belady', stats='belady')
        add('P1/belady', stats='belady', p1=P1())
        add('P1r1.0/belady', stats='belady', p1=P1(1.0))
    if name == 'pfq':
        # ── A. per-layer predictor P1 (same token l+1): recall sweep under four prefetch flows ──
        R1 = (.5, .6, .7, .8, .85, .9, .95, 1.0)
        for r in R1:
            add(f'A naive r{r}', stats='lru', p1=P1(r))
            add(f'A fld r{r}', stats='lru', p1=P1(r), pf_victim='fld')
            add(f'A p3evict r{r}', stats='lru', p1=P1(r), p3=P3(4, .9))
            add(f'A belady r{r}', stats='belady', p1=P1(r))
        for r in (.85, 1.0):
            for D in (2, 3, 6):
                add(f'A fld r{r} D{D}', stats='lru', p1=P1(r, D), pf_victim='fld')
            add(f'A fifo r{r}', stats='lru', p1=P1(r), fifo=True)
            add(f'A fifo fld r{r}', stats='lru', p1=P1(r), fifo=True, pf_victim='fld')
            add(f'A fld issue1 r{r}', stats='lru', p1=dict(P1(r), issue=1), pf_victim='fld')
            add(f'A fld chunk3 r{r}', stats='lru', p1=P1(r), pf_victim='fld', hw=dict(chunks=3))
        # ── B. cross-token predictor P3: accuracy x horizon x error correlation, alone and with P1 ──
        for rho in (.45, .6, .7, .8, .9, 1.0):
            for h in (4, 8):
                for c in (0., 1.):
                    add(f'B evict h{h} r{rho} c{c}', stats='lru', p3=P3(h, rho, corr=c))
                    add(f'B +P1 h{h} r{rho} c{c}', stats='lru', p1=P1(), p3=P3(h, rho, corr=c))
        # ── C. pre-attention predictor P2 (current layer, issued at attention start) ──
        for r in (.8, .9, .95, 1.0):
            add(f'C P2 fld r{r}', stats='lru', p2=dict(r=r), pf_victim='fld')
            add(f'C P1+P2 fld r{r}', stats='lru', p1=P1(), p2=dict(r=r), pf_victim='fld')
        # ── references ──
        add('ref P0 lru', stats='lru')
        add('ref P0 belady', stats='belady')
    if name == 'hyb':
        E8 = 18_878_976
        H = lambda mode, B, **kw: dict(mode=mode, B=B, **kw)
        for B in (40., 60., 90., 150., 250.):
            b = int(B)
            add(f'H cpu_all B{b}', stats='lru', hybrid=H('cpu_all', B))
            add(f'H static B{b}', stats='lru', hybrid=H('static', B))
            add(f'H dyn lru all B{b}', stats='lru', hybrid=H('dynamic', B, admit='all'))
            add(f'H dyn lru better B{b}', stats='lru', hybrid=H('dynamic', B, admit='better'))
            add(f'H dyn erd better B{b}', stats='erd', hybrid=H('dynamic', B, admit='better'))
            add(f'H dyn lru all +P1 B{b}', stats='lru', p1=P1(), hybrid=H('dynamic', B, admit='all'))
            add(f'H dyn P3 better B{b}', stats='lru', p3=P3(4, .9, corr=1.), hybrid=H('dynamic', B, admit='better'))
            add(f'H dyn belady better B{b}', stats='belady', hybrid=H('dynamic', B, admit='better'))
            add(f'H split lru B{b}', stats='lru', hybrid=H('split', B))
            add(f'H split lru +P1 B{b}', stats='lru', p1=P1(), hybrid=H('split', B))
            add(f'H split belady B{b}', stats='belady', hybrid=H('split', B))
        for B in (60., 150.):
            b = int(B)
            for tag, byt in (('int4', int(E8 * .53)), ('bf16', 2 * E8)):
                add(f'H cpu_all {tag} B{b}', stats='lru', hybrid=H('cpu_all', B, bytes=byt))
                add(f'H static {tag} B{b}', stats='lru', hybrid=H('static', B, bytes=byt))
                add(f'H dyn lru all {tag} B{b}', stats='lru', hybrid=H('dynamic', B, admit='all', bytes=byt))
                add(f'H split lru {tag} B{b}', stats='lru', hybrid=H('split', B, bytes=byt))
        for tag, kw in (('nosteal', dict(steal=0.)), ('disp0.1', dict(dispatch=.1)), ('chunk3', {})):
            hw = dict(chunks=3) if tag == 'chunk3' else {}
            add(f'H static {tag} B60', stats='lru', hybrid=H('static', 60., **kw), hw=hw)
            add(f'H dyn lru all {tag} B60', stats='lru', hybrid=H('dynamic', 60., admit='all', **kw), hw=hw)
            add(f'H split lru {tag} B60', stats='lru', hybrid=H('split', 60., **kw), hw=hw)
        for cap in (666, 858):
            add(f'H static C{cap} B60', stats='lru', hybrid=H('static', 60.), cap=cap)
            add(f'H dyn lru all C{cap} B60', stats='lru', hybrid=H('dynamic', 60., admit='all'), cap=cap)
            add(f'H split lru C{cap} B60', stats='lru', hybrid=H('split', 60.), cap=cap)
    if name == 'pf2_v1':
        # real systems' prefetch flows (see prefetch-flow research), predictor recall sweep
        for r in (.6, .7, .8, .85, .9, 1.0):
            # Mixtral-offloading: per-layer LRU pools, top-2 guesses into 4 side buffers, used -> admitted
            add(f'F mixoff r{r}', stats='lru', partition=True, pf_buffer=4, p1=dict(P1(r), issue=2))
            # ProMoE: per-layer LRU pools, predict l+1..l+2, 3-chunk copies with demand preemption,
            # last layer output predicts the next token's layers 0..2
            add(f'F promoe r{r}', stats='lru', partition=True, p1=dict(P1(r, 2), cross=3, r_cross=max(.3, r - .2)),
                hw=dict(chunks=3))
            # HOBBIT-like: global cache, l+1..l+3, farthest-layer-distance victims for prefetch
            add(f'F hobbit r{r}', stats='lru', p1=P1(r, 3), pf_victim='fld')
        add('F partition lru', stats='lru', partition=True)
        add('F global lru', stats='lru')
        for fl, kw in (('promoe', dict(partition=True, p1=dict(P1(.85, 2), cross=3, r_cross=.65), hw=dict(chunks=3))),
                       ('hobbit', dict(p1=P1(.85, 3), pf_victim='fld'))):
            for rho in (.7, .9):
                add(f'F {fl} r0.85 +P3 r{rho}', stats='lru', p3=P3(8, rho, corr=1.), **kw)
        # hybrid split (HybriMoE-like) with predictors, host DRAM 60 GB/s
        for r in (.6, .85, 1.0):
            add(f'F split +P1 r{r} B60', stats='lru', p1=P1(r), hybrid=dict(mode='split', B=60.))
        for rho in (.7, .9):
            add(f'F split +P3 r{rho} B60', stats='lru', p3=P3(8, rho, corr=1.), hybrid=dict(mode='split', B=60.))
            add(f'F split +P1+P3 r{rho} B60', stats='lru', p1=P1(), p3=P3(8, rho, corr=1.), hybrid=dict(mode='split', B=60.))
    if name == 'pf3':
        # predictor ranking and miss-conditional recall (prefetch-flow research, axes 1 and 3)
        for r in (.6, .8, .85, .9, 1.0):
            add(f'G fld rank-random r{r}', stats='lru', p1=dict(P1(r), rank='random'), pf_victim='fld')
            add(f'G naive rank-random r{r}', stats='lru', p1=dict(P1(r), rank='random'))
        for r in (.85, .9):
            for gap in (.1, .2):
                add(f'G fld missgap{gap} r{r}', stats='lru', p1=dict(P1(r), miss_gap=gap), pf_victim='fld')
                add(f'G fld missgap{gap} rank-random r{r}', stats='lru', p1=dict(P1(r), miss_gap=gap, rank='random'), pf_victim='fld')
        for r in (.85, .95):
            add(f'G mixoff rank-random r{r}', stats='lru', partition=True, pf_buffer=4, p1=dict(P1(r), issue=2, rank='random'))
            add(f'G promoe rank-random r{r}', stats='lru', partition=True, hw=dict(chunks=3),
                p1=dict(P1(r, 2), cross=3, r_cross=max(.3, r - .2), rank='random'))
            add(f'G hobbit-fifo r{r}', stats='lru', p1=P1(r), pf_victim='fld', fifo=True)
            add(f'G hobbit-fifo rank-random r{r}', stats='lru', p1=dict(P1(r), rank='random'), pf_victim='fld', fifo=True)
    if name == 'pf4':
        # host issue latency (routing read-back) and the C=752 knife edge (critique of the flow research)
        for d in (.05, .1):
            add(f'K P0 lru drev{d}', stats='lru', hw=dict(d_rev=d))
            add(f'K fld r0.85 drev{d}', stats='lru', p1=P1(), pf_victim='fld', hw=dict(d_rev=d))
            add(f'K mixoff r0.85 drev{d}', stats='lru', partition=True, pf_buffer=4, p1=dict(P1(), issue=2), hw=dict(d_rev=d))
            add(f'K partition lru drev{d}', stats='lru', partition=True, hw=dict(d_rev=d))
        add('K P0 lru C800', stats='lru', cap=800)
        add('K naive r0.85 C800', stats='lru', p1=P1(), cap=800)
        add('K fld r0.85 C800', stats='lru', p1=P1(), pf_victim='fld', cap=800)
        add('K mixoff r0.85 C800', stats='lru', partition=True, pf_buffer=4, p1=dict(P1(), issue=2), cap=800)
        add('K partition lru C800', stats='lru', partition=True, cap=800)
        add('K P0 erd C800', stats='erd', cap=800)
    if name == 'hyb2':
        # host classes (2DPC desktop 20-55 GB/s), per-layer CPU call/sync overhead, DMA contention
        H = lambda mode, B, **kw: dict(mode=mode, B=B, **kw)
        for B in (25., 40., 60.):
            b = int(B)
            if B == 25.:
                for key, kw in (('cpu_all', {}), ('static', {}), ('split lru', {})):
                    add(f'H {key} B{b}', stats='lru', hybrid=H(key.split()[0], B, **kw))
                add(f'H dyn lru all B{b}', stats='lru', hybrid=H('dynamic', B, admit='all'))
            for O in (.1, .3):
                for key in ('cpu_all', 'static', 'split'):
                    add(f'H {key} disp{O} B{b}', stats='lru', hybrid=H(key, B, dispatch=O))
            add(f'H split +P3 r0.9 B{b}', stats='lru', p3=P3(8, .9, corr=1.), hybrid=H('split', B))
            add(f'H split nosteal B{b}', stats='lru', hybrid=H('split', B, steal=0.))
        for B in (90., 150.):
            add(f'H split +P3 r0.9 B{int(B)}', stats='lru', p3=P3(8, .9, corr=1.), hybrid=H('split', B))
        for B in (60., 250.):
            add(f'H split warm B{int(B)}', stats='lru', hybrid=H('split', B), warm_hot=True)
            add(f'H split warm +P3 r0.9 B{int(B)}', stats='lru', p3=P3(8, .9, corr=1.), hybrid=H('split', B), warm_hot=True)
        # GPU path with the same per-layer host overhead as a fair comparison
        for dr in (.1, .3):
            add(f'H gpu lru drev{dr}', stats='lru', hw=dict(d_rev=dr))
            add(f'H gpu P3+P1 drev{dr}', stats='lru', p1=P1(), p3=P3(8, .9, corr=1.), hw=dict(d_rev=dr))
    if name == 'pf5':
        # can aborting a wrong copy at a chunk boundary rescue a non-separating ranking?
        for ch in (3, 6):
            for r in (.85, .9):
                add(f'G fld rank-random r{r} chunk{ch}', stats='lru', p1=dict(P1(r), rank='random'), pf_victim='fld',
                    hw=dict(chunks=ch))
            add(f'G mixoff rank-random r0.85 chunk{ch}', stats='lru', partition=True, pf_buffer=4,
                p1=dict(P1(.85), issue=2, rank='random'), hw=dict(chunks=ch))
        for ch in (3, 6):
            add(f'K P0 lru chunk{ch}', stats='lru', hw=dict(chunks=ch))
            add(f'K partition lru chunk{ch}', stats='lru', partition=True, hw=dict(chunks=ch))
    if name == 'cap2':
        # eviction only, every realistic size with its GPU + the 4090 link with bigger caches
        pts = [(c, g) for c, g, _ in C_REAL] + [(c, '4090') for c in C_STRUCT if (c, '4090') not in [(x, y) for x, y, _ in C_REAL]]
        for cap, gpu in pts:
            b = f'B {gpu} C{cap}'
            add(f'{b} lru', cap=cap, gpu=gpu)
            add(f'{b} lru part', cap=cap, gpu=gpu, partition=True)
            add(f'{b} lru alloc', cap=cap, gpu=gpu, partition=True, lcap='alloc')
            add(f'{b} erd', cap=cap, gpu=gpu, stats='erd')
            add(f'{b} erd part', cap=cap, gpu=gpu, stats='erd', partition=True)
            add(f'{b} hazard', cap=cap, gpu=gpu, hz_cls=4, p3=P3S('hazard', .5, K=k_for(cap), h=max(8, k_for(cap))))
            add(f'{b} hazard part', cap=cap, gpu=gpu, partition=True, hz_cls=4,
                p3=P3S('hazard', .5, K=k_for(cap), h=max(8, k_for(cap))))
            add(f'{b} hazard prompt', cap=cap, gpu=gpu, hz_cls=4,
                p3=P3S('hazard', .5, K=k_for(cap), h=max(8, k_for(cap)), prompt_age=True))
            add(f'{b} belady', cap=cap, gpu=gpu, stats='belady')
            add(f'{b} lru floor', cap=cap, gpu=gpu, hw=dict(floor=True))
            add(f'{b} belady floor', cap=cap, gpu=gpu, stats='belady', hw=dict(floor=True))
            if cap >= 2000:      # steady state: start from the cache the previous request left
                add(f'{b} lru warm', cap=cap, gpu=gpu, warm_prev=True)
                add(f'{b} lru part warm', cap=cap, gpu=gpu, partition=True, warm_prev=True)
                add(f'{b} hazard warm', cap=cap, gpu=gpu, hz_cls=4, warm_prev=True,
                    p3=P3S('hazard', .5, K=k_for(cap), h=max(8, k_for(cap))))
                add(f'{b} belady warm', cap=cap, gpu=gpu, stats='belady', warm_prev=True)
    if name == 'pred2':
        # the recency-coupled P3 at realized rho 0.47 (kappa 0, realizable now) .. 0.86 (kappa 2)
        for cap, gpu in C_KEY:
            K = k_for(cap)
            for part in (False, True):
                pt = 'part' if part else 'shared'
                b = f'M {gpu} C{cap} {pt}'
                for kap in (0., .5, 1., 2.):
                    for mk in ('hard', 'bayes', 'bayes1') + (('age_first',) if kap == 1. else ()):
                        extra = dict(K=K, h=max(8, K)) if mk.startswith('bayes') else {}
                        add(f'{b} k{kap} {mk}', cap=cap, gpu=gpu, partition=part, hz_cls=4, p3=PS(kap, mk, **extra))
                    if kap in (0., 1.):
                        add(f'{b} k{kap} bayes prompt', cap=cap, gpu=gpu, partition=part, hz_cls=4,
                            p3=PS(kap, 'bayes', K=K, h=max(8, K), prompt_age=True))
                for kap in (1., 2.):     # truth signal decaying with distance (0.7 per token)
                    for mk in ('hard', 'bayes'):
                        extra = dict(K=K, h=max(8, K)) if mk.startswith('bayes') else {}
                        add(f'{b} k{kap} g0.7 {mk}', cap=cap, gpu=gpu, partition=part, hz_cls=4,
                            p3=PS(kap, mk, gamma_k=.7, **extra))
    if name == 'pf2':
        # prefetch flows with each GPU's link, eviction by LRU / by the Bayesian P3 key
        for cap, gpu in C_KEY:
            K = k_for(cap)
            for part in (False, True):
                pt = 'part' if part else 'shared'
                b = f'F {gpu} C{cap} {pt}'
                add(f'{b} P0', cap=cap, gpu=gpu, partition=part)
                for iss in (8, 4):
                    add(f'{b} P1 r0.85 issue{iss}', cap=cap, gpu=gpu, partition=part, p1=dict(P1(), issue=iss),
                        pf_victim='fld')
                for kk in (6, 4):     # P1 names only kk experts (a confidence cutoff); the rest are not protected
                    add(f'{b} P1 r0.85 k{kk}', cap=cap, gpu=gpu, partition=part, p1=dict(P1(), k=kk), pf_victim='fld')
                add(f'{b} P1 r0.85 random-rank k6', cap=cap, gpu=gpu, partition=part,
                    p1=dict(P1(), k=6, rank='random'), pf_victim='fld')
                add(f'{b} P1 r0.85 guard1', cap=cap, gpu=gpu, partition=part, p1=P1(), pf_victim='fld', pf_guard=1)
                add(f'{b} P1 r0.85 random-rank issue4', cap=cap, gpu=gpu, partition=part,
                    p1=dict(P1(), issue=4, rank='random'), pf_victim='fld')
                add(f'{b} P1 r0.85 chunk3 real', cap=cap, gpu=gpu, partition=part, p1=P1(), pf_victim='fld',
                    hw=dict(chunks=3, real_lane=True, issue_gap_ms=.01))
                for kap in (0., 1.):
                    add(f'{b} k{kap} bayes', cap=cap, gpu=gpu, partition=part, hz_cls=4, p3=PS(kap, 'bayes', K=K, h=max(8, K)))
                    add(f'{b} k{kap} bayes +P1 issue4', cap=cap, gpu=gpu, partition=part, hz_cls=4, pf_victim='fld',
                        p3=PS(kap, 'bayes', K=K, h=max(8, K)), p1=dict(P1(), issue=4))
                    add(f'{b} k{kap} bayes +P3 W2', cap=cap, gpu=gpu, partition=part, hz_cls=4,
                        p3=PS(kap, 'bayes', K=K, h=max(8, K), window=2))
                add(f'{b} belady', cap=cap, gpu=gpu, partition=part, stats='belady')
                add(f'{b} oracle', cap=cap, gpu=gpu, partition=part, stats='belady', p3=dict(P3(8, 1.0), window=8))
                if gpu != '4090':    # the prefetch sign at large C depends on the per-layer overhead: both ends
                    fl = dict(floor=True)
                    add(f'{b} floor P0', cap=cap, gpu=gpu, partition=part, hw=fl)
                    for iss in (8, 4):
                        add(f'{b} floor P1 r0.85 issue{iss}', cap=cap, gpu=gpu, partition=part, hw=fl,
                            p1=dict(P1(), issue=iss), pf_victim='fld')
                    for kk in (6, 4):
                        add(f'{b} floor P1 r0.85 k{kk}', cap=cap, gpu=gpu, partition=part, hw=fl,
                            p1=dict(P1(), k=kk), pf_victim='fld')
                    add(f'{b} floor P1 r0.85 random-rank k6', cap=cap, gpu=gpu, partition=part, hw=fl,
                        p1=dict(P1(), k=6, rank='random'), pf_victim='fld')
                    add(f'{b} floor P1 r0.85 chunk3 real', cap=cap, gpu=gpu, partition=part, p1=P1(), pf_victim='fld',
                        hw=dict(fl, chunks=3, real_lane=True, issue_gap_ms=.01))
                    add(f'{b} floor k1.0 bayes +P1 issue4', cap=cap, gpu=gpu, partition=part, hw=fl, hz_cls=4,
                        pf_victim='fld', p3=PS(1., 'bayes', K=K, h=max(8, K)), p1=dict(P1(), issue=4))
                    add(f'{b} floor belady', cap=cap, gpu=gpu, partition=part, hw=fl, stats='belady')
                    add(f'{b} floor oracle', cap=cap, gpu=gpu, partition=part, hw=fl, stats='belady',
                        p3=dict(P3(8, 1.0), window=8))
    if name == 'hyb3':
        # FP8 experts (227 GB: 256 GB host) with a 4090; host classes of HOSTS; GPU cache per-layer pools
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for cap in (636, 821):
            for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
                for ap in ('lane', 'zero_copy'):
                    b = f'H3 C{cap} {host} {ap}'
                    add(f'{b} cpu_all', cap=cap, gpu='4090', hybrid=HH('cpu_all', host, act_path=ap))
                    add(f'{b} static', cap=cap, gpu='4090', hybrid=HH('static', host, act_path=ap))
                    add(f'{b} dynamic', cap=cap, gpu='4090', partition=True, hybrid=HH('dynamic', host, admit='all', act_path=ap))
                    add(f'{b} split', cap=cap, gpu='4090', partition=True, hybrid=HH('split', host, act_path=ap))
                    add(f'{b} split +P1 issue4', cap=cap, gpu='4090', partition=True, pf_victim='fld',
                        p1=dict(P1(), issue=4), hybrid=HH('split', host, act_path=ap))
            add(f'H3 C{cap} gpu lru part', cap=cap, gpu='4090', partition=True)
            add(f'H3 C{cap} gpu lru', cap=cap, gpu='4090')
    if name == 'hybrule':
        # does the eviction gain of the layer-wise bayes key survive when the CPU computes misses? hyb3's host
        # classes and result paths at 4090 C821, with the GPU-cache policies of lwise (same P1 ranking, K, D)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        cap = 821
        K = max(k_for(cap), -(-376 // L))
        lay = lambda kap: dict(hz_cls=4, pf_victim='fld', p3=PL(376, [kap], K=K))
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                b = f'HR C{cap} {host} {ap}'
                sp = dict(cap=cap, gpu='4090', hybrid=HH('split', host, act_path=ap))
                dy = dict(cap=cap, gpu='4090', hybrid=HH('dynamic', host, admit='all', act_path=ap))
                add(f'{b} split lru part', partition=True, **sp)           # = hyb3 '{b} split'
                add(f'{b} split lru', **sp)
                add(f'{b} split erd part', stats='erd', partition=True, **sp)
                add(f'{b} split moeinf part', stats='erd', pf_victim='fld', p1=P1R(.75), partition=True, **sp)
                add(f'{b} split belady', stats='belady', **sp)
                add(f'{b} split belady part', stats='belady', partition=True, **sp)
                for kap in (0., 1.):
                    add(f'{b} split lay k{kap} D376', p1=P1R(.85), **lay(kap), **sp)
                    add(f'{b} split lay k{kap} D376 noP1', **lay(kap), **sp)
                add(f'{b} split lay k1.0 D376 part', p1=P1R(.85), partition=True, **lay(1.), **sp)
                add(f'{b} split lay k1.0 D376 part noP1', partition=True, **lay(1.), **sp)
                add(f'{b} dynamic lru part', partition=True, **dy)         # = hyb3 '{b} dynamic'
                add(f'{b} dynamic lru', **dy)
                add(f'{b} dynamic belady', stats='belady', **dy)
                add(f'{b} dynamic belady part', stats='belady', partition=True, **dy)
                for kap in (0., 1.):
                    add(f'{b} dynamic lay k{kap} D376', **lay(kap), **dy)
                add(f'{b} dynamic lay k1.0 D376 part', partition=True, **lay(1.), **dy)
                # background admission that asks the policy's key ('better': admit only if the new expert's key
                # beats the victim's); for LRU 'better' = 'all' (a fresh stamp always wins)
                db = dict(cap=cap, gpu='4090', hybrid=HH('dynamic', host, admit='better', act_path=ap))
                add(f'{b} dynamic better belady', stats='belady', **db)
                add(f'{b} dynamic better belady part', stats='belady', partition=True, **db)
                for kap in (0., 1.):
                    add(f'{b} dynamic better lay k{kap} D376', **lay(kap), **db)
                add(f'{b} dynamic better lay k1.0 D376 part', partition=True, **lay(1.), **db)
                # pv: victims of non-demand transfers by the policy's key over the whole pool, instead of fld
                # (HOBBIT's farthest-layer-first, meant for P1 copies; in dynamic mode every admission is non-demand,
                # so fld confined every eviction to the current layer: diag_victim, 2026-10-10)
                for kap in (0., 1.):
                    add(f'{b} dynamic lay k{kap} D376 pv', **dict(lay(kap), pf_victim='policy'), **dy)
                    add(f'{b} dynamic better lay k{kap} D376 pv', **dict(lay(kap), pf_victim='policy'), **db)
                    add(f'{b} split lay k{kap} D376 pv', p1=P1R(.85), **dict(lay(kap), pf_victim='policy'), **sp)
        # the GPU-only rows of lwise with pv (does fld for P1 copies change the headline?)
        for kap in (0., 1.):
            add(f'HR C{cap} gpu lay k{kap} D376 pv', cap=cap, gpu='4090', p1=P1R(.85), **dict(lay(kap), pf_victim='policy'))
            add(f'HR C{cap} gpu lay k{kap} D376', cap=cap, gpu='4090', p1=P1R(.85), **lay(kap))      # = lwise row
    if name == 'more2':
        # wider search at the key sizes: combinations of the levers that each helped or were untested
        for cap, gpu in C_KEY:
            K = k_for(cap)
            b = f'X {gpu} C{cap}'
            bk = dict(K=K, h=max(8, K))
            add(f'{b} alloc hazard', cap=cap, gpu=gpu, partition=True, lcap='alloc', hz_cls=4, p3=P3S('hazard', .5, **bk))
            for kap in (0., 1.):
                add(f'{b} alloc k{kap} bayes', cap=cap, gpu=gpu, partition=True, lcap='alloc', hz_cls=4, p3=PS(kap, 'bayes', **bk))
                add(f'{b} k{kap} bayes bypass8', cap=cap, gpu=gpu, hz_cls=4, bypass=8, p3=PS(kap, 'bayes', **bk))
                add(f'{b} k{kap} bayes floor', cap=cap, gpu=gpu, hz_cls=4, hw=dict(floor=True), p3=PS(kap, 'bayes', **bk))
                add(f'{b} k{kap} bayes fix0.5', cap=cap, gpu=gpu, hz_cls=4, p3=PS(kap, 'bayes', fix=.5, **bk))
                if cap >= 2000:
                    add(f'{b} k{kap} bayes warm', cap=cap, gpu=gpu, hz_cls=4, warm_prev=True, p3=PS(kap, 'bayes', **bk))
            add(f'{b} lru floor P1 issue4', cap=cap, gpu=gpu, hw=dict(floor=True), p1=dict(P1(), issue=4), pf_victim='fld')
            add(f'{b} P1 D2 issue4', cap=cap, gpu=gpu, p1=dict(P1(.85, 2), issue=4), pf_victim='fld')
            add(f'{b} P1 D3 issue4', cap=cap, gpu=gpu, p1=dict(P1(.85, 3), issue=4), pf_victim='fld')
            add(f'{b} k1.0 bayes +P3 W4', cap=cap, gpu=gpu, hz_cls=4, p3=PS(1., 'bayes', window=4, **bk))
            add(f'{b} k2.0 bayes +P3 W2 +P1 issue4', cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld',
                p3=PS(2., 'bayes', window=2, **bk), p1=dict(P1(), issue=4))
            add(f'{b} oracle floor', cap=cap, gpu=gpu, stats='belady', hw=dict(floor=True), p3=dict(P3(8, 1.0), window=8))
            add(f'{b} belady floor', cap=cap, gpu=gpu, stats='belady', hw=dict(floor=True))
            add(f'{b} lru', cap=cap, gpu=gpu)
    if name == 'pred_all':
        # the recency-coupled P3 at the other realistic sizes and the 4090 structural sizes
        for cap, gpu in ((529, '4090'), (740, '4090'), (1039, '5090'), (2186, '6000ada'), (3486, 'h100'), (4007, 'a100')):
            K = k_for(cap)
            for part in (False, True):
                b = f"M {gpu} C{cap} {'part' if part else 'shared'}"
                for kap in (0., 1., 2.):
                    for mk in ('hard', 'bayes'):
                        extra = dict(K=K, h=max(8, K)) if mk == 'bayes' else {}
                        add(f'{b} k{kap} {mk}', cap=cap, gpu=gpu, partition=part, hz_cls=4, p3=PS(kap, mk, **extra))
    if name == 'seeds':
        # other draws of the synthetic predictor's noise: is a P3 result one lucky draw?
        for c in grid('pred2'):
            m = c['name']
            if ' shared ' in m and re.search(r' k(0\.0|1\.0|2\.0) (hard|bayes)$', m):
                for off in (1000, 2000):
                    out.append(dict(c, name=f'{m} s{off}', seed_off=off))
    if name == 'rep2':
        # the headline configurations again on an independent validation sample (val2)
        keep = []
        for cap, gpu in C_KEY:
            keep += [f'B {gpu} C{cap} {p}' for p in ('lru', 'lru part', 'lru alloc', 'erd part', 'hazard', 'hazard part',
                                                    'hazard prompt', 'belady')]
            for pt in ('shared', 'part'):
                keep += [f'M {gpu} C{cap} {pt} k{k} {m}' for k in ('0.0', '1.0', '2.0') for m in ('hard', 'bayes')]
                keep += [f'F {gpu} C{cap} {pt} {f}' for f in ('P0', 'P1 r0.85 issue4', 'k1.0 bayes +P1 issue4', 'oracle')]
        for B in (40, 60):
            for ap in ('lane', 'zero_copy'):
                keep += [f'H3 C821 B{B} k0.5 {ap} {m}' for m in ('static', 'dynamic', 'split', 'split +P1 issue4')]
        keep.append('H3 C821 gpu lru')
        pool = {c['name']: c for g in ('cap2', 'pred2', 'pf2', 'hyb3') for c in grid(g)}
        for n in keep:
            out.append(dict(pool[n], name='R ' + n, split='validation2'))
    # -- wider set of cases (2026-09-28): precision, link speed, accuracy curves, P1 accuracy, combinations --
    E8, E4, E16 = 18_878_976, 10_616_832, 37_748_736      # FP8 (+F32 scales), Q4-class 4.5 bit/w, BF16
    if name == 'prec2':
        # the same VRAM budget holds more INT4 experts (and fewer BF16); each moves in less (more) time
        for c8, gpu in ((529, '4090'), (821, '4090'), (1268, '5090'), (2015, 'l40s')):
            for prec, eb in (('int4', E4),):
                cap = int(c8 * E8 / eb)
                b = f'P {gpu} {prec} C{cap}'
                hw = dict(e_bytes=eb)
                K = k_for(cap)
                bk = dict(K=K, h=max(8, K))
                add(f'{b} lru', cap=cap, gpu=gpu, hw=hw)
                add(f'{b} lru part', cap=cap, gpu=gpu, hw=hw, partition=True)
                add(f'{b} hazard', cap=cap, gpu=gpu, hw=hw, hz_cls=4, p3=P3S('hazard', .5, **bk))
                add(f'{b} belady', cap=cap, gpu=gpu, hw=hw, stats='belady')
                add(f'{b} P1 issue4', cap=cap, gpu=gpu, hw=hw, p1=dict(P1(), issue=4), pf_victim='fld')
                for kap in (0., 1.):
                    add(f'{b} k{kap} bayes', cap=cap, gpu=gpu, hw=hw, hz_cls=4, p3=PS(kap, 'bayes', **bk))
                add(f'{b} k1.0 bayes +P1 issue4', cap=cap, gpu=gpu, hw=hw, hz_cls=4, pf_victim='fld',
                    p3=PS(1., 'bayes', **bk), p1=dict(P1(), issue=4))
                add(f'{b} oracle', cap=cap, gpu=gpu, hw=hw, stats='belady', p3=dict(P3(8, 1.0), window=8))
    if name == 'link2':
        # the same GPU and cache on a slower / faster host link (PCIe 3.0 or x8, pageable memory, Gen4 board)
        # 4090 in a PCIe 4.0 x8 slot (dual-GPU boards) or a PCIe 3.0 x16 host: ~12 GB/s;
        # 5090 / H100 on a PCIe 4.0 host: ~25 GB/s
        for cap, gpu, links in ((636, '4090', (12.,)), (821, '4090', (12.,)), (1268, '5090', (25.,)),
                                (3987, 'h100', (25.,))):
            K = k_for(cap)
            bk = dict(K=K, h=max(8, K))
            for lg in links:
                b = f'N {gpu} link{int(lg)} C{cap}'
                hw = dict(link_gbs=lg)
                add(f'{b} lru', cap=cap, gpu=gpu, hw=hw)
                add(f'{b} lru part', cap=cap, gpu=gpu, hw=hw, partition=True)
                add(f'{b} hazard', cap=cap, gpu=gpu, hw=hw, hz_cls=4, p3=P3S('hazard', .5, **bk))
                add(f'{b} belady', cap=cap, gpu=gpu, hw=hw, stats='belady')
                add(f'{b} P1 issue4', cap=cap, gpu=gpu, hw=hw, p1=dict(P1(), issue=4), pf_victim='fld')
                add(f'{b} P1 k6', cap=cap, gpu=gpu, hw=hw, p1=dict(P1(), k=6), pf_victim='fld')
                add(f'{b} k1.0 bayes', cap=cap, gpu=gpu, hw=hw, hz_cls=4, p3=PS(1., 'bayes', **bk))
                add(f'{b} k1.0 bayes +P1 issue4', cap=cap, gpu=gpu, hw=hw, hz_cls=4, pf_victim='fld',
                    p3=PS(1., 'bayes', **bk), p1=dict(P1(), issue=4))
                add(f'{b} oracle', cap=cap, gpu=gpu, hw=hw, stats='belady', p3=dict(P3(8, 1.0), window=8))
    if name == 'acc2':
        # Accuracy curve of the recency-coupled P3 and truth decay by distance.
        for cap, gpu in C_KEY:
            K = k_for(cap)
            bk = dict(K=K, h=max(8, K))
            for part in ((False, True) if cap < 752 else (False,)):
                b = 'A %s C%d %s' % (gpu, cap, 'part' if part else 'shared')
                for kap in (.25, .75, 1.5, 3.):
                    for mk in ('hard', 'bayes'):
                        add(f'{b} k{kap} {mk}', cap=cap, gpu=gpu, partition=part, hz_cls=4,
                            p3=PS(kap, mk, **(bk if mk == 'bayes' else {})))
                for kap in (1., 2.):
                    for gk in (.85,):
                        for mk in ('hard', 'bayes'):
                            add(f'{b} k{kap} g{gk} {mk}', cap=cap, gpu=gpu, partition=part, hz_cls=4,
                                p3=PS(kap, mk, gamma_k=gk, **(bk if mk == 'bayes' else {})))
                    for mk in ('hard', 'bayes'):     # noisier scores: false names also among non-recent experts
                        add(f'{b} k{kap} sig0.5 {mk}', cap=cap, gpu=gpu, partition=part, hz_cls=4,
                            p3=PS(kap, mk, sigma=.5, **(bk if mk == 'bayes' else {})))
    if name == 'p1acc':
        # same-token next-layer prediction accuracy x GPU: where does prefetch start to pay?
        for cap, gpu in C_KEY:
            for r in (.75, .95, 1.0):
                for iss in (8, 4):
                    add(f'Y {gpu} C{cap} P1 r{r} issue{iss}', cap=cap, gpu=gpu, p1=dict(P1(r), issue=iss), pf_victim='fld')
            add(f'Y {gpu} C{cap} P0', cap=cap, gpu=gpu)
            for r in (.75, .95):
                add(f'Y {gpu} C{cap} P1 r{r} k6', cap=cap, gpu=gpu, p1=dict(P1(r), k=6), pf_victim='fld')
            if gpu != '4090':
                for r in (.75, .95, 1.0):
                    add(f'Y {gpu} C{cap} floor P1 r{r} issue4', cap=cap, gpu=gpu, hw=dict(floor=True),
                        p1=dict(P1(r), issue=4), pf_victim='fld')
                for r in (.75, .95):
                    add(f'Y {gpu} C{cap} floor P1 r{r} k6', cap=cap, gpu=gpu, hw=dict(floor=True),
                        p1=dict(P1(r), k=6), pf_victim='fld')
                add(f'Y {gpu} C{cap} floor P0', cap=cap, gpu=gpu, hw=dict(floor=True))
    if name == 'combo':
        # the levers together
        for cap, gpu in C_KEY:
            K = k_for(cap)
            bk = dict(K=K, h=max(8, K))
            b = f'Z {gpu} C{cap}'
            for kap in (0., 1.):
                add(f'{b} alloc k{kap} bayes +P1 issue4', cap=cap, gpu=gpu, partition=True, lcap='alloc', hz_cls=4,
                    pf_victim='fld', p3=PS(kap, 'bayes', **bk), p1=dict(P1(), issue=4))
                add(f'{b} k{kap} bayes prompt +P1 issue4 guard1', cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld', pf_guard=1,
                    p3=PS(kap, 'bayes', prompt_age=True, **bk), p1=dict(P1(), issue=4))
                add(f'{b} k{kap} bayes +P1 issue4 +P3 W2', cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld',
                    p3=PS(kap, 'bayes', window=2, **bk), p1=dict(P1(), issue=4))
            add(f'{b} alloc hazard +P1 issue4', cap=cap, gpu=gpu, partition=True, lcap='alloc', hz_cls=4, pf_victim='fld',
                p3=P3S('hazard', .5, **bk), p1=dict(P1(), issue=4))
            add(f'{b} lru', cap=cap, gpu=gpu)
    if name == 'q4hyb':
        # INT4 experts (127 GB: a 192 GB desktop holds them), 4090 (4K / 32K context) and 5090 (4K)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for cap, gpu in ((1459, '4090'), (940, '4090'), (2254, '5090')):
            hw = dict(e_bytes=E4)
            for host in ('desk2dpc', 'deskfast', 'hedt4ch'):
                for ap in ('lane', 'zero_copy'):
                    b = f'Q4 {gpu} C{cap} {host} {ap}'
                    add(f'{b} cpu_all', cap=cap, gpu=gpu, hw=hw, hybrid=HH('cpu_all', host, act_path=ap))
                    add(f'{b} static', cap=cap, gpu=gpu, hw=hw, hybrid=HH('static', host, act_path=ap))
                    add(f'{b} dynamic', cap=cap, gpu=gpu, hw=hw, partition=True, hybrid=HH('dynamic', host, admit='all', act_path=ap))
                    add(f'{b} split', cap=cap, gpu=gpu, hw=hw, partition=True, hybrid=HH('split', host, act_path=ap))
            K = k_for(cap)
            add(f'Q4 {gpu} C{cap} gpu lru', cap=cap, gpu=gpu, hw=hw)
            add(f'Q4 {gpu} C{cap} gpu lru part', cap=cap, gpu=gpu, hw=hw, partition=True)
            add(f'Q4 {gpu} C{cap} gpu k0.0 bayes', cap=cap, gpu=gpu, hw=hw, hz_cls=4, p3=PS(0., 'bayes', K=K, h=max(8, K)))
            add(f'Q4 {gpu} C{cap} gpu P1 issue4', cap=cap, gpu=gpu, hw=hw, p1=dict(P1(), issue=4), pf_victim='fld')
    if name == 'hyb5090':
        # FP8 experts with a 5090 (PCIe5); 256 GB host: desktop 2DPC is tight, HEDT / workstation fit
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for host in ('desk2dpc', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                b = f'H5 C1268 {host} {ap}'
                add(f'{b} static', cap=1268, gpu='5090', hybrid=HH('static', host, act_path=ap))
                add(f'{b} dynamic', cap=1268, gpu='5090', partition=True, hybrid=HH('dynamic', host, admit='all', act_path=ap))
                add(f'{b} split', cap=1268, gpu='5090', partition=True, hybrid=HH('split', host, act_path=ap))
        add('H5 C1268 gpu lru', cap=1268, gpu='5090')
        add('H5 C1268 gpu lru part', cap=1268, gpu='5090', partition=True)
    if name == 'multi':
        # several GPUs, layers split in halves / quarters (pipeline, batch 1), each GPU its own link + pool
        rigs = (('2x4090 x8x8', '4090', [1088, 1022], dict(link_gbs=12.0)),   # desktop: CPU lanes bifurcated x8/x8
                ('2x4090 x16', '4090', [1088, 1022], {}),                      # HEDT: x16 each
                ('4x4090 x16', '4090', [1186, 1191, 1191, 1121], {}),          # workstation (TR PRO): x16 each
                ('2x5090 x8x8', '5090', [1535, 1469], dict(link_gbs=25.0)),    # desktop Gen5 x8/x8
                ('2x5090 x16', '5090', [1535, 1469], {}))
        for tag, gpu, caps, hw in rigs:
            n, cap = len(caps), sum(caps)
            dv = dict(n=n, caps=caps, hop_ms=.02)
            K = k_for(cap)
            bk = dict(K=K, h=max(8, K))
            b = f'G {tag} C{cap}'
            common = dict(cap=cap, gpu=gpu, hw=hw, devices=dv)
            add(f'{b} lru', **common)
            add(f'{b} lru part', partition=True, **common)
            add(f'{b} hazard', hz_cls=4, p3=P3S('hazard', .5, **bk), **common)
            add(f'{b} belady', stats='belady', **common)
            add(f'{b} P1 issue4', p1=dict(P1(), issue=4), pf_victim='fld', **common)
            add(f'{b} P1 k6', p1=dict(P1(), k=6), pf_victim='fld', **common)
            add(f'{b} P1 D3 k6', p1=dict(P1(.85, 3), k=6), pf_victim='fld', **common)
            for kap in (0., 1.):
                add(f'{b} k{kap} bayes', hz_cls=4, p3=PS(kap, 'bayes', **bk), **common)
            add(f'{b} k1.0 bayes +P1 k6', hz_cls=4, p3=PS(1., 'bayes', **bk), p1=dict(P1(), k=6), pf_victim='fld', **common)
            add(f'{b} oracle', stats='belady', p3=dict(P3(8, 1.0), window=8), **common)
            add(f'{b} floor lru', **dict(common, hw=dict(hw, floor=True)))
            add(f'{b} floor P1 k6', p1=dict(P1(), k=6), pf_victim='fld', **dict(common, hw=dict(hw, floor=True)))
            # prefetch into the other GPUs while this one computes: P3 names for the rest of the token
            for kap in (1., 2.):
                add(f'{b} k{kap} bayes +P3 W48', hz_cls=4, p3=PS(kap, 'bayes', window=48, **bk), **common)
            # tensor-parallel approximation (every expert split over the n GPUs): n links in parallel per
            # miss, the whole cache, compute split n ways, two all-reduces per layer via the host
            base = hw_for(gpu)
            tp = dict(link_gbs=n * hw.get('link_gbs', base.link_gbs), hbm_gbs=n * base.hbm_gbs, d_rev=.010 + .04)
            ct = dict(cap=cap, gpu=gpu, hw=tp)
            bt = f'G {tag} tp-approx C{cap}'
            add(f'{bt} lru', **ct)
            add(f'{bt} lru part', partition=True, **ct)
            add(f'{bt} belady', stats='belady', **ct)
            add(f'{bt} P1 k6', p1=dict(P1(), k=6), pf_victim='fld', **ct)
            add(f'{bt} k1.0 bayes', hz_cls=4, p3=PS(1., 'bayes', **bk), **ct)
        # the single-GPU references of the same GPU model
        for gpu, per in (('4090', 821), ('5090', 1268)):
            add(f'G 1x{gpu} C{per} lru', cap=per, gpu=gpu)
            add(f'G 1x{gpu} C{per} P1 k6', cap=per, gpu=gpu, p1=dict(P1(), k=6), pf_victim='fld')
    if name == 'nvme':
        # RAM too small for the experts: host RAM is an LRU page cache (warm: most popular first), the rest on NVMe
        #   FP8 227 GB with 64 / 128 / 192 GB RAM; INT4 127 GB with 64 / 96 GB RAM; about 16 GB left to the OS
        E8_, E4_ = 18_878_976, 10_616_832
        # host expert pool = RAM - 16 GiB (OS, runtime, non-expert copies), application-managed (O_DIRECT reads
        # into a pinned or pageable buffer, LRU), not the OS page cache
        cases = (('fp8 ram64', E8_, 821, 48), ('fp8 ram128', E8_, 821, 112), ('fp8 ram192', E8_, 821, 176),
                 ('int4 ram64', E4_, 1459, 48), ('int4 ram96', E4_, 1459, 80))
        for tag, eb, cap, gb in cases:
            hcap = int(gb * 2 ** 30 / eb)
            for ssd, gbs in (('gen4', 6.5), ('gen4s', 5.8), ('gen5', 12.0)):
                for link, lg in (('pinned', 23.9), ('pageable', 13.0)):
                    if link == 'pageable' and ssd != 'gen4':
                        continue
                    b = f'V {tag} {ssd} {link} C{cap}'
                    common = dict(cap=cap, gpu='4090', hw=dict(e_bytes=eb, link_gbs=lg),
                                  nvme=dict(host_cap=hcap, gbs=gbs, init='pop'))
                    K = k_for(cap)
                    bk = dict(K=K, h=max(8, K))
                    add(f'{b} lru', **common)
                    add(f'{b} lru part', partition=True, **common)
                    add(f'{b} hazard', hz_cls=4, p3=P3S('hazard', .5, **bk), **common)
                    add(f'{b} belady', stats='belady', **common)
                    add(f'{b} P1 k6', p1=dict(P1(), k=6), pf_victim='fld', **common)
                    for kap in (0., 1.):
                        add(f'{b} k{kap} bayes', hz_cls=4, p3=PS(kap, 'bayes', **bk), **common)
                    add(f'{b} k1.0 bayes +P3 W2', hz_cls=4, p3=PS(1., 'bayes', window=2, **bk), **common)
        for tag, eb, cap in (('fp8', E8_, 821), ('int4', E4_, 1459)):     # everything in RAM (no NVMe tier)
            for link, lg in (('pinned', 23.9), ('pageable', 13.0)):
                b = f'V {tag} ramall {link} C{cap}'
                common = dict(cap=cap, gpu='4090', hw=dict(e_bytes=eb, link_gbs=lg))
                add(f'{b} lru', **common)
                add(f'{b} lru part', partition=True, **common)
                add(f'{b} P1 k6', p1=dict(P1(), k=6), pf_victim='fld', **common)
    if name == 'gh200':
        # GH200 96 GB: 4893 FP8 expert slots (4K context, lean reserve: the AUDIT section 5.1 method on 97871 MiB)
        cap = 4893
        K = k_for(cap)
        bk = dict(K=K, h=max(8, K))
        for fl in (False, True):
            b = 'GH C4893' + (' floor' if fl else '')
            common = dict(cap=cap, gpu='gh200', hw=dict(floor=True) if fl else {})
            add(f'{b} lru', **common)
            add(f'{b} lru part', partition=True, **common)
            add(f'{b} hazard', hz_cls=4, p3=P3S('hazard', .5, **bk), **common)
            add(f'{b} belady', stats='belady', **common)
            add(f'{b} P1 issue4', p1=dict(P1(), issue=4), pf_victim='fld', **common)
            add(f'{b} P1 k6', p1=dict(P1(), k=6), pf_victim='fld', **common)
            for kap in (0., 1.):
                add(f'{b} k{kap} bayes', hz_cls=4, p3=PS(kap, 'bayes', **bk), **common)
            add(f'{b} oracle', stats='belady', p3=dict(P3(8, 1.0), window=8), **common)
    if name == 'numa':
        # dual-socket host (approximation, see HOSTS['dual8ch']) with a 4090: FP8 and INT4 experts
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for cap, eb, tag in ((821, 18_878_976, 'fp8'), (1459, 10_616_832, 'int4')):
            for host in ('dual8ch', 'dual8ch_obl', 'ws8ch'):
                for ap in ('lane', 'zero_copy'):
                    b = f'U {tag} C{cap} {host} {ap}'
                    hw = dict(e_bytes=eb)
                    add(f'{b} cpu_all', cap=cap, gpu='4090', hw=hw, hybrid=HH('cpu_all', host, act_path=ap))
                    add(f'{b} static', cap=cap, gpu='4090', hw=hw, hybrid=HH('static', host, act_path=ap))
                    add(f'{b} split', cap=cap, gpu='4090', hw=hw, partition=True, hybrid=HH('split', host, act_path=ap))
    if name == 'prompt2':
        # prompt-length sensitivity: the recorded prefill (median 17 tokens) plus 128 / 512 tokens
        for cap, gpu in ((752, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100'), (4894, 'pro6000')):
            K = k_for(cap)
            for ex in (128, 512):
                b = f'W {gpu} C{cap} +{ex}'
                add(f'{b} lru', cap=cap, gpu=gpu, prompt_extra=ex)
                add(f'{b} lru part', cap=cap, gpu=gpu, prompt_extra=ex, partition=True)
                add(f'{b} hazard', cap=cap, gpu=gpu, prompt_extra=ex, hz_cls=4, p3=P3S('hazard', .5, K=K, h=max(8, K)))
                add(f'{b} belady', cap=cap, gpu=gpu, prompt_extra=ex, stats='belady')
                add(f'{b} P1 issue4', cap=cap, gpu=gpu, prompt_extra=ex, p1=dict(P1(), issue=4), pf_victim='fld')
                if gpu != '4090':
                    add(f'{b} P1 k6', cap=cap, gpu=gpu, prompt_extra=ex, p1=dict(P1(), k=6), pf_victim='fld')
                    add(f'{b} floor lru', cap=cap, gpu=gpu, prompt_extra=ex, hw=dict(floor=True))
                    add(f'{b} floor P1 k6', cap=cap, gpu=gpu, prompt_extra=ex, hw=dict(floor=True), p1=dict(P1(), k=6),
                        pf_victim='fld')
                add(f'{b} k1.0 bayes', cap=cap, gpu=gpu, prompt_extra=ex, hz_cls=4, p3=PS(1., 'bayes', K=K, h=max(8, K)))
                add(f'{b} oracle', cap=cap, gpu=gpu, prompt_extra=ex, stats='belady', p3=dict(P3(8, 1.0), window=8))
    if name == 'real':
        # the comparison that matters: schedulers of published systems, each with its predictor's published
        # quality and an imperfect confidence ranking (a wrong name outranks a right one with p = 0.045);
        # our proposals get the same P1 (ProMoE-class 0.85). Belady only as the bound.
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        for cap, gpu in C_KEY:
            K = k_for(cap)
            b = f'R {gpu} C{cap}'
            cm = dict(cap=cap, gpu=gpu)
            pool = dict(partition=True) if cap <= 1268 else {}      # the better pool without a predictor (cap2)
            add(f'{b} sys lru part', partition=True, **cm)
            add(f'{b} sys vllm-lfru', partition=True, stats='rate', **cm)            # per-layer frequency + recency
            add(f'{b} sys mixoff', partition=True, pf_buffer=4, p1=dict(P1R(.85), issue=2), **cm)
            add(f'{b} sys promoe', partition=True, p1=P1R(.85, 2, cross=3, r_cross=.65),
                hw=dict(chunks=3, real_lane=True, issue_gap_ms=.01), **cm)
            add(f'{b} sys hobbit', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03), **cm)   # FLD term only
            add(f'{b} sys moeinf', stats='erd', pf_victim='fld', p1=P1R(.75), **cm)        # activation-aware + prefetch
            add(f'{b} our erd +P1', stats='erd', pf_victim='fld', p1=P1R(.85), **pool, **cm)
            add(f'{b} our k0.0 bayes +P1', hz_cls=4, pf_victim='fld', p1=P1R(.85),
                p3=PS(0., 'bayes', K=K, h=max(8, K)), **pool, **cm)
            for kap, hh, gk in ((.5, 2, .7), (1., 2, .7), (1., 4, .85)):
                add(f'{b} our k{kap} h{hh} g{gk} bayes +P1', hz_cls=4, pf_victim='fld', p1=P1R(.85),
                    p3=PS(kap, 'bayes', K=K, h=hh, gamma_k=gk), **pool, **cm)
            if gpu != '4090':           # the confidence cutoff matters where the link is not saturated
                add(f'{b} our erd +P1 k6', stats='erd', pf_victim='fld', p1=P1R(.85, k=6), **pool, **cm)
                add(f'{b} our k1.0 h2 g0.7 bayes +P1 k6', hz_cls=4, pf_victim='fld', p1=P1R(.85, k=6),
                    p3=PS(1., 'bayes', K=K, h=2, gamma_k=.7), **pool, **cm)
                fl = dict(floor=True)
                add(f'{b} floor sys promoe', partition=True, p1=P1R(.85, 2, cross=3, r_cross=.65),
                    hw=dict(fl, chunks=3, real_lane=True, issue_gap_ms=.01), cap=cap, gpu=gpu)
                add(f'{b} floor sys hobbit', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03), hw=fl, **cm)
                add(f'{b} floor our erd +P1 k6', stats='erd', pf_victim='fld', p1=P1R(.85, k=6), hw=fl, **pool, **cm)
                add(f'{b} floor our k1.0 h2 g0.7 bayes +P1 k6', hz_cls=4, pf_victim='fld', p1=P1R(.85, k=6), hw=fl,
                    p3=PS(1., 'bayes', K=K, h=2, gamma_k=.7), **pool, **cm)
            # the full proposals: our eviction + the same P1 (k6 where the link is not saturated) + ProMoE-style
            # 3-chunk copies with preemption + farthest-layer victims for speculative copies
            kk = dict(k=6) if gpu != '4090' else {}
            ln = dict(chunks=3, real_lane=True, issue_gap_ms=.01)
            for fl_tag, hwx in (('', {}), ('floor ', dict(floor=True))):
                if fl_tag and gpu == '4090':
                    continue
                add(f'{b} {fl_tag}full A erd', stats='erd', pf_victim='fld', p1=P1R(.85, **kk), hw=dict(ln, **hwx),
                    **pool, **cm)
                add(f'{b} {fl_tag}full B k0.0 bayes', hz_cls=4, pf_victim='fld', p1=P1R(.85, **kk), hw=dict(ln, **hwx),
                    p3=PS(0., 'bayes', K=K, h=max(8, K)), **pool, **cm)
                for kap, hh, gk in ((.5, 2, .7), (1., 2, .7)):
                    add(f'{b} {fl_tag}full C k{kap} h{hh} g{gk} bayes', hz_cls=4, pf_victim='fld', p1=P1R(.85, **kk),
                        hw=dict(ln, **hwx), p3=PS(kap, 'bayes', K=K, h=hh, gamma_k=gk, window=2), **pool, **cm)
            add(f'{b} bound belady', stats='belady', **cm)
    if name == 'real_sys':
        # fairness twins for grid 'real' (same name prefix 'R', analysed together): every published-system
        # scheduler also in the other pool, with the 6-name P1 cutoff our non-4090 proposals use, and with the
        # floor constants for all of them; plus Bayesian configurations on the 4090 in the shared pool.
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        SYSX = (('lru', True, {}), ('vllm-lfru', True, dict(stats='rate')),
                ('mixoff', True, dict(pf_buffer=4, p1=dict(P1R(.85), issue=2))),
                ('promoe', True, dict(p1=P1R(.85, 2, cross=3, r_cross=.65),
                                      hw=dict(chunks=3, real_lane=True, issue_gap_ms=.01))),
                ('hobbit', False, dict(pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03))),
                ('moeinf', False, dict(stats='erd', pf_victim='fld', p1=P1R(.75))))
        ln = dict(chunks=3, real_lane=True, issue_gap_ms=.01)
        for cap, gpu in C_KEY:
            K = k_for(cap)
            b = f'R {gpu} C{cap}'
            cm = dict(cap=cap, gpu=gpu)
            for sname, part, kw in SYSX:
                own = f'{sname} part' if sname == 'lru' else sname      # the name used in grid 'real'
                alt = 'shared' if part else 'part'
                add(f'{b} sys {sname} {alt}', partition=not part, **kw, **cm)
                if gpu == '4090':
                    continue
                fl = dict(kw.get('hw', {}), floor=True)
                if sname not in ('promoe', 'hobbit'):                  # those two have floor twins in 'real'
                    add(f'{b} floor sys {own}', partition=part, **dict(kw, hw=fl), **cm)
                if 'p1' in kw:
                    k6 = dict(kw, p1=dict(kw['p1'], k=6))
                    add(f'{b} sys {sname} k6', partition=part, **k6, **cm)
                    add(f'{b} floor sys {sname} k6', partition=part, **dict(k6, hw=fl), **cm)
            if gpu == '4090':
                add(f'{b} our k0.0 bayes +P1 shared', hz_cls=4, pf_victim='fld', p1=P1R(.85),
                    p3=PS(0., 'bayes', K=K, h=max(8, K)), **cm)
                for kap, hh, gk in ((.5, 2, .7), (1., 2, .7), (1., 4, .85)):
                    add(f'{b} our k{kap} h{hh} g{gk} bayes +P1 shared', hz_cls=4, pf_victim='fld', p1=P1R(.85),
                        p3=PS(kap, 'bayes', K=K, h=hh, gamma_k=gk), **cm)
                add(f'{b} full B k0.0 bayes shared', hz_cls=4, pf_victim='fld', p1=P1R(.85), hw=ln,
                    p3=PS(0., 'bayes', K=K, h=max(8, K)), **cm)
                for kap, hh, gk in ((.5, 2, .7), (1., 2, .7)):
                    add(f'{b} full C k{kap} h{hh} g{gk} bayes shared', hz_cls=4, pf_victim='fld', p1=P1R(.85), hw=ln,
                        p3=PS(kap, 'bayes', K=K, h=hh, gamma_k=gk, window=2), **cm)
    if name == 'seq':
        # SeqMoE's eviction rule (lambda-discounted sum of per-step use probabilities over c = 8 steps,
        # arXiv 2609.12978) against ours (expected distance to the next use) on the same predictor, the same
        # 8-step horizon and the same calibrated probabilities: the rule alone. Eviction only (no P1), then
        # with the real grid's P1 (compare with the published schedulers). Run on 32 requests (stride 4).
        RK = dict(rank='score', rank_kappa=.7)
        for cap, gpu in ((821, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100'), (4894, 'pro6000')):
            pool = dict(partition=True) if gpu == '5090' else {}
            pt = 'part' if pool else 'shared'
            kk = dict(k=6) if gpu != '4090' else {}
            for kap in (0., 1., 2.):
                b = f'S {gpu} C{cap} {pt} k{kap}'
                cw = dict(cap=cap, gpu=gpu, hz_cls=4, **pool)
                for hh in ((8, 16) if cap >= 2015 else (8,)):
                    for lam in (.5, .95):
                        add(f'{b} h{hh} seq lam{lam}', p3=PS(kap, 'seqscore', K=hh, h=hh, lam=lam), **cw)
                    add(f'{b} h{hh} bayes', p3=PS(kap, 'bayes', K=hh, h=hh), **cw)
                # the literal reading of SeqMoE section 7.1: the next-step forecast goes to prefetch, the score
                # averages steps i+1..i+8
                add(f'{b} h9 seq lam0.5 skip1', p3=PS(kap, 'seqscore', K=9, h=9, lam=.5, skip=1), **cw)
                if kap > 0:
                    pw = dict(pf_victim='fld', p1=dict(P1(.85), **RK, **kk))
                    add(f'{b} h8 seq lam0.5 +P1', p3=PS(kap, 'seqscore', K=8, h=8, lam=.5), **pw, **cw)
                    add(f'{b} h8 bayes +P1', p3=PS(kap, 'bayes', K=8, h=8), **pw, **cw)
            add(f'S {gpu} C{cap} {pt} lru', cap=cap, gpu=gpu, **pool)
            add(f'S {gpu} C{cap} {pt} erd', cap=cap, gpu=gpu, stats='erd', **pool)
            add(f'S {gpu} C{cap} {pt} belady', cap=cap, gpu=gpu, stats='belady', **pool)
    if name == 'seqsys':
        # SeqMoE as a published-system baseline (arXiv 2609.12978): CacheScore eviction (lambda 0.5, c = 8 steps),
        # next-token prefetch with k' = k + 3 names led by >= L/2 layers, one global pool, no same-token P1; its predictor
        # at several predictor quality settings. A comparison uses the same predictor with the Bayesian key
        # + P1 (the hacc configuration) and the bayes key + SeqMoE's prefetch. 64 requests, pairs with grid 'real'.
        RK = dict(rank='score', rank_kappa=.7)
        HB = {636: 4, 821: 4, 1268: 6, 2015: 16, 3987: 32, 4894: 32}      # our best horizon per size (hacc)
        for cap, gpu in ((636, '4090'), (821, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100'), (4894, 'pro6000')):
            pool = dict(partition=True) if gpu == '5090' else {}
            kk = dict(k=6) if gpu != '4090' else {}
            pfw = dict(pf_k=11, prefetch=L // 2, window=L // 2)
            for kap in (0., .5, 1., 1.4):
                b = f'Q {gpu} C{cap} k{kap}'
                cm = dict(cap=cap, gpu=gpu, hz_cls=4)
                add(f'{b} seqmoe', p3=PS(kap, 'seqscore', K=8, h=8, lam=.5, **pfw), **cm)
                if kap >= 1.:
                    add(f'{b} seqmoe lam0.95', p3=PS(kap, 'seqscore', K=8, h=8, lam=.95, **pfw), **cm)
                for hh in sorted({8, HB[cap]}):
                    add(f'{b} ours P1 h{hh}', p3=PS(kap, 'bayes', K=max(k_for(cap), hh), h=hh), pf_victim='fld',
                        p1=dict(P1(.85), **RK, **kk), **pool, **cm)
                add(f'{b} ours pf11', p3=PS(kap, 'bayes', K=max(k_for(cap), 8), h=8, **pfw), **cm)
    if name == 'topk':
        # SeqMoE-style prefetch from the next-token forecast (lead >= L/2 layers: the first half at the token
        # boundary, then a 47-layer window) with k' names per layer in the predictor's confidence order,
        # optionally capped per layer; eviction by the bayes key on the 8 names; one shared pool, no P1.
        # Does widening to k' = k + 3 = 11 cost transfers? Hit rate is recorded next to decode time.
        for cap, gpu in ((821, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100'), (4894, 'pro6000')):
            K = max(k_for(cap), 8)
            for kap in (1., 1.4):
                b = f'T {gpu} C{cap} k{kap}'
                cw = dict(cap=cap, gpu=gpu, hz_cls=4)
                pk = lambda **x: PS(kap, 'bayes', K=K, h=8, **x)
                add(f'{b} evict only', p3=pk(), **cw)
                for kp in (6, 8, 11):
                    add(f'{b} pf{kp}', p3=pk(pf_k=kp, prefetch=L // 2, window=L // 2), **cw)
                for kp in (8, 11):
                    for cp in (1, 2):      # copy budget per layer (SeqMoE: capacity before the deadline)
                        add(f'{b} pf{kp} cap{cp}', p3=pk(pf_k=kp, pf_n=cp, prefetch=L // 2, window=L // 2), **cw)
                add(f'{b} P1 k6', p3=pk(), pf_victim='fld',
                    p1=dict(P1(.85), rank='score', rank_kappa=.7, **({} if gpu == '4090' else dict(k=6))), **cw)
    if name in ('hacc_s', 'hacc_l', 'hacc_x', 'hacc_xs'):
        # how far and how well must the predictor see: flat accuracy (gamma_k 1) for h tokens from the next
        # one, nothing beyond (prior only); the key reads the whole horizon (K >= h). Our eviction + the
        # real grid's P1 (0.85, imperfect ranking; 6 names where the link is not saturated), compared with
        # the fastest published-system scheduler of the real grid on the same requests.
        # h spans the cache lifetime (slots / evictions per token, cap2 erd): 4090 1.4-2, 5090 4, L40S 10,
        # H100 50, PRO 6000 100 tokens
        # kappa 0 (the ID-only predictor, realizable now) at the same h and K is the control: W minus it is the
        # value of token-level evidence. hacc_x: the error-structure band (sigma 0.5: false names spread beyond
        # the recent experts) and the floor constants at the non-4090 points.
        RK = dict(rank='score', rank_kappa=.7)
        PTS_S = ((636, '4090', (2, 3, 4, 6)), (821, '4090', (2, 3, 4, 6)))
        PTS_L = ((1268, '5090', (2, 3, 4, 6, 8)), (2015, 'l40s', (2, 4, 8, 12, 16)), (3987, 'h100', (4, 8, 16, 32)),
                 (4894, 'pro6000', (4, 8, 16, 32)))
        FLH = {'5090': (2, 4, 8), 'l40s': (4, 8, 16), 'h100': (8, 16, 32), 'pro6000': (8, 16, 32)}
        pts = PTS_S if name in ('hacc_s', 'hacc_xs') else PTS_L          # hacc_xs: the 4090 part of hacc_x
        for cap, gpu, hs in pts:
            pool = dict(partition=True) if gpu == '5090' else {}    # the better pool with a predictor (pred2 / pf2)
            pt = 'part' if pool else 'shared'
            kk = dict(k=6) if gpu != '4090' else {}
            for hh in hs:
                cw = dict(cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK, **kk), **pool)
                K2 = max(k_for(cap), hh)
                tail = ' k6' if kk else ''
                if name not in ('hacc_x', 'hacc_xs'):
                    for kap in (0., .5, .75, 1., 1.5, 2.):
                        add(f'W {gpu} C{cap} {pt} k{kap} h{hh} bayes +P1{tail}', p3=PS(kap, 'bayes', K=K2, h=hh), **cw)
                    continue
                for kap in (1., 2.):
                    add(f'W {gpu} C{cap} {pt} k{kap} h{hh} sig0.5 bayes +P1{tail}',
                        p3=PS(kap, 'bayes', K=K2, h=hh, sigma=.5), **cw)
                if hh in FLH.get(gpu, ()):
                    for kap in (0., 1., 2.):
                        add(f'W {gpu} C{cap} {pt} floor k{kap} h{hh} bayes +P1{tail}', p3=PS(kap, 'bayes', K=K2, h=hh),
                            hw=dict(floor=True), **cw)
    if name in ('lhacc_s', 'lhacc_l'):
        # grid hacc_s / hacc_l with the layer-wise predictor (engine p3 unit 'layer'): at every layer the newest
        # prediction names layers l+1 .. l+D, D = h x L (the same reach as the token horizon h), flat strength
        # kappa; same bayes key, K, pool, hazard and P1 as the W rows, so WL minus W isolates the unit.
        RK = dict(rank='score', rank_kappa=.7)
        PTS_S = ((636, '4090', (2, 3, 4, 6)), (821, '4090', (2, 3, 4, 6)))
        PTS_L = ((1268, '5090', (2, 3, 4, 6, 8)), (2015, 'l40s', (2, 4, 8, 12, 16)), (3987, 'h100', (4, 8, 16, 32)),
                 (4894, 'pro6000', (4, 8, 16, 32)))
        for cap, gpu, hs in (PTS_S if name == 'lhacc_s' else PTS_L):
            pool = dict(partition=True) if gpu == '5090' else {}
            pt = 'part' if pool else 'shared'
            kk = dict(k=6) if gpu != '4090' else {}
            tail = ' k6' if kk else ''
            for hh in hs:
                cw = dict(cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK, **kk), **pool)
                for kap in (0., .5, .75, 1., 1.5, 2.):
                    add(f'WL {gpu} C{cap} {pt} k{kap} D{hh * L} bayes +P1{tail}',
                        p3=PL(hh * L, [kap], K=max(k_for(cap), hh)), **cw)
    if name == 'lseqsys':
        # grid seqsys, our rows with the layer-wise predictor (SeqMoE itself keeps its next-token predictor, as
        # published; its rows are read from seqsys). 'ours pf11' -> layer-wise prefetch: the 11 best names of every
        # target 1..47 layers ahead (SeqMoE's k' = k + 3, lead L/2), no P1.
        RK = dict(rank='score', rank_kappa=.7)
        HB = {636: 4, 821: 4, 1268: 6, 2015: 16, 3987: 32, 4894: 32}
        for cap, gpu in ((636, '4090'), (821, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100'), (4894, 'pro6000')):
            pool = dict(partition=True) if gpu == '5090' else {}
            kk = dict(k=6) if gpu != '4090' else {}
            for kap in (0., .5, 1., 1.4):
                b = f'QL {gpu} C{cap} k{kap}'
                cm = dict(cap=cap, gpu=gpu, hz_cls=4)
                for hh in sorted({8, HB[cap]}):
                    add(f'{b} ours P1 D{hh * L}', p3=PL(hh * L, [kap], K=max(k_for(cap), hh)), pf_victim='fld',
                        p1=dict(P1(.85), **RK, **kk), **pool, **cm)
                add(f'{b} ours pf11', p3=PL(8 * L, [kap], K=max(k_for(cap), 8), lw_pf_k=11, lw_pf_win=L // 2), **cm)
    if name == 'lextra':
        # layer-wise twins of the token-level rows the deck cites outside the main grids. Token rows with
        # PS(kappa, K=K, h=max(8, K)) read min(h, K + 1) tokens, so the twin reach is D = min(max(8, K), K + 1) x L.
        RK = dict(rank='score', rank_kappa=.7)
        E8, E4 = 18_878_976, 10_616_832
        reach = lambda K: min(max(8, K), K + 1) * L
        # pf2 'F 4090 C821 shared k{0,1} bayes' and '+P3 W2' (prefetch the names of the next 2 layers)
        K = k_for(821)
        for kap in (0., 1.):
            add(f'XL 4090 C821 shared k{kap} bayes', cap=821, gpu='4090', hz_cls=4, p3=PL(reach(K), [kap], K=K))
        add('XL 4090 C821 shared k0.0 bayes +W2', cap=821, gpu='4090', hz_cls=4,
            p3=PL(reach(K), [0.], K=K, lw_pf_k=8, lw_pf_win=2))
        # prec2 'P 4090 int4 C1459 k1.0 bayes': INT4 experts in the same VRAM
        c4 = int(821 * E8 / E4)
        K = k_for(c4)
        add(f'XL 4090 int4 C{c4} k1.0 bayes', cap=c4, gpu='4090', hw=dict(e_bytes=E4), hz_cls=4,
            p3=PL(reach(K), [1.], K=K))
        for cap, gpu in ((3987, 'h100'), (4894, 'pro6000')):
            K = k_for(cap)
            # prompt2 'W {gpu} C{cap} +128 k1.0 bayes' and the recorded-prefill twin
            for ex in (0, 128):
                add(f'XL {gpu} C{cap} +{ex} k1.0 bayes', cap=cap, gpu=gpu, hz_cls=4, p3=PL(reach(K), [1.], K=K),
                    **({'prompt_extra': ex} if ex else {}))
            # topk 'T {gpu} C{cap} k{kap} evict only' (8 tokens, no P1, no prefetch)
            for kap in (1., 1.4):
                add(f'XL {gpu} C{cap} k{kap} evict only', cap=cap, gpu=gpu, hz_cls=4,
                    p3=PL(8 * L, [kap], K=max(K, 8)))
            # hacc_x 'W {gpu} C{cap} shared k{kap} h32 sig0.5 bayes +P1 k6': false names spread wider
            for kap in (1., 2.):
                add(f'WL {gpu} C{cap} shared k{kap} D{32 * L} sig0.5 bayes +P1 k6', cap=cap, gpu=gpu, hz_cls=4,
                    pf_victim='fld', p1=dict(P1(.85), **RK, k=6), p3=PL(32 * L, [kap], K=max(K, 32), sigma=.5))
    if name == 'fu1':
        # Follow-up configurations.
        RK = dict(rank='score', rank_kappa=.7)
        E8, E4 = 18_878_976, 10_616_832
        # (1) INT4 eviction-only row with the K rule of the other rows (K = max(k_for, D/L)); FP8 twin likewise
        c4 = int(821 * E8 / E4)
        for tag, cap, hw in (('fp8', 821, {}), ('int4', c4, dict(e_bytes=E4))):
            b = f'FU {tag} 4090 C{cap}'
            add(f'{b} lru part', cap=cap, gpu='4090', partition=True, **({'hw': hw} if hw else {}))
            for D in (376, 470):
                add(f'{b} k1.0 D{D} evict', cap=cap, gpu='4090', hz_cls=4, p3=PL(D, [1.], K=max(k_for(cap), -(-D // L))),
                    **({'hw': hw} if hw else {}))
        # (2) L40S with the SeqMoE-class predictor (kappa 1.4) at 188 layers (and 376 for the curve)
        for D in (188, 376):
            add(f'FU l40s C2015 k1.4 ours P1 D{D}', cap=2015, gpu='l40s', hz_cls=4, pf_victim='fld',
                p1=dict(P1(.85), **RK, k=6), p3=PL(D, [1.4], K=max(k_for(2015), -(-D // L))))
        # (3) the ID-only predictor at 94 / 188 layers (lwise has it only at 376)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        for D in (94, 188):
            add(f'FU 4090 C821 lay k0.0 D{D}', p3=PL(D, [0.], K=max(k_for(821), -(-D // L))), **cw)
        # (5) fld vs policy victims for our P1 copies at the big caches (P1 k = 6 there: more non-demand copies);
        #     the fld rows equal lhacc_l's WL rows (same cfg), so they double as a reproduction check
        for cap, gpu, Ds in ((2015, 'l40s', (752, 1504)), (3987, 'h100', (1504, 3008)), (4894, 'pro6000', (3008,))):
            for D in Ds:
                for pv, pvn in (('fld', ''), ('policy', ' pv')):
                    add(f'FU WL {gpu} C{cap} shared k1.0 D{D} bayes +P1 k6{pvn}', cap=cap, gpu=gpu, hz_cls=4,
                        pf_victim=pv, p1=dict(P1(.85), **RK, k=6), p3=PL(D, [1.], K=max(k_for(cap), D // L)))
        # (4) our rule when the request starts from the cache the previous request left behind (warm_prev)
        for cap, gpu, D, kk in ((821, '4090', 376, {}), (2015, 'l40s', 1504, dict(k=6)), (3987, 'h100', 3008, dict(k=6))):
            b = f'FU {gpu} C{cap}'
            ours = dict(cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK, **kk),
                        p3=PL(D, [1.], K=max(k_for(cap), -(-D // L))))
            for wt, wk in (('cold', {}), ('warm', dict(warm_prev=True))):
                add(f'{b} {wt} lru part', cap=cap, gpu=gpu, partition=True, **wk)
                add(f'{b} {wt} moeinf part', stats='erd', pf_victim='fld', p1=dict(P1(.75), **RK), partition=True,
                    cap=cap, gpu=gpu, **wk)
                add(f'{b} {wt} belady', stats='belady', cap=cap, gpu=gpu, **wk)
                add(f'{b} {wt} k1.0 D{D}', **ours, **wk)
                add(f'{b} {wt} k0.0 D{D}', **dict(ours, p3=PL(D, [0.], K=max(k_for(cap), -(-D // L)))), **wk)
    if name == 'fu2':
        # robustness of the layer-wise headline (2026-10-10): (a) the independent request sample val2 (never run:
        # grid rep2 was defined but not run), (b) other draws of the synthetic predictor's noise, (c) longer prompts
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        K = k_for(821)
        lay = lambda kap, D=376, **kw: dict(cw, p3=PL(D, [kap], K=max(K, -(-D // L))), **kw)
        base = {'moeinf part': dict(stats='erd', pf_victim='fld', p1=dict(P1(.75), **RK), partition=True, cap=821, gpu='4090'),
                'lru part': dict(partition=True, cap=821, gpu='4090'),
                'belady': dict(stats='belady', cap=821, gpu='4090')}
        ours = {'lay k1.0 D376': lay(1.), 'lay k0.0 D376': lay(0.), 'lay k2.0 D376': lay(2.), 'lay k1.0 D188': lay(1., 188),
                'lay decay D376': dict(cw, p3=PL(376, LW_DECAY, K=max(K, 4))),
                'lay k1.0 D376 pv': dict(lay(1.), pf_victim='policy')}
        for n, c in {**base, **ours}.items():                                   # (a)
            add(f'V2 4090 C821 {n}', split='validation2', **c)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        sp = dict(cap=821, gpu='4090', hybrid=HH('split', 'desk2dpc', act_path='zero_copy'))
        db = dict(cap=821, gpu='4090', hybrid=HH('dynamic', 'desk2dpc', admit='better', act_path='zero_copy'))
        dy = dict(cap=821, gpu='4090', hybrid=HH('dynamic', 'desk2dpc', admit='all', act_path='zero_copy'))
        lp = lambda kap: dict(hz_cls=4, pf_victim='policy', p3=PL(376, [kap], K=max(K, 4)))
        add('V2 HR desk2dpc zero_copy split erd part', split='validation2', stats='erd', partition=True, **sp)
        add('V2 HR desk2dpc zero_copy split lay k1.0 D376 noP1 pv', split='validation2', **lp(1.), **sp)
        add('V2 HR desk2dpc zero_copy dynamic lru', split='validation2', **dy)
        add('V2 HR desk2dpc zero_copy dynamic better lay k1.0 D376 pv', split='validation2', **lp(1.), **db)
        for off in (1000, 2000):                                                # (b)
            for n in ('lay k1.0 D376', 'lay k0.0 D376', 'lay k2.0 D376'):
                add(f'SD 4090 C821 {n} s{off}', seed_off=off, **ours[n])
        for ex in (128, 512):                                                   # (c)
            for n, c in {**base, 'lay k1.0 D376': ours['lay k1.0 D376'], 'lay k0.0 D376': ours['lay k0.0 D376']}.items():
                add(f'PX 4090 C821 +{ex} {n}', prompt_extra=ex, **c)
    if name == 'fu3':
        # how much of the P1 prefetch gains rests on its optimistic ranking (default: every right name before every
        # wrong one; 'score': rank_kappa 0.7, a wrong name outranks a right one w.p. 0.045; 'random': uninformed)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                b = f'H3 C821 {host} {ap}'
                for rk in ('score', 'random'):
                    add(f'{b} split +P1 issue4 rank{rk}', cap=821, gpu='4090', partition=True, pf_victim='fld',
                        p1=dict(P1(), issue=4, rank=rk), hybrid=HH('split', host, act_path=ap))
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld')
        for rk in ('random',):
            add(f'FU3 4090 C821 sys moeinf part rank{rk}', stats='erd', pf_victim='fld', partition=True, cap=821,
                gpu='4090', p1=dict(P1(.75), rank=rk, rank_kappa=.7))
            add(f'FU3 4090 C821 lay k1.0 D376 rank{rk}', p1=dict(P1(.85), rank=rk, rank_kappa=.7),
                p3=PL(376, [1.], K=max(k_for(821), 4)), **cw)
            add(f'FU3 4090 C821 lay k0.0 D376 rank{rk}', p1=dict(P1(.85), rank=rk, rank_kappa=.7),
                p3=PL(376, [0.], K=max(k_for(821), 4)), **cw)
            add(f'FU3 4090 C821 lru part +P1 rank{rk}', partition=True, cap=821, gpu='4090', pf_victim='fld',
                p1=dict(P1(.85), issue=4, rank=rk))
        add('FU3 4090 C821 lru part +P1 rankopt', partition=True, cap=821, gpu='4090', pf_victim='fld',
            p1=dict(P1(.85), issue=4))
    if name == 'fu4':
        # the statistics-only eviction rule of the published systems (erd, MoE-Infinity-like) in dynamic mode, so the
        # dynamic gains of our key (also ID-only / logit1) are measured against more than LRU; plus the
        # prior-only key (hazard: our key without any predictor evidence)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                b = f'HR C821 {host} {ap}'
                for adm in ('all', 'better'):
                    dd = dict(cap=821, gpu='4090', hybrid=HH('dynamic', host, admit=adm, act_path=ap))
                    tag = '' if adm == 'all' else ' better'
                    add(f'{b} dynamic{tag} erd pv', stats='erd', pf_victim='policy', **dd)
                    add(f'{b} dynamic{tag} erd part', stats='erd', partition=True, **dd)
                    add(f'{b} dynamic{tag} hazard pv', hz_cls=4, pf_victim='policy',
                        p3=P3S('hazard', .5, K=max(k_for(821), 4)), **dd)
    if name == 'fu5':
        # open points of the 2026-10-10 audit (AUTONOMOUS_20261010.md 7):
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        # (1) link sweep: our row (lhacc_s cfg) with fld vs pv victims, and the two baselines, at 96 / 160 / 256 GB/s
        for link in (96., 160., 256.):
            hwl = dict(link_gbs=link)
            b = f'L5 4090 C821 link{int(link)}'
            ours = dict(cap=821, gpu='4090', hz_cls=4, p1=dict(P1(.85), **RK), p3=PL(376, [1.], K=max(k_for(821), 4)), hw=hwl)
            add(f'{b} ours fld', pf_victim='fld', **ours)
            add(f'{b} ours pv', pf_victim='policy', **ours)
            add(f'{b} sys moeinf part', stats='erd', pf_victim='fld', p1=P1R(.75), partition=True, cap=821, gpu='4090', hw=hwl)
            add(f'{b} sys hobbit part', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03), partition=True, cap=821, gpu='4090', hw=hwl)
        # (2) big caches with an uninformed P1 ranking: baselines (top-6 variants) and ours; plus ours without P1
        for cap, gpu, D in ((2015, 'l40s', 1504), (3987, 'h100', 3008), (4894, 'pro6000', 3008)):
            b = f'B5 {gpu} C{cap}'
            cm = dict(cap=cap, gpu=gpu)
            add(f'{b} sys hobbit k6 rankrandom', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03, k=6, rank='random'), **cm)
            add(f'{b} sys moeinf k6 rankrandom', stats='erd', pf_victim='fld', p1=dict(P1R(.75), k=6, rank='random'), **cm)
            pl = PL(D, [1.], K=max(k_for(cap), D // L))
            add(f'{b} ours k1.0 D{D} +P1 k6 rankrandom', hz_cls=4, pf_victim='fld',
                p1=dict(P1(.85), rank='random', rank_kappa=.7, k=6), p3=pl, **cm)
            add(f'{b} ours k1.0 D{D} evict', hz_cls=4, p3=pl, **cm)
            add(f'{b} ours k0.0 D{D} evict', hz_cls=4, p3=PL(D, [0.], K=max(k_for(cap), D // L)), **cm)
        # (3) SeqMoE-class predictor without P1 at the 4090 sizes (vs 'Q 4090 C{cap} k1.4 seqmoe')
        for cap in (636, 821):
            add(f'Q5 4090 C{cap} k1.4 D376 evict', cap=cap, gpu='4090', hz_cls=4, p3=PL(376, [1.4], K=max(k_for(cap), 4)))
    if name == 'fu6':
        # split mode: the statistics rule erd in the shared pool as well (hybrule ran erd per-layer only; in dynamic
        # mode erd shared/pv was the fastest rule without a predictor, grid fu4)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                sp = dict(cap=821, gpu='4090', hybrid=HH('split', host, act_path=ap))
                add(f'HR C821 {host} {ap} split erd', stats='erd', **sp)
                add(f'HR C821 {host} {ap} split erd pv', stats='erd', pf_victim='policy', **sp)
    if name == 'ext2':
        # the learned ID-history predictor (logit1) where CPU computes misses (dynamic: admit by key, pv; split:
        # eviction only) and at the big GPU-only caches (names beyond staleness 6 reuse the 6-token model)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        K = max(k_for(821), 4)
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                b = f'HR C821 {host} {ap}'
                db = dict(cap=821, gpu='4090', hybrid=HH('dynamic', host, admit='better', act_path=ap))
                add(f'{b} dynamic better logit1 D376 pv', hz_cls=4, pf_victim='policy', p3=PLX(376, 'logit1', K=K), **db)
            sp = dict(cap=821, gpu='4090', hybrid=HH('split', host, act_path='zero_copy'))
            add(f'HR C821 {host} zero_copy split logit1 D376 noP1', hz_cls=4, pf_victim='fld', p3=PLX(376, 'logit1', K=K), **sp)
        RK = dict(rank='score', rank_kappa=.7)
        for cap, gpu, Ds in ((2015, 'l40s', (752, 1504)), (3987, 'h100', (1504, 3008))):
            for D in Ds:
                add(f'EX {gpu} C{cap} shared logit1 D{D} bayes +P1 k6', cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld',
                    p1=dict(P1(.85), **RK, k=6), p3=PLX(D, 'logit1', K=max(k_for(cap), D // L)))
    if name == 'ext3':
        # the GRU sequence predictor (predictor_seq.py, skip features; trained locally on cal[64:256]) in the key
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        for D in (94, 188, 376):
            add(f'EX 4090 C821 gru1 D{D}', p3=PLX(D, 'gru1', K=max(k_for(821), -(-D // L))), **cw)
        add('EX 4090 C636 gru1 D376', p3=PLX(376, 'gru1', K=max(k_for(636), 4)), **dict(cw, cap=636))
        add('EX 4090 C636 logit1 D376 n64', p3=PLX(376, 'logit1', K=max(k_for(636), 4)), **dict(cw, cap=636))
        for D in (752, 1504):
            add(f'EX l40s C2015 shared gru1 D{D} bayes +P1 k6', cap=2015, gpu='l40s', hz_cls=4, pf_victim='fld',
                p1=dict(P1(.85), **RK, k=6), p3=PLX(D, 'gru1', K=max(k_for(2015), D // L)))
    if name == 'fu7':
        # cache x link grid (meeting_20261009/capgrid, grid_srv.make_cfg) cells with baseline link load <= 1.2:
        # compare fld and pv victim selection with the two baseline configurations.
        src = {c['name']: c for g in ('lhacc_s', 'real', 'real_sys') for c in grid(g)}
        for cap, link in ((1459, 160.), (2015, 160.), (3000, 96.), (3000, 160.)):
            hh = max(4, round(4 * cap / 821))
            for n, tag in (('R 4090 C821 sys hobbit part', 'hobbit part'), ('R 4090 C821 sys moeinf part', 'moeinf part'),
                           ('R 4090 C821 sys moeinf', 'moeinf'), ('WL 4090 C821 shared k1.0 D376 bayes +P1', 'ours')):
                c = json.loads(json.dumps(src[n]))
                c['cap'], c['hw'] = cap, dict(c.get('hw', {}), link_gbs=link)
                if tag == 'ours':
                    c['p3']['D'], c['p3']['K'] = hh * L, max(k_for(cap), hh)
                    for pv in ('fld', 'policy'):
                        out.append(dict(c, name=f'G7 C{cap} link{int(link)} ours {pv}', pf_victim=pv))
                else:
                    out.append(dict(c, name=f'G7 C{cap} link{int(link)} {tag}'))
    if name in ('ext5', 'ext7'):
        # ext5: the GRU trained on 320 requests (cal[64:256] + val2), names 'gru2'; ext7: hidden 768 on 384 requests
        # (+ the odd val requests), names 'gru3'
        gn = 'gru2' if name == 'ext5' else 'gru3'
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        for D in (188, 376):
            add(f'EX 4090 C821 {gn} D{D}', p3=PLX(D, gn, K=max(k_for(821), -(-D // L))), **cw)
        add(f'EX 4090 C636 {gn} D376', p3=PLX(376, gn, K=max(k_for(636), 4)), **dict(cw, cap=636))
        add(f'EX l40s C2015 shared {gn} D752 bayes +P1 k6', cap=2015, gpu='l40s', hz_cls=4, pf_victim='fld',
            p1=dict(P1(.85), **RK, k=6), p3=PLX(752, gn, K=max(k_for(2015), 8)))
    if name == 'dec3':
        # 2026-10-11: split Belady's gain into WHEN (layer position, known for free) and WHETHER (which token reuses
        # the page), eviction only, shared pool unless 'part'. layerdist = position only (every page assumed reused at
        # its layer's next turn; ties LRU; NOT SpecMD Least-Stale, which protects current-token experts);
        # belady_tok = knows the reuse token but not the position in it (ties LRU, which inside a token is layer
        # order, i.e. anti-position); belady = both. 2026-10-12: grid dec3r adds belady_tokr (ties by a fixed random
        # rank per page, position-free).
        for cap in (188, 376, 529, 636, 752, 821):
            b = f'D3 4090 C{cap}'
            add(f'{b} lru', cap=cap, gpu='4090')
            add(f'{b} lru part', cap=cap, gpu='4090', partition=True)
            add(f'{b} layerdist', cap=cap, gpu='4090', stats='layerdist')
            add(f'{b} belady_tok', cap=cap, gpu='4090', stats='belady_tok')
            add(f'{b} belady', cap=cap, gpu='4090', stats='belady')
            add(f'{b} belady part', cap=cap, gpu='4090', stats='belady', partition=True)
    if name == 'lsx':
        # 2026-10-12: SpecMD Least-Stale in flowsim. Eviction only (shared pool, as dec3) at 4090 188-821 and L40S
        # 2015 / H100 cells; then with the same P1 as our rows (pf_victim policy: LS chooses every victim) at 636 / 821.
        for gpu, cap in [('4090', c) for c in (188, 376, 529, 636, 752, 821)] + [('l40s', 2015), ('h100', 3987)]:
            b = f'LS {gpu} C{cap}'
            for pol in ('ls_lo', 'ls_hi', 'ls_cyc', 'ls_t', 'ls_age'):
                add(f'{b} {pol}', cap=cap, gpu=gpu, stats=pol)
            if gpu != '4090':                       # 4090 references are the dec3 rows
                for pol in ('lru', 'layerdist', 'belady'):
                    add(f'{b} {pol}', cap=cap, gpu=gpu, stats=pol)
                add(f'{b} lru part', cap=cap, gpu=gpu, partition=True)
        RK = dict(rank='score', rank_kappa=.7)
        for cap in (636, 821):
            b = f'LS 4090 C{cap}'
            for pol in ('ls_lo', 'ls_hi', 'ls_cyc', 'ls_age', 'lru'):
                add(f'{b} {pol} +P1', cap=cap, gpu='4090', stats=pol, pf_victim='policy', p1=dict(P1(.85), **RK))
            add(f'{b} lru part +P1', cap=cap, gpu='4090', partition=True, pf_victim='policy', p1=dict(P1(.85), **RK))
    if name == 'dec3r':
        for cap in (188, 376, 529, 636, 752, 821):
            add(f'D3 4090 C{cap} belady_tokr', cap=cap, gpu='4090', stats='belady_tokr')
    if name in ('syn2', 'syn3'):
        # 2026-10-12: oracle compositions (synth_names.py ... o / o2): same rule, P1 and calibration as syn1
        RK = dict(rank='score', rank_kappa=.7)
        ED = (8, 32, 93, 188, 282)
        for nm in (SYN_O_NAMES if name == 'syn2' else SYN_O2_NAMES):
            for cap in (821, 636):
                add(f'SY 4090 C{cap} {nm} D376', cap=cap, gpu='4090', hz_cls=4, pf_victim='fld',
                    p1=dict(P1(.85), **RK), p3=PLXL(376, nm, 8, ED, K=max(k_for(cap), 4)))
    if name == 'ext9':
        # 2026-10-12: logitres (predictor_ext.py) = logit1 with a resident-focused model for recent experts
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        for cap in (821, 636, 752):
            add(f'EX 4090 C{cap} logitres D376', p3=PLX(376, 'logitres', K=max(k_for(cap), 4)), **dict(cw, cap=cap))
    if name == 'dec3x':
        # 2026-10-12: Belady's split at the larger caches (references: grid lsx's LS l40s / h100 rows)
        for gpu, cap in (('l40s', 2015), ('h100', 3987)):
            for pol in ('belady_tok', 'belady_tokr'):
                add(f'LS {gpu} C{cap} {pol}', cap=cap, gpu=gpu, stats=pol)
    if name in ('syn1', 'syn1c'):
        # 2026-10-11: same overall recall, different split between experts the last token used ('recent') and the
        # rest ('novel'): synth_names.py writes data/extl_syn_<level>_<variant>/ (names for every row from the history
        # only, one group) and their per-distance calibration. Same rule and P1 as the grul1 rows (extl1).
        RK = dict(rank='score', rank_kappa=.7)
        ED = (8, 32, 93, 188, 282)
        for nm in (SYN_NAMES if name == 'syn1' else SYN_C_NAMES):
            for cap in (821, 636):
                add(f'SY 4090 C{cap} {nm} D376', cap=cap, gpu='4090', hz_cls=4, pf_victim='fld',
                    p1=dict(P1(.85), **RK), p3=PLXL(376, nm, 8, ED, K=max(k_for(cap), 4)))
    if name in ('extl0', 'extl1'):
        # layer-wise offline predictors (PLXL). extl0: gru3's token-wise names replicated over the groups with gru3's
        # calibration -> must reproduce 'EX 4090 C821 gru3 D376' exactly (plumbing); extl1: the layer-wise GRU 'grul1'
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        if name == 'extl0':
            add('EXL 4090 C821 gru3rep D376', p3=PLXL(376, 'gru3rep', 8, cal='gru3', origin='layer', K=max(k_for(821), 4)), **cw)
        else:
            ED = (8, 32, 93, 188, 282)
            for D in (188, 376):
                add(f'EXL 4090 C821 grul1 D{D}', p3=PLXL(D, 'grul1', 8, ED, K=max(k_for(821), -(-D // L))), **cw)
            add('EXL 4090 C636 grul1 D376', p3=PLXL(376, 'grul1', 8, ED, K=max(k_for(636), 4)), **dict(cw, cap=636))
            add('EXL 4090 C821 grul1 D376 pv', p3=PLXL(376, 'grul1', 8, ED, K=max(k_for(821), 4)), **dict(cw, pf_victim='policy'))
            add('EXL l40s C2015 shared grul1 D752 bayes +P1 k6', cap=2015, gpu='l40s', hz_cls=4, pf_victim='fld',
                p1=dict(P1(.85), **RK, k=6), p3=PLXL(752, 'grul1', 8, ED, K=max(k_for(2015), 8)))
    if name == 'specmd1':
        # 2026-10-13: SpecMD's setting in flowsim: the cache carries over from the previous request (warm_prev) and
        # prefetch reaches 1 or 4 layers ahead (prefetched experts count as current for LS; pf_victim policy), so
        # prefill (TTFT) can lose prefetched experts before use ('collision misses')
        RK = dict(rank='score', rank_kappa=.7)
        for gpu, cap in (('4090', 376), ('4090', 821), ('l40s', 2015)):
            for pf, p1 in (('nopf', None), ('p1d1', dict(P1(.85, 1), **RK)), ('p1d4', dict(P1(.85, 4), **RK))):
                b = f'SM {gpu} C{cap} {pf}'
                kw = dict(cap=cap, gpu=gpu, warm_prev=True, pf_victim='policy', p1=p1)
                add(f'{b} lru warm', **kw)
                add(f'{b} lru part warm', partition=True, **kw)
                for pol in ('ls_age', 'ls_cyc', 'belady'):
                    add(f'{b} {pol} warm', stats=pol, **kw)
    if name == 'batch1':
        # 2026-10-13: batched decode (B requests in lockstep, union of their experts per layer), eviction only.
        # belady_h<D> = Belady that sees next uses only D layers ahead: the horizon an eviction oracle needs per (GPU, B).
        # Run with --reqs 64 --stride 1: a B-config uses requests i .. i+B-1 for i % B == 0 (same 64 requests for all B).
        for gpu, cap in (('4090', 821), ('l40s', 2015), ('h100', 3987)):
            for B in (1, 2, 4, 8):
                b = f'BT {gpu} C{cap} B{B}'
                add(f'{b} lru part', cap=cap, gpu=gpu, batch=B, partition=True)
                add(f'{b} lru', cap=cap, gpu=gpu, batch=B)
                add(f'{b} ls_age', cap=cap, gpu=gpu, batch=B, stats='ls_age')
                add(f'{b} belady', cap=cap, gpu=gpu, batch=B, stats='belady')
                for D in (16, 94, 188, 376, 752, 1504, 3008):
                    add(f'{b} belady_h{D}', cap=cap, gpu=gpu, batch=B, stats=f'belady_h{D}')
    if name == 'h94':
        # 2026-10-13: the one-token view (user): every predictor read only up to one token of layers ahead (D = 94,
        # the next opportunity of any cached expert), against the same rows at D = 376
        RK = dict(rank='score', rank_kappa=.7)
        ED = (8, 32, 93, 188, 282)
        for cap in (821, 636):
            cw = dict(cap=cap, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
            for D in (94, 376):
                Kd = max(k_for(cap), -(-D // L))
                b = f'H{D} 4090 C{cap}'
                for kap in (0., 1.):
                    add(f'{b} lay k{kap}', p3=PL(D, [kap], K=Kd), **cw)
                for nm in ('gru3', 'logit1'):
                    add(f'{b} {nm}', p3=PLX(D, nm, K=Kd), **cw)
                for nm in ('grul1', 'grulc4', 'syn_c_k1_rec', 'syn_o_cache', 'syn_o_cur', 'syn_o_rec4', 'syn_o_all', 'syn_o_nov'):
                    add(f'{b} {nm}', p3=PLXL(D, nm, 8, ED, K=Kd), **cw)
    if name == 'paper1':
        # 2026-10-13: one self-contained comparison for the write-up (same requests, same P1 for every proposal):
        # structure (shared / per-layer LRU, SpecMD LS), published schedulers (own predictors) and moeinf at our P1,
        # ID-history score, learned ID predictors, synthetic 0.66, the cache-content oracle and Belady, each in the
        # shared pool and in per-layer pools; serial predictor cost on grul1 (added to t_head per token); eviction-only
        # structure / statistics rows at L40S / H100
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        p1 = P1R(.85)
        ED = (8, 32, 93, 188, 282)
        th = hw_for('4090').t_head
        for cap in (188, 376, 636, 821):
            b = f'PP 4090 C{cap}'
            cm = dict(cap=cap, gpu='4090')
            Kd = max(k_for(cap), 4)
            for pt, pk in (('', {}), (' part', dict(partition=True))):
                add(f'{b} lru{pt} +P1', pf_victim='policy', p1=p1, **pk, **cm)
                add(f'{b} sys moeinf{pt}', stats='erd', pf_victim='fld', p1=P1R(.75), **pk, **cm)
                add(f'{b} erd{pt} +P1', stats='erd', pf_victim='fld', p1=p1, **pk, **cm)
                add(f'{b} k0.0{pt} +P1', hz_cls=4, pf_victim='fld', p1=p1, p3=PL(376, [0.], K=Kd), **pk, **cm)
                add(f'{b} k1.0{pt} +P1', hz_cls=4, pf_victim='fld', p1=p1, p3=PL(376, [1.], K=Kd), **pk, **cm)
                for nm in ('grul1', 'grulc4', 'syn_o_cache'):
                    add(f'{b} {nm}{pt} D376', hz_cls=4, pf_victim='fld', p1=p1, p3=PLXL(376, nm, 8, ED, K=Kd), **pk, **cm)
                add(f'{b} belady{pt}', stats='belady', **pk, **cm)
            for pol in ('ls_cyc', 'ls_age'):
                add(f'{b} {pol} +P1', stats=pol, pf_victim='policy', p1=p1, **cm)
            add(f'{b} sys hobbit', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03), **cm)
            add(f'{b} sys promoe part', partition=True, p1=P1R(.85, 2, cross=3, r_cross=.65),
                hw=dict(chunks=3, real_lane=True, issue_gap_ms=.01), **cm)
            if cap in (636, 821):
                for c in (2, 5, 10, 20, 40):
                    add(f'{b} grul1 D376 cost{c}', hz_cls=4, pf_victim='fld', p1=p1, hw=dict(t_head=th + c),
                        p3=PLXL(376, 'grul1', 8, ED, K=Kd), **cm)
        for gpu, cap in (('l40s', 2015), ('h100', 3987)):
            b = f'PP {gpu} C{cap}'
            cm = dict(cap=cap, gpu=gpu)
            for pt, pk in (('', {}), (' part', dict(partition=True))):
                for st in ('lru', 'erd', 'belady'):
                    add(f'{b} {st}{pt}', stats=st, **pk, **cm)
            for pol in ('ls_cyc', 'ls_age'):
                add(f'{b} {pol}', stats=pol, **cm)
    if name == 'pfx1':
        # 2026-10-14: does prefill fill the cache so that decode starts with a bulk retention decision? Eviction only,
        # cold start, per-step rows (step_log). Prompt: rec = recorded (median 16 tokens); u512 = recorded + 512
        # uncorrelated tokens (prompt2's +512); c128 / c512 / c2048 = recorded + n generated tokens correlated with the
        # request's own decode (pfx_gen.py: a calibrated SCENARIO, Spearman 0.80 at 512 tokens, built from the
        # aggregate decode profile only - no order or timing). erd-d / erd-pfsd: erd with the decaying prior for pages
        # not used in decode yet, f = q (information-free twin) / f = the prompt; parameters fitted on the recorded
        # calibration prompts (pfx_fit_v1.json 'rec'); erd-pfs: no decay (twin = erd); erd-pfsd*: parameters fitted
        # under the row's own scenario; erd-pfsd-x: the prompt of another request (null). Scenario-major order, so the
        # rec rows (reproduction gate against paper1) finish first.
        assert PFX_FIT.exists(), 'run pfx_gen first (data/pfx_fit_v1.json)'
        fit = json.loads(PFX_FIT.read_text(encoding='utf-8'))
        PF = lambda d, decay, f='own': dict(M=d['M'], a=d['a'], decay=decay, f=f)
        rd, rn = fit['rec']['decay'], fit['rec']['nodecay']
        SC = (('rec', {}), ('u512', dict(prompt_extra=512)), ('c128', dict(prompt_corr=128)),
              ('c512', dict(prompt_corr=512)), ('c2048', dict(prompt_corr=2048)))
        PTS = (('4090', 821, ('rec', 'c2048')), ('l40s', 2015, None), ('h100', 3987, None), ('pro6000', 4894, None))
        for sc, skw in SC:
            for gpu, cap, only in PTS:
                if only and sc not in only:
                    continue
                b = f'PX {gpu} C{cap} {sc}'
                cm = dict(cap=cap, gpu=gpu, step_log=True, **skw)
                for pt, pk in (('', {}), (' part', dict(partition=True))):
                    add(f'{b} lru{pt}', **pk, **cm)
                    add(f'{b} erd{pt}', stats='erd', **pk, **cm)
                    add(f'{b} erd-d{pt}', stats='erd', pfseed=PF(rd, 1, 'q'), **pk, **cm)
                    add(f'{b} erd-pfsd{pt}', stats='erd', pfseed=PF(rd, 1), **pk, **cm)
                    add(f'{b} belady{pt}', stats='belady', **pk, **cm)
                add(f'{b} erd-pfs', stats='erd', pfseed=PF(rn, 0), **cm)
                add(f'{b} erd-pfsd*', stats='erd', pfseed=PF(fit[sc]['decay'], 1), **cm)
                add(f'{b} erd-pfsd-x', stats='erd', pfseed=PF(rd, 1, 'other'), **cm)
                add(f'{b} ls_age', stats='ls_age', **cm)
    if name in ('pbc1', 'pbc2', 'pbcv3', 'pbcv3gru'):
        # 2026-10-14: the PbC statistics port (trace test decided PORT on val even and val3, out/pbc_tables.md; plan =
        # Cache and predictor configuration.
        # pbc1 (A, val even, --reqs 64 --stride 2): the EXL names of the bagged pbc-P / B1L+ / pbc-E models through h94's
        # rule, h94's controls rerun (identical configs: their records must equal h94's), + C821 D188.
        # pbc2 (B, val even): erd keyed by per-layer pi (run.PASS_STATS) with P1 in shared and per-layer pools at the
        # 4090 sizes, paper1's references (identical configs), the combined row (grul1's bayes key with erd-pbcp's pi as
        # its prior), and eviction-only rows at L40S C2015 / H100 C3987 (reported only).
        # pbcv3 (val3, --reqs 128): the decision rows of A and B, k0.0, and the references (prefix 'V3 '); pbcv3gru:
        # grul1 / grulc4 on val3, only once their val3 names exist (venv-torch).
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        ED = (8, 32, 93, 188, 282)
        HOOK = ('erd',) + PASS_STATS
        POOLS = (('', {}), (' part', dict(partition=True)))
        v3 = dict(split='validation3') if name.startswith('pbcv3') else {}
        pre = 'V3 ' if v3 else ''
        for cap in (821, 636):
            cw = dict(cap=cap, gpu='4090', hz_cls=4, pf_victim='fld', p1=P1R(.85), **v3)
            if name == 'pbc1':
                for D in (94, 376):
                    Kd = max(k_for(cap), -(-D // L))
                    for nm in ('pbcp', 'b1lp', 'pbce', 'grul1', 'grulc4'):
                        add(f'H{D} 4090 C{cap} {nm}', p3=PLXL(D, nm, 8, ED, K=Kd), **cw)
                    add(f'H{D} 4090 C{cap} lay k0.0', p3=PL(D, [0.], K=Kd), **cw)
                    add(f'H{D} 4090 C{cap} logit1', p3=PLX(D, 'logit1', K=Kd), **cw)
                if cap == 821:
                    for nm in ('pbcp', 'b1lp', 'grul1'):
                        add(f'H188 4090 C821 {nm}', p3=PLXL(188, nm, 8, ED, K=max(k_for(cap), 2)), **cw)
            Kd = max(k_for(cap), 4)
            if name == 'pbcv3gru':
                for nm in ('grul1', 'grulc4'):
                    add(f'V3 H376 4090 C{cap} {nm}', p3=PLXL(376, nm, 8, ED, K=Kd), **cw)
            if name == 'pbcv3':
                for nm in ('pbcp', 'b1lp', 'pbce'):
                    add(f'V3 H376 4090 C{cap} {nm}', p3=PLXL(376, nm, 8, ED, K=Kd), **cw)
                add(f'V3 H376 4090 C{cap} lay k0.0', p3=PL(376, [0.], K=Kd), **cw)
                src = {c['name']: c for c in grid('real') + grid('real_sys')}
                for k in ('sys moeinf', 'sys moeinf part', 'sys mixoff', 'sys hobbit part', 'sys promoe', 'sys lru part',
                          'bound belady'):
                    c = json.loads(json.dumps(src[f'R 4090 C{cap} {k}']))
                    c.update(name=f'V3 R 4090 C{cap} {k}', **v3)
                    out.append(c)
            if name in ('pbc2', 'pbcv3'):
                b = f'{pre}PB 4090 C{cap}'
                cm = dict(cap=cap, gpu='4090', **v3)
                for pt, pk in POOLS:
                    for st in HOOK:
                        add(f'{b} {st}{pt} +P1', stats=st, pf_victim='fld', p1=P1R(.85), **pk, **cm)
                    add(f'{b} lru{pt} +P1', pf_victim='policy', p1=P1R(.85), **pk, **cm)
                    if name == 'pbc2':
                        add(f'{b} sys moeinf{pt}', stats='erd', pf_victim='fld', p1=P1R(.75), **pk, **cm)
                        add(f'{b} belady{pt}', stats='belady', **pk, **cm)
                if name == 'pbc2':
                    add(f'{b} sys hobbit', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03), **cm)
                    add(f'{b} sys promoe part', partition=True, p1=P1R(.85, 2, cross=3, r_cross=.65),
                        hw=dict(chunks=3, real_lane=True, issue_gap_ms=.01), **cm)
                    for nm, kw in (('grul1', {}), ('grul1+pbcp', dict(lw_prior='erd-pbcp'))):
                        add(f'{b} {nm} D376', hz_cls=4, pf_victim='fld', p1=P1R(.85),
                            p3=PLXL(376, 'grul1', 8, ED, K=Kd, **kw), **cm)
        if name == 'pbc2':
            for gpu, cap in (('l40s', 2015), ('h100', 3987)):
                for pt, pk in POOLS:
                    for st in HOOK + ('lru',):
                        add(f'PB {gpu} C{cap} {st}{pt}', stats=st, cap=cap, gpu=gpu, **pk)
    if name in ('lsx2', 'lsx2v3'):
        # Combine token-level statistics with the layer axis from Least-Stale.
        # Engine LSX_POL: LS's class first (stale = not used / prefetched / P1-predicted in the current pass, below
        # current; the same ls_pass bit LS uses), erd's statistics inside the class. Row names (ASCII):
        #   ls+<src>-pi  = lsx_pi:  inside the class larger (1 - pi) / pi first (token axis only)    ("ls+erdπ", "ls+pbcpπ")
        #   ls+<src>-E   = lsx_e:   inside the class erd's E = d0 + L (1 - pi) / pi (layer distance included)
        #   ls+<src>-lex = lsx_lex: LS's whole layer axis (class, then ls_cyc's layer order), pi in place of the LRU
        #                  stamp among one layer's pages (= ls_cyc with a constant pi)
        #   pi-only <src> = lsx_tok: the statistics alone (lsx_pi without the class; = lru with a constant pi)
        #   <src> = erd (the shipped Stats model) | pbcp (the PbC hook, stats erd-pbcp); erdL (pbc2's twin, reported).
        # The 2 x 2 {LS class} x {layer distance d0} of one pi: pi-only (neither), erd pv (d0), ls+X-pi (class),
        # ls+X-E (both); ls_t = LS's class with LRU inside (= ls+X-pi with a constant pi), ls_cyc = ls+X-lex likewise.
        # 4090 188 / 376 / 636 / 821: paper1's P1 (0.85, rank score kappa 0.7). pf_victim: every LSX row uses 'policy'
        # (the engine refuses anything else: fld / window would pick prefetch victims ignoring the class) as LS's rows
        # do (the engine ignores pf_victim for LS); erd / erd-pbcp / erdL keep paper1's / pbc2's 'fld'; '<st> pv' = the
        # same with 'policy' (erd pv - erd = the pf_victim rule alone).
        # No per-layer pools: inside one layer's pool d0 is the same for every page (lsx_pi = lsx_e = lsx_lex there) and
        # the class bit separates only pages used or P1-named in this pass (P1 names are T3 until the layer's gate, then
        # keep the current class, wrong names included) from stale ones.
        # L40S C2015 / H100 C3987: eviction only (no prefetch: pf_victim plays no part).
        # References identical in config (lsx2_report checks them record for record): LX 4090 C* {ls_cyc, ls_age, erd}
        # +P1 = paper1 PP ...; LX 4090 C{636, 821} {erd, erd-pbcp, erdL} +P1 = pbc2 PB ...; LX {l40s, h100} {lru part,
        # ls_cyc, ls_age, erd} = paper1 PP ...; LX {l40s, h100} {lru part, erd, erd-pbcp} = pbc2 PB ...
        # Order: the decision rows (primary and secondary rule) of every cap first, then the attribution rows, then the
        # large GPUs. lsx2v3 (val3, --reqs 128 --stride 1; run only if lsx2's pre-registered rule passes on val even):
        # the decision rows and paper1's 4090 'sys' rows on val3 (prefix 'V3 ', split validation3).
        p1 = dict(P1(.85), rank='score', rank_kappa=.7)
        PV = dict(pf_victim='policy', p1=p1)
        LXD = (('ls_cyc +P1', dict(stats='ls_cyc', **PV)),
               ('ls_age +P1', dict(stats='ls_age', **PV)),
               ('erd-pbcp +P1', dict(stats='erd-pbcp', pf_victim='fld', p1=p1)),
               ('erd-pbcp pv +P1', dict(stats='erd-pbcp', **PV)),
               ('ls+pbcp-pi +P1', dict(stats='lsx_pi', pi='erd-pbcp', **PV)),
               ('ls+pbcp-E +P1', dict(stats='lsx_e', pi='erd-pbcp', **PV)),
               ('ls+pbcp-lex +P1', dict(stats='lsx_lex', pi='erd-pbcp', **PV)))
        LXA = (('erd +P1', dict(stats='erd', pf_victim='fld', p1=p1)),
               ('erd pv +P1', dict(stats='erd', **PV)),
               ('pi-only erd +P1', dict(stats='lsx_tok', pi='erd', **PV)),
               ('pi-only pbcp +P1', dict(stats='lsx_tok', pi='erd-pbcp', **PV)),
               ('ls+erd-pi +P1', dict(stats='lsx_pi', pi='erd', **PV)),
               ('ls+erd-E +P1', dict(stats='lsx_e', pi='erd', **PV)),
               ('ls+erd-lex +P1', dict(stats='lsx_lex', pi='erd', **PV)),
               ('ls_t +P1', dict(stats='ls_t', **PV)))
        CAPS4 = (188, 376, 636, 821)
        if name == 'lsx2':
            for part in (LXD, LXA):
                for cap in CAPS4:
                    for k, kw in part:
                        add(f'LX 4090 C{cap} {k}', cap=cap, gpu='4090', **kw)
                    if part is LXA and cap in (636, 821):
                        add(f'LX 4090 C{cap} erdL +P1', cap=cap, gpu='4090', stats='erdL', pf_victim='fld', p1=p1)
            for gpu, cap in (('l40s', 2015), ('h100', 3987)):
                b = f'LX {gpu} C{cap}'
                add(f'{b} lru part', stats='lru', cap=cap, gpu=gpu, partition=True)
                for st in ('ls_cyc', 'ls_age', 'erd', 'erd-pbcp'):
                    add(f'{b} {st}', stats=st, cap=cap, gpu=gpu)
                for src, tag in (('erd', 'erd'), ('erd-pbcp', 'pbcp')):
                    add(f'{b} pi-only {tag}', stats='lsx_tok', pi=src, cap=cap, gpu=gpu)
                    for pol, sx in (('lsx_pi', 'pi'), ('lsx_e', 'E'), ('lsx_lex', 'lex')):
                        add(f'{b} ls+{tag}-{sx}', stats=pol, pi=src, cap=cap, gpu=gpu)
        else:
            v3 = dict(split='validation3')
            pp = {c['name']: c for c in grid('paper1')}
            for cap in CAPS4:
                for k, kw in LXD:
                    add(f'V3 LX 4090 C{cap} {k}', cap=cap, gpu='4090', **kw, **v3)
                for k in ('sys moeinf', 'sys moeinf part', 'sys hobbit', 'sys promoe part'):
                    c = json.loads(json.dumps(pp[f'PP 4090 C{cap} {k}']))
                    c.update(name=f'V3 PP 4090 C{cap} {k}', **v3)
                    out.append(c)
    if name == 'extl3':
        # 2026-10-12: layer-wise GRUs trained on the eviction spec (predictor_seq trainlc): grulc0 = same loss as
        # grul1 but selected by the spec score (control), grulc1 / grulc4 = + lam x the cached-expert loss
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        ED = (8, 32, 93, 188, 282)
        for nm in ('grulc0', 'grulc1', 'grulc4'):
            for cap in (821, 636):
                add(f'EXL 4090 C{cap} {nm} D376', p3=PLXL(376, nm, 8, ED, K=max(k_for(cap), 4)), **dict(cw, cap=cap))
    if name == 'extl2':
        # the layer-wise GRU (grul1) where the CPU computes misses: ext8's rows (gru3) with PLXL, vs the erd rows of fu4 / fu6
        ED = (8, 32, 93, 188, 282)
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        K = max(k_for(821), 4)
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                db = dict(cap=821, gpu='4090', hybrid=HH('dynamic', host, admit='better', act_path=ap))
                add(f'HRL C821 {host} {ap} dynamic better grul1 D376 pv', hz_cls=4, pf_victim='policy',
                    p3=PLXL(376, 'grul1', 8, ED, K=K), **db)
            sp = dict(cap=821, gpu='4090', hybrid=HH('split', host, act_path='zero_copy'))
            add(f'HRL C821 {host} zero_copy split grul1 D376 noP1', hz_cls=4, pf_victim='fld',
                p3=PLXL(376, 'grul1', 8, ED, K=K), **sp)
    if name in ('ext4', 'ext6', 'ext8'):
        # the GRU predictor where the CPU computes misses (vs the erd rows of fu4 / fu6); ext6 = gru2 (320 requests),
        # ext8 = gru3 (hidden 768, 384 requests)
        gn = {'ext4': 'gru1', 'ext6': 'gru2', 'ext8': 'gru3'}[name]
        HH = lambda mode, host, **kw: dict(mode=mode, fix_admit=True, **HOSTS[host], **kw)
        K = max(k_for(821), 4)
        for host in ('desk2dpc', 'deskfast', 'hedt4ch', 'ws8ch'):
            for ap in ('lane', 'zero_copy'):
                db = dict(cap=821, gpu='4090', hybrid=HH('dynamic', host, admit='better', act_path=ap))
                add(f'HR C821 {host} {ap} dynamic better {gn} D376 pv', hz_cls=4, pf_victim='policy',
                    p3=PLX(376, gn, K=K), **db)
            sp = dict(cap=821, gpu='4090', hybrid=HH('split', host, act_path='zero_copy'))
            add(f'HR C821 {host} zero_copy split {gn} D376 noP1', hz_cls=4, pf_victim='fld', p3=PLX(376, gn, K=K), **sp)
    if name == 'ext1':
        # offline predictors in the layer-wise key (engine src 'ext', predictor_ext.py). k0rep must reproduce lwise's
        # 'LW 4090 C821 lay k0.0 D376' exactly; logit1 = the learned ID-history predictor (expert IDs + prefill usage)
        RK = dict(rank='score', rank_kappa=.7)
        cw = dict(cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK))
        add('EX 4090 C821 k0rep D376', p3=PLX(376, 'k0rep', K=max(k_for(821), 4)), **cw)
        for D in (94, 188, 376):
            add(f'EX 4090 C821 logit1 D{D}', p3=PLX(D, 'logit1', K=max(k_for(821), -(-D // L))), **cw)
        for cap in (636, 752):                     # the other realistic 4090 sizes (vs lwise_cap rows)
            add(f'EX 4090 C{cap} logit1 D376', p3=PLX(376, 'logit1', K=max(k_for(cap), 4)), **dict(cw, cap=cap))
    if name == 'lhacc_x':
        # grid hacc_x / hacc_xs with the layer-wise predictor: the sigma 0.5 error band at every point and reach,
        # and the floor constants at the non-4090 points (rows WL ... sig0.5 / floor)
        RK = dict(rank='score', rank_kappa=.7)
        PTS = ((636, '4090', (2, 3, 4, 6)), (821, '4090', (2, 3, 4, 6)), (1268, '5090', (2, 3, 4, 6, 8)),
               (2015, 'l40s', (2, 4, 8, 12, 16)), (3987, 'h100', (4, 8, 16, 32)), (4894, 'pro6000', (4, 8, 16, 32)))
        FLH = {'5090': (2, 4, 8), 'l40s': (4, 8, 16), 'h100': (8, 16, 32), 'pro6000': (8, 16, 32)}
        for cap, gpu, hs in PTS:
            pool = dict(partition=True) if gpu == '5090' else {}
            pt = 'part' if pool else 'shared'
            kk = dict(k=6) if gpu != '4090' else {}
            tail = ' k6' if kk else ''
            for hh in hs:
                cw = dict(cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK, **kk), **pool)
                K2 = max(k_for(cap), hh)
                for kap in (1., 2.):
                    add(f'WL {gpu} C{cap} {pt} k{kap} D{hh * L} sig0.5 bayes +P1{tail}',
                        p3=PL(hh * L, [kap], K=K2, sigma=.5), **cw)
                if hh in FLH.get(gpu, ()):
                    for kap in (0., 1., 2.):
                        add(f'WL {gpu} C{cap} {pt} floor k{kap} D{hh * L} bayes +P1{tail}',
                            p3=PL(hh * L, [kap], K=K2), hw=dict(floor=True), **cw)
    if name == 'capsys':
        # the published-system rows of grids real / real_sys (C752 rows) at the small 4090 caches of lwise_cap, so every
        # cache size has the fastest published system as its reference (names as in real: 'R 4090 C{cap} sys ...')
        src = [c for c in grid('real') + grid('real_sys') if c['name'].startswith('R 4090 C752 sys ')]
        for cap in (188, 376):
            for c in src:
                c2 = json.loads(json.dumps(c))
                c2['name'], c2['cap'] = c['name'].replace('C752', f'C{cap}'), cap
                out.append(c2)
    if name == 'lwcheck':
        # the incremental layer-wise update against the full recompute (lw_full): must be identical
        RK = dict(rank='score', rank_kappa=.7)
        for full in (False, True):
            t = ' full' if full else ''
            add(f'LC 4090 C821 k1.0 D376{t}', cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK),
                p3=PL(376, [1.], K=4, lw_full=full))
            add(f'LC 4090 C821 decay D376{t}', cap=821, gpu='4090', hz_cls=4, pf_victim='fld', p1=dict(P1(.85), **RK),
                p3=PL(376, LW_DECAY, K=4, lw_full=full))
            add(f'LC h100 C3987 k1.0 D3008{t}', cap=3987, gpu='h100', hz_cls=4, pf_victim='fld',
                p1=dict(P1(.85), **RK, k=6), p3=PL(3008, [1.], K=32, lw_full=full))
            add(f'LC 5090 C1268 k1.4 pf11{t}', cap=1268, gpu='5090', hz_cls=4,
                p3=PL(752, [1.4], K=8, lw_pf_k=11, lw_pf_win=L // 2, lw_full=full))
    if name in ('lwise', 'lwise_cap'):
        # layer-wise instead of token-level evidence for the eviction key (engine p3 unit 'layer'): at every
        # layer the newest prediction names layers l+1..l+D (possibly running into the next tokens). Same
        # bayes key, hazard prior, P1 prefetch and pool as hacc's 4090 rows; the token-level W rows and the
        # fastest published-system variant are rerun alongside on the same requests.
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        pts = ((821, '4090'),) if name == 'lwise' else LW_CAPS
        for cap, gpu in pts:
            K = k_for(cap)
            b = f'LW {gpu} C{cap}'
            cw = dict(cap=cap, gpu=gpu, hz_cls=4, pf_victim='fld', p1=P1R(.85))
            add(f'{b} sys moeinf part', stats='erd', pf_victim='fld', p1=P1R(.75), partition=True, cap=cap, gpu=gpu)
            add(f'{b} sys moeinf', stats='erd', pf_victim='fld', p1=P1R(.75), cap=cap, gpu=gpu)
            add(f'{b} lru part', partition=True, cap=cap, gpu=gpu)
            add(f'{b} belady', stats='belady', cap=cap, gpu=gpu)
            for kap in (0., 1.):
                add(f'{b} tok k{kap} h4', p3=PS(kap, 'bayes', K=max(K, 4), h=4), **cw)
            if name == 'lwise_cap':          # below one token's working set the per-layer pool may win
                add(f'{b} tok k1.0 h4 part', p3=PS(1., 'bayes', K=max(K, 4), h=4), partition=True, **cw)
            sweep = (((1., (1, 2, 4, 8, 16, 47, 94, 188, 376)), (2., (1, 4, 16, 94, 376)), (0., (376,)))
                     if name == 'lwise' else ((1., (1, 8, 94, 376)),))
            for kap, Ds in sweep:
                for D in Ds:
                    add(f'{b} lay k{kap} D{D}', p3=PL(D, [kap], K=max(K, -(-D // L))), **cw)
            for D in ((8, 94, 376) if name == 'lwise' else (376,)):
                add(f'{b} lay decay D{D}', p3=PL(D, LW_DECAY, K=max(K, -(-D // L))), **cw)
    if name == 'pfocc':
        # how many of the C slots prefetch itself holds (prefetched, not used yet, + the copy in flight): every
        # published-system scheduler of grid 'real' and our 4090 configuration, at the 4090 sizes
        RK = dict(rank='score', rank_kappa=.7)
        P1R = lambda r, D=1, **kw: dict(P1(r, D), **RK, **kw)
        for cap in (636, 821):
            cm = dict(cap=cap, gpu='4090', pf_track=True)
            b = f'PO 4090 C{cap}'
            add(f'{b} sys mixoff', partition=True, pf_buffer=4, p1=dict(P1R(.85), issue=2), **cm)
            add(f'{b} sys promoe', partition=True, p1=P1R(.85, 2, cross=3, r_cross=.65),
                hw=dict(chunks=3, real_lane=True, issue_gap_ms=.01), **cm)
            add(f'{b} sys hobbit', pf_victim='fld', p1=dict(P1R(.96, 3), dec=.03), **cm)
            add(f'{b} sys moeinf part', stats='erd', pf_victim='fld', p1=P1R(.75), partition=True, **cm)
            add(f'{b} tok k1.0 h4', hz_cls=4, pf_victim='fld', p1=P1R(.85), p3=PS(1., 'bayes', K=4, h=4), **cm)
            add(f'{b} seqmoe-like P1 D8', hz_cls=4, pf_victim='fld', p1=P1R(.85, 8), p3=PS(1., 'bayes', K=4, h=4), **cm)
    if name == 'hzn':
        # how far the predictor sees: names only the next h tokens (beyond: prior only), truth kept (gamma_k 1)
        # or fading 0.7 per token toward the ID-only floor; bayes key with the K chosen for the size
        for cap, gpu in ((821, '4090'), (1268, '5090'), (2015, 'l40s'), (3987, 'h100')):
            K = k_for(cap)
            for kap in (1., 2.):
                for hh in (1, 2, 4):
                    for gk in (1., .7):
                        add(f'M {gpu} C{cap} shared k{kap} h{hh} g{gk} bayes', cap=cap, gpu=gpu, hz_cls=4,
                            p3=PS(kap, 'bayes', h=hh, gamma_k=gk, K=K))
    if name == 'sel2':
        # hold-out choice of K (expected-distance horizon) per cache size, v2 data (split 'hold')
        for cap, gpu in C_KEY:
            for part in (False, True):
                pt = ' part' if part else ''
                add(f'Q2 C{cap}{pt} lru', cap=cap, gpu=gpu, partition=part, split='hold')
                for K in (2, 4, 8, 16):
                    add(f'Q2 C{cap}{pt} K{K} hazard', cap=cap, gpu=gpu, partition=part, split='hold', hz_cls=4,
                        p3=P3S('hazard', .5, K=K, h=max(8, K)))
                    for kap in (0., 1.):
                        add(f'Q2 C{cap}{pt} K{K} k{kap} bayes', cap=cap, gpu=gpu, partition=part, split='hold', hz_cls=4,
                            p3=PS(kap, 'bayes', K=K, h=max(8, K)))
    if name == 'soft_sel':
        # hold-out choice (calibration requests 24..31) of K, hazard classes, tau, votes
        for cap in (752, 1880):
            add(f'Q C{cap} lru', cap=cap, stats='lru', split='calibration')
            for ncls in (1, 4):
                for K, tail in ((1, 0), (2, 0), (3, 0), (4, 0), (8, 0), (8, 1)):
                    kk = dict(K=K, tail=tail)
                    add(f'Q C{cap} hz{ncls} K{K}{"t" if tail else ""} hazard', cap=cap, stats='lru', hz_cls=ncls,
                        split='calibration', p3=P3S('hazard', .45, **kk))
                    for rho in (.45, .6):
                        for m in ('bayes', 'bayes1'):
                            add(f'Q C{cap} hz{ncls} K{K}{"t" if tail else ""} r{rho} {m}', cap=cap, stats='lru',
                                hz_cls=ncls, split='calibration', p3=P3S(m, rho, **kk))
            for rho in (.45, .6):
                for tau in (.3, .5, .7):
                    add(f'Q C{cap} r{rho} conf{tau}', cap=cap, stats='lru', split='calibration', p3=P3S('conf', rho, tau=tau))
                for v in (2, 3, 4):
                    add(f'Q C{cap} r{rho} vote{v}', cap=cap, stats='lru', split='calibration', p3=P3S('vote', rho, votes=v))
                for m in ('hard', 'near', 'age_first'):
                    add(f'Q C{cap} r{rho} {m}', cap=cap, stats='lru', split='calibration', p3=P3S(m, rho))
        # K for the other cache sizes (and a longer K at 1880), popularity classes fixed at 4
        for cap, Ks in ((470, (2, 3, 4, 6, 8)), (1128, (2, 3, 4, 6, 8)), (752, (6,)), (1880, (6, 12, 16))):
            if cap in (470, 1128):
                add(f'Q C{cap} lru', cap=cap, stats='lru', split='calibration')
            for K in Ks:
                add(f'Q C{cap} hz4 K{K} hazard', cap=cap, stats='lru', hz_cls=4, split='calibration', p3=P3S('hazard', .45, K=K))
                for rho in (.45, .6):
                    for m in ('bayes', 'bayes1'):
                        add(f'Q C{cap} hz4 K{K} r{rho} {m}', cap=cap, stats='lru', hz_cls=4, split='calibration',
                            p3=P3S(m, rho, K=K, h=max(8, K)))
    if name == 'soft':
        # can a mediocre P3 (rho 0.45-0.6) be used without loss? integration mode x accuracy x
        # error structure / decay x cache size. Names: S C{cap} {set} r{rho} {mode}.
        # K (opportunities in the expected-distance key) and 4 popularity classes: chosen on
        # calibration requests 24..31 (grid soft_sel, out/soft_sel.md)
        ew = json.loads((ROOT / 'diagnostics/flowsim/out/decay.json').read_text(encoding='utf-8'))['acc']['ewma0.7'][:8]

        def modes(cap):
            for mk, mkw in SOFT_MODES:
                extra = dict(hz_cls=4) if mk in ('bayes', 'bayes1', 'conf') else {}
                if mk in ('bayes', 'bayes1'):
                    mkw = dict(mkw, K=K_SOFT[cap])
                yield mk, mkw, extra

        for cap in (470, 752, 1128, 1880):
            add(f'S C{cap} ref lru', cap=cap, stats='lru')
            add(f'S C{cap} ref belady', cap=cap, stats='belady')
            add(f'S C{cap} ref age', cap=cap, stats='lru', p3=P3S('age', .45))
            add(f'S C{cap} ref hazard', cap=cap, stats='lru', hz_cls=4, p3=P3S('hazard', .45, K=K_SOFT[cap]))
            for sk, skw in SOFT_SET:
                for rho in (.45, .6, .75, .9):
                    for mk, mkw, extra in modes(cap):
                        add(f'S C{cap} {sk} r{rho} {mk}', cap=cap, stats='lru', p3=P3S(rho=rho, **{**skw, **mkw}), **extra)
            # the realizable ID-only predictor (ewma of past routing): the same 8 per layer for every
            # target token, accuracy by distance as measured (decay.py)
            for mk, mkw, extra in modes(cap):
                add(f'S C{cap} ewma {mk}', cap=cap, stats='lru', p3=P3S(rho=ew[0], src='ewma', rho_j=ew, **mkw), **extra)
        for rho in (.45, .6, .75, .9):     # plain geometric decay to 0
            for mk, mkw, extra in modes(752):
                add(f'S C752 cg r{rho} {mk}', stats='lru', p3=P3S(rho=rho, corr=1., gamma=.85, **mkw), **extra)
    if name == 'trace':
        for n, kw in (('P0/lru', dict(stats='lru')), ('P1/lru', dict(stats='lru', p1=P1())),
                      ('P0+P3 h4 r0.9/lru', dict(stats='lru', p3=P3(4, .9))), ('P0/belady', dict(stats='belady'))):
            add(n, trace=(65,), **kw)
    if name == 'select_k':
        for k in (1, 2, 4, 8, 16):
            add(f'P0/learned k{k}', stats='learned', k=k, split='calibration')
            add(f'P0+P3 h4 r0.9/learned k{k}', stats='learned', k=k, p3=P3(4, .9), split='calibration')
        add('P0/lru', stats='lru', split='calibration')
        add('P0/rate', stats='rate', split='calibration')
        add('P0/layerdist', stats='layerdist', split='calibration')
        add('P0/erd', stats='erd', split='calibration')
        add('P0+P3 h4 r0.9/erd', stats='erd', p3=P3(4, .9), split='calibration')
        for w in (47, 94, 188, 376):
            add(f'P0/pwin{w}', stats=f'pwin{w}', split='calibration')
        add('P0/belady', stats='belady', split='calibration')
    if name == 'smoke':
        out = [c for c in out if c['name'] in ('P0/learned', 'P1 protect-only/learned', 'P1 issue1/learned',
                                               'P0+P3 h4 r0.9/learned', 'P0+P3 h4 r0.9 pf4/learned', 'P1/lru chunk3')]
    for c in out:
        p3 = c.get('p3') or {}
        if c.get('lcap') == 'alloc':
            c['alloc_v'] = CODE_TAGS['alloc_v']
        if c.get('warm_prev'):
            c['warm_v'] = CODE_TAGS['warm_v']
        if p3.get('prompt_age'):
            c['age_v'] = CODE_TAGS['age_v']
        if p3 and p3.get('mode', 'hard') == 'hard':
            c['hard_v'] = CODE_TAGS['hard_v']
        if p3.get('mode') in ('bayes', 'bayes1', 'conf'):
            c['ev_v'] = CODE_TAGS['ev_v']
        if (c.get('p1') or {}).get('k') is not None:
            c['p1k_v'] = CODE_TAGS['p1k_v']
        if (c.get('p3') or {}).get('pf_n') is not None:
            c['pfn_v'] = CODE_TAGS['pfn_v']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', default='smoke')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reqs', type=int, default=32)
    ap.add_argument('--first', type=int, default=0)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--stride', type=int, default=1)
    a = ap.parse_args()
    cfgs = grid(a.grid)
    if a.only:
        cfgs = [c for c in cfgs if c['name'] in a.only]
    if not cfgs:
        ap.error('no configurations matched the requested grid and --only values')
    jobs = [(i, c) for c in cfgs for i in range(a.first, a.first + a.reqs * a.stride, a.stride)
            if i % int(c.get('batch', 1)) == 0]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ck = lambda c: json.dumps(c, sort_keys=True)
    done = set()
    if a.out.exists():
        for line in a.out.read_text(encoding='utf-8').splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # a line cut short by a stop
                continue
            done.add((r['name'], r['req'], ck(r['cfg'])))
    jobs = [j for j in jobs if (j[1]['name'], j[0], ck(j[1])) not in done]
    if DATA == 'v2' and jobs:              # calibrate the score predictors the grid uses, once, in parallel
        init()
        cache = p3cal.load_cache()
        todo = {}
        for c in cfgs:
            p3 = c.get('p3')
            for q in (lw_cal_p3s(p3) if p3 and p3.get('unit') == 'layer' else [p3]):
                if q and q.get('src') == 'score' and p3cal.signature(q, DATA) not in cache:
                    todo[p3cal.signature(q, DATA)] = q
        if todo:
            print(f'p3cal: {len(todo)} configs', flush=True)
            with ProcessPoolExecutor(min(a.workers, len(todo)), mp_context=MP, initializer=init) as pool:
                for sg, res in pool.map(cal_job, list(todo.values())):
                    p3 = todo[sg]
                    cache[sg] = dict(p3={kk: p3.get(kk) for kk in ('kappa', 'gamma_k', 'sigma', 'fix', 'h', 'ew_a', 'k',
                                                                   'prompt_age')}, **res)
                    print(f"p3cal kappa={p3['kappa']} h={p3['h']} gamma_k={p3.get('gamma_k', 1.)} -> "
                          f"rho0 {res['rho_j'][0]} rhoN {res['rho_n']}", flush=True)
            p3cal.CACHE.write_text(json.dumps(cache), encoding='utf-8')
        if any(c.get('lcap') == 'alloc' for c in cfgs):
            layer_miss(workers=a.workers)
    print(f'{len(cfgs)} configs, {len(jobs)} jobs to run', flush=True)
    t0 = time.perf_counter()
    err = a.out.with_name(a.out.stem + '_errors.jsonl')
    n_err = 0
    with a.out.open('a', encoding='utf-8') as f, ProcessPoolExecutor(a.workers, mp_context=MP, initializer=init) as pool:
        for k, r in enumerate(pool.map(run_safe, jobs, chunksize=1), 1):
            if 'error' in r:
                n_err += 1
                with err.open('a', encoding='utf-8') as fe:
                    fe.write(json.dumps(r) + '\n')
            else:
                if DATA == 'v2':         # per-step and per-layer lists are not used by the v2 analysis
                    r.pop('steps', None)
                    r.pop('layer_stall_ms', None)
                f.write(json.dumps(r) + '\n')
                f.flush()
            if k % 20 == 0 or k == len(jobs):
                print(f'{k}/{len(jobs)} {time.perf_counter() - t0:.0f}s errors {n_err}', flush=True)
    if n_err:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
