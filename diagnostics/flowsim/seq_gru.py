# -*- coding: utf-8 -*-
"""SeqMoE-style eviction score from our GRU predictor (2026-10-17, external review experiment E3b; new file, additive).

SeqMoE (arXiv 2609.12978) evicts the cached expert with the smallest CacheScore = sum_k lam^k P(used at step i+k) /
sum_k lam^k over the next c steps (lam 0.5, c 8). Closest faithful version with what the simulator has:

  probabilities  the layer-wise GRU predictor grul1's per-layer softmax probability of the expert for the next token and
                 the token after (the score files gru_prep.py / m30_gru.py write: [T, L, X, 2] log-softmax, variant c =
                 layer m's row is made once layers 0..m of the anchor token are known; the same files erd-pbceg reads,
                 checked by pbc_erd.load_gru: route hash, file hash, GRU weights of the fusion file, code hash)
  score          S = (lam p1 + lam^2 p2) / (lam + lam^2), lam = 0.5, p_k = exp(log-softmax) (k = 1, 2 tokens ahead)
  deviations     c = 2 steps (only two horizons exist in the score files), not 8; p_k is a softmax share (sums to 1 per
                 layer), not a calibrated per-expert use probability; the order of S is what eviction uses, and a common
                 factor (e.g. 8 for top-8) does not change it
  before decode  row 0 (decode token 0, no decode history yet): S = q / 8 (calibration popularity, softmax scale);
                 prefill keeps the shipped prior q (PassStats)

The engine runs it as policy lsx_tok with this table as pi: the key is erd's base with d0 = L, E = L + L (1 - pi) / pi,
which orders pages by pi alone (largest evicted last), LRU stamp on ties; P1-named pages keep the protection tier, and
pf_victim 'policy' (the key picks every victim), as the statistics rows. pi = 1 / (1 - ln S) maps S in (0, 1] to (0, 1]
monotonically, so E = L (1 - ln S) and the key orders pages exactly by S (resolution 0.01 layer in E, about 1e-4 in ln S;
erd's floor pi >= 1e-3 is reached only below S = e^-999). Timing: at the gate of layer m of token t the pages of layer m
take row t + 1 (the GRU of anchor t), at the start of token t every page takes row t (anchor t - 1): the hook timing
erd-pbceg uses (stats.PassStats).
"""
import numpy as np

from diagnostics.flowsim.engine import L, X, P

LAM = 0.5


def score_table(g, q, lam=LAM):
    """float32 [T + 1, P] pi table from GRU log-softmax scores g [T, P, 2] (float16) and the popularity prior q [P]"""
    g = np.asarray(g, np.float64)
    T = g.shape[0]
    assert g.shape == (T, P, 2) and np.isfinite(g).all(), g.shape
    p = np.exp(np.minimum(g, 0.))                               # softmax shares, <= 1
    S = (lam * p[..., 0] + lam * lam * p[..., 1]) / (lam + lam * lam)
    S0 = np.clip(np.asarray(q, np.float64) / 8., 1e-300, 1.)
    S = np.vstack([S0[None], S])
    S = np.clip(S, 1e-300, 1.)
    tab = 1. / (1. - np.log(S))
    return tab.astype(np.float32)


def pass_stats(base, cfg, i, req):
    """the PassStats object of an lsx row with pi 'seqgru' (run.make_stats)"""
    from diagnostics.flowsim import pbc_erd
    from diagnostics.flowsim import run as R
    from diagnostics.flowsim.stats import PassStats
    assert base == 'seqgru'
    assert i is not None and req is not None and 'batch' not in cfg and not cfg.get('warm_prev') \
        and not cfg.get('pfseed'), 'seqgru: one request, cold start'
    k = R.SPLITS[cfg.get('split', 'validation')]
    r = R.G[k][i, :cfg.get('tokens', 128)]
    pc = np.stack(req.ntok[0]).astype(np.int64) if req.has_prefill else np.zeros((L, X), np.int64)
    g, gp = pbc_erd.load_gru(k, i, R.G[k][i], pc, int(req.prompt_len), model='erd-pbceg')
    ps = PassStats(score_table(g[:len(r)], R.G['q'], cfg.get('seq_lam', LAM)), R.G['q'], routes=r, name='seqgru')
    ps.gru_prov = dict(gp, lam=float(cfg.get('seq_lam', LAM)))
    return ps
