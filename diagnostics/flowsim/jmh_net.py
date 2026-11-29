# -*- coding: utf-8 -*-
"""jmh set model M4 and its ablations (2026-11-09; design D§4, review 1 #5). One parameter layout, two forwards: numpy
(float32; the simulator and every offline score) and torch (training only; imported lazily). Parity gate G-parity:
max |logit| <= 1e-4 between them.

Inputs of one (row j, layer m) pass: x [128, 31] per-expert features (jmh_feat.M4_COLS + resident flag + cap / 1000),
ctx [8], nb [24, 29] the experts of S_{a,m-1}, S_{a,m-2}, S_{a-1,m} (their routing features), nbm [24] present, hot [128]
(resident or used now).
  M4  : encoder -> + pooled context (attention-pool over the 24 neighbour experts' embeddings + slot-type embedding)
        -> 2 x [pre-LN 2-head attention, queries = all 128 experts, keys / values = the HOT experts only; pre-LN FFN]
        -> LN -> 4 class logits (next-use offset +1, +2, +3, beyond)
  M4p : the same with the attention sublayer replaced by an FFN of equal size (pooled context kept)
  M4n : no pooled context, attention replaced by an FFN (the no-set ablation; per-expert inputs unchanged)
Empty hot set: the attention sublayer adds 0 (both forwards). No neighbours: the pooled context is 0.
"""
import numpy as np

from diagnostics.flowsim.jmh_feat import NF4, NF4X, NCTX, NNB

D, HEADS, DFF = 32, 2, 64
ARCHS = ('M4', 'M4p', 'M4n')


def has_att(arch):
    return arch == 'M4'


def has_pool(arch):
    return arch in ('M4', 'M4p')


def shapes(arch):
    s = dict(enc_w=(NF4X, D), enc_b=(D,), ctx_w=(NCTX, D), out_g=(D,), out_b=(D,), out_w=(D, 4), out_c=(4,))
    if has_pool(arch):
        s.update(nb_w=(NF4, D), nb_b=(D,), nb_type=(3, D), pool_g=(D,), pool_b=(D,), pool_q=(D,), pool_w=(D, D))
    for b in range(2):
        s[f'b{b}_g1'] = (D,)
        s[f'b{b}_c1'] = (D,)
        if has_att(arch):
            s[f'b{b}_qkv'] = (D, 3 * D)
            s[f'b{b}_o'] = (D, D)
        else:
            s[f'b{b}_m1'] = (D, DFF)
            s[f'b{b}_m1b'] = (DFF,)
            s[f'b{b}_m2'] = (DFF, D)
            s[f'b{b}_m2b'] = (D,)
        s[f'b{b}_g2'] = (D,)
        s[f'b{b}_c2'] = (D,)
        s[f'b{b}_f1'] = (D, DFF)
        s[f'b{b}_f1b'] = (DFF,)
        s[f'b{b}_f2'] = (DFF, D)
        s[f'b{b}_f2b'] = (D,)
    return s


def n_params(arch):
    return int(sum(np.prod(v) for v in shapes(arch).values()))


def init_params(arch, seed=0, scale=.1):
    """random float32 parameters (cost stand-ins and tests); LN gains 1, biases 0"""
    rng = np.random.default_rng(seed)
    out = {}
    for k, s in shapes(arch).items():
        if k.endswith(('_g', '_g1', '_g2')) or k in ('pool_g', 'out_g'):
            out[k] = np.ones(s, np.float32)
        elif len(s) == 1:
            out[k] = np.zeros(s, np.float32)
        else:
            out[k] = (rng.standard_normal(s) * scale).astype(np.float32)
    return out


def _ln(x, g, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + np.float32(1e-5)) * g + b


def np_forward(W, arch, x, ctx, nb, nbm, hot):
    """class logits [128, 4] float32 (numpy, one pass)"""
    x = np.asarray(x, np.float32)
    h = x @ W['enc_w'] + W['enc_b'] + np.asarray(ctx, np.float32) @ W['ctx_w']
    if has_pool(arch) and nbm.any():
        e = np.asarray(nb, np.float32)[nbm] @ W['nb_w'] + W['nb_b'] + W['nb_type'][np.flatnonzero(nbm) // 8]
        z = _ln(e, W['pool_g'], W['pool_b'])
        s = z @ W['pool_q'] / np.float32(np.sqrt(D))
        s = np.exp(s - s.max())
        a = s / s.sum()
        h = h + (a @ e) @ W['pool_w']
    hidx = np.flatnonzero(hot)
    for b in range(2):
        z = _ln(h, W[f'b{b}_g1'], W[f'b{b}_c1'])
        if has_att(arch):
            if hidx.size:
                qkv = z @ W[f'b{b}_qkv']
                q, k, v = qkv[:, :D], qkv[hidx, D:2 * D], qkv[hidx, 2 * D:]
                dh = D // HEADS
                o = np.empty_like(z)
                for hh in range(HEADS):
                    sl = slice(hh * dh, (hh + 1) * dh)
                    sc = q[:, sl] @ k[:, sl].T / np.float32(np.sqrt(dh))
                    sc = np.exp(sc - sc.max(1, keepdims=True))
                    sc = sc / sc.sum(1, keepdims=True)
                    o[:, sl] = sc @ v[:, sl]
                h = h + o @ W[f'b{b}_o']
        else:
            h = h + np.maximum(z @ W[f'b{b}_m1'] + W[f'b{b}_m1b'], 0) @ W[f'b{b}_m2'] + W[f'b{b}_m2b']
        z = _ln(h, W[f'b{b}_g2'], W[f'b{b}_c2'])
        h = h + np.maximum(z @ W[f'b{b}_f1'] + W[f'b{b}_f1b'], 0) @ W[f'b{b}_f2'] + W[f'b{b}_f2b']
    return _ln(h, W['out_g'], W['out_b']) @ W['out_w'] + W['out_c']


def load(path):
    z = np.load(path)
    arch = str(z['arch'])
    return arch, {k: z[k].astype(np.float32) for k in shapes(arch)}


def save(path, arch, W):
    np.savez(path, arch=np.array(arch), **{k: np.asarray(v, np.float32) for k, v in W.items()})


# ── torch (training; imported lazily so the simulator never needs torch) ──
def torch_module(arch):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch = arch
            self.p = nn.ParameterDict({k: nn.Parameter(torch.zeros(s)) for k, s in shapes(arch).items()})
            g = torch.Generator().manual_seed(20261109)
            for k, s in shapes(arch).items():
                with torch.no_grad():
                    if k.endswith(('_g1', '_g2')) or k in ('pool_g', 'out_g'):
                        self.p[k].fill_(1.)
                    elif len(s) == 2:
                        self.p[k].copy_(torch.randn(s, generator=g) * (1. / np.sqrt(s[0])))
                    elif k == 'pool_q':
                        self.p[k].copy_(torch.randn(s, generator=g) * .1)

        @staticmethod
        def ln(x, g, b):
            m = x.mean(-1, keepdim=True)
            v = ((x - m) ** 2).mean(-1, keepdim=True)
            return (x - m) / torch.sqrt(v + 1e-5) * g + b

        def forward(self, x, ctx, nb, nbm, hot):
            """batched: x [B, 128, 31], ctx [B, 8], nb [B, 24, 29], nbm [B, 24] bool, hot [B, 128] bool -> [B, 128, 4]"""
            W = self.p
            h = x @ W['enc_w'] + W['enc_b'] + (ctx @ W['ctx_w'])[:, None, :]
            if has_pool(arch):
                typ = torch.arange(NNB, device=x.device) // 8
                e = nb @ W['nb_w'] + W['nb_b'] + W['nb_type'][typ][None]
                z = self.ln(e, W['pool_g'], W['pool_b'])
                s = (z @ W['pool_q']) / np.sqrt(D)
                s = s.masked_fill(~nbm, float('-inf'))
                anyn = nbm.any(1, keepdim=True)
                a = torch.softmax(torch.where(anyn, s, torch.zeros_like(s)), 1) * anyn * nbm
                h = h + ((a[:, :, None] * e).sum(1) @ W['pool_w'])[:, None, :]
            B = x.shape[0]
            dh = D // HEADS
            anyh = hot.any(1)
            for b in range(2):
                z = self.ln(h, W[f'b{b}_g1'], W[f'b{b}_c1'])
                if has_att(arch):
                    qkv = z @ W[f'b{b}_qkv']
                    q, k, v = qkv[..., :D], qkv[..., D:2 * D], qkv[..., 2 * D:]
                    q = q.view(B, -1, HEADS, dh).transpose(1, 2)
                    k = k.view(B, -1, HEADS, dh).transpose(1, 2)
                    v = v.view(B, -1, HEADS, dh).transpose(1, 2)
                    sc = q @ k.transpose(-1, -2) / np.sqrt(dh)                     # [B, H, 128, 128]
                    m = hot[:, None, None, :]
                    sc = sc.masked_fill(~m, float('-inf'))
                    sc = torch.where(anyh[:, None, None, None], sc, torch.zeros_like(sc))
                    att = torch.softmax(sc, -1) * anyh[:, None, None, None]
                    o = (att @ v).transpose(1, 2).reshape(B, -1, D)
                    h = h + o @ W[f'b{b}_o']
                else:
                    h = h + torch.relu(z @ W[f'b{b}_m1'] + W[f'b{b}_m1b']) @ W[f'b{b}_m2'] + W[f'b{b}_m2b']
                z = self.ln(h, W[f'b{b}_g2'], W[f'b{b}_c2'])
                h = h + torch.relu(z @ W[f'b{b}_f1'] + W[f'b{b}_f1b']) @ W[f'b{b}_f2'] + W[f'b{b}_f2b']
            return self.ln(h, W['out_g'], W['out_b']) @ W['out_w'] + W['out_c']

        def numpy_params(self):
            return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.p.items()}

        def load_numpy(self, Wn):
            import torch as _t
            with _t.no_grad():
                for k, v in Wn.items():
                    self.p[k].copy_(_t.from_numpy(np.asarray(v, np.float32)))
    return Net()
