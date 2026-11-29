# -*- coding: utf-8 -*-
"""jsel pointer networks: architectures and the NUMPY forward (2026-11-07).
numpy only (no engine import), so the torch venv imports it too (jsel_train.py builds the same networks in torch and
exports them to the npz format read here; the parity gate G1 compares the two forwards).

A model scores the candidates of one shortlist S (M pages in the formula's eviction order):
  x_i = standardised features of candidate i (the model's columns of jsel_feat's NI = 20 per-candidate inputs)
  h_i = x_i W_in + b_in (+ c W_c for models with the pooled resident context c, NC = 8; no bias)
  2 pre-LN blocks:  h = h + MIX(LN h) ;  h = h + FFN(LN h)    (FFN d -> 2d -> d, ReLU)
     MIX = 4-head self-attention over S (key mask)  for 'tog'
         = a per-candidate FFN d -> 2d -> d         for 'sep', 'sepctx', 'sepmin' (no interaction between candidates)
  z_i = LN(h_i) w_o + b_o     (one logit per candidate; softmax over S)
arch     columns              context  MIX
sepmin   0 1 2 14 (pi, E, d0, LRU age: the formula's inputs)   no   FFN
sep      all 20               no       FFN
sepctx   all 20               yes      FFN       (tog - sepctx = attention only)
tog      all 20               yes      attention
zero     all 20               yes      attention, every weight 0 (gate G0m / G0a: equal logits -> base order)
"""
import hashlib
from pathlib import Path

import numpy as np

D, HEADS, FF = 32, 4, 64
NI, NC = 20, 8
EPS = 1e-5
NEG = np.float32(-1e9)          # mask value (finite: no NaN in all-masked rows; torch uses the same)
ALL = tuple(range(NI))
ARCH = {'sepmin': dict(cols=(0, 1, 2, 14), ctx=False, att=False),
        'sep': dict(cols=ALL, ctx=False, att=False),
        'sepctx': dict(cols=ALL, ctx=True, att=False),
        'tog': dict(cols=ALL, ctx=True, att=True),
        'zero': dict(cols=ALL, ctx=True, att=True)}
BLOCK_ATT = ('g1', 'b1', 'Wqkv', 'bqkv', 'Wo', 'bo', 'g2', 'b2', 'W1', 'c1', 'W2', 'c2')
BLOCK_FFN = ('g1', 'b1', 'A1', 'a1', 'A2', 'a2', 'g2', 'b2', 'W1', 'c1', 'W2', 'c2')
NBLOCK = 2


def shapes(arch):
    a = ARCH[arch]
    ni = len(a['cols'])
    s = dict(mu=(ni,), sd=(ni,), Win=(ni, D), bin=(D,), gf=(D,), bf=(D,), wo=(D,), bo=(1,))
    if a['ctx']:
        s.update(cmu=(NC,), csd=(NC,), Wc=(NC, D))
    for k in range(NBLOCK):
        if a['att']:
            s.update({f'{k}.g1': (D,), f'{k}.b1': (D,), f'{k}.Wqkv': (D, 3 * D), f'{k}.bqkv': (3 * D,),
                      f'{k}.Wo': (D, D), f'{k}.bo': (D,)})
        else:
            s.update({f'{k}.g1': (D,), f'{k}.b1': (D,), f'{k}.A1': (D, FF), f'{k}.a1': (FF,), f'{k}.A2': (FF, D),
                      f'{k}.a2': (D,)})
        s.update({f'{k}.g2': (D,), f'{k}.b2': (D,), f'{k}.W1': (D, FF), f'{k}.c1': (FF,), f'{k}.W2': (FF, D),
                  f'{k}.c2': (D,)})
    return s


def nparams(arch):
    """trainable parameters (mu / sd / cmu / csd are fixed standardisation constants)"""
    return int(sum(np.prod(v) for k, v in shapes(arch).items() if k not in ('mu', 'sd', 'cmu', 'csd')))


def zero_weights(mu=None, sd=None, cmu=None, csd=None):
    """the gate model: every weight 0 (LN gains 1), so every candidate gets the same logit (b_o = 0) and S0's tie rule
    (first in the formula's order) picks the formula's victim; standardisation 0 / 1 unless given"""
    w = {}
    for k, s in shapes('zero').items():
        w[k] = np.zeros(s, np.float32)
        if k.endswith('g1') or k.endswith('g2') or k == 'gf':
            w[k][:] = 1
    w['sd'][:] = 1
    w['csd'][:] = 1
    for k, v in (('mu', mu), ('sd', sd), ('cmu', cmu), ('csd', csd)):
        if v is not None:
            w[k] = np.asarray(v, np.float32)
    return w


def save(path, arch, w, meta=None):
    """npz (allow_pickle False on load): arch, cols, heads + every array of shapes(arch) as float32"""
    sh = shapes(arch)
    assert set(w) >= set(sh), sorted(set(sh) - set(w))
    arr = {k: np.asarray(w[k], np.float32).reshape(sh[k]) for k in sh}
    arr['arch'] = np.array(arch)
    arr['cols'] = np.array(ARCH[arch]['cols'], np.int64)
    arr['heads'] = np.array(HEADS, np.int64)
    for k, v in (meta or {}).items():
        arr['meta_' + k] = np.asarray(v)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        np.savez(f, **arr)
    return sha256_file(path)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Model:
    """a loaded npz; forward1 (one shortlist, the simulator's path) and forward (a batch with masks)"""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as zf:
            z = {k: zf[k] for k in zf.files}
        self.path = str(path)
        self.sha256 = sha256_file(path)
        self.arch = str(z['arch'])
        a = ARCH[self.arch]
        self.cols = np.asarray(z['cols'], np.int64)
        assert tuple(self.cols.tolist()) == a['cols'], (self.arch, self.cols)
        assert int(z['heads']) == HEADS
        self.ctx, self.att = a['ctx'], a['att']
        self.w = {k: np.asarray(z[k], np.float32) for k in shapes(self.arch)}
        for k, s in shapes(self.arch).items():
            assert self.w[k].shape == s, (k, self.w[k].shape, s)
        self.meta = {k[5:]: z[k] for k in z if k.startswith('meta_')}
        self.allcols = self.cols.size == NI and bool(np.all(self.cols == np.arange(NI)))
        self._fold()

    def _fold(self):
        """exact algebra in float64, stored float32: standardisation into W_in (and the context into a bias), LN gains /
        biases into the next matmul, 1 / sqrt(d_head) into the query columns (the torch forward does it unfolded; G1
        bounds the rounding difference)"""
        w = {k: v.astype(np.float64) for k, v in self.w.items()}
        isd = 1 / w['sd']
        self.Win = (w['Win'] * isd[:, None]).astype(np.float32)
        self.bin = (w['bin'] - (w['mu'] * isd) @ w['Win']).astype(np.float32)
        if self.ctx:
            cisd = 1 / w['csd']
            self.Wc = (w['Wc'] * cisd[:, None]).astype(np.float32)
            self.bc = (-(w['cmu'] * cisd) @ w['Wc']).astype(np.float32)
        self.fb = []
        sc = 1 / np.sqrt(D // HEADS)
        for k in range(NBLOCK):
            g = lambda n: w[f'{k}.{n}']
            b = {}
            if self.att:
                Wq = g('Wqkv') * g('g1')[:, None]
                bq = g('b1') @ g('Wqkv') + g('bqkv')
                Wq[:, :D] *= sc
                bq[:D] *= sc
                b.update(M1=Wq, m1=bq, Wo=g('Wo'), bo=g('bo'))
            else:
                b.update(M1=g('A1') * g('g1')[:, None], m1=g('b1') @ g('A1') + g('a1'), A2=g('A2'), a2=g('a2'))
            b.update(W1=g('W1') * g('g2')[:, None], c1=g('b2') @ g('W1') + g('c1'), W2=g('W2'), c2=g('c2'))
            self.fb.append({n: v.astype(np.float32) for n, v in b.items()})
        self.wo = (w['wo'] * w['gf']).astype(np.float32)
        self.bo = np.float32(w['bf'] @ w['wo'] + w['bo'][0])

    # ── one shortlist (no padding): F [m, NI] float32 raw features, c [NC] raw context ──
    def forward1(self, F, c=None):
        x = F if self.allcols else F[:, self.cols]
        h = x @ self.Win
        h += self.bin if not self.ctx else self.bin + (c @ self.Wc + self.bc)
        m = h.shape[0]
        for b in self.fb:
            u = _norm(h)
            if self.att:
                qkv = u @ b['M1'] + b['m1']
                q = qkv[:, :D].reshape(m, HEADS, D // HEADS).transpose(1, 0, 2)
                k = qkv[:, D:2 * D].reshape(m, HEADS, D // HEADS).transpose(1, 2, 0)
                v = qkv[:, 2 * D:].reshape(m, HEADS, D // HEADS).transpose(1, 0, 2)
                s = q @ k
                s -= s.max(-1, keepdims=True)
                np.exp(s, out=s)
                s /= s.sum(-1, keepdims=True)
                h += (s @ v).transpose(1, 0, 2).reshape(m, D) @ b['Wo'] + b['bo']
            else:
                t = u @ b['M1']
                t += b['m1']
                np.maximum(t, 0, out=t)
                h += t @ b['A2'] + b['a2']
            t = _norm(h) @ b['W1']
            t += b['c1']
            np.maximum(t, 0, out=t)
            h += t @ b['W2'] + b['c2']
        return (_norm(h) @ self.wo + self.bo).astype(np.float32)

    # ── a batch: F [B, M, NI], valid [B, M] bool, c [B, NC] -> logits [B, M] (invalid = NEG) ──
    def forward(self, F, valid, c=None, chunk=1024):
        out = np.empty(valid.shape, np.float32)
        for a in range(0, F.shape[0], chunk):
            out[a:a + chunk] = self._fwd(F[a:a + chunk], valid[a:a + chunk], None if c is None else c[a:a + chunk])
        return out

    def _fwd(self, F, valid, c):
        x = F if self.allcols else F[:, :, self.cols]
        h = x @ self.Win + self.bin
        if self.ctx:
            h = h + (c @ self.Wc + self.bc)[:, None, :]
        B, m = h.shape[:2]
        kmask = np.where(valid, np.float32(0), NEG)[:, None, None, :]     # [B, 1, 1, M]
        for b in self.fb:
            u = _norm(h)
            if self.att:
                qkv = u @ b['M1'] + b['m1']
                q = qkv[..., :D].reshape(B, m, HEADS, D // HEADS).transpose(0, 2, 1, 3)
                k = qkv[..., D:2 * D].reshape(B, m, HEADS, D // HEADS).transpose(0, 2, 3, 1)
                v = qkv[..., 2 * D:].reshape(B, m, HEADS, D // HEADS).transpose(0, 2, 1, 3)
                s = q @ k + kmask
                s = np.exp(s - s.max(-1, keepdims=True))
                s /= s.sum(-1, keepdims=True)
                h = h + ((s @ v).transpose(0, 2, 1, 3).reshape(B, m, D) @ b['Wo'] + b['bo'])
            else:
                h = h + (np.maximum(u @ b['M1'] + b['m1'], 0) @ b['A2'] + b['a2'])
            h = h + (np.maximum(_norm(h) @ b['W1'] + b['c1'], 0) @ b['W2'] + b['c2'])
        z = _norm(h) @ self.wo + self.bo
        return np.where(valid, z, NEG).astype(np.float32)


_ONES = np.full((D, 1), 1 / D, np.float32)


def _norm(h):
    """layer norm without gain / bias (folded into the next matmul); means as matmuls (faster for small rows)"""
    d = h - h @ _ONES
    v = (d * d) @ _ONES
    v += np.float32(EPS)
    np.sqrt(v, out=v)
    d /= v
    return d


# ── distributions and selector inputs (numpy; used by the hook, calibration and tests) ──
def softmax(z, T=1.0):
    z = np.asarray(z, np.float64) / float(T)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def seq_conf(p_sorted):
    """Plackett-Luce conditional confidences along the model's order: c_k = p_(k) / (1 - sum_{j<k} p_(j))"""
    p = np.asarray(p_sorted, np.float64)
    rem = 1 - np.concatenate([[0.], np.cumsum(p)[:-1]])
    return p / np.maximum(rem, 1e-300)


def platt(c, a, b):
    """calibration map P(argmax in Y) = sigmoid(a logit(c) + b) of the top-choice probability c"""
    c = np.clip(np.asarray(c, np.float64), 1e-12, 1 - 1e-12)
    return 1 / (1 + np.exp(-(a * (np.log(c) - np.log1p(-c)) + b)))
