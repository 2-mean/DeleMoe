# -*- coding: utf-8 -*-
"""jmh core (2026-11-09). numpy only (both
venvs). Constants, request sets, folds, labels, the calibration step (isotonic PAV), the selector keys, the numpy forward
of exported gradient-boosted trees, and the offline metrics. Nothing here touches the simulator.

Conventions
  page p = m X + e; table row j = a + 1 (anchor a = last decode token whose layer-m routing is known; a = -1 = prefill
  only); a table is float32 [T + 1, P, 3] of cumulative c_h = P(next decode use at offset k <= h | row), h = 1, 2, 3.
  Offsets: k = u - a for the first decode use u > a; classes 1, 2, 3, 4 (= beyond, incl. never).
  Selector keys are float64, SMALLER = evicted first (the engine's convention); ties go to the LRU stamp; the P1 tier T3
  is kept (evicted only if every evictable page is T3). G0 = 'Gint' = the engine's own integer erd key.
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from diagnostics.flowsim.engine import L, X, P, BASE_MAX

HERE = Path(__file__).resolve().parent
CAPS = (636, 821)
HRES = {636: 132, 821: 197}                 # residence horizon in layers: round(1.4 L), round(2.1 L) (established)
SEED = 20261109
SPLIT_CODE = {'calibration': 1, 'hold': 2, 'validation': 3, 'validation3': 4}    # review 2 #8: int seeds only
SKEY = {'calibration': 'cal', 'hold': 'hold', 'validation': 'val', 'validation3': 'val3', 'validation2': 'val2'}
NH = 3
TILT = 1e-6

# ── models ──
ENGINE_MODELS = ('M0', 'M0s8')
TABLE_MODELS = ('M1', 'M1p', 'M1r', 'M2', 'M2nr', 'M3r', 'M3s')
INSIM_MODELS = ('M3', 'M4', 'M4n', 'M4p')
DAGGER_MODELS = ('M3D', 'M4D', 'M3Dr', 'M4Dl', 'M3I', 'M4I')   # D = chosen; Dr / Dl = refit / last epoch; I = init + mp calib
LEARNED = ('M2', 'M2nr', 'M3r', 'M3s', 'M3', 'M4', 'M4n', 'M4p')
NONLEARNED = ('M0', 'M1', 'M1p', 'M1r')
LADDER = NONLEARNED + LEARNED               # every model that gets the full selection grid
PER_CAP_TABLE = ('M3s',)                    # tables that differ by cap (stacker fitted per cap)
SELS = ('Sc', 'Sa1', 'Sa2', 'Sb')

# ── request sets (split, first, n, stride); dry versions below ──
SETS = {
    'train': ('calibration', 64, 160, 1),
    'hold': ('hold', 0, 48, 1),
    'inf': ('calibration', 224, 32, 1),
    'sel': ('calibration', 32, 32, 1),
    'val3': ('validation3', 0, 128, 1),
    'vale': ('validation', 0, 64, 2),
    'dcol': ('calibration', 64, 64, 1),     # DAgger collection (training requests; + hold)
}
DRY_TOKENS = 16


def dry():
    return os.environ.get('JMH_DRY', '0') == '1'


def tokens():
    return DRY_TOKENS if dry() else 128


def set_reqs(name, is_dry=None):
    """[(split, i)] of a registered set"""
    isd = dry() if is_dry is None else is_dry
    if isd:
        if name == 'train':
            fa, fb = folds_train()
            return [('calibration', fa[0]), ('calibration', fb[0])]
        return {'hold': [('hold', 0), ('hold', 1)], 'inf': [('calibration', 224)],
                'sel': [('calibration', 32), ('calibration', 33)],
                'val3': [('validation3', 16), ('validation3', 17)],
                'vale': [('validation', 16), ('validation', 18)],
                'dcol': [('calibration', 64)]}[name]
    s, f, n, st = SETS[name]
    return [(s, i) for i in range(f, f + n * st, st)]


def grid_args(name, is_dry=None):
    """(first, reqs, stride) for run.py of a single-split set"""
    rs = set_reqs(name, is_dry)
    st = rs[1][1] - rs[0][1] if len(rs) > 1 else 1
    return rs[0][1], len(rs), st


# ── folds (PbC cross-fit, pbc_stats.split_folds on F) ──
_FOLD = {}


def _fold_map():
    if not _FOLD:
        from diagnostics.flowsim import pbc_stats as PS
        D = PS.Data()
        F = [('cal', i) for i in range(64, 256)] + [('val2', i) for i in range(128)] + \
            [('val', i) for i in range(1, 128, 2)]
        A, B = PS.split_folds(F, D.bench)
        _FOLD.update({k: 'A' for k in A})
        _FOLD.update({k: 'B' for k in B})
    return _FOLD


def fold_of(split, i):
    """'A' / 'B' for a request of F (PbC fold), None outside F"""
    return _fold_map().get((SKEY[split], int(i)))


def versions(split, i):
    """the PbC feature versions a request is scored with: outside F both (bagged); inside F the OTHER fold's (its
    count tables and cx lift tables exclude the request; the window logits' weights saw it - disclosed)"""
    f = fold_of(split, i)
    return ('A', 'B') if f is None else (('B',) if f == 'A' else ('A',))


def in_train(split, i):
    """a training request of the HGB / set models (their M3r inputs must be the out-of-fold M3rO table)"""
    return (split, int(i)) in set(set_reqs('train'))


def folds_train():
    """training requests (cal 64..223) by PbC fold"""
    fm = _fold_map()
    fa = [i for i in range(64, 224) if fm[('cal', i)] == 'A']
    fb = [i for i in range(64, 224) if fm[('cal', i)] == 'B']
    return fa, fb


def rng_for(tag, split, i):
    return np.random.default_rng([SEED, int(tag), SPLIT_CODE[split], int(i)])


# ── labels ──
def next_tok(routes):
    """routes [T, L, 8] (rank order) -> NU [T + 1, P] int16: first decode use u > a of each page for anchor a = j - 1
    (row j), T if none. Row 0 (a = -1) = first decode use."""
    T = routes.shape[0]
    used = np.zeros((T, P), bool)
    for t in range(T):
        used[t, (np.arange(L)[:, None] * X + routes[t].astype(np.int64)).ravel()] = True
    NU = np.full((T + 1, P), T, np.int16)
    nxt = np.full(P, T, np.int16)
    for t in range(T - 1, -1, -1):
        nxt = np.where(used[t], t, nxt).astype(np.int16)
        NU[t] = nxt                          # row t = anchor t - 1: first use u >= t, i.e. u > t - 1
    NU[T] = T
    return NU


def classes(NU, j):
    """class 1..4 of row j (anchor a = j - 1): k = u - a capped at 4"""
    k = NU[j].astype(np.int64) - (j - 1)
    return np.minimum(k, 4).astype(np.int8)


def label_ok_rows(T):
    """rows whose three horizons are observable: anchors a <= T - 4 -> rows 0 .. T - 3"""
    return np.arange(0, T - 2)


# ── probabilities ──
def geometric(pi):
    """M0's implicit multi-horizon law c_h = 1 - (1 - pi)^h; c_1 = pi exactly (bit-identity of the G0 key)"""
    pi = np.asarray(pi, np.float64)
    return np.stack([pi, 1 - (1 - pi) ** 2, 1 - (1 - pi) ** 3], -1)


def c_from_logits(z):
    """class logits [..., 4] -> cumulative c [..., 3] (float64)"""
    z = np.asarray(z, np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(-1, keepdims=True)
    return np.cumsum(p[..., :3], -1)


def q_from_c(c):
    c = np.asarray(c, np.float64)
    c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2]
    q1 = np.clip(c1, 0, 1)
    q2 = np.clip(c2 - c1, 0, 1)
    q3 = np.clip(c3 - c2, 0, 1)
    q4 = np.clip(1 - c3, 0, 1)
    return q1, q2, q3, q4


def logits_from_c(c):
    """pseudo class logits of a cumulative table (non-learned models; temperature report only)"""
    q = np.stack(q_from_c(c), -1)
    return np.log(np.clip(q, 1e-6, 1))


# ── isotonic calibration (PAV, numpy) ──
def pav(x, y, w=None, grid=1e-5):
    """weighted isotonic (non-decreasing) fit of y on x. Pre-aggregates x on a grid (round(x / grid)). Returns knots
    (xs, ys): block lower edges and block means; apply with iso_apply (piecewise constant, right-continuous)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, np.float64)
    g = np.round(x / grid).astype(np.int64)
    u, inv = np.unique(g, return_inverse=True)
    sw = np.bincount(inv, w)
    sy = np.bincount(inv, w * y)
    xs = (u - 0.5) * grid                    # block lower edges: every x that rounds to u is >= its edge
    ok = sw > 0
    xs, sw, sy = xs[ok], sw[ok], sy[ok]
    # PAV over the aggregated points
    bx, bw, by = [], [], []
    for xi, wi, yi in zip(xs.tolist(), sw.tolist(), (sy / sw).tolist()):
        bx.append(xi)
        bw.append(wi)
        by.append(yi)
        while len(by) > 1 and by[-2] > by[-1]:
            w2 = bw[-2] + bw[-1]
            y2 = (by[-2] * bw[-2] + by[-1] * bw[-1]) / w2
            bw[-2], by[-2] = w2, y2
            bx.pop()
            bw.pop()
            by.pop()
    return np.asarray(bx, np.float64), np.asarray(by, np.float64)


def iso_apply(knots, x):
    xs, ys = knots
    x = np.asarray(x, np.float64)
    k = np.searchsorted(xs, x, side='right') - 1
    return ys[np.clip(k, 0, len(ys) - 1)]


def calibrate(c_raw, cal, layer=None):
    """c_raw [..., 3] -> calibrated [..., 3]: per horizon isotonic (global or per layer), cumulative max over h, then
    + TILT x raw (plateaus keep the raw order). cal = {'h': [knots_h1, knots_h2, knots_h3], 'per_layer': [bool x 3],
    'layer': {h: [knots per layer]}}; layer [...] (int) is needed where per_layer is set."""
    c_raw = np.asarray(c_raw, np.float64)
    out = np.empty_like(c_raw)
    for h in range(NH):
        if cal['per_layer'][h]:
            assert layer is not None, 'per-layer calibration needs the layer'
            lk = cal['layer'][str(h)]
            o = np.empty(c_raw.shape[:-1])
            lay = np.broadcast_to(layer, c_raw.shape[:-1])
            for m in np.unique(lay):
                s = lay == m
                o[s] = iso_apply(lk[int(m)], c_raw[..., h][s])
            out[..., h] = o
        else:
            out[..., h] = iso_apply(cal['h'][h], c_raw[..., h])
    out = np.maximum.accumulate(out, axis=-1)
    return out + TILT * c_raw


def cal_to_json(cal):
    j = dict(per_layer=[bool(b) for b in cal['per_layer']],
             h=[[k[0].tolist(), k[1].tolist()] for k in cal['h']])
    j['layer'] = {h: [[k[0].tolist(), k[1].tolist()] for k in v] for h, v in cal.get('layer', {}).items()}
    return j


def cal_from_json(j):
    return dict(per_layer=list(j['per_layer']), h=[(np.asarray(a), np.asarray(b)) for a, b in j['h']],
                layer={h: [(np.asarray(a), np.asarray(b)) for a, b in v] for h, v in j.get('layer', {}).items()})


# ── selector keys (smaller = evicted first) ──
def d0_of(pages, cur_layer):
    d0 = (np.asarray(pages) // X - cur_layer) % L
    return np.where(d0 == 0, L, d0)


def coef(sel, c, prm):
    """per-page coefficients of a selector from c [n, 3] (float64); the key at layer distance d0 is key(sel, co, d0)"""
    q1, q2, q3, q4 = q_from_c(c)
    if sel in ('Sc', 'Gint'):
        c1 = np.maximum(c[..., 0], 1e-3)
        return (L * (1 - c1) / c1,)
    if sel == 'Sa1':
        return (q1, q2, q3)
    hz = np.clip(q3 / np.maximum(q3 + q4, 1e-12), 1e-3, 1)
    tau = (1 - hz) / hz
    if sel == 'Sa2':
        return (L * (q2 + 2 * q3 + q4 * (3 + tau)),)
    if sel == 'Sb':
        lam = float(prm['lam'])
        return (q1 + q2 * np.exp(-1 / lam) + q3 * np.exp(-2 / lam) + q4 * np.exp(-(3 + tau) / lam),)
    raise ValueError(sel)


def key(sel, co, d0, prm, cap):
    d0 = np.asarray(d0, np.float64)
    if sel == 'Sc':
        return -(d0 + co[0])
    if sel == 'Gint':                            # the engine's own integer key (gate G0), as a float (exact < 2^53)
        e = d0 + co[0]
        return (BASE_MAX - np.minimum(e * 100, BASE_MAX).astype(np.int64)).astype(np.float64)
    if sel == 'Sa1':
        H = HRES[cap]
        return co[0] * (d0 <= H) + co[1] * (d0 + L <= H) + co[2] * (d0 + 2 * L <= H)
    if sel == 'Sa2':
        return -(d0 + co[0])
    if sel == 'Sb':
        return np.exp(-d0 / (float(prm['mu']) * L)) * co[0]
    raise ValueError(sel)


def coef1(sel, c, prm):
    """scalar coef of one page (c = 3 floats); the same arithmetic as coef"""
    c1, c2, c3 = float(c[0]), float(c[1]), float(c[2])
    if sel in ('Sc', 'Gint'):
        c1 = max(c1, 1e-3)
        return (L * (1 - c1) / c1,)
    q1 = min(max(c1, 0.), 1.)
    q2 = min(max(c2 - c1, 0.), 1.)
    q3 = min(max(c3 - c2, 0.), 1.)
    if sel == 'Sa1':
        return (q1, q2, q3)
    q4 = min(max(1 - c3, 0.), 1.)
    hz = min(max(q3 / max(q3 + q4, 1e-12), 1e-3), 1.)
    tau = (1 - hz) / hz
    if sel == 'Sa2':
        return (L * (q2 + 2 * q3 + q4 * (3 + tau)),)
    lam = float(prm['lam'])
    return (q1 + q2 * math.exp(-1 / lam) + q3 * math.exp(-2 / lam) + q4 * math.exp(-(3 + tau) / lam),)


def key1(sel, co, d0, prm, cap):
    """scalar key; Gint = the engine's _use arithmetic (BASE_MAX - int(min(e * 100, BASE_MAX)))"""
    d0 = float(d0)
    if sel in ('Sc', 'Sa2'):
        return -(d0 + co[0])
    if sel == 'Gint':
        return float(BASE_MAX - int(min((d0 + co[0]) * 100, BASE_MAX)))
    if sel == 'Sa1':
        H = HRES[cap]
        return co[0] * (d0 <= H) + co[1] * (d0 + L <= H) + co[2] * (d0 + 2 * L <= H)
    return math.exp(-d0 / (float(prm['mu']) * L)) * co[0]


def vwin(c, d0, cap):
    """P(needed within the residence horizon) (S-a1's value; the S-d deferral scale)"""
    q1, q2, q3, _ = q_from_c(c)
    return key('Sa1', (q1, q2, q3), d0, {}, cap)


def sb_grid(is_dry=None):
    """(lam, mu) points of S-b: grid {0.5, 1, 2} x mu / lam in {1, 2} (6) + the untuned default point lam = mu = H / L
    (per cap); dry: 2 points + default"""
    pts = [(0.5, 1), (1, 1), (2, 1), (0.5, 2), (1, 2), (2, 2)]
    if dry() if is_dry is None else is_dry:
        pts = [(1, 1), (1, 2)]
    return [(float(lm), float(lm * r)) for lm, r in pts]


def sb_default(cap):
    h = HRES[cap] / L
    return (round(h, 6), round(h, 6))


# ── numpy forward of exported gradient-boosted trees (sklearn HistGradientBoosting, numerical splits, no NaN) ──
def gb_load(path):
    z = np.load(path)
    return dict(feat=z['feat'], thr=z['thr'], left=z['left'], right=z['right'], leaf=z['leaf'], value=z['value'],
                base=z['base'], depth=int(z['depth']), ncls=int(z['ncls']), cls=z['cls'])


def gb_raw(m, Xf):
    """raw class scores [n, ncls] (float64): baseline + sum of leaf values. Trees padded to equal node counts; tree t
    belongs to class cls[t]. Every node with is_leaf keeps its index (absorbing)."""
    Xf = np.asarray(Xf, np.float64)
    n = Xf.shape[0]
    nt = m['feat'].shape[0]
    out = np.repeat(m['base'][None, :], n, 0).astype(np.float64)
    if n == 0 or nt == 0:
        return out
    tr = np.arange(nt)[None, :]
    rows = np.arange(n)[:, None]
    node = np.zeros((n, nt), np.int64)
    for _ in range(m['depth']):
        f = m['feat'][tr, node]
        go = Xf[rows, f] <= m['thr'][tr, node]
        nxt = np.where(go, m['left'][tr, node], m['right'][tr, node])
        node = np.where(m['leaf'][tr, node], node, nxt)
    v = m['value'][tr, node]                                 # [n, nt]
    for k in range(m['ncls']):
        s = m['cls'] == k
        out[:, k] += v[:, s].sum(1)
    return out


# ── metrics ──
def logloss(p, y, w=None):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, np.float64)
    w = np.ones_like(p) if w is None else np.asarray(w, np.float64)
    return float(-(w * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / max(w.sum(), 1e-12))


def ece(p, y, nb=15):
    p = np.asarray(p, np.float64)
    y = np.asarray(y, np.float64)
    if p.size == 0:
        return float('nan')
    o = np.argsort(p, kind='stable')
    return float(sum(abs(p[b].mean() - y[b].mean()) * b.size for b in np.array_split(o, nb) if b.size) / p.size)


def auc(p, y):
    p = np.asarray(p, np.float64)
    y = np.asarray(y) > 0
    n1 = int(y.sum())
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    o = np.argsort(p, kind='stable')
    r = np.empty(p.size)
    r[o] = np.arange(1, p.size + 1)
    # average ranks over ties
    ps = p[o]
    st = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    en = np.r_[st[1:], ps.size]
    for a, b in zip(st, en):
        if b - a > 1:
            r[o[a:b]] = (a + 1 + b) / 2
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cat_logloss(c, cls, w=None):
    q = np.stack(q_from_c(c), -1)
    pk = np.take_along_axis(q, (np.asarray(cls, np.int64) - 1)[..., None], -1)[..., 0]
    w = np.ones_like(pk) if w is None else np.asarray(w, np.float64)
    return float(-(w * np.log(np.clip(pk, 1e-6, 1))).sum() / max(w.sum(), 1e-12))


# ── files ──
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def jdump(o, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(o, indent=1, sort_keys=True, default=float), encoding='utf-8')
    os.replace(tmp, p)


def jload(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def jroot():
    """root of every jmh artifact: <JMH_OUT>/jmh"""
    return Path(os.environ.get('JMH_OUT', HERE / 'out')) / 'jmh'


def table_sub(model, cap=None):
    return f'{model}_C{cap}' if model in PER_CAP_TABLE else model


def table_path(root, model, split, i, cap=None):
    return Path(root) / 'tables' / table_sub(model, cap) / f'{SKEY[split]}_{int(i)}.npz'


def check_table(root, model, split, i, cap, sha_manifests):
    """the table file of a row: its model directory's manifest must have the sha256 the row spec carries, and the file
    the sha256 the manifest lists"""
    sub = table_sub(model, cap)
    mf = Path(root) / 'tables' / sub / 'manifest.json'
    want = (sha_manifests or {}).get(sub)
    got = sha256_file(mf) if mf.exists() else None
    if want is None or got != want:
        raise ValueError(f'jmh: table manifest {mf}: sha256 {str(got)[:16]} != row spec {str(want)[:16]}')
    p = table_path(root, model, split, i, cap)
    fs = jload(mf)['files'].get(p.name)
    if fs is None or sha256_file(p) != fs:
        raise ValueError(f'jmh: table {p}: not in its manifest or sha256 differs')
    return p


def dump_path(ddir, cap, split, i):
    return Path(ddir) / f'C{cap}' / f'{SKEY[split]}_{int(i)}.npz'


def load_dump(ddir, cap, split, i, T):
    """(res0 [P] bool, res [T, L, X] bool, cnt [T, L, L] uint8) of a dump file (residency at each decode SEES)"""
    z = np.load(dump_path(ddir, cap, split, i))
    res0 = np.unpackbits(z['res0'])[:P].astype(bool)
    res = np.unpackbits(z['res'], axis=1)[:, :X].astype(bool).reshape(T, L, X)
    cnt = z['cnt'].reshape(T, L, L)
    return res0, res, cnt, z


def sample_sets(tag, split, i, T, rate):
    """[(j, m)] sampled sets (row j = anchor j - 1 <= T - 4, layer m), Bernoulli(rate), seeded per request"""
    rows = label_ok_rows(T)
    u = rng_for(tag, split, i).random((rows.size, L))
    jj, mm = np.nonzero(u < rate)
    return [(int(rows[a]), int(b)) for a, b in zip(jj, mm)]
