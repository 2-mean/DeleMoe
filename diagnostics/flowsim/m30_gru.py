# -*- coding: utf-8 -*-
"""GRU scores for erd-pbceg on Qwen3-30B-A3B. FLOWSIM_MODEL=qwen30b,
venv-torch only.

This module uses the engine's 30B model constants and paths. pbc_erd checks a score file's sidecar against the
sha256 of the code that writes the files. In a 30B process pbc_erd names this file (pbc_erd.GRU_CODE).

The scores are gru_prep.scores (= the Q2 study's q2_gru.scores, variant 'c') on the 30B layer-wise GRU
models/m30_grul1 (predictor_seq trainl in a 30B process; its seql.pt sha1 is models/m30_grul1/seql.sha1): for page
(m, e) at anchor a, row a = the GRU state through token a - 1 plus token a's layers 0..m; heads w = 1, 2; per-layer
log-softmax, float16 [T, L, E, 2].

Out: data/m30/gruc_grul1/{split}_{i}.npy + .json (route_sig, sha256, seql_sha1, variant 'c' / k / kc_sha1,
code_sha256 = this file, torch / numpy, model 'qwen30b'), both through a temporary name and os.replace. A request whose
files exist and verify is skipped unless --force. Evaluation requests (val, any index) are refused unless --prereg
names a stamped pre-registration and --prereg-sha its sha256; the refusal comes before torch, the model or any
routing is loaded. The GRU weights and pre-registration file are not included with the example data.

  FLOWSIM_MODEL=qwen30b venv-torch/bin/python -m diagnostics.flowsim.m30_gru --check --force --job cal:0-31 --job hold:0-31
  FLOWSIM_MODEL=qwen30b venv-torch/bin/python -m diagnostics.flowsim.m30_gru --force --job val:0-63
      --prereg <prereg-file> --prereg-sha S
Splits: cal (0-31 calibration, 32-159 training), hold, val (data/m30/routes_m30.npz).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from diagnostics.flowsim import model_cfg as MC     # noqa: E402
from diagnostics.flowsim import pbc_erd as PE       # noqa: E402  (numpy only: route_sig, the sidecar rules)
from diagnostics.flowsim.engine import L, X as E, K  # noqa: E402

P = L * E
KC = np.arange(L) + 1                               # variant 'c': layer m's row knows layers 0..m of the current token
assert np.array_equal(KC, PE.GRU_KC)


def model_dir():
    return Path(os.environ.get('M30_GRU_MODEL', HERE / 'models/m30_grul1'))


def seql_sha1(mdir=None):
    return hashlib.sha1((Path(mdir or model_dir()) / 'seql.pt').read_bytes()).hexdigest()


def want_sha1(mdir=None):
    """the sha1 trainl wrote next to the weights (models/m30_grul1/seql.sha1)"""
    f = Path(mdir or model_dir()) / 'seql.sha1'
    return f.read_text(encoding='utf-8').strip() if f.exists() else None


def load_model(mdir=None):
    """gru_prep.load_model on the 30B model (checks that the model is a 30B one)"""
    import torch
    from diagnostics.flowsim import predictor_seq as PSQ
    md = Path(mdir or model_dir())
    res = json.loads((md / 'seql_result.json').read_text(encoding='utf-8'))
    if res.get('m30', {}).get('model') != MC.MODEL:
        raise SystemExit(f'{md}: not a {MC.MODEL} model (seql_result.json m30.model {res.get("m30", {}).get("model")})')
    m = PSQ.SeqL(res['base']['hidden'], res['base']['hidden'], res['args']['G'])
    sd = torch.load(md / 'seql.pt')
    sd.pop('cb', None)
    m.load_state_dict(sd)
    m.eval()
    return m


def scores(model, r, pc, pl, ks):
    """gru_prep.scores (q2_gru.scores) verbatim with the engine's L. ks: [L] known-layer count used for layer m ->
    log-softmax [T, L, E, 2] (w = 1, 2)"""
    import torch
    from diagnostics.flowsim import predictor_seq as PSQ
    assert PSQ.L == L and PSQ.E == E, (PSQ.L, PSQ.E, L, E)
    with torch.no_grad():
        x, p = PSQ.batch([r], [pc], [pl])
        T = x.shape[1]
        h0 = torch.tanh(model.p0(p))[None]
        y, _ = model.gru(torch.relu(model.inp(x)), h0)
        st = torch.cat([h0.transpose(0, 1), y], 1)[0, :T]                       # [T, H]
        fe = model.feats(x, p)[0, :T]                                            # [T, 6, L, E]
        xv = x.view(T, L, E)
        Wp = model.pin.weight.view(-1, L, E)                                     # [H, L, E]
        Cl = torch.einsum("tle,hle->tlh", xv, Wp)                                # per-layer contribution
        pinc = torch.cat([torch.zeros(T, 1, Cl.shape[2]), Cl.cumsum(1)], 1) + model.pin.bias   # [T, L+1, H]: k known
        ks_t = torch.as_tensor(ks)
        gi = torch.clamp(ks_t // model.G, max=model.NG - 1)
        Z = st[:, None, :] + torch.tanh(pinc[:, ks_t, :]) + model.gemb[gi][None]  # [T, L, H]
        Wo = model.out.weight.view(L, E, -1)
        bo = model.out.bias.view(L, E)
        known = (torch.arange(L)[None, :] < ks_t[:, None]).float()              # [L(m), L(l)] rows: layer m's k
        km = known[torch.arange(L), torch.arange(L)]                             # is layer m itself known (always)
        out = []
        for w in (1, 2):
            h = torch.relu(Z + model.jemb[w])
            lg = torch.einsum('tlh,leh->tle', h, Wo) + bo
            lg = lg + torch.einsum('f,tfle->tle', model.sw[w], fe)
            lg = lg + model.pw[w] * xv * km[None, :, None]
            out.append(torch.log_softmax(lg, -1))
        return torch.stack(out, -1).numpy().astype(np.float16)


def flat(model, r, pc, pl):
    """variant 'c' as the hook reads it: float16 [T, P, 2] (page index m * 128 + e)"""
    s = scores(model, r, pc, pl, KC)
    return s.reshape(s.shape[0], P, 2)


def check_forward_l(model, r, pc, pl, names=None):
    """gru_prep.check_forward_l: k = 8g for every layer must reproduce SeqL.forward_l(g) at heads w = 1, 2 (float16
    storage); names (data/m30/extl_grul1/cal_0.npy) -> top-8 agreement reported"""
    import torch
    from diagnostics.flowsim import predictor_seq as PSQ
    res = {}
    with torch.no_grad():
        x, p = PSQ.batch([r], [pc], [pl])
        T = x.shape[1]
        for g in sorted({0, 1, model.NG // 2, model.NG - 1}):
            ref = torch.log_softmax(model.forward_l(x, p, torch.full((1, T), g, dtype=torch.long))[0], -1)[:, 1:3]
            mine = scores(model, r, pc, pl, np.full(L, 8 * g))
            d = float(np.abs(mine.astype(np.float32) - ref.permute(0, 2, 3, 1).numpy()).max())
            res[g] = dict(max_abs=d)
            if d >= 2e-2:
                raise SystemExit(f'check_forward_l: g {g} max |diff| {d} >= 2e-2')
            if names is not None:
                top = ref.topk(K, -1).indices.numpy()                            # [T, 2 (w=1,2), L, K]
                same = np.mean([np.array_equal(np.sort(top[:, j], -1), np.sort(names[:, g, j + 1].astype(np.int64), -1))
                                for j in range(2)])
                res[g]['names_identical'] = float(same)
            print('check g', g, res[g], flush=True)
    return res


def is_decision(split, i):
    return split == 'val'                            # 30B: every val request is the evaluation set


def prereg_ok(path, want):
    """the stamped pre-registration: sha256 of the body above the '---' line = the stamp line's = want"""
    if not path or not want or not Path(path).exists():
        return False
    s = Path(path).read_text(encoding='utf-8')
    body, sep, tail = s.rpartition('\n---\nsha256(body above) = ')
    h = hashlib.sha256(body.encode('utf-8')).hexdigest()
    return bool(sep) and h == tail.strip() == want


def parse_idx(spec):
    """'a-b[:s]' (inclusive) or 'a' -> list"""
    rng, _, st = spec.partition(':')
    a, _, b = rng.partition('-')
    return list(range(int(a), int(b or a) + 1, int(st or 1)))


class Routes:
    def __init__(self):
        self.z = np.load(MC.PATHS['routes'])

    def req(self, split, i):
        z = self.z
        r, pc, pl = z[split][i], z[split + '_prompt'][i], int(z[split + '_plen'][i])
        if pl != int(np.asarray(pc)[0].sum() // K) or r.shape[1] != L:
            raise SystemExit(f'{split} {i}: stored plen {pl} != prompt counts / 8, or {r.shape[1]} layers')
        return r, pc, pl


def verify(out, split, i, sig, seql):
    f, sf = out / f'{split}_{i}.npy', out / f'{split}_{i}.json'
    try:
        if not (f.exists() and sf.exists()):
            return None
        m = json.loads(sf.read_text(encoding='utf-8'))
        sh = hashlib.sha256(f.read_bytes()).hexdigest()
    except (OSError, ValueError):
        return None
    return None if PE.gru_meta_problems(m, sig, sh, seql) or m.get('model') != MC.MODEL else m


def write_atomic(path, data):
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main():
    if MC.IS_DEFAULT:
        raise SystemExit('m30_gru: set FLOWSIM_MODEL=qwen30b in the shell (235B scores: gru_prep.py)')
    MC.check_env()
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', action='append', default=[], help='split:a-b[:step] (repeatable)')
    ap.add_argument('--out', default=str(HERE / 'data/m30/gruc_grul1'))
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--check', action='store_true', help="forward_l consistency check on cal 0 first")
    ap.add_argument('--prereg', default=None)
    ap.add_argument('--prereg-sha', default=None)
    ap.add_argument('--report', default=None)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    jobs = []
    for j in a.job:
        split, _, spec = j.partition(':')
        if split not in ('cal', 'val', 'hold'):
            raise SystemExit(f'unknown split {split}')
        jobs += [(split, i) for i in parse_idx(spec)]
    dec = [k for k in jobs if is_decision(*k)]
    if dec and not prereg_ok(a.prereg, a.prereg_sha):        # before torch, the model or any routing is loaded
        raise SystemExit(f'{len(dec)} evaluation requests ({dec[:3]}...) refused: no stamped pre-registration '
                         f'(--prereg {a.prereg} --prereg-sha {a.prereg_sha})')
    import torch
    torch.set_num_threads(a.threads)
    mdir = Path(a.model_dir) if a.model_dir else model_dir()
    sha = seql_sha1(mdir)
    if sha != want_sha1(mdir):
        raise SystemExit(f'{mdir}/seql.pt sha1 {sha} != {mdir}/seql.sha1 {want_sha1(mdir)}')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(mdir)
    R = Routes()
    code = PE.gru_code_sha256()
    assert code == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'pbc_erd.GRU_CODE is not this file'
    summ = dict(model=MC.MODEL, seql_sha1=sha, torch=torch.__version__, numpy=np.__version__, threads=a.threads,
                out=str(out), code_sha256=code, force=bool(a.force), prereg_sha=a.prereg_sha if dec else None,
                made=0, skipped=0)
    if a.check:
        r, pc, pl = R.req('cal', 0)
        nf = MC.PATHS['ext_root'] / 'extl_grul1/cal_0.npy'
        summ['check_forward_l'] = check_forward_l(model, r, pc, pl, np.load(nf) if nf.exists() else None)
    t0 = time.time()
    for n, (split, i) in enumerate(jobs):
        r, pc, pl = R.req(split, i)
        sig = PE.route_sig(r, pc, pl)
        m = None if a.force else verify(out, split, i, sig, sha)
        if m is None:
            ts = time.time()
            s = scores(model, r, pc, pl, KC)
            if s.shape != (r.shape[0], L, E, 2) or not np.isfinite(s).all():
                raise SystemExit(f'{split} {i}: scores {s.shape} not finite / wrong shape')
            f = out / f'{split}_{i}.npy'
            tmp = out / f'.{split}_{i}.tmp.npy'
            np.save(tmp, s)
            os.replace(tmp, f)
            m = dict(split=split, i=i, shape=list(s.shape), dtype='float16', **PE.GRU_VARIANT,
                     kc_sha1=PE.gru_kc_sha1(KC), code_sha256=code, route_sig=sig,
                     sha256=hashlib.sha256(f.read_bytes()).hexdigest(), seql_sha1=sha, torch=torch.__version__,
                     numpy=np.__version__, threads=a.threads, sec=round(time.time() - ts, 3), model=MC.MODEL,
                     made=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            write_atomic(out / f'{split}_{i}.json', json.dumps(m, indent=1).encode('utf-8'))
            summ['made'] += 1
        else:
            summ['skipped'] += 1
        if (n + 1) % 16 == 0 or n + 1 == len(jobs):
            print(f'{n + 1}/{len(jobs)} {time.time() - t0:.0f}s made {summ["made"]} skipped {summ["skipped"]}', flush=True)
    summ['jobs'] = len(jobs)
    summ['sec'] = round(time.time() - t0, 1)
    print(json.dumps(summ, indent=1), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(summ, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
