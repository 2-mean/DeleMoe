# -*- coding: utf-8 -*-
"""GRU scores for the erd-pbceg hook (grid pbcg). Runs in venv-torch only; the simulator reads the files with numpy
(pbc_erd.load_gru), so the simulator environment stays numpy-only.

grul1 (the layer-wise GRU predictor_seq.SeqL; weights models/grul1, seql.pt
sha1 49c19eb7d1cba6209f193933bff5ebaf28b028dd) scored exactly as the Q2 study's q2_gru.scores, variant 'c': for page
(m, e) at anchor a, row a = the GRU state through token a - 1 plus token a's layers 0..m (k = m + 1 known layers: the
same information boundary as the statistics' features, which use layer m's routing of tokens <= a); heads w = 1 (token
a + 1) and w = 2 (token a + 2); per-layer log-softmax over the 128 experts, float16 [T, L, E, 2]. `scores` and
`check_forward_l` are q2_gru.scores / q2_gru.check (out_v2/q2/scripts/q2_gru.py) with only the paths parametrised.

Out: <out>/{split}_{i}.npy and {split}_{i}.json: route_sig (pbc_erd.route_sig of the stored routing, prompt counts and
prompt length - the hook recomputes it from the request it runs and stops on a mismatch), sha256 of the .npy, seql.pt
sha1, variant 'c' / k 'm+1' / kc_sha1, code_sha256 (sha256 of this file: the hook refuses a file whose sidecar does not
name the installed gru_prep.py), torch / numpy versions, threads, and with --q2 the comparison with the Q2 study's own
score file of that request (work/gru/c_<i>.npy for cal, work/gru_hold/c_<i>.npy for hold). Both files are written to a
temporary name and renamed. A request whose two files exist and verify (pbc_erd.gru_meta_problems) is skipped unless
--force. Decision
requests (val even, val3) are refused unless --prereg names the stamped pre-registration and --prereg-sha its sha256
(the file's body hash must equal both); the refusal comes before torch, the model or any routing is loaded.
The GRU weights, 235B routing data, and pre-registration file are not included with the example data.

  python -m diagnostics.flowsim.gru_prep --check --force --job cal:0-63 --job hold:0-47 [--q2 data/q2/work]
  python -m diagnostics.flowsim.gru_prep --force --job val:0-126:2 --job val3:0-127 --prereg <prereg-file>
      --prereg-sha S
Splits: cal, val, val2, hold (data/routes_v2.npz), val3 (data/routes_v3.npz). --idx specs a-b[:step], inclusive.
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
from diagnostics.flowsim import pbc_erd as PE      # noqa: E402  (numpy only: route_sig, the sidecar rules)

L, E, K = 94, 128, 8
P = L * E
KC = np.arange(L) + 1                               # variant 'c': layer m's row knows layers 0..m of the current token
assert np.array_equal(KC, PE.GRU_KC)
SEQL_SHA1 = '49c19eb7d1cba6209f193933bff5ebaf28b028dd'   # grul1's seql.pt


def model_dir():
    return Path(os.environ.get('PBCG_GRU_MODEL', HERE / 'models/grul1'))


def seql_sha1(mdir=None):
    return hashlib.sha1((Path(mdir or model_dir()) / 'seql.pt').read_bytes()).hexdigest()


def load_model(mdir=None):
    """q2_gru.load_model with the directory as an argument"""
    import torch
    from diagnostics.flowsim import predictor_seq as PS
    md = Path(mdir or model_dir())
    res = json.loads((md / 'seql_result.json').read_text(encoding='utf-8'))
    m = PS.SeqL(res['base']['hidden'], res['base']['hidden'], res['args']['G'])
    sd = torch.load(md / 'seql.pt')
    sd.pop('cb', None)
    m.load_state_dict(sd)
    m.eval()
    return m


def scores(model, r, pc, pl, ks):
    """q2_gru.scores verbatim. ks: [L] known-layer count used for layer m -> log-softmax [T, L, E, 2] (w = 1, 2)"""
    import torch
    from diagnostics.flowsim import predictor_seq as PS
    with torch.no_grad():
        x, p = PS.batch([r], [pc], [pl])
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
    """q2_gru.check: k = 8g for every layer must reproduce SeqL.forward_l(g) at heads w = 1, 2 (float16 storage);
    names (the shipped data/extl_grul1/cal_0.npy) -> top-8 agreement reported. Returns the max |diff| per g."""
    import torch
    from diagnostics.flowsim import predictor_seq as PS
    res = {}
    with torch.no_grad():
        x, p = PS.batch([r], [pc], [pl])
        T = x.shape[1]
        for g in (0, 1, 5, 11):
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
    return split == 'val3' or (split == 'val' and i % 2 == 0)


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
        self.z = {}

    def req(self, split, i):
        src = 'data/routes_v3.npz' if split == 'val3' else 'data/routes_v2.npz'
        if src not in self.z:
            self.z[src] = np.load(HERE / src)
        z = self.z[src]
        r, pc, pl = z[split][i], z[split + '_prompt'][i], int(z[split + '_plen'][i])
        if pl != int(np.asarray(pc)[0].sum() // K):
            raise SystemExit(f'{split} {i}: stored plen {pl} != prompt counts / 8')
        return r, pc, pl


def q2_file(q2, split, i):
    if q2 is None:
        return None
    f = Path(q2) / {'cal': 'gru', 'hold': 'gru_hold'}.get(split, '-') / f'c_{i}.npy'
    return f if f.exists() else None


def verify(out, split, i, sig):
    """the sidecar of an existing score file if both files are readable and pbc_erd.gru_meta_problems finds nothing
    (route_sig, sha256, seql, variant, kc, code = this gru_prep.py), else None (the file is made again)"""
    f, sf = out / f'{split}_{i}.npy', out / f'{split}_{i}.json'
    try:
        if not (f.exists() and sf.exists()):
            return None
        m = json.loads(sf.read_text(encoding='utf-8'))
        sh = hashlib.sha256(f.read_bytes()).hexdigest()
    except (OSError, ValueError):                      # a truncated / unreadable sidecar: make the request again
        return None
    return None if PE.gru_meta_problems(m, sig, sh, SEQL_SHA1) else m


def write_atomic(path, data):
    """bytes -> path via a temporary file and os.replace (a stop leaves the old file or none, never half of one)"""
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', action='append', default=[], help='split:a-b[:step] (repeatable)')
    ap.add_argument('--out', default=str(HERE / 'data/gruc_grul1'))
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--threads', type=int, default=16)      # the Q2 study's Q2_THREADS
    ap.add_argument('--check', action='store_true', help="q2_gru's forward_l consistency check on cal 0 first")
    ap.add_argument('--q2', default=None, help='the Q2 work dir: compare cal / hold files with its gru/, gru_hold/')
    ap.add_argument('--prereg', default=None)
    ap.add_argument('--prereg-sha', default=None)
    ap.add_argument('--report', default=None, help='write a json summary here')
    ap.add_argument('--force', action='store_true', help='make every requested file again, even if it verifies')
    a = ap.parse_args()
    jobs = []
    for j in a.job:
        split, _, spec = j.partition(':')
        if split not in ('cal', 'val', 'val2', 'hold', 'val3'):
            raise SystemExit(f'unknown split {split}')
        jobs += [(split, i) for i in parse_idx(spec)]
    dec = [k for k in jobs if is_decision(*k)]
    if dec and not prereg_ok(a.prereg, a.prereg_sha):        # before torch, the model or any routing is loaded
        raise SystemExit(f'{len(dec)} decision requests ({dec[:3]}...) refused: no stamped pre-registration '
                         f'(--prereg {a.prereg} --prereg-sha {a.prereg_sha})')
    import torch
    torch.set_num_threads(a.threads)
    mdir = Path(a.model_dir) if a.model_dir else model_dir()
    sha = seql_sha1(mdir)
    if sha != SEQL_SHA1:
        raise SystemExit(f'{mdir}/seql.pt sha1 {sha} is not grul1 ({SEQL_SHA1})')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(mdir)
    R = Routes()
    code = PE.gru_code_sha256()
    summ = dict(seql_sha1=sha, torch=torch.__version__, numpy=np.__version__, threads=a.threads, out=str(out),
                code_sha256=code, force=bool(a.force), prereg_sha=a.prereg_sha if dec else None, made=0, skipped=0,
                q2={})
    if a.check:
        r, pc, pl = R.req('cal', 0)
        nf = HERE / 'data/extl_grul1/cal_0.npy'
        summ['check_forward_l'] = check_forward_l(model, r, pc, pl, np.load(nf) if nf.exists() else None)
    t0 = time.time()
    for n, (split, i) in enumerate(jobs):
        r, pc, pl = R.req(split, i)
        sig = PE.route_sig(r, pc, pl)
        m = None if a.force else verify(out, split, i, sig)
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
                     numpy=np.__version__, threads=a.threads, sec=round(time.time() - ts, 3),
                     made=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
            qf = q2_file(a.q2, split, i)
            if qf is not None:
                ref = np.load(qf)
                d = np.abs(ref.astype(np.float32) - s.astype(np.float32))
                m['q2'] = dict(file=str(qf), identical=bool(np.array_equal(ref, s)), max_abs=float(d.max()),
                               n_diff=int((d > 0).sum()))
            write_atomic(out / f'{split}_{i}.json', json.dumps(m, indent=1).encode('utf-8'))
            summ['made'] += 1
        else:
            summ['skipped'] += 1
        if 'q2' in m:
            summ['q2'][f'{split}_{i}'] = m['q2']
        if (n + 1) % 16 == 0 or n + 1 == len(jobs):
            print(f'{n + 1}/{len(jobs)} {time.time() - t0:.0f}s made {summ["made"]} skipped {summ["skipped"]}', flush=True)
    q = list(summ['q2'].values())
    summ['q2_all_identical'] = bool(q) and all(x['identical'] for x in q)
    summ['q2_max_abs'] = max((x['max_abs'] for x in q), default=None)
    summ['jobs'] = len(jobs)
    summ['sec'] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'q2'}, indent=1), flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(summ, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
