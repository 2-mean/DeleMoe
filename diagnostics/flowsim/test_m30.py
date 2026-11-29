# -*- coding: utf-8 -*-
"""Model switch checks (2026-10-17; stage 1: engine, data paths, base methods;
stage 2: the training stages' branches - pbc_stats / pbc_erd / synth_names / predictor_seq defaults and sets).

  python -m unittest diagnostics.flowsim.test_m30        (numpy only; the 30B half runs in a subprocess with
                                                          FLOWSIM_MODEL=qwen30b, synthetic requests, no data files)
"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

_SUB30 = r'''
import json, numpy as np
from diagnostics.flowsim import model_cfg as MC, engine as E, run as R, p3cal
from diagnostics.flowsim.engine import Sim, Request, hw_for, L, X, K
out = dict(model=MC.MODEL, L=L, X=X, K=K, P=E.P, E_BYTES=E.E_BYTES, NE_BYTES=E.NE_BYTES, HEAD_BYTES=E.HEAD_BYTES,
           NE_FLOP=E.NE_FLOP, E_FLOP=E.E_FLOP, src2=str(R.SRC2), src3=str(R.SRC3), p3cal=str(p3cal.CACHE),
           ncal=MC.ROLES['n_cal_a'], k30=[R.k_for_m30(c) for c in (325, 419, 1105, 2015, 2925, 4744)])
hw = {g: hw_for(g) for g in ('4090', '4060', '4070', '4060ti16', '4080')}
out['compute'] = {g: L * (h.t_ne + h.d_rev + K * h.t_e) + h.t_head for g, h in hw.items()}
out['xfer'] = {g: h.xfer_ms for g, h in hw.items()}
out['sig'] = p3cal.signature(dict(h=34, k=8, src='ext', ext='grul1#c1', kappa=1.), 'v2')
rng = np.random.default_rng(7)
T = 12
dec = np.stack([np.stack([rng.choice(X, K, replace=False) for _ in range(L)]) for _ in range(T)]).astype(np.int16)
M = np.zeros((T, L, X), bool)
np.put_along_axis(M, dec.astype(np.int64), True, axis=2)
ov = (M[1:] & M[:-1]).sum((0, 2))
s4 = Sim(Request(dec), hw_for('4090'), 8 * L, 'lru', partition=True)
o4 = s4.run()
xs = {id(x): x for _, _, x in s4.links if x.cls != 'act' and x.tpos >= L}
loads = np.bincount(np.array([x.p // X for x in xs.values()], dtype=np.int64), minlength=L)
out['g4'] = [int(o4['counts']['hit']), int(ov.sum()), bool((T * K - loads == ov).all())]
pc = np.zeros((L, X), np.int64)
for l in range(L):
    pc[l, rng.choice(X, 20, replace=False)] = 1
pc[:, :8] += 5                                     # rows sum to 8 x plen: every layer the same total
pc[:, 8] += 160 - pc.sum(1)
seen, first = pc > 0, 0
for t in range(T):
    first += int((M[t] & ~seen).sum()); seen |= M[t]
o5 = Sim(Request(dec, prompt_counts=pc), hw_for('4090'), X * L, 'lru').run()
out['g5'] = [int(o5['prefill']['transfers']), int((pc > 0).sum()), int(o5['transfers']['total']), first,
             int(o5['counts']['evictions'])]
try:
    R.run_one((0, dict(name='a 235B row', cap=821)))
    out['refuse_235b_row'] = False
except AssertionError:
    out['refuse_235b_row'] = True
try:
    R.make_stats('erd', {})
    out['refuse_erd'] = False
except AssertionError:
    out['refuse_erd'] = True
try:
    R.make_stats('erd-pbce', {})
    out['refuse_pass_stats'] = False
except AssertionError:
    out['refuse_pass_stats'] = True
print(json.dumps(out))
'''


# 2026-10-17 (stage 2): the training stages' 30B branches (pbc_stats / pbc_erd / synth_names / predictor_seq / grids)
_SUB30_2 = r'''
import json, numpy as np
from diagnostics.flowsim import model_cfg as MC, pbc_erd as PE, pbc_stats as PS, synth_names as SN, m30_grids as G
class D:
    pass
d = D()
d.bench = {('cal', i): 'subj%d' % (i % 9) for i in range(160)}
d.r = {}
d.val3 = False
S = PS.make_sets(d, False)
out = dict(ready=list(PE.MODELS_READY), gru_code=PE.GRU_CODE, gru_dir=PE.GRU_DIR, work=PE.PBC_WORK, models=PE.PBC_MODELS,
           fuse=str(PE.fuse_path('erd-pbceg')), haz=PE.HAZ_TAIL, L=PS.L, NG=PS.NG,
           F=sorted(i for _, i in S['F']), test=sorted(i for _, i in S['test']), A=len(S['A']), B=len(S['B']),
           AB=sorted(i for _, i in S['A'] + S['B']), lc=sorted(S['lc']), cal64=S['cal64'],
           keys={k: len(v) for k, v in MC.KEYS30.items()}, edges=list(MC.EDGES), D=MC.D_NAMES, ng=MC.NG)
rng = np.random.default_rng(3)
r = np.stack([np.stack([rng.choice(128, 8, replace=False) for _ in range(48)]) for _ in range(6)]).astype(np.int16)
SN.POP = np.full((48, 128), 1 / 128)
out['syn_groups'] = int(SN.gen(SN.masks(r), SN.POP, 'k1', 'o_cache', [11, 0, 0, 0]).shape[1])
sm = G.m30smokeall()
out['smokeall'] = [len(sm), all(c['split'] == 'calibration' and c['name'].startswith('M30T ') for c in sm)]
try:
    import torch  # noqa: F401
    from diagnostics.flowsim import predictor_seq as SQ
    out['seq'] = [SQ.L, SQ.E, SQ.K, str(SQ.SRC)]
except ImportError:
    out['seq'] = None
print(json.dumps(out))
'''


def _sub(code, model):
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    if model is None:
        env.pop('FLOWSIM_MODEL', None)
    else:
        env['FLOWSIM_MODEL'] = model
    return subprocess.run([sys.executable, '-c', code], cwd=str(ROOT), env=env, capture_output=True, text=True,
                          timeout=600)


class Default235B(unittest.TestCase):
    """unset FLOWSIM_MODEL = every constant, path and set of the code before model_cfg existed"""

    def test_constants_are_the_old_literals(self):
        from diagnostics.flowsim import model_cfg as MC, engine as E
        if os.environ.get('FLOWSIM_MODEL', 'qwen235b') != 'qwen235b':
            self.skipTest('runs under the default model only')
        self.assertEqual(MC.MODEL, 'qwen235b')
        self.assertEqual((E.L, E.X, E.K, E.P), (94, 128, 8, 94 * 128))
        self.assertEqual((E.E_BYTES, E.NE_BYTES, E.HEAD_BYTES), (18_878_976, 72_386_048, 151_936 * 4096 * 2))
        for f in (150e12, 165.2e12, 1e12, 3.3e13):
            h = E.HW(gpu_flops=f)
            self.assertEqual(h.ne_tok, 2 * 70e6 / f * 1e3)
            self.assertEqual(h.e_tok, 2 * 3 * 4096 * 1536 / f * 1e3)
        for nt in (1, 7, 555, 4096, 131072):
            self.assertEqual(float(nt) * E.E_FLOP, float(nt) * 2 * 3 * 4096 * 1536)
        old = {'4090': (23.9, 1008.0), '5090': (50.0, 1792.0), 'l40s': (25.0, 864.0), '6000ada': (25.0, 960.0),
               'a100': (25.0, 1935.0), 'h100': (55.0, 2000.0), 'pro6000': (53.0, 1792.0), 'gh200': (375.0, 4000.0)}
        for g, (lk, hb) in old.items():
            self.assertEqual(E.GPUS[g], dict(link_gbs=lk, hbm_gbs=hb))

    def test_paths_and_sets(self):
        from diagnostics.flowsim import model_cfg as MC, run as R, p3cal
        if MC.MODEL != 'qwen235b':
            self.skipTest('runs under the default model only')
        self.assertEqual(R.SRC2, ROOT / 'diagnostics/flowsim/data/routes_v2.npz')
        self.assertEqual(R.SRC3, ROOT / 'diagnostics/flowsim/data/routes_v3.npz')
        self.assertEqual(p3cal.CACHE, HERE / 'out/p3cal.json')
        self.assertEqual(MC.PATHS['routes'].resolve(), R.SRC2.resolve())
        self.assertEqual(MC.PATHS['routes3'].resolve(), R.SRC3.resolve())
        self.assertEqual(MC.PATHS['p3cal'], p3cal.CACHE)
        self.assertEqual(MC.ROLES['n_cal_a'], 64)
        # the signature of a 235B config is the one stored in out/p3cal.json (no model key)
        import hashlib
        p3 = dict(h=34, k=8, src='ext', ext='grul1#c1', kappa=1.)
        d = {k: p3.get(k) for k in ('kappa', 'gamma_k', 'sigma', 'fix', 'h', 'ew_a', 'k', 'prompt_age')}
        d.update(data='v2', v=2, src='ext', ext='grul1#c1')
        self.assertEqual(p3cal.signature(p3, 'v2'), hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16])

    def test_stage2_hook_paths_and_sets_235b(self):
        """2026-10-17 (stage 2): pbc_erd's 235B defaults are the literals it had; pbc_stats.make_sets' 235B lists;
        synth_names' oracle groups (12)"""
        from diagnostics.flowsim import model_cfg as MC
        if MC.MODEL != 'qwen235b':
            self.skipTest('runs under the default model only')
        import hashlib
        import numpy as np
        from diagnostics.flowsim import pbc_erd as PE, pbc_stats as PS, synth_names as SN
        self.assertIn('qwen235b', PE.MODELS_READY)
        self.assertEqual((PE.GRU_CODE, PE.GRU_DIR, PE.PBC_WORK, PE.PBC_MODELS),
                         ('gru_prep.py', 'data/gruc_grul1', 'out/pbc_work', 'out/pbc_models.json'))
        self.assertEqual(PE.FUSE_FILE, {'erd-pbceg': ('PBC_FUSE', 'out/pbc_fuse_eg.json'),
                                        'erd-pbcer': ('PBC_FUSE_R', 'out/pbc_fuse_er.json')})
        self.assertEqual(PE.HAZ_TAIL[0], 0.09587932156228031)
        self.assertEqual(PE.gru_code_sha256(), hashlib.sha256((HERE / 'gru_prep.py').read_bytes()).hexdigest())
        if 'PBC_GRU' not in os.environ:
            self.assertEqual(PE.gru_dir(), HERE / 'data/gruc_grul1')

        class D:
            pass
        d = D()
        d.bench = {(k, i): f'b{i % 7}' for k, n in (('cal', 256), ('val2', 128), ('val', 128)) for i in range(n)}
        d.r, d.val3 = {}, False
        S = PS.make_sets(d, False)
        self.assertEqual(S['F'], [('cal', i) for i in range(64, 256)] + [('val2', i) for i in range(128)] +
                         [('val', i) for i in range(1, 128, 2)])
        self.assertEqual(S['test'], [('val', i) for i in range(0, 128, 2)])
        self.assertEqual(S['cal64'], [('cal', i) for i in range(64)])
        self.assertEqual(sorted(S['A'] + S['B']), sorted(S['F']))
        self.assertEqual(sorted(S['lc']), [96, 192])
        rng = np.random.default_rng(3)
        r = np.stack([np.stack([rng.choice(128, 8, replace=False) for _ in range(94)]) for _ in range(5)]).astype(np.int16)
        self.assertEqual(SN.gen(SN.masks(r), np.full((94, 128), 1 / 128), 'k1', 'o_cache', [11, 0, 0, 0]).shape,
                         (5, 12, 6, 94, 8))

    def test_row_of_another_model_refused(self):
        from diagnostics.flowsim import model_cfg as MC, run as R
        if MC.MODEL != 'qwen235b':
            self.skipTest('runs under the default model only')
        with self.assertRaises(AssertionError):
            R.run_one((0, dict(name='a 30B row', cap=419, model='qwen30b')))


class Model30B(unittest.TestCase):
    """FLOWSIM_MODEL=qwen30b in a subprocess (module constants are fixed at import)"""

    @classmethod
    def setUpClass(cls):
        p = _sub(_SUB30, 'qwen30b')
        assert p.returncode == 0, p.stderr[-3000:]
        cls.o = json.loads(p.stdout.strip().splitlines()[-1])
        p = _sub("from diagnostics.flowsim import p3cal; print(p3cal.signature(dict(h=34, k=8, src='ext', "
                 "ext='grul1#c1', kappa=1.), 'v2'))", None)
        assert p.returncode == 0, p.stderr[-3000:]
        cls.sig235 = p.stdout.strip().splitlines()[-1]

    def test_constants(self):
        o = self.o
        self.assertEqual((o['model'], o['L'], o['X'], o['K'], o['P']), ('qwen30b', 48, 128, 8, 6144))
        self.assertEqual((o['E_BYTES'], o['NE_BYTES'], o['HEAD_BYTES']), (4_719_744, 19_411_968, 622_329_856))
        self.assertEqual((o['NE_FLOP'], o['E_FLOP']), (2 * 19_136_512, 2 * 3 * 2048 * 768))
        # M30_DESIGN 2.3 / 6.4: per-token compute (ms) and one copy (ms)
        for g, want in (('4090', 6.35), ('4080', 8.04), ('4070', 10.52), ('4060ti16', 16.78), ('4060', 17.64)):
            self.assertAlmostEqual(o['compute'][g], want, delta=.006)
        self.assertAlmostEqual(o['xfer']['4090'], .1995, delta=1e-4)
        self.assertAlmostEqual(o['xfer']['4060'], .3970, delta=1e-4)
        self.assertEqual(o['k30'], [4, 4, 16, 16, 16, 16])
        self.assertEqual(o['ncal'], 32)

    def test_paths_are_the_models_own(self):
        o = self.o
        self.assertTrue(o['src2'].replace('\\', '/').endswith('diagnostics/flowsim/data/m30/routes_m30.npz'))
        self.assertFalse(Path(o['src3']).exists())
        self.assertTrue(o['p3cal'].replace('\\', '/').endswith('diagnostics/flowsim/out/m30/p3cal.json'))
        self.assertNotEqual(o['sig'], self.sig235)

    def test_g4_g5_exact_on_a_synthetic_48_layer_request(self):
        hit, ov, per_layer = self.o['g4']
        self.assertEqual(hit, ov)
        self.assertTrue(per_layer)
        pre, union, dec_copies, first, ev = self.o['g5']
        self.assertEqual(pre, union)
        self.assertEqual(dec_copies, first)
        self.assertEqual(ev, 0)

    def test_refusals(self):
        self.assertTrue(self.o['refuse_235b_row'])
        self.assertTrue(self.o['refuse_erd'])
        self.assertTrue(self.o['refuse_pass_stats'])

    def test_stage2_training_branches(self):
        """2026-10-17 (stage 2): 30B hook paths, sets (F = cal 32-159, test = cal 0-31), 6 oracle groups, smoke grid"""
        p = _sub(_SUB30_2, 'qwen30b')
        self.assertEqual(p.returncode, 0, p.stderr[-3000:])
        o = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertIn('qwen30b', o['ready'])
        self.assertEqual((o['gru_code'], o['gru_dir'], o['work'], o['models']),
                         ('m30_gru.py', 'data/m30/gruc_grul1', 'out/m30/pbc/pbc_work', 'out/m30/pbc/pbc_models.json'))
        self.assertTrue(o['fuse'].replace('\\', '/').endswith('diagnostics/flowsim/out/m30/pbc_fuse_eg.json'))
        self.assertIsNone(o['haz'])
        self.assertEqual((o['L'], o['NG'], o['ng'], o['D'], o['edges']), (48, 6, 6, 192, [8, 32, 47, 96, 144]))
        self.assertEqual(o['F'], list(range(32, 160)))
        self.assertEqual(o['test'], list(range(32)))
        self.assertEqual(o['AB'], list(range(32, 160)))
        self.assertEqual((o['A'], o['B'], o['lc'], o['cal64']), (64, 64, [32, 64], []))
        self.assertEqual(o['keys'], dict(cal_a=32, F=128, hold=32, eval=64))
        self.assertEqual(o['syn_groups'], 6)
        self.assertEqual(o['smokeall'], [133, True])
        if o['seq'] is not None:
            self.assertEqual(o['seq'][:3], [48, 128, 8])
            self.assertTrue(o['seq'][3].replace('\\', '/').endswith('diagnostics/flowsim/data/m30/routes_m30.npz'))

    def test_unknown_model_stops(self):
        p = _sub('from diagnostics.flowsim import engine', 'qwen-unknown')
        self.assertNotEqual(p.returncode, 0)
        self.assertIn('FLOWSIM_MODEL', p.stderr)


if __name__ == '__main__':
    unittest.main()
