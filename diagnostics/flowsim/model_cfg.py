# -*- coding: utf-8 -*-
"""Model table of flowsim (2026-10-17).

One environment variable picks the model when the process starts:

  FLOWSIM_MODEL unset or 'qwen235b'  Qwen3-235B-A22B FP8: every constant and path exactly as before this file existed
                                     (the 235B values below are the literal expressions engine.py / run.py held)
  FLOWSIM_MODEL='qwen30b'            Qwen3-30B-A3B FP8 (constants: M30_DESIGN 2.2; data: data/m30, results: out/m30*)

Module constants are fixed at import (engine.L etc.), so set the variable in the shell before python starts
(M30_DESIGN 8.4 risk 15); run.init() checks that the environment still names the model of this import.
An unknown name stops at import.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent          # diagnostics/flowsim

MODELS = {
    # L layers, X experts per layer, K routed per token; bytes: one expert (FP8 + F32 128x128 block scales), the
    # non-expert weights of one layer, the BF16 lm_head; prefill FLOP constants (per token per layer, per token per expert)
    'qwen235b': dict(L=94, X=128, K=8, E_BYTES=18_878_976, NE_BYTES=72_386_048, HEAD_BYTES=151_936 * 4096 * 2,
                     NE_FLOP=2 * 70e6, E_FLOP=2 * 3 * 4096 * 1536, sub=None),
    # Qwen3-30B-A3B (model config.json + safetensors headers, M30_DESIGN 2.1-2.2): hidden 2048, moe_intermediate 768,
    # 32 heads / 4 KV heads / head_dim 128, vocab 151936, lm_head not tied. Expert 3 x 2048 x 768 + 288 F32 scales;
    # non-expert = attention 18,874,368 + scales 4,608 + router 524,288 (BF16) + norms 8,704; NE_FLOP = 2 x (attention
    # 18,874,368 + router 262,144) parameters
    'qwen30b': dict(L=48, X=128, K=8, E_BYTES=4_719_744, NE_BYTES=19_411_968, HEAD_BYTES=151_936 * 2048 * 2,
                    NE_FLOP=2 * 19_136_512, E_FLOP=2 * 3 * 2048 * 768, sub='m30'),
}
DEFAULT = 'qwen235b'
MODEL = os.environ.get('FLOWSIM_MODEL', DEFAULT)
if MODEL not in MODELS:
    raise ValueError(f'FLOWSIM_MODEL={MODEL!r} is not a known model {sorted(MODELS)}')
SPEC = MODELS[MODEL]
IS_DEFAULT = MODEL == DEFAULT
SUB = SPEC['sub']

# Paths. 235B: the paths the code always used (listed for reference; run.py / p3cal.py keep their own literal lines
# for 235B, test_m30 checks they agree). 30B paths are under data/m30 and out/m30.
PATHS = {
    'qwen235b': dict(routes=HERE / 'data/routes_v2.npz', routes3=HERE / 'data/routes_v3.npz',
                     hazard=HERE / 'out/hazard_v2_v3.npz', layer_miss=HERE / 'out/layer_miss_v3_v2.npy',
                     p3cal=HERE / 'out/p3cal.json', k2=HERE / 'out/k2.json', ext_root=HERE / 'data',
                     out=HERE / 'out', data=HERE / 'data'),
    'qwen30b': dict(routes=HERE / 'data/m30/routes_m30.npz',
                    routes3=HERE / 'data/m30/routes_m30_val3_none.npz',     # no new-request set for 30B: never exists
                    hazard=HERE / 'out/m30/hazard_v2_v3.npz', layer_miss=HERE / 'out/m30/layer_miss_v3_v2.npy',
                    p3cal=HERE / 'out/m30/p3cal.json', k2=None, ext_root=HERE / 'data/m30',
                    out=HERE / 'out/m30', data=HERE / 'data/m30'),
}[MODEL]

# Request sets (M30_DESIGN 4). n_cal_a = the calibration (analysis) requests at the front of 'cal'.
ROLES = {
    'qwen235b': dict(n_cal_a=64, cal_a=('cal', 0, 64), F=(('cal', 64, 256), ('val2', 0, 128), ('val', 'odd')),
                     hold=('hold', 0, 48), eval=('val', 'even'), new=('val3', 0, 128)),
    'qwen30b': dict(n_cal_a=32, cal_a=('cal', 0, 32), F=(('cal', 32, 160),), hold=('hold', 0, 32), eval=('val', 0, 64),
                    new=None),
}[MODEL]


# 2026-10-17 (stage 2, additive): what the 30B training stages read (235B values listed for reference only; the 235B
# code keeps its own literal lines). NG = EXL groups of 8 layers; D_NAMES = 4 tokens of layers (GRU / perfect names);
# EDGES = the layer-distance classes of their calibration.
NG = (SPEC['L'] - 1) // 8 + 1
D_NAMES = 4 * SPEC['L']
EDGES = {'qwen235b': (8, 32, 93, 188, 282), 'qwen30b': (8, 32, 47, 96, 144)}[MODEL]
# 30B request keys (file key, index) by role (M30_DESIGN 4; data/m30/routes_m30.npz: cal = calibration 0-31 + training
# 32-159, hold 0-31, val 0-63 = evaluation)
KEYS30 = dict(cal_a=[('cal', i) for i in range(32)], F=[('cal', i) for i in range(32, 160)],
              hold=[('hold', i) for i in range(32)], eval=[('val', i) for i in range(64)])


def check_env():
    """the environment still names the model this process imported (M30_DESIGN 8.4 risk 15)"""
    env = os.environ.get('FLOWSIM_MODEL', DEFAULT)
    assert env == MODEL, f'FLOWSIM_MODEL changed after import: {env!r} != {MODEL!r}'
    return MODEL
