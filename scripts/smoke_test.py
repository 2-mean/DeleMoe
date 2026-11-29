"""flowsim smoke test on the bundled sample data (numpy only).

Run from the repository root:

    python scripts/smoke_test.py            # one row: Qwen3-30B-A3B, RTX 4090, 325-slot cache, layer-wise LRU + P1
    python scripts/smoke_test.py --all      # all 42 rows of grid m30smoke (about 30-60 s with 4 workers)
    python scripts/smoke_test.py --v1       # also one Qwen3-235B-A22B row on the old 6.4 MB route set

Steps:
  1. copy sample_data/ into the paths the code reads (diagnostics/flowsim/data/m30/,
     diagnostics/persistent-cache-20260913/routes.npz); existing files are left alone
  2. check every array of routes_m30.npz against routes_m30.sha256.json, and the placed 235B v1 routes.npz
     against its file sha256
  3. run the simulator through its normal entry point (run.main via m30_grids) and print decode time
  4. compare decode_ms with the stored references: diagnostics/flowsim/out_v2/m30/stage1_smoke.jsonl for the
     30B rows, V1_REF_MS below for the --v1 row
Outputs go to smoke_out/ (git-ignored). Exit code 0 = every compared row matches the reference.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FS = ROOT / 'diagnostics' / 'flowsim'
SD = ROOT / 'sample_data'
OUT = ROOT / 'smoke_out'
REF30 = FS / 'out_v2' / 'm30' / 'stage1_smoke.jsonl'
ONE_ROW = 'M30S 4090 C325 lru part +P1'
V1_ROW = 'P1/lru chunk3'
# decode_ms of V1_ROW on request 0, made by the reference code (row 'P1/lru chunk3', req 0 of the
# sensitivity run out/sens.jsonl; that output file is not in the repository)
V1_REF_MS = 40623.791193890844
V1_SHA256 = '2d2e06b46dc958edf845c5e3362abf9f272b86d55b7a94cfa6cd9660884d48ff'   # sample_data/qwen235b_v1/routes.npz

PLACE = [
    (SD / 'qwen30b_m30' / 'routes_m30.npz', FS / 'data' / 'm30' / 'routes_m30.npz'),
    (SD / 'qwen30b_m30' / 'routes_m30.sha256.json', FS / 'data' / 'm30' / 'routes_m30.sha256.json'),
    (SD / 'qwen30b_m30' / 'sets_m30.json', FS / 'data' / 'm30' / 'sets_m30.json'),
    (SD / 'qwen235b_v1' / 'routes.npz', ROOT / 'diagnostics' / 'persistent-cache-20260913' / 'routes.npz'),
]


def place():
    for src, dst in PLACE:
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f'placed {dst.relative_to(ROOT)}')


def check_arrays():
    want = json.loads((FS / 'data/m30/routes_m30.sha256.json').read_text(encoding='utf-8'))['arrays']
    with np.load(FS / 'data/m30/routes_m30.npz', allow_pickle=False) as z:
        for k, w in want.items():
            got = hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()
            if got != w['sha256']:
                sys.exit(f'routes_m30.npz array {k}: sha256 mismatch')
    print(f'routes_m30.npz: {len(want)} arrays match routes_m30.sha256.json')
    v1 = ROOT / 'diagnostics' / 'persistent-cache-20260913' / 'routes.npz'
    if hashlib.sha256(v1.read_bytes()).hexdigest() != V1_SHA256:
        sys.exit(f'{v1.relative_to(ROOT)}: sha256 differs from sample_data/qwen235b_v1/routes.npz; delete it and rerun')
    print('routes.npz (235B v1): sha256 matches')


def run(env_extra, module, grid, out, only, workers):
    if out.exists():
        out.unlink()                       # run.main resumes from an existing file; start clean
    err = out.with_name(out.stem + '_errors.jsonl')
    if err.exists():
        err.unlink()
    cmd = [sys.executable, '-m', module, '--grid', grid, '--out', str(out), '--reqs', '1', '--workers', str(workers)]
    if only:
        cmd += ['--only', only]
    env = dict(os.environ, **env_extra)
    print('$', ' '.join(f'{k}={v}' for k, v in env_extra.items()), ' '.join(['python'] + cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    rows = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines() if l.strip()]
    if err.exists():
        print(f'ERRORS: see {err.relative_to(ROOT)}')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true', help='all 42 rows of m30smoke instead of one')
    ap.add_argument('--v1', action='store_true', help='also run one Qwen3-235B-A22B row (old route set)')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    place()
    check_arrays()

    ref = {r['name']: r for r in map(json.loads, REF30.read_text(encoding='utf-8').splitlines())}
    rows = run(dict(FLOWSIM_MODEL='qwen30b'), 'diagnostics.flowsim.m30_grids', 'm30smoke',
               OUT / 'smoke30.jsonl', None if a.all else ONE_ROW, a.workers)
    bad = 0
    w = max([len(n) for n in ref] + [len('row')]) + 1
    print(f'\n{"row":{w}s} {"decode_ms":>11s} {"reference":>11s}  match')
    for r in sorted(rows, key=lambda r: list(ref).index(r['name']) if r['name'] in ref else 1e9):
        rv = ref.get(r['name'], {}).get('decode_ms')
        ok = rv is not None and abs(r['decode_ms'] - rv) <= 1e-6 * max(1.0, abs(rv))
        bad += not ok
        print(f'{r["name"]:{w}s} {r["decode_ms"]:11.3f} {rv if rv is None else round(rv, 3):>11}  {"yes" if ok else "NO"}')
    want = len(ref) if a.all else 1
    if len(rows) != want:
        bad += 1
        print(f'expected {want} rows, got {len(rows)}')
    print(f'Qwen3-30B-A3B: {len(rows)} rows, {len(rows) - bad if len(rows) == want else "?"} match the reference')

    if a.v1:
        r1 = run(dict(FLOW_DATA='v1', FLOWSIM_MODEL='qwen235b'), 'diagnostics.flowsim.run', 'smoke',
                 OUT / 'smoke235_v1.jsonl', V1_ROW, a.workers)
        ok = len(r1) == 1 and abs(r1[0]['decode_ms'] - V1_REF_MS) <= 1e-6 * V1_REF_MS
        bad += not ok
        for r in r1:
            print(f'Qwen3-235B-A22B (v1 routes) {r["name"]}: decode_ms {r["decode_ms"]:.3f}, '
                  f'reference {V1_REF_MS:.3f}, match {"yes" if ok else "NO"}')
        if len(r1) != 1:
            print(f'expected 1 row, got {len(r1)}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
