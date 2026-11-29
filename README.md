# MoE Expert offloading 시뮬레이터

GPU에 올린 MoE 모델에서 Expert를 CPU 메모리에서 GPU로 가져오는 상황을 계산하는 시뮬레이터입니다. 토큰과 층별 Expert 사용 기록을 입력받아 캐시 교체, prefetch, 전송 대기 시간을 반영한 decode 시간을 계산합니다.

Qwen3-30B-A3B와 Qwen3-235B-A22B의 예제 routing 데이터를 포함합니다. 계산 결과는 시뮬레이션 값이며 실제 GPU 실행 시간과 구별해야 합니다. 처리 방식과 모델별 설정은 [SPEC.md](diagnostics/flowsim/SPEC.md)에 정리했습니다.

## 설치

Python 3.11 이상이 필요합니다. 저장소 최상위 폴더에서 실행합니다.

```bash
python -m venv .venv
```

macOS와 Linux에서는 `source .venv/bin/activate`, Windows PowerShell에서는 `.venv\Scripts\Activate.ps1`로 가상환경을 활성화합니다. PowerShell에서 실행 정책으로 활성화가 막히면 가상환경의 Python을 직접 지정할 수 있습니다.

```bash
pip install -r requirements.txt
```

## 예제 실행

```bash
python scripts/smoke_test.py
python scripts/smoke_test.py --all
python scripts/smoke_test.py --v1
```

이 예제들은 **설치된 코드가 제공된 기준값을 재현하는지 확인**하기 위한 것입니다. 30B에서는 보정용 요청 1개를 사용하며, 각 실행은 decode 토큰 128개를 처리합니다. 첫 명령은 LRU 설정 하나를 실행합니다.

`--all`은 같은 요청 1개에서 GPU·캐시 크기, 캐시 교체 방식, prefetch 유무를 조합한 42개 설정을 확인합니다. 42개는 요청 수가 아닌 설정 수입니다. LRU는 layer별로 분할한 캐시를 사용하고 Least-Stale과 Belady는 공용 캐시를 사용하므로, 이 결과에는 캐시 구성의 차이도 포함됩니다.

`--v1`은 기본 30B 설정과 함께 235B v1 routing 데이터의 요청 1개를 실행합니다. 235B v1은 prefill routing 대신 보정 요청의 decode routing을 대용으로 사용합니다. 이 예제의 결과는 서로 다른 설정의 동작을 확인하는 데 사용할 수 있으며, 요청 1개만으로 일반적인 성능 우위를 판단하기는 어렵습니다.

실행 결과는 `smoke_out/`에 저장됩니다. 같은 명령을 다시 실행하면 해당 폴더의 같은 이름 결과 파일을 새로 만듭니다. 샘플 데이터는 첫 실행 때 필요한 위치에 복사됩니다.

## 직접 비교하기

먼저 위의 smoke test를 한 번 실행해 샘플 데이터를 준비합니다. 아래 명령은 30B 평가 요청 2개에서 4090, 캐시 325칸, LRU와 prefetch를 적용합니다.

```bash
# macOS / Linux
FLOWSIM_MODEL=qwen30b python -m diagnostics.flowsim.m30_grids --grid m30base --out example_lru.jsonl --reqs 2 --stride 1 --workers 1 --only "M30 4090 C325 lru part +P1"
```

```powershell
# Windows PowerShell
$env:FLOWSIM_MODEL='qwen30b'
python -m diagnostics.flowsim.m30_grids --grid m30base --out example_lru.jsonl --reqs 2 --stride 1 --workers 1 --only "M30 4090 C325 lru part +P1"
Remove-Item Env:FLOWSIM_MODEL
```

출력 JSONL의 각 줄은 한 요청의 결과입니다. `decode_ms`는 decode 128토큰에 걸린 시뮬레이션 시간이고, cache hit 및 전송 관련 값도 함께 기록됩니다. `--only`를 생략하면 `m30base`의 42개 설정을 모두 실행합니다. 결과 파일이 이미 있으면 이어서 실행하므로 새로운 비교에는 다른 파일명을 사용합니다.

## 통계 기반 교체 예제

통계 기반 방식은 과거 routing 기록으로 Expert 사용 통계와 회귀 계수를 먼저 만들고, 이를 읽어 캐시에서 제거할 Expert를 고릅니다. 새 요청을 실행할 때마다 통계를 처음부터 학습하는 방식은 아닙니다.

다음은 포함된 30B 기록에서 학습 요청 8개를 이용해 작은 예제용 통계를 만들고, 별도의 평가 요청 2개로 `erd-pbce`를 실행하는 방법입니다. 통계와 계수는 실행 과정에서 생성되며 저장소에 미리 포함돼 있지 않습니다. 요청 수가 적은 동작 확인용이므로 이 결과만으로 성능을 평가하지 않습니다.

먼저 위의 smoke test를 실행해 데이터를 준비합니다.

```bash
# macOS / Linux
export FLOWSIM_MODEL=qwen30b
python -m diagnostics.flowsim.pbc_stats m30trace --smoke --no_lc --workers 2
export PBC_MODELS=diagnostics/flowsim/out/m30/pbc_smoke/pbc_models.json
export PBC_WORK=diagnostics/flowsim/out/m30/pbc_smoke/pbc_work
python -m diagnostics.flowsim.m30_grids --grid m30 --out example_pbce.jsonl --reqs 2 --workers 1 --only "M30 4090 C325 erd-pbce pv +P1"
unset FLOWSIM_MODEL PBC_MODELS PBC_WORK
```

```powershell
# Windows PowerShell
$env:FLOWSIM_MODEL='qwen30b'
python -m diagnostics.flowsim.pbc_stats m30trace --smoke --no_lc --workers 2
$env:PBC_MODELS='diagnostics/flowsim/out/m30/pbc_smoke/pbc_models.json'
$env:PBC_WORK='diagnostics/flowsim/out/m30/pbc_smoke/pbc_work'
python -m diagnostics.flowsim.m30_grids --grid m30 --out example_pbce.jsonl --reqs 2 --workers 1 --only "M30 4090 C325 erd-pbce pv +P1"
Remove-Item Env:FLOWSIM_MODEL, Env:PBC_MODELS, Env:PBC_WORK
```

결과 파일이 이미 있으면 완료된 요청은 다시 실행하지 않습니다. 새 비교를 시작할 때는 다른 파일명을 지정합니다. 실행 도중 오류가 발생한 요청은 `_errors.jsonl` 파일에 기록되며 명령은 오류 상태로 종료됩니다.

## 테스트

```bash
python -m unittest diagnostics.flowsim.test_m30
```

추가 데이터가 필요한 검사는 데이터가 없을 때 건너뜁니다. 일부 추가 예측기는 별도 학습 데이터와 모델 가중치가 필요합니다.
