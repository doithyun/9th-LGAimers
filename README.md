# 9th LG Aimers | 투구 제구 성공 확률 예측 AI

LG Aimers 9기 온라인 해커톤(Phase 2)에서 **투구 직전 정보만으로 제구 성공 확률을 예측하는 모델**을 개발한 프로젝트입니다. 신경망 기반 확률 예측, CatBoost 잔차 및 실패 원인 모델, 경기 유형별 전문가와 확률 보정을 단계적으로 앙상블했습니다.

## 대회 결과

| 구분 | 최종 결과 |
| --- | ---: |
| Brier Skill Score | **1146.06326** |
| 리더보드 순위 | **99 / 1,087팀** |
| 백분위 | **상위 10% (약 9.1%)** |

## 1. 문제 정의

- **타깃** — 투구 단위 제구 성공 확률 예측(이진 확률 예측)
- **정답** — `control_success`, 제구 성공 1 / 실패 0
- **출력** — 각 투구의 제구 성공 확률 $p\in[0,1]$
- **제출 방식** — 학습된 `model/`, 추론 코드 `script.py`, `requirements.txt`를 담은 `submit.zip` 코드 제출

제구 실패는 다음 세 경우를 의미합니다.

1. 스트라이크존 한가운데 부근으로 들어간 투구
2. 스트라이크존에서 크게 벗어난 투구
3. 포수의 요구 방향과 반대 방향으로 들어간 투구

그 외 유효한 투구는 제구 성공으로 정의합니다.

## 2. 평가지표 — Brier Skill Score

확률 예측의 정확도를 평가하기 위해 Brier Score(BS)를 사용하며, 전체 평가 데이터의 평균 제구율을 상수로 예측하는 기준선 대비 개선 정도를 점수로 환산합니다.

$$
BS=\frac{1}{N}\sum_{i=1}^{N}(p_i-y_i)^2,\qquad r=\frac{1}{N}\sum_{i=1}^{N} y_i
$$

```math
\mathrm{Score} = \max\left(0, 100000\left(1-\frac{BS}{r(1-r)}\right)\right)
```

$p_i$는 예측 확률, $y_i$는 실제 이진 정답, $r$은 평가 데이터의 비공개 평균 제구 성공률입니다. 따라서 분류 정확도와 함께 예측 확률의 보정(calibration)이 중요합니다.

## 3. 데이터 및 피처 엔지니어링

| 데이터 | 내용 | 규모 |
| --- | --- | ---: |
| `train.csv` | 2019–2024시즌 투구 직전 정보와 제구 성공 여부 | 1,475,092행 |
| `test.csv` | 2025시즌 투구 직전 정보 | 실제 평가 245,789행 |
| `trackman_history.csv` | 2019–2024 TrackMan 투구 특성 로그 | 1,793,078행 |
| `sample_submission.csv` | `row_id`, `control_success` 제출 양식 | 평가 행과 동일 |

- 경기 상황 — 이닝, 볼·스트라이크·아웃 카운트, 득점 차이, 승리 기대 확률, 레버리지 지수
- 선수 및 주자 정보 — 투수·타자의 ID 및 손잡이, 팀, 출루 상황
- 과거 이력 — `asof_*` 누적 제구율, 최근 1·3·5경기 제구율, 실패 유형별 비율, 구종 구사율
- TrackMan — 과거 구속, 회전수, 수직·수평 무브먼트, 릴리스 높이·좌우 위치, 익스텐션 등의 요약 특성
- 파생 피처 — 선수·시즌별 고정 prior, 표본 수 기반 smoothing, 볼카운트·손잡이 조합, 과거 구종 구성 및 투구 특성

TrackMan 데이터는 공식 학습 구간의 과거 이력으로 활용합니다. 현재 투구의 실제 구종, 위치, 결과 및 물리 측정값은 추론 시 사용하지 않습니다. 공식 데이터는 대회 참여 목적에 한정되어 있어 이 저장소에 원본 CSV와 행 단위 파생·OOF 데이터는 포함하지 않습니다.

## 4. 최종 앙상블 (P12)

```mermaid
flowchart TD
    A["투구 직전 상태 + 학습 데이터 기반 고정 통계"] --> B["V5 · V10 · V11 기본 신경망"]
    B --> C["V12 · V13 · V14 · V15 전문가 및 calibration"]
    C --> D["V24 Ridge 잔차 보정"]
    D --> E["V30 TrackMan 기반 CatBoost 잔차 전문가"]
    E --> F["V41 · V80 · V85 실패 원인 모델"]
    F --> G{"경기 유형"}
    G -->|R| H["V95 구종 구성 기반 보정"]
    G -->|F| I["V111 · V113 · V120 CatBoost 앙상블"]
    H --> J["V230 · V290 · P1 확률 보정"]
    I --> J
    J --> K["P12 선수별 현재 이력 적응 보정"]
    K --> L["제구 성공 확률"]
```

### 기본 모델과 전문가

| 계열 | 알고리즘 / 역할 | 적용 방식 |
| --- | --- | --- |
| V5 | Embedding MLP, Anchored DeepFM-MoE | 3개 신경망 평균, 기본 앙상블 25% |
| V10 | Anchored DeepFM-MoE, 과거 선수 이력과 경기 상태 | 2개 신경망 평균, 기본 앙상블 25% |
| V11 | 상태 및 현재 시즌 기반 Anchored DeepFM-MoE | 상태 15%, 현재 시즌 35% |
| V12 | 최근 시즌 및 cold-start 전문 신경망 | 최근 모델 50%, cold 모델은 표본 신뢰도에 따라 최대 45% 보정 |
| V13 | Reliability-Gated Deep & Cross Network(DCN) | 기존 예측에 10% 혼합 |
| V14 | 현재 시즌 prior 및 2개 Anchored DeepFM-MoE 모델 | 이력 수에 따른 전문가 30% 혼합 |
| V15 | Multi-task Anchored Model | 충분한 현재 시즌 이력이 있는 선수에 50% 혼합 |
| V24 | Ridge 기반 compact residual | 0.30 강도의 잔차 보정 |
| V30 | CatBoostRegressor + TrackMan 과거 통계 | 전문가 예측 20% 혼합 |
| V41 / V80 / V85 | CatBoostClassifier 직접 성공 모델 및 실패 원인별 모델 | V80 전문가 40%, V85 최근 이력 보정 |
| V111 / V113 / V120 | R/F 분리, 경험적 베이즈 및 CatBoost 전문가 | R에는 V95, F에는 경기 월별 전문가 결합 후 60% 혼합 |

기본 확률은 다음과 같이 계산하고, 이후 각 전문가의 게이트 및 고정 가중치를 순차 적용합니다.

$$
p_{\mathrm{base}}=0.25p_{V5}+0.25p_{V10}+0.15p_{V11,\mathrm{state}}+0.35p_{V11,\mathrm{season}}
$$

실제 가중치와 전처리 설정은 [`model/`](model/)의 메타데이터 및 저장된 모델 상태에 포함되어 있습니다.

### 실패 원인별 모델링 (V80)

제구 성공을 직접 예측하는 V41 offset 모델과 가운데 몰림, 포수 요구 반대 방향, 존 밖 투구 위험을 각각 예측하는 CatBoost 모델 3개를 결합합니다. 조건부 실패 위험을 이용해 성공 확률을 구성하고, 직접 예측 logit을 보정합니다. 여러 조건에서 발생하는 실패 유형의 차이를 학습할 수 있게 설계했습니다.

### 경기 유형별 전문가 (V111–V211)

- R행 — 공식 학습 데이터의 구종·카운트별 성공률을 이용한 V95 경험적 베이즈 보정
- F행 — 2024 F 데이터로 학습한 seed 91·2026 CatBoost 모델(50:50)과 ID를 직접 입력하지 않는 depth 4·5 모델(50:50)을 사용
- F 전문 모델의 ID 미사용 계열 비중은 경기 월에 따라 6월까지 75%, 7–8월 50%, 9월 이후 0%이며, 완성된 전문가를 기존 예측에 60% 혼합

### 최종 확률 보정 (V290–P12)

V230의 logit 기울기 1.05와 R행 수준 이동(+0.008)을 유지하며 P1 계열의 F 과신 완화 및 P12의 R 적응 보정을 적용합니다. P12는 해당 행의 누적 제구 성공률과 공식 2024 데이터로 저장한 투수별 prior의 양의 차이를 사용하며, 표본 수에 따라 보정량을 축소합니다.

```math
\Delta p = \min\left(\frac{1}{15}\frac{n}{n+100}\mathrm{clip}(r_{\mathrm{current}}-r_{\mathrm{prior}},0,0.08), 0.00533333\right)
```

R행의 예측에 $\Delta p$를 더하고 최종 확률을 유효 범위로 제한합니다. 실제 구현은 [`model/p10_regime_upshift.py`](model/p10_regime_upshift.py), 보정 설정은 [`model/p10_regime_upshift.json`](model/p10_regime_upshift.json)에 있습니다.

## 5. 버전 및 학습 자료

주요 제출 파일은 [`submissions/`](submissions/)에, 모델별 학습 소스는 [`training/`](training/)에 보관했습니다. [버전 안내](docs/versions.md)에서 각 버전의 역할과 확인된 점수를 볼 수 있습니다.

검증 과정에서는 시즌 전진 검증, 투수 그룹 분리 검증, 경기 월별 검증 및 R/F 분리 평가를 사용했습니다. 평가 시 각 행과 공식 학습 데이터에서 사전에 저장한 상태로 독립 추론하도록 구성했으며, 행 순서를 바꾸거나 단일 행만 추론하는 검사도 수행했습니다.

## 6. 실행 방법

### 실행 환경 및 데이터 준비

평가 서버 환경은 Python 3.11, PyTorch 2.7.1(CUDA 12.8), Ubuntu 22.04, NVIDIA L4 GPU였습니다. 로컬 실행에는 Python 3.11을 권장하며 CUDA가 없으면 CPU를 사용합니다.

```bash
git clone https://github.com/doithyun/9th-LGAimers.git
cd 9th-LGAimers
python -m pip install -r requirements-local.txt
```

공식 배포 데이터에서 권한이 있는 파일을 직접 `data/`에 배치합니다.

```text
9th-LGAimers/
├── README.md
├── script.py
├── requirements.txt          # 평가 서버용 추가 패키지
├── requirements-local.txt    # 로컬 추론 환경
├── model/                   # 최종 가중치, 전처리 상태, 보조 코드
├── data/                    # 사용자가 배치하는 공식 데이터
│   ├── train.csv
│   ├── test.csv
│   ├── sample_submission.csv
│   └── trackman_history.csv
├── training/                # 모델별 학습 코드
├── submissions/             # 주요 제출 ZIP 원본
└── docs/
```

### 추론

저장소 루트에서 실행합니다. 저장된 모델이 있으므로 추론 자체에는 `data/test.csv`와 `data/sample_submission.csv`만 필요합니다.

```bash
python script.py
```

결과는 `output/submission.csv`에 `row_id,control_success` 형식으로 저장됩니다. 공개 배포본의 5행 샘플은 실행 형식 확인용입니다. 최종 대회 점수는 평가 서버의 비공개 데이터에서 측정했습니다.

### 학습 코드 및 제출

- [학습 코드 안내](training/README.md)에서 기본 신경망, V24, V41/V80, F 전문가 등의 재학습 진입점과 별도 입력물을 확인할 수 있습니다.
- 기본 모델의 재학습에는 공식 데이터 및 모델별 중간 산출물이 필요합니다. V30의 정확한 원본 학습 스크립트 등 일부 자료가 누락되어 있어 전체 앙상블의 처음부터의 완전 재학습은 현재 보관본에서 보장하지 않습니다.
- [`submissions/baseball_submit_p12.zip`](submissions/baseball_submit_p12.zip)은 최종 후보로 사용한 원본 ZIP입니다.
- 수정된 모델로 코드 제출물을 생성하려면 `python package_submit.py`를 실행합니다. 생성되는 `submit.zip`은 `model/`, `script.py`, `requirements.txt`만 포함합니다.

## 데이터 및 사용 범위

LG AI연구원과 데이콘의 LG Aimers 9기 해커톤 팀 프로젝트입니다. 대회 규정 및 팀의 권한 범위에서 보관·사용합니다. 데이터나 학습 산출물의 외부 재배포 권한은 부여하지 않습니다.
