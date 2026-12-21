# baseball_submit_v290 구조 및 재학습 자료

> 이 문서는 과거 V290 재학습 번들의 설명을 보관한 자료입니다. 현재 저장소에서는 `runtime_submit/` 대신 루트에 P12 추론 파일을 두었으며, V290 실행 파일은 `submissions/baseball_submit_v290.zip`에 보관했습니다. 대회 데이터 및 `derived_training_data/`와 행 단위 OOF 파일은 저장소에 포함하지 않았습니다. 아래 경로는 원래 번들 기준입니다.

이 묶음은 `baseball_submit_v290.zip`을 분석하기 위한 자료입니다.

- `runtime_submit/`: 실제 v290 제출 ZIP과 동일한 추론 코드·설정·가중치 64개
- `training/`: 현재 작업 폴더에서 확인된 v290 계보의 학습 코드
- `derived_training_data/`: V41·V80·V111 계열 학습에 쓰인 공식 데이터 기반 파생 파일
- `inspect_artifacts.py`: 바이너리 가중치와 상태 파일의 구조를 요약해서 보는 도구

공식 `train.csv`, `test.csv`, `sample_submission.csv`, `trackman_history.csv`는 중복과 용량 문제로 넣지 않았습니다. 직접 `data/`에 배치해야 합니다.

## 1. 전체 추론 흐름

v290은 하나의 분류기가 아니라 다음 단계를 직렬로 쌓은 앙상블입니다.

1. V5 신경망 3개를 동일 비율로 평균합니다.
2. V10 신경망 2개를 동일 비율로 평균합니다.
3. V11의 상태 모델과 현재 시즌 모델을 결합합니다.
4. 기본 예측은 `0.25×V5 + 0.25×V10 + 0.15×V11-state + 0.35×V11-season`입니다.
5. V12 recent/cold 전문가, 고정 확률 보정, V13·V14·V15 전문가를 차례로 적용합니다.
6. V24 compact 선형 잔차 보정과 V30 CatBoost 잔차 모델을 적용합니다.
7. V80/V85가 가운데·반대 방향·존 밖 실패 원인을 분해한 CatBoost 보정을 적용합니다.
8. V111/V113/V120이 `game_type=R`과 `game_type=F`를 서로 다른 전문가로 보정합니다.
9. 마지막 V230/V290 후처리가 중심 확률 0.487을 기준으로 logit 기울기 1.05를 적용하고, R 행에만 logit `+0.008`을 더합니다.

모든 테스트 피처 변환은 현재 행과 학습 데이터에서 미리 저장한 상태만 사용합니다.

## 2. 단계별 세부 구조

### V5~V11 기본 신경망

- V5: `v5_baseline`, `v5_anchored_42`, `v5_anchored_137`을 1/3씩 평균
- V10: `v10_career`, `v10_state`를 1/2씩 평균
- V11: `v11_state` 15%, `v11_season` 35%
- 각 `.pt`는 PyTorch 가중치이며 같은 이름의 `_preprocessor.joblib`이 입력 스키마·인코더·정규화 값을 보관합니다.
- `feature_state.joblib`에는 과거 시즌 snapshot, 고정 prior, 앙상블 비율, 캘리브레이션 값이 들어 있습니다.

### V12~V15 전문가

- V12 recent: 전체 예측 쪽으로 0.50 비율 이동
- V12 cold: 투수 이력이 적을수록 강해지는 sigmoid gate와 0.45 비율 사용
- 고정 calibration: logit에 `0.9027×logit - 0.0256`
- V13: DCN 예측을 전체 행에 10% 혼합
- V14: 현재 시즌 투구 수가 30~1200일 때만 적용
  - anchor 44%, true 모델 36%, blend 모델 20%로 V14 내부 결합
  - 그 결과를 기존 예측에 30% 혼합
- V15: 현재 시즌 투구 수가 1500보다 클 때 50% 혼합

### V24 compact residual

- `v24_compact_only_state.npz`
- 기존 예측 logit, 경기 유형, 볼카운트, 투수 표본 신뢰도와의 상호작용으로 작은 잔차를 보정합니다.
- 적용 scale은 0.30입니다.

### V30 forward residual

- `v30_residual.cbm`: 267-tree CatBoost 회귀 모델
- 공식 과거 데이터와 TrackMan 파생 상태를 이용한 343개 피처
- `v30_trackman_state_2024.npz`, `v30_forward_state_2025.joblib`, `v30_current_season_state.joblib` 사용
- V30 전문가 결과를 기존 예측에 20% 혼합

### V80/V85 failure-cause stack

- `v80_v41_offset.cbm`: 직접 성공 확률 보정, 371 trees
- `v80_cause_middle.cbm`: 가운데 몰림 위험, 160 trees
- `v80_cause_reverse.cbm`: 포수 요구 반대 방향 위험, 220 trees
- `v80_cause_outside.cbm`: 존 밖 위험, 260 trees
- 세 실패 위험을 결합한 전문가를 기존 예측에 40% 혼합합니다.
- 현재 시즌 투구 수가 1200 이상인 투수에는 최근 200구 신호를 `-0.2746645949` 계수로 대칭 보정합니다.

주의: `v80_metadata.json`의 연구용 `go_no_go`에는 일부 실패 플래그가 남아 있지만, 실제 `script.py`는 이 값을 gate로 읽지 않고 고정된 40% 혼합을 수행합니다.

### V111/V113/V120 game-type 전문가

- R 행: 공식 2024 학습 데이터로 저장한 V95 경험적 베이즈 신호를 scale 0.45로 적용
- F 행:
  - seed 91과 seed 2026 ID CatBoost를 50:50 평균
  - ID를 제거한 depth 4·5 CatBoost를 50:50 평균
  - no-ID 전문가 gate는 3~6월 0.75, 7~8월 0.50, 9월 이후 0.00
  - 완성된 F 전문가를 기존 예측에 60% 혼합

### V230/V290 최종 후처리

- `v230_level.py`, `v230_level.json`
- 중심 확률: 0.487
- 기울기: 1.05
- F shift: 0.000
- R shift: +0.008 logit
- `ahead_r`, `ahead_f`는 모두 0이라 투수 유리 카운트 보정 코드는 현재 실질적으로 꺼져 있습니다.

## 3. 원본 v230_r1과 v290의 차이

두 ZIP의 파일명과 `script.py`는 같습니다. 실제로 달라진 파일은 일곱 개뿐입니다.

- V80 CatBoost 가중치 4개
- `v80_metadata.json`
- `v230_level.py`
- `v230_level.json`

따라서 v290은 기본 V5~V15, V24, V30, V111/V113/V120을 그대로 두고 V80 계층과 최종 sharpness/level 보정을 바꾼 버전입니다.

## 4. 학습 코드 폴더

### `training/01_base_v5_v15`

V5~V15 신경망과 최종 기본 스택을 학습하는 코드입니다. 가장 직접적인 실행 진입점은 다음 파일입니다.

```bash
python train_final_submit_best.py --data-dir /content/data --work-dir /content/v290_base --zip-path /content/v290_base.zip --batch-size 8192
```

### `training/02_v24_compact`

V24 compact residual을 학습·패키징합니다. base OOF 예측 CSV가 추가로 필요합니다.

### `training/03_v41`

V41 offset CatBoost의 forward-fold 학습 코드입니다. 정렬된 TrackMan 파일과 이전 단계 OOF 예측이 필요합니다.

### `training/04_v80_v85`

V80 failure-cause CatBoost와 V85 recent correction을 학습·패키징합니다. 원본 Colab README와 검증 결과도 포함했습니다.

### `training/05_v111`

V111의 R/F 전문가와 frozen state를 재생성하는 독립 학습 패키지입니다. 이 폴더의 `README.md`에 실행 명령이 있습니다.

### `training/06_v113_v120`

F 전문가의 추가 seed와 no-ID depth 4·5 모델 학습 코드입니다. 원본 코드는 작업자 PC의 절대 경로가 고정되어 있으므로 실행 전에 각 파일의 `ROOT`를 현재 Colab 경로로 바꿔야 합니다.

### `training/07_v230_postprocess`

V230은 새 모델 학습이 아니라 OOF/LB 결과로 고정 상수를 선택하는 후처리 연구 단계입니다. 실제 적용 코드는 `v230_level.py`와 `v230_level.json`입니다.

## 5. 완전 재학습 가능성

현재 자료만으로 V5~V15, V24, V41, V80/V85, V111, V113, V120의 코드 확인과 부분별 실험은 가능합니다. V24에 필요한 `v19_oof_base_2024.csv`도 해당 폴더에 넣었습니다.

다만 **V30의 정확한 원본 학습 스크립트는 현재 제출물과 작업 폴더에서 발견되지 않았습니다.** V30의 최종 가중치·상태·피처 변환 코드는 `runtime_submit/model/`에 모두 있으므로 추론과 구조 분석은 가능하지만, V30까지 포함한 완전한 처음부터의 재학습은 현재 자료만으로는 재현할 수 없습니다.

또한 저장된 V41/V80 학습기는 각각 `v37_predictions`, `v30_validation_predictions`, `v41_validation_predictions` 형식의 중간 OOF 파일을 요구합니다. 이 정확한 중간 파일들은 현재 자료에서 발견되지 않았습니다. `derived_training_data/v85_validation_predictions.csv`는 최종 방향 비교 자료라서 위 입력 파일을 그대로 대체하지는 않습니다. 따라서 V41/V80 코드는 구조와 새 실험에 사용할 수 있지만, 현재 ZIP만으로 기존 가중치를 바이트 단위로 완전 재현한다고 보장할 수는 없습니다.

## 6. 데이터 배치

```text
data/
├── train.csv
├── test.csv
├── sample_submission.csv
└── trackman_history.csv
```

`derived_training_data/`에는 다음 두 파일이 있습니다.

- `v26_aligned_mechanics_2019_2024.csv`: 공식 train과 TrackMan을 정렬한 학습용 파생 데이터
- `v85_validation_predictions.csv`: V85 단계의 OOF/검증 예측

두 파일 모두 대회 공식 데이터에서 파생된 자료이므로 본 대회 목적 안에서만 사용해야 합니다.

## 7. 파일 열어보기

번들 루트에서 다음을 실행하면 `.pt`, `.joblib`, `.cbm`, `.npz`, `.json`, `.py` 파일의 핵심 구조를 요약합니다.

```bash
python inspect_artifacts.py --model-dir runtime_submit/model
```

바이너리 파일은 텍스트 편집기로 직접 열기보다 위 도구나 각 라이브러리의 load 함수를 사용해야 합니다.
