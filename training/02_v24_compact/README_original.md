# V24 팀 공유 패키지

이 패키지는 대회 공식 데이터 자체를 포함하지 않습니다. 각 팀원은 주최 측에서
받은 `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`를 사용해야 합니다.

## 공유할 핵심 파일

- `training/train_final_submit_best.py`
  - V5·V10·V11·V12·V13·V14·V15의 13개 신경망을 전체 학습하고 기본 제출물을 만드는 메인 학습 코드입니다.
  - 같은 폴더의 다른 Python 파일들은 메인 코드가 불러오는 필수 모듈입니다.
- `v24_residual/build_v24_compact_only.py`
  - 기본 13개 모델의 예측에 V24 Ridge 잔차 보정을 학습·추가하고 최종 제출 ZIP을 만드는 코드입니다.
- `v24_residual/v19_oof_base_2024.csv`
  - V24 Ridge 보정을 학습할 때 사용한 2024 전진 검증 OOF 예측입니다.
- `submission/baseball_submit_v24.zip`
  - 실제 리더보드 제출용 완성 파일입니다. 압축 내부 루트는 `model/`, `script.py`, `requirements.txt` 구조입니다.

## 기본 13개 모델 학습

Colab T4 GPU에서 `training` 폴더로 이동한 뒤 실행합니다.

```bash
python -u train_final_submit_best.py \
  --data-dir /content/open/data \
  --work-dir /content/v24_base_work \
  --zip-path /content/v24_base_submit.zip
```

`--data-dir`은 실제 공식 데이터가 있는 경로에 맞게 바꿉니다.

## V24 Ridge 보정 및 최종 ZIP 생성

기본 학습이 만든 `/content/v24_base_work`를 입력으로 사용합니다.

```bash
python -u v24_residual/build_v24_compact_only.py \
  --base-submit-dir /content/v24_base_work \
  --data-dir /content/open/data \
  --oof-path v24_residual/v19_oof_base_2024.csv \
  --work-dir /content/v24_final_work \
  --zip-path /content/baseball_submit_v24_rebuilt.zip
```

## 대회 규칙 관련

- 외부 데이터와 외부 API를 사용하지 않습니다.
- 테스트 전체 분포나 다른 테스트 행의 통계를 사용하지 않습니다.
- 추론 피처는 현재 테스트 행과 공식 학습 데이터로 저장한 상태만 사용합니다.
- TrackMan 데이터는 V24에 사용하지 않았습니다.
