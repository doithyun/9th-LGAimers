# 학습 코드 안내

이 폴더는 팀 프로젝트에서 사용한 버전별 학습 및 비교 실험의 소스 코드를 보관한다. 공식 데이터, 행 단위 검증 예측(OOF) CSV 및 TrackMan 매칭 파생 CSV는 별도로 준비해야 한다.

| 폴더 | 실행 진입점 | 용도 |
| --- | --- | --- |
| [01_base_v5_v15](01_base_v5_v15/) | `train_final_submit_best.py` | 기본 신경망, 최근/현재 시즌 및 cold-start 전문가 |
| [02_v24_compact](02_v24_compact/) | `build_v24_compact_only.py` | Ridge 기반 잔차 보정 |
| [03_v41](03_v41/) | `train_rank_v41_offset.py`, `train_final_submit_v41.py` | CatBoost offset 학습 및 제출 생성 |
| [04_v80_v85](04_v80_v85/) | `train_rank_v80_causes.py`, `train_final_submit_v85.py` | 실패 원인별 학습과 V85 결합 |
| [05_v111](05_v111/) | `train_v111_symmetric.py` | R/F 분리 및 V95/V91 전문가 |
| [06_v113_v120](06_v113_v120/) | `train_v113_f_seed2026.py`, `train_v120_final_noids.py` | F seed / ID 미사용 전문가 |
| [07_v230_postprocess](07_v230_postprocess/) | `research_v230_*.py` | 확률 보정 및 가중치 실험 |
| [08_late_experiments](08_late_experiments/) | `experiment_p8_r_group_tuning.py`, `experiment_p10_regime_upshift.py` 등 | R/F 검증, P1·P8·P10·P12 실험 |

## 기본 신경망 학습 예시 (Colab)

```bash
python training/01_base_v5_v15/train_final_submit_best.py \
  --data-dir /content/data \
  --work-dir /content/base_work \
  --zip-path /content/base_submit.zip \
  --batch-size 8192
```

각 하위 폴더의 기존 README에는 추가 단계의 인자 및 실행 절차가 기록되어 있다. 일부 파일에는 초기 작업 환경의 절대 경로와 중간 OOF 파일명 등이 남아 있다. 재학습 시 해당 경로를 현재 환경에 맞춰 조정해야 한다.

## 보관 범위와 재현성

- V30의 정확한 원본 학습 스크립트는 확보되지 않았다. 학습된 가중치, 피처 변환 코드와 고정 상태는 루트 `model/` 및 제출 ZIP에 포함되어 있다.
- V41/V80/V111 학습에 필요한 정렬된 TrackMan 테이블과 과거 OOF 일부는 이 저장소에 포함되어 있지 않다. 기존 README가 참조하는 `alignment/` 스크립트 및 일부 보조 코드도 현재 보관본에 없다.
- 최종 제출 파일은 저장된 상태로 실행할 수 있다. 전체 모델을 처음부터 학습하여 동일한 가중치와 리더보드 점수를 재현하려면 위 누락 자료가 추가로 필요하다.
