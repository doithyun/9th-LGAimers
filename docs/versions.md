# 주요 모델 버전

최종 리더보드 기록은 1146.06326점, 1,087팀 중 99위다. 아래 점수는 팀의 실제 제출 기록 중 확인된 값과 이전 실험에서 공유된 값을 구분해 기록했다. 사용하지 않은 실험도 설계 비교 및 보관을 위해 일부 포함했다.

| 버전 | 주요 변경 | 제출 파일 |
| --- | --- | --- |
| V24 | V5–V15 신경망 + Ridge compact residual | `baseball_submit_v24.zip` |
| V30 | TrackMan 및 과거 이력을 활용한 CatBoost 잔차 전문가 | `baseball_submit_v30.zip` |
| V41 | 신뢰도 기반 anchor에 CatBoost logit offset | `baseball_submit_v41.zip` |
| V85 / V86 | 세 가지 실패 원인별 모델과 최근 투구 이력 보정 | `baseball_submit_v85_high.zip`, `baseball_submit_v86.zip` |
| V111 symmetric | R/F 분리 전문가 및 V95 구종 구성 보정 | `baseball_submit_sym.zip` |
| V112 | F 전문가 ablation 및 혼합 검토 | `baseball_submit_v112.zip` |
| V113 | F 전문가의 추가 seed 앙상블 | `baseball_submit_v113.zip` |
| V120 / V121 | ID 미사용 F 모델 depth 4·5와 월별 gate | `baseball_submit_v120.zip`, `baseball_submit_v121.zip` |
| V211 | V113 seed 앙상블과 V121 no-ID gate 결합 | V230·V290·P12에 계승 |
| V230 R1 | R 전용 logit 이동 | `v230_r1.zip` |
| V290 | V80 가중치와 후처리 갱신 | `baseball_submit_v290.zip` |
| P1 | F 예측 확률의 과신 완화 | `baseball_submit_p1.zip` |
| P1 F180 | F sharpness 계수 -0.18 | `p1_f180.zip` |
| P8 | R 전용 CatBoost 잔차 전문가와 월 gate | `baseball_submit_p8.zip` |
| P10 | R 선수별 사전 기록 대비 개선 신호 상향 | `baseball_submit_p10.zip` |
| P12 | P10 보정 강도 약 2/3인 최종 후보 | `baseball_submit_p12.zip` |

## 확인된 리더보드 점수

| 버전 | 점수 |
| --- | ---: |
| V86 | 1121.27399 |
| V111 symmetric | 1128.91619 |
| V230 R1 | 1132.10250 |
| P1 F180 | 1144.93132 |
| P10 | 1145.80551 |
| 최종 팀 기록 | **1146.06326** |

P8은 투수 분리 검증에서 R BSS +1.8049를 기록했으나 실제 리더보드에서는 기존 SOTA보다 약 0.1점 낮았다. P10은 P1 F180 대비 +0.87419점 기록을 확인했다. 다년간의 분포 차이가 있어 과거 시즌 내부 검증과 실제 리더보드 결과를 구분한다.

원본 ZIP의 파일 구조와 가중치는 그대로 보관했다. 루트의 `script.py`와 `model/`은 마지막 후보 P12 ZIP에서 추출한 실행 파일이며, Python 캐시만 제외했다.

더 상세한 V290 계층별 구성은 [V290 구조 문서](v290_structure.md)를 참조한다. 원래 작업 폴더의 파일명, 별도 입력물 및 링크는 당시 학습 환경을 설명하기 위해 남아 있다.
