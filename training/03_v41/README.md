# V30 75% + V41 25% final submission

이 패키지는 리더보드 1098점의 정확한 V30 제출본을 그대로 보존하고,
검증에서 고정한 V41 offset-logloss 확률을 25%만 혼합합니다. V41은
2019~2024 공식 학습 데이터로 재학습되며 2025 test 행은 서로 집계하지
않습니다.

## Colab 실행

```python
!unzip -oq /content/baseball_v41_submit_code.zip -d /content/baseball_v41_submit
!pip install -q catboost==1.2.10

!python /content/baseball_v41_submit/train_final_submit_v41.py \
  --data-dir /content/data \
  --work-dir /content/final_submit_v41 \
  --zip-path /content/baseball_submit_v41.zip \
  --task-type GPU
```

완료되면 `/content/baseball_submit_v41.zip`만 대회에 제출합니다. 생성 과정이
마지막 5행 sample test로 자동 추론 검사를 통과해야 `READY`가 출력됩니다.

