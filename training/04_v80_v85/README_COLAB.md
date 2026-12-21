# V80 stage-calibrated causes

V80 preserves the exact V41/V30 stack and tests one correction only.  It
models the three control-failure causes in the observable order
`middle-any -> reverse-only -> outside-residual`, calibrates every cause on its
own conditional risk set, and adds only the cause residual that is not already
contained in V41.

The 2024 audit reconstructs the actual best V30 submission recipe (20% blend,
residual scale 1.0) from its OOF residuals, rather than reusing the older
17.5%/0.94 validation selection.  The legacy V37 phase base is shown only as a
diagnostic and cannot decide GO/NO-GO.  Cause-model iteration counts are fixed
in advance; the target validation season is never used for early stopping.

This is a strict validation experiment, not a guaranteed submission.  The
final builder intentionally stops unless every forward and untouched-2024
GO/NO-GO condition passes.

## Colab layout

Upload and extract `baseball_v80_colab_v2.zip` so that the scripts are directly in
`/content/baseball_v80`.  Put the official files in `/content/data`:

```text
/content/
├── baseball_v80/
│   ├── train_rank_v80_causes.py
│   ├── train_final_submit_v80.py
│   ├── v26_aligned_mechanics_2019_2024.csv
│   ├── metrics_v41.json
│   ├── v41_validation_predictions.csv
│   ├── v30_validation_predictions.csv
│   ├── metrics_v30.json
│   └── base_v30/
└── data/
    ├── train.csv
    ├── test.csv
    ├── sample_submission.csv
    └── trackman_history.csv
```

## 1. Validation

```python
!pip -q install catboost==1.2.10

!python /content/baseball_v80/train_rank_v80_causes.py \
  --data-dir /content/data \
  --aligned-path /content/baseball_v80/v26_aligned_mechanics_2019_2024.csv \
  --v41-predictions /content/baseball_v80/v41_validation_predictions.csv \
  --v41-metrics /content/baseball_v80/metrics_v41.json \
  --v30-predictions /content/baseball_v80/v30_validation_predictions.csv \
  --v30-validation-metrics /content/baseball_v80/metrics_v30.json \
  --v30-submit-metadata /content/baseball_v80/base_v30/model/v30_metadata.json \
  --output-dir /content/baseball_artifacts_v80 \
  --task-type GPU \
  --folds 2021,2022,2023,2024
```

Expected runtime is approximately 15--25 minutes on a Colab GPU.  The 2021
fold is required because later cause calibrators may read only earlier OOF
seasons.  Input and source hashes are part of the cache signature.  If Colab
disconnects, rerun the same command with `--resume`; use a new output directory
after changing any source code or options.

Download and send back:

- `/content/baseball_artifacts_v80/metrics_v80.json`
- `/content/baseball_artifacts_v80/v80_validation_predictions.csv`

## 2. Final submission (only after GO)

Check `metrics_v80.json -> go_no_go -> submit`.  When it is `false`, do not
override it; the final builder will refuse to train.

```python
!python /content/baseball_v80/train_final_submit_v80.py \
  --base-submit-dir /content/baseball_v80/base_v30 \
  --data-dir /content/data \
  --aligned-path /content/baseball_v80/v26_aligned_mechanics_2019_2024.csv \
  --validation-metrics /content/baseball_artifacts_v80/metrics_v80.json \
  --work-dir /content/final_submit_v80 \
  --zip-path /content/baseball_submit_v80.zip \
  --task-type GPU
```

The resulting competition ZIP has exactly `script.py`, `requirements.txt`,
and `model/` at its root.  It includes no training rows, Trackman CSV, or
validation labels.  The inference path uses 2019--2024 fitted states and treats
every 2025 test row independently.
