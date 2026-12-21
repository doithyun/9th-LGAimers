# Best promoted submission: V12 + V13 + V14 + V15

This package trains the fixed forward-validation winner and creates the actual
competition upload file `baseball_submit_best.zip`.

The inference formula is fixed before seeing 2025 labels:

1. calibrated V12 base;
2. 10% V13 DCN globally;
3. 30% V14 honest meta for `30 <= current-season pitcher n <= 1200`;
4. 50% V15 multitask for `current-season pitcher n > 1500`.

V16 and V17 are intentionally excluded.

## Colab layout

```text
/content/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
└── baseball_best/
    └── Python source files from this package
```

`trackman_history.csv` is not used.

## Train and create submit.zip

```bash
!python /content/baseball_best/train_final_submit_best.py \
  --data-dir /content/data \
  --work-dir /content/final_submit_best \
  --zip-path /content/baseball_submit_best.zip \
  --batch-size 8192
```

The run first creates the proven V11 base, then trains the promoted specialists.
Training can take a while.  The final stage automatically runs the exact
packaged `script.py` on the distributed sample and verifies:

- finite probabilities in `[0, 1]`;
- correct submission rows;
- row-order invariance;
- row-subset invariance.

Only upload `/content/baseball_submit_best.zip` to the competition.

## Reuse a completed V11 base after interruption

Use this only when `/content/final_submit_best/model/feature_state.joblib` is a
completed, unmodified V11 base and the Colab filesystem has not reset:

```bash
!python /content/baseball_best/train_final_submit_best.py \
  --data-dir /content/data \
  --work-dir /content/final_submit_best \
  --zip-path /content/baseball_submit_best.zip \
  --batch-size 8192 \
  --skip-base
```

If the script refuses `--skip-base`, run without it to rebuild cleanly.
