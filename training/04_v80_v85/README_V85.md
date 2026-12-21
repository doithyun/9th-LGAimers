# V85 directional package

V85 keeps the exact V30 submission base, replaces V41's 25% expert arm with
the V80 sequential failure-cause expert, and then applies one high-sample
recent-200 mean-reversion rule.  All evaluation features are row-local.  The
builder never reads 2025 labels or aggregates test rows.

## Recommended submission order

1. `symmetric + expert_weight=0.25`: safest direction check.
2. `symmetric + expert_weight=0.40`: bounded higher-upside candidate.
3. `deadzone + expert_weight=0.25`: late-season-sensitive diagnostic.

Do not submit several near-identical weights.  One safe result and one 0.40
result are enough to learn whether the V80 cause direction transfers to 2025.

## Validation reference

- Canonical exact V41 2024: BSS 914.99
- V80 cause model (`alpha=0.55` validation recipe): 928.86
- V80 + symmetric recent arm: 935.09
- V80 + asymmetric dead-zone arm: 936.79

The final V80 alpha stored for 2025 is 0.65 because it was fitted after all
forward OOF folds.  At alpha 0.65 the symmetric stack scores 936.46 on the same
2024 replay.  The dead-zone profile is more aggressive and concentrates its
gain in late season; use the symmetric profile first.

## Colab

Upload `baseball_v85_colab_code.zip`, unzip it to `/content/baseball_v85`, and
place the official files under `/content/data`:

```text
/content/data/train.csv
/content/data/test.csv
/content/data/sample_submission.csv
/content/data/trackman_history.csv
```

Build the recommended symmetric package:

```bash
!python /content/baseball_v85/train_final_submit_v85.py \
  --recent-profile symmetric \
  --expert-weight 0.25 \
  --data-dir /content/data \
  --work-dir /content/final_submit_v85_safe \
  --zip-path /content/baseball_submit_v85_safe.zip \
  --task-type GPU
```

Build the bounded higher-upside expert-weight probe.  On the canonical 2024
submission replay, increasing the expert weight from 0.25 to 0.40 raised full
BSS from 936.46 to 945.20 while still beating the exact V41 base in Mar--Jun,
Jul--Aug, and Sep+.  The 0.25 setting remains the historically safer choice.

```bash
!python /content/baseball_v85/repack_v85_weight.py \
  --work-dir /content/final_submit_v85_safe \
  --expert-weight 0.40 \
  --zip-path /content/baseball_submit_v85_high.zip
```

This repack takes seconds and does not retrain the models.

Build the higher-variance directional package after the first result:

```bash
!python /content/baseball_v85/train_final_submit_v85.py \
  --recent-profile deadzone \
  --expert-weight 0.25 \
  --data-dir /content/data \
  --work-dir /content/final_submit_v85_deadzone \
  --zip-path /content/baseball_submit_v85_deadzone.zip \
  --task-type GPU
```

Download:

```python
from google.colab import files
files.download('/content/baseball_submit_v85_safe.zip')
```

The V80 historical forward screen failed in 2023 even though canonical 2024
improved in every phase.  V85 therefore is an explicit direction probe, not a
guaranteed leaderboard improvement.  This fact is intentionally retained in
`metrics_v80.json`.
