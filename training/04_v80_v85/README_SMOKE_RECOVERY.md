# V85 smoke-test recovery

The original failure at `single-row` did not come from training or inference.
The smoke test temporarily wrote a one-row `test.csv` while leaving the original
five-row `sample_submission.csv`.  The production script correctly rejected the
four row IDs for which no prediction existed.

This package aligns `sample_submission.csv` to every smoke chunk.  The actual
submission inference formula is unchanged.

## Recover an already trained Colab work directory

If `/content/final_submit_v85_safe` still exists, do **not** retrain:

```bash
!python /content/v85_recovery/recover_completed_v85.py \
  --work-dir /content/final_submit_v85_safe \
  --data-dir /content/data \
  --zip-path /content/baseball_submit_v85_safe_recovered.zip
```

Then download:

```python
from google.colab import files
files.download("/content/baseball_submit_v85_safe_recovered.zip")
```

## Fresh build

Use the fixed full code package and the same command as before:

```bash
!python /content/baseball_v85_fixed/train_final_submit_v85.py \
  --recent-profile symmetric \
  --data-dir /content/data \
  --work-dir /content/final_submit_v85_safe \
  --zip-path /content/baseball_submit_v85_safe.zip \
  --task-type GPU
```
