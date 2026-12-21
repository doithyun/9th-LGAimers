# V111 symmetric — training-code bundle

This bundle rebuilds the two trained parts added by the leaderboard-best V111
(`1128`):

- `game_type=R`: V95 prior-season pitch-type empirical-Bayes correction,
  fixed logit scale `0.45`;
- `game_type=F`: V91 `hier_prior_ids_d4` CatBoost specialist, fixed blend
  weight `0.60`;
- base: V85 `w40 symmetric`, fixed expert weight `0.40` and recent-200
  coefficient `-0.27466459492740136`.

The V91 model and both V91/V95 lookup states are recreated from official 2024
training labels.  No V111 model weight is included in the code ZIP.

## Inputs

```text
data/
├── train.csv
├── test.csv
├── sample_submission.csv
└── trackman_history.csv

base_v111/                  # extracted existing V85-w40 or V111 submit ZIP
├── script.py
├── requirements.txt
└── model/
```

`--base-submit-dir` may point to the extracted 1128-point V111 ZIP.  Existing
`v111_*` files are deliberately ignored and retrained.  The remaining V85 base
weights are copied unchanged.  This separation avoids spending roughly an
hour retraining the already-frozen V5/V10/V11/V12/V13/V14/V15/V30/V80 base
when the request is specifically for the V111 training code.

## One-line training command

If the aligned file already exists:

```bash
python train_v111_symmetric.py --base-submit-dir /content/base_v111 --data-dir /content/data --aligned-path /content/v26_aligned_mechanics_2019_2024.csv --work-dir /content/final_v111_retrained --zip-path /content/baseball_submit_v111_retrained.zip
```

Windows PowerShell example:

```powershell
python .\train_v111_symmetric.py --base-submit-dir C:\base_v111 --data-dir C:\data --aligned-path C:\data\v26_aligned_mechanics_2019_2024.csv --work-dir C:\final_v111_retrained --zip-path C:\baseball_submit_v111_retrained.zip
```

Expected time after alignment: about 2–5 minutes on a typical 6-core CPU,
mostly CSV loading and package smoke checks.  Peak RAM is normally below
6 GB.  The frozen CatBoost recipe intentionally runs on CPU for deterministic
reproduction; a GPU is not needed.

## Build the aligned official TrackMan table

Run this once when the aligned CSV is unavailable:

```bash
python alignment/prepare_aligned_trackman.py --data-dir /content/data --work-dir /content/v111_mapping --output-path /content/v26_aligned_mechanics_2019_2024.csv
```

It uses only `train.csv` and `trackman_history.csv`.  Depending on storage and
CPU, matching/alignment usually takes about 5–20 minutes and can use several
GB of RAM.  Re-running without `--force` validates and reuses the completed
CSV.

## Output and safeguards

The final ZIP has exactly `script.py`, `requirements.txt`, and `model/` at its
root.  The trainer performs full/shuffled/every-singleton inference on the
provided sample test and rejects the package if a row changes when unrelated
test rows are removed.  Inference uses no test-wide mean, group, quantile,
order, rolling window, or distribution calibration.

Run a code-only check without training:

```bash
python static_check.py
```

## Full V85 base source

`base_v85_reference/` contains source-only reference files for rebuilding the
underlying base:

- `v24/`: V5/V10/V11/V12/V13/V14/V15 stack and compact residual sources;
- `v30/`: V30 forward residual source;
- `v85/`: V80 cause models and V85 symmetric wrapper.

No pretrained `.pt`, `.cbm`, `.joblib`, or `.npz` file is included there.
The promoted V111 overlay trainer above is the recommended entry point because
it exactly targets the two components that distinguish V111 from V85.

## Competition compliance

- Training inputs: official competition files only.
- The aligned table is training-only and is not placed in `submit.zip`.
- Each evaluation row is predicted independently from that row plus frozen
  states fitted on official training data.
- No 2025 label or external baseball statistic is used.
