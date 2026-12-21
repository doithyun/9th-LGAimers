# V230-R1 development report

## Starting point

- Frozen starting submission: `v230_r1.zip`
- Actual leaderboard score: **1132.1025018669**
- The verified R-game logit shift `+0.008` is preserved in every candidate.
- All original V230-R1 model and state files remain byte-identical. Candidates only patch `script.py` and add one row-local calibration module/state, plus one small CatBoost model where noted.

## Main finding

The most stable remaining error is conditional on `game_type × ball/strike count` and, more weakly, `game_type × prediction band × count`.

The frozen correction tables are trained only from official 2024 forward OOF residuals. Their global residual mean is removed, so they do not undo the leaderboard-verified V230-R1 level shift. The correction for a test row uses only that row's game type, count and V230-R1 prediction.

A shallow context-only CatBoost residual model adds a small complementary signal. It excludes pitcher ID, batter ID, pitcher team, batter team and game month. It uses the current row's situation, handedness, runner state, leverage, pre-pitch cumulative rates and the frozen V230-R1 prediction. Its training target is centered, so it cannot learn a global level reversal.

## Recommended candidates

| Candidate | Difference from V230-R1 | Rolling OOF gain | Fold gains (Jun / Jul-Aug / late) | Use |
|---|---|---:|---|---|
| `v238` | Conservative count prior + context CatBoost seed 2026 at 20% | +10.27 | +14.19 / +11.22 / +3.23 | First submission |
| `v235` | Conservative count prior + context CatBoost seed 230 at 15% | +9.64 | +13.10 / +10.24 / +3.93 | Second seed / stability check |
| `v232` | Conservative count prior only; no new model | +8.18 | +7.60 / +9.84 / +5.36 | Simplest fallback |
| `v237` | Count and CatBoost correction on R rows only; F unchanged | +5.57 | +11.00 / +2.50 / +5.23 | Cross-season conservative fallback |

`v236` reached +11.93 rolling OOF, but applies more correction to F rows. F count effects reversed in the available 2023 late-season check, so it is not in the primary four despite the higher 2024 number.

## Stability evidence

- 2024 count-state correlations across expanding training windows: **0.84–0.96** overall.
- R-game count structure correlation from 2023 to 2024: **0.88**.
- F-game count structure was not stable across years. This is why `v232`, `v235`, `v238` downweight F corrections and `v237` disables them entirely.
- Selected candidates were positive in every forward validation fold.
- `v235`, `v236`, `v237`, `v238` use 57 residual-model features. Packaged training and inference matrices matched with numeric maximum difference `0.0` and categorical mismatch count `0`.

## Rule and execution audit

- Uses no aggregate, mean, rank, rolling value or frequency computed from `test.csv`.
- A row's output is invariant to test-row order, batch size and presence of other test rows.
- Shuffle delta: `0.0`.
- Single-row delta: `0.0`.
- ZIP roots are exactly `model/`, `script.py`, `requirements.txt`.
- Every packaged Python file passes AST parsing.
- Added CatBoost residual stage benchmark: **245,789 rows in 6.65 seconds** on the local CPU environment.

## Submission strategy

Submit `v238` first. If it clearly improves on 1132.1025, use `v235` only if a second seed probe is worth a daily slot; otherwise keep the remaining slots for a follow-up tuned from the observed transfer. If `v238` falls, try `v232` to isolate whether CatBoost or the count prior failed. If F-season transfer is suspected, use `v237`.

Local OOF gains are not guaranteed leaderboard gains because the leaderboard is 2025 and the validation is official 2024 forward OOF. The candidates were deliberately selected for temporal stability rather than maximum in-sample gain.
