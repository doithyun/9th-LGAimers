"""Build the clean V24 compact-only calibration from frozen best-stack artifacts.

V24 compact-only preserves the best stack and adds six validated row-local interactions that let the
residual ridge adjust base-model confidence by game type, pitcher reliability,
and count. No statistic is computed from the evaluation frame.
"""

from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ID = "row_id"
TARGET = "control_success"
VERSION = "v24_compact_only_clean_1"
ALPHA = 1000.0
SCALE = 0.30
CORRECTION_CLIP = 0.03
LOW_CARDINALITY = (
    "game_type",
    "top_bottom",
    "base_state",
    "count_state",
    "pitcher_team",
    "batter_team",
)


POSTPROCESSOR_SOURCE = r'''
def v24c_add_compact_features(rows, base_prediction):
    probability = np.clip(np.asarray(base_prediction, dtype=np.float64), 1e-5, 1 - 1e-5)
    logit = np.log(probability / (1 - probability))
    pitcher_n = pd.to_numeric(rows["asof_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
    output = pd.DataFrame(index=rows.index)
    output["pred_logit_x_game_f"] = logit * rows["game_type"].astype(str).eq("F").to_numpy(np.float64)
    output["pred_logit_x_pitcher_rel500"] = logit * (pitcher_n / (pitcher_n + 500.0)).to_numpy(np.float64)
    output["pred_logit_x_log_pitcher_n"] = logit * np.log1p(pitcher_n).to_numpy(np.float64)
    output["pred_logit_x_three_ball"] = logit * rows["balls_before"].eq(3).to_numpy(np.float64)
    output["pred_logit_x_two_strike"] = logit * rows["strikes_before"].eq(2).to_numpy(np.float64)
    output["pred_logit_x_full_count"] = logit * (
        rows["balls_before"].eq(3) & rows["strikes_before"].eq(2)
    ).to_numpy(np.float64)
    return output


def v24c_row_matrix(rows, base_prediction, state):
    probability = np.clip(np.asarray(base_prediction, dtype=np.float64), 1e-5, 1 - 1e-5)
    logit = np.log(probability / (1 - probability))
    numeric_columns = state["numeric_columns"].astype(str).tolist()
    numeric = rows.reindex(columns=numeric_columns).apply(pd.to_numeric, errors="coerce")
    compact = v24c_add_compact_features(rows, base_prediction)
    for column in compact.columns:
        if column in numeric_columns:
            numeric[column] = compact[column]
    medians = pd.Series(state["numeric_medians"], index=numeric_columns)
    means = pd.Series(state["numeric_means"], index=numeric_columns)
    stds = pd.Series(state["numeric_stds"], index=numeric_columns)
    numeric = ((numeric.fillna(medians) - means) / stds).clip(-8, 8)

    categories = pd.DataFrame({
        "game_type": rows["game_type"].astype(str),
        "top_bottom": rows["top_bottom"].astype(str),
        "base_state": rows["base_state"].astype(str),
        "count_state": rows["balls_before"].astype(str) + "_" + rows["strikes_before"].astype(str),
        "pitcher_team": rows["pitcher_team_id"].astype(str),
        "batter_team": rows["batter_team_id"].astype(str),
    }, index=rows.index)
    dummy_columns = state["dummy_columns"].astype(str).tolist()
    dummies = pd.get_dummies(categories, dtype=np.float64).reindex(
        columns=dummy_columns, fill_value=0.0
    )
    raw_matrix = np.column_stack([
        np.ones(len(rows), dtype=np.float64),
        probability,
        logit,
        numeric.to_numpy(np.float64),
        dummies.to_numpy(np.float64),
    ])
    matrix = (raw_matrix - state["matrix_means"]) / state["matrix_stds"]
    return matrix


def apply_v24c_row_residual(rows, base_prediction, model_dir):
    path = os.path.join(model_dir, "v24_compact_only_state.npz")
    with np.load(path, allow_pickle=False) as loaded:
        state = {key: loaded[key] for key in loaded.files}
    matrix = v24c_row_matrix(rows, base_prediction, state)
    correction = matrix @ state["coef"]
    correction = np.clip(correction, -float(state["correction_clip"][0]), float(state["correction_clip"][0]))
    result = np.clip(
        np.asarray(base_prediction, dtype=np.float64)
        + float(state["scale"][0]) * correction,
        1e-5,
        1 - 1e-5,
    )
    print(f"V24 compact-only residual: scale={float(state['scale'][0]):.2f}")
    return result
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-submit-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--oof-path", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    return parser.parse_args()


def safe_reset(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"Unsafe output path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    excluded = {
        ID,
        TARGET,
        "season",
        "game_month",
        "pitcher_id",
        "batter_id",
        "pitcher_team_id",
        "batter_team_id",
        "top_bottom",
        "game_type",
        "base_state",
        "base_prediction",
    }
    return [column for column in frame.columns if column not in excluded]


def category_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "game_type": frame.game_type.astype(str),
        "top_bottom": frame.top_bottom.astype(str),
        "base_state": frame.base_state.astype(str),
        "count_state": frame.balls_before.astype(str) + "_" + frame.strikes_before.astype(str),
        "pitcher_team": frame.pitcher_team_id.astype(str),
        "batter_team": frame.batter_team_id.astype(str),
    }, index=frame.index)


def fit_state(frame: pd.DataFrame, base_prediction: np.ndarray) -> dict[str, np.ndarray]:
    frame = frame.copy()
    compact = pd.DataFrame(index=frame.index)
    probability_for_features = np.clip(
        np.asarray(base_prediction, dtype=np.float64), 1e-5, 1 - 1e-5
    )
    logit_for_features = np.log(probability_for_features / (1 - probability_for_features))
    pitcher_n = pd.to_numeric(frame["asof_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
    compact["pred_logit_x_game_f"] = logit_for_features * frame["game_type"].astype(str).eq("F").to_numpy(np.float64)
    compact["pred_logit_x_pitcher_rel500"] = logit_for_features * (pitcher_n / (pitcher_n + 500.0)).to_numpy(np.float64)
    compact["pred_logit_x_log_pitcher_n"] = logit_for_features * np.log1p(pitcher_n).to_numpy(np.float64)
    compact["pred_logit_x_three_ball"] = logit_for_features * frame["balls_before"].eq(3).to_numpy(np.float64)
    compact["pred_logit_x_two_strike"] = logit_for_features * frame["strikes_before"].eq(2).to_numpy(np.float64)
    compact["pred_logit_x_full_count"] = logit_for_features * (
        frame["balls_before"].eq(3) & frame["strikes_before"].eq(2)
    ).to_numpy(np.float64)
    for column in compact.columns:
        frame[column] = compact[column]
    y = frame[TARGET].to_numpy(np.float64)
    probability = np.clip(np.asarray(base_prediction, dtype=np.float64), 1e-5, 1 - 1e-5)
    residual = y - probability
    logit = np.log(probability / (1 - probability))
    columns = numeric_columns(frame)
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    medians = numeric.median().fillna(0.0)
    numeric = numeric.fillna(medians)
    means = numeric.mean()
    stds = numeric.std().replace(0, 1).fillna(1)
    numeric = ((numeric - means) / stds).clip(-8, 8)
    dummies = pd.get_dummies(category_frame(frame), dtype=np.float64)
    raw_matrix = np.column_stack([
        np.ones(len(frame), dtype=np.float64),
        probability,
        logit,
        numeric.to_numpy(np.float64),
        dummies.to_numpy(np.float64),
    ])
    matrix_means = raw_matrix.mean(axis=0)
    matrix_stds = raw_matrix.std(axis=0)
    matrix_stds[matrix_stds < 1e-6] = 1.0
    matrix_means[0] = 0.0
    matrix_stds[0] = 1.0
    matrix = (raw_matrix - matrix_means) / matrix_stds
    gram = matrix.T @ matrix
    gram.flat[:: gram.shape[0] + 1] += ALPHA
    coef = np.linalg.solve(gram, matrix.T @ residual)
    return {
        "version": np.asarray([VERSION]),
        "numeric_columns": np.asarray(columns, dtype=np.str_),
        "numeric_medians": medians.to_numpy(np.float64),
        "numeric_means": means.to_numpy(np.float64),
        "numeric_stds": stds.to_numpy(np.float64),
        "dummy_columns": np.asarray(dummies.columns.astype(str).tolist(), dtype=np.str_),
        "matrix_means": matrix_means,
        "matrix_stds": matrix_stds,
        "coef": coef,
        "alpha": np.asarray([ALPHA]),
        "scale": np.asarray([SCALE]),
        "correction_clip": np.asarray([CORRECTION_CLIP]),
        "uses_test_distribution": np.asarray([0], dtype=np.int8),
    }


def build_script(base_path: Path, output_path: Path) -> None:
    source = base_path.read_text(encoding="utf-8")
    definition_marker = "def add_features(df: pd.DataFrame) -> pd.DataFrame:"
    if definition_marker not in source:
        raise RuntimeError("Could not locate feature-function insertion point")
    source = source.replace(
        definition_marker,
        POSTPROCESSOR_SOURCE + "\n\n" + definition_marker,
        1,
    )
    call_marker = "    del v11\n\n    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))"
    replacement = (
        "    del v11\n"
        "    final = apply_v24c_row_residual(test, final, model_dir)\n\n"
        "    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))"
    )
    if call_marker not in source:
        raise RuntimeError("Could not locate final-prediction insertion point")
    source = source.replace(call_marker, replacement, 1)

    logging_replacements = (
        (
            '''        print(
            f"Best stack V14 weight={v14_weight:.2f} "
            f"coverage={v14_gate.mean():.4f}"
        )''',
            '        print(f"Best stack V14 weight={v14_weight:.2f}")',
        ),
        (
            '''        print(
            f"Best stack V15 weight={v15_weight:.2f} "
            f"coverage={v15_gate.mean():.4f}"
        )''',
            '        print(f"Best stack V15 weight={v15_weight:.2f}")',
        ),
        (
            '''    print(
        f"Saved {out_path}: rows={len(sample):,}, mean={sample[TARGET_COL].mean():.6f}, "
        f"total={time.time() - started:.1f}s"
    )''',
            '    print(f"Saved {out_path}: rows={len(sample):,}, total={time.time() - started:.1f}s")',
        ),
    )
    for old, new in logging_replacements:
        if old not in source:
            raise RuntimeError("Could not locate test-aggregate logging block")
        source = source.replace(old, new, 1)
    compile(source, str(output_path), "exec")
    output_path.write_text(source, encoding="utf-8")


def build_zip(work: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(work / "script.py", "script.py")
        archive.write(work / "requirements.txt", "requirements.txt")
        for path in sorted((work / "model").rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(work).as_posix())


def test_row_invariance(test: pd.DataFrame, state_path: Path) -> None:
    namespace = {"np": np, "pd": pd, "os": os}
    exec(POSTPROCESSOR_SOURCE, namespace)
    apply = namespace["apply_v24c_row_residual"]
    base = np.linspace(0.35, 0.65, len(test), dtype=np.float64)
    original = apply(test, base, state_path.parent)
    reversed_test = test.iloc[::-1]
    reversed_base = base[::-1]
    reversed_prediction = apply(reversed_test, reversed_base, state_path.parent)[::-1]
    if not np.allclose(original, reversed_prediction, atol=1e-12, rtol=0):
        raise RuntimeError("V24 compact-only prediction changed when test row order changed")
    if len(test) >= 2:
        subset = apply(test.iloc[:2], base[:2], state_path.parent)
        if not np.allclose(original[:2], subset, atol=1e-12, rtol=0):
            raise RuntimeError("V24 compact-only prediction changed when unrelated rows were removed")


def main() -> None:
    args = parse_args()
    base = args.base_submit_dir.resolve()
    data = args.data_dir.resolve()
    work = args.work_dir.resolve()
    output = args.zip_path.resolve()
    safe_reset(work)
    (work / "model").mkdir(parents=True)

    raw = pd.read_csv(data / "train.csv", encoding="utf-8-sig", low_memory=False)
    oof = pd.read_csv(args.oof_path.resolve(), usecols=[ID, "base_prediction"])
    train_2024 = raw.loc[raw.season.eq(2024)].merge(oof, on=ID, validate="one_to_one")
    if train_2024.base_prediction.isna().any():
        raise RuntimeError("Missing base OOF predictions")
    state = fit_state(train_2024, train_2024.base_prediction.to_numpy(np.float64))

    shutil.copytree(base / "model", work / "model", dirs_exist_ok=True)
    state_path = work / "model" / "v24_compact_only_state.npz"
    np.savez_compressed(state_path, **state)
    build_script(base / "script.py", work / "script.py")
    shutil.copy2(base / "requirements.txt", work / "requirements.txt")

    sample_test = pd.read_csv(data / "test.csv", encoding="utf-8-sig")
    test_row_invariance(sample_test, state_path)
    build_zip(work, output)
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
    required = {"script.py", "requirements.txt", "model/v24_compact_only_state.npz"}
    if not required.issubset(names):
        raise RuntimeError(f"Invalid ZIP structure; missing={sorted(required - names)}")
    print("V24 compact-only row-order/subset invariance: PASS")
    print(f"READY: {output} size={output.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
