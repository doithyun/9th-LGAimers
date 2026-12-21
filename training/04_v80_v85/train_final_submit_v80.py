"""Train and package V80 only after its untouched audit passes.

The builder preserves the exact V30 submission base, trains the exact V41 expert
through 2024, and replaces only V41's fixed 25% expert with the validated V80
cause-residual expert.  It refuses to run when metrics_v80.json says NO-GO.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from train_rank_v80_causes import (
    CAT_COLUMNS, VERSION, build_year_block, cause_model_params, logit,
    v41_model_params,
)
from v14_features import add_v14_current_season_features, fit_v14_inference_state
from v30_features import build_v30_state
from v32_features import build_v32_state, save_v32_state
from v33_features import TARGET, build_v33_state, load_v33_aligned, save_v33_state
from v41_features import ensure_v41_schema
from v79_features import build_v79_state
from v80_targets import (
    STAGES, build_auxiliary_table, build_cause_prior_state, logit as cause_logit,
)


SOURCE_DIR = Path(__file__).resolve().parent
SEASON_WEIGHT = {
    2020: 0.16,
    2021: 0.238328,
    2022: 0.3844,
    2023: 0.62,
    2024: 1.0,
}


INFERENCE_SOURCE = r'''
def apply_v80_replacement(rows, current_prediction, model_dir):
    import importlib
    import json
    import os
    import sys

    import joblib
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    with open(os.path.join(model_dir, "v80_metadata.json"), "r", encoding="utf-8") as file:
        metadata = json.load(file)

    module14 = importlib.import_module("v14_features")
    module30 = importlib.import_module("v30_features")
    module32 = importlib.import_module("v32_features")
    module33 = importlib.import_module("v33_features")
    module34 = importlib.import_module("v34_features")
    module41 = importlib.import_module("v41_features")
    module79 = importlib.import_module("v79_features")
    module80 = importlib.import_module("v80_targets")

    season_state = joblib.load(
        os.path.join(model_dir, "v80_current_season_state.joblib")
    )
    state30 = joblib.load(
        os.path.join(model_dir, "v80_forward_state_2025.joblib")
    )
    state32 = module32.load_v32_state(
        os.path.join(model_dir, "v80_state32_2025.npz")
    )
    state33 = module33.load_v33_state(
        os.path.join(model_dir, "v80_state33_2025.npz")
    )
    mechanics_state = joblib.load(
        os.path.join(model_dir, "v80_mechanics_state_2025.joblib")
    )
    cause_state = joblib.load(
        os.path.join(model_dir, "v80_cause_prior_state_2025.joblib")
    )

    # All fitted states use official 2019--2024 data only.  Every operation on
    # evaluation rows is row-local and invariant to test order/chunking.
    enriched = module14.apply_v14_inference_features(rows, season_state)
    common = module32.build_v32_row_features(enriched, state32)
    common = pd.concat(
        [common, module33.transform_v33(common, state33)], axis=1
    )
    common = module30.transform_v30(common, state30)
    global_rate = float(state30["global_rate"])
    anchor30 = module30.make_v30_anchor(common, global_rate)
    common, dynamic_anchor = module34.build_v34_anchor_features(common, global_rate)
    common, v41_anchor = module41.add_v41_offset_features(
        common, anchor30, dynamic_anchor
    )
    features = module32.select_v32_features(common)
    cause_anchors = module80.build_cause_anchors(enriched, cause_state)
    features = pd.concat(
        [
            features,
            module80.anchor_feature_frame(cause_anchors, features.index),
            module79.transform_v79(features, mechanics_state),
        ],
        axis=1,
    )

    direct_features = module41.ensure_v41_schema(
        features, metadata["base_feature_columns"], metadata["base_cat_columns"]
    )
    direct_model = CatBoostClassifier()
    direct_model.load_model(os.path.join(model_dir, "v80_v41_offset.cbm"))
    direct_raw = np.asarray(
        direct_model.predict(direct_features, prediction_type="RawFormulaVal"),
        np.float64,
    ).reshape(-1)
    v41_anchor = np.clip(np.asarray(v41_anchor, np.float64), 0.02, 0.98)
    v41_logit = np.log(v41_anchor) - np.log1p(-v41_anchor)
    direct_logit = np.clip(
        v41_logit + float(metadata["v41_temperature"]) * direct_raw,
        -20.0, 20.0,
    )
    direct = 1.0 / (1.0 + np.exp(-direct_logit))

    anchor_hazards = np.asarray(cause_anchors["hazards"], np.float64)
    hazard = np.empty_like(anchor_hazards)
    for position, stage in enumerate(metadata["stage_order"]):
        stage_features = module41.ensure_v41_schema(
            features,
            metadata["stage_feature_columns"][stage],
            metadata["stage_cat_columns"][stage],
        )
        model = CatBoostClassifier()
        model.load_model(os.path.join(model_dir, f"v80_cause_{stage}.cbm"))
        correction = np.asarray(
            model.predict(stage_features, prediction_type="RawFormulaVal"),
            np.float64,
        ).reshape(-1)
        calibration = metadata["stage_calibration"]["stages"][stage]
        anchor = np.clip(anchor_hazards[:, position], 1e-5, 1.0 - 1e-5)
        anchor_logit = np.log(anchor) - np.log1p(-anchor)
        value = np.clip(
            anchor_logit
            + float(calibration["temperature"]) * correction
            + float(calibration["bias"]),
            -20.0, 20.0,
        )
        hazard[:, position] = 1.0 / (1.0 + np.exp(-value))

    cause_success = np.prod(1.0 - hazard, axis=1)
    anchor_success = np.asarray(cause_anchors["states"], np.float64)[:, 0]
    cause_success = np.clip(cause_success, 1e-5, 1.0 - 1e-5)
    anchor_success = np.clip(anchor_success, 1e-5, 1.0 - 1e-5)
    cause_delta = np.clip(
        (np.log(cause_success) - np.log1p(-cause_success))
        - (np.log(anchor_success) - np.log1p(-anchor_success)),
        -0.35, 0.35,
    )
    direct_for_logit = np.clip(direct, 0.02, 0.98)
    expert_logit = np.clip(
        (np.log(direct_for_logit) - np.log1p(-direct_for_logit))
        + float(metadata["alpha"]) * cause_delta,
        -20.0, 20.0,
    )
    expert = 1.0 / (1.0 + np.exp(-expert_logit))

    base = np.asarray(current_prediction, np.float64)
    fixed_weight = float(metadata["blend_weight"])
    result = np.clip(
        base + fixed_weight * (expert - base), 1e-5, 1.0 - 1e-5
    )
    print(
        f"V80 replacement: weight={fixed_weight:.2f} "
        f"alpha={float(metadata['alpha']):.3f} "
        f"base={base.mean():.5f} v41={direct.mean():.5f} "
        f"cause={cause_success.mean():.5f} result={result.mean():.5f}"
    )
    return result
'''


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-submit-dir", type=Path, default=SOURCE_DIR / "base_v30"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--aligned-path", type=Path,
        default=SOURCE_DIR / "v26_aligned_mechanics_2019_2024.csv",
    )
    parser.add_argument(
        "--validation-metrics", type=Path,
        default=SOURCE_DIR / "metrics_v80.json",
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--task-type", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--cause-depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=4141)
    return parser.parse_args()


def safe_reset(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"Unsafe output path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_shared_helpers(base_submit_dir: Path) -> None:
    for filename in ("v14_features.py", "v27_features.py", "v28_features.py", "v30_features.py"):
        source = SOURCE_DIR / filename
        base = base_submit_dir / "model" / filename
        if not source.exists() or not base.exists():
            raise FileNotFoundError(f"Missing shared helper for parity check: {filename}")
        if file_hash(source) != file_hash(base):
            raise RuntimeError(f"Shared helper differs from exact V30 base: {filename}")


def build_script(base_path: Path, output_path: Path) -> None:
    source = base_path.read_text(encoding="utf-8")
    marker = "def add_features(df: pd.DataFrame) -> pd.DataFrame:"
    if source.count(marker) != 1:
        raise RuntimeError("Exact V30 feature insertion marker is not unique")
    source = source.replace(marker, INFERENCE_SOURCE + "\n\n" + marker, 1)
    call = (
        "    final = apply_v30_forward_residual(test, final, model_dir)\n\n"
        "    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))"
    )
    replacement = (
        "    final = apply_v30_forward_residual(test, final, model_dir)\n"
        "    final = apply_v80_replacement(test, final, model_dir)\n\n"
        "    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))"
    )
    if source.count(call) != 1:
        raise RuntimeError("The base directory must be the exact unpatched V30 submission")
    source = source.replace(call, replacement, 1)
    compile(source, str(output_path), "exec")
    output_path.write_text(source, encoding="utf-8")


def validate_configuration(metrics: dict) -> dict:
    if metrics.get("version") != VERSION:
        raise ValueError("Use metrics_v80.json produced by this V80 package")
    go_no_go = metrics.get("go_no_go", {})
    if go_no_go.get("submit") is not True:
        raise RuntimeError(
            "V80 validation did not pass GO/NO-GO; final training is forbidden"
        )
    alpha = float(metrics.get("final_alpha_2025", -1.0))
    if not 0.0 < alpha <= 0.80:
        raise ValueError(f"Unsafe V80 alpha: {alpha}")
    base_columns = list(metrics["base_feature_columns"])
    base_categories = list(metrics["base_cat_columns"])
    stage_columns = {
        stage: list(metrics["stage_feature_columns"][stage]) for stage in STAGES
    }
    stage_categories = {
        stage: list(metrics["stage_cat_columns"][stage]) for stage in STAGES
    }
    if len(base_columns) != len(set(base_columns)):
        raise ValueError("Duplicate V80 base columns")
    if not set(base_categories).issubset(base_columns):
        raise ValueError("Invalid V80 base categories")
    for stage in STAGES:
        if len(stage_columns[stage]) != len(set(stage_columns[stage])):
            raise ValueError(f"Duplicate V80 {stage} columns")
        if not set(stage_categories[stage]).issubset(stage_columns[stage]):
            raise ValueError(f"Invalid V80 {stage} categories")

    calibration = dict(metrics["final_stage_calibration_2025"])
    if tuple(calibration.get("fit_years", ())) != (2021, 2022, 2023, 2024):
        raise ValueError("V80 final calibration must use forward OOF 2021--2024")
    for stage in STAGES:
        item = calibration["stages"][stage]
        if item.get("success") is not True:
            raise ValueError(f"V80 {stage} calibration did not converge")
        if not 0.00 <= float(item["temperature"]) <= 1.40:
            raise ValueError(f"Unsafe V80 {stage} temperature")
        if not -0.15 <= float(item["bias"]) <= 0.15:
            raise ValueError(f"Unsafe V80 {stage} bias")
    stage_iterations = {
        stage: int(metrics["final_stage_iterations"][stage]) for stage in STAGES
    }
    if not all(1 <= value <= 1000 for value in stage_iterations.values()):
        raise ValueError(f"Unsafe V80 stage iterations: {stage_iterations}")
    v41_iterations = int(metrics["v41_final_iterations"])
    if not 1 <= v41_iterations <= 1200:
        raise ValueError(f"Unsafe V80 V41 iterations: {v41_iterations}")
    v41_temperature = float(metrics["v41_temperature"])
    if not 0.40 <= v41_temperature <= 1.20:
        raise ValueError(f"Unsafe V80 V41 temperature: {v41_temperature}")
    return {
        "alpha": alpha, "blend_weight": 0.25,
        "base_columns": base_columns, "base_categories": base_categories,
        "stage_columns": stage_columns, "stage_categories": stage_categories,
        "stage_calibration": calibration,
        "stage_iterations": stage_iterations,
        "v41_iterations": v41_iterations,
        "v41_temperature": v41_temperature,
    }


def archive_workdir(work: Path, output: Path) -> set[str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = {"script.py", "requirements.txt"}
    expected.update(
        path.relative_to(work).as_posix()
        for path in (work / "model").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(expected):
            archive.write(work / Path(name), name)
    return expected


def smoke_test(directory: Path, data_dir: Path) -> None:
    local_data = directory / "data"
    local_data.mkdir(exist_ok=True)
    shutil.copy2(data_dir / "test.csv", local_data / "test.csv")
    shutil.copy2(
        data_dir / "sample_submission.csv", local_data / "sample_submission.csv"
    )
    source_test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    source_sample = pd.read_csv(
        data_dir / "sample_submission.csv", encoding="utf-8-sig"
    )
    if source_test.row_id.duplicated().any() or source_sample.row_id.duplicated().any():
        raise RuntimeError("V80 smoke inputs contain duplicate row_id values")

    def run_case(rows: pd.DataFrame, label: str) -> pd.DataFrame:
        # The production script intentionally rejects a sample template that
        # asks for row_ids absent from test.csv.  Keep the template aligned
        # with each smoke chunk, including the one-row invariance check.
        row_ids = set(rows.row_id.tolist())
        case_sample = source_sample.loc[source_sample.row_id.isin(row_ids)].copy()
        if len(case_sample) != len(rows) or set(case_sample.row_id) != row_ids:
            raise RuntimeError(f"V80 smoke row_id mismatch before run: {label}")
        rows.to_csv(local_data / "test.csv", index=False, encoding="utf-8-sig")
        case_sample.to_csv(
            local_data / "sample_submission.csv",
            index=False,
            encoding="utf-8-sig",
        )
        output_path = directory / "output" / "submission.csv"
        if output_path.exists():
            output_path.unlink()
        completed = subprocess.run(
            [sys.executable, "script.py"], cwd=directory,
            text=True, capture_output=True,
        )
        print(completed.stdout)
        if completed.returncode:
            print(completed.stderr)
            raise RuntimeError(f"Packaged V80 smoke test failed: {label}")
        return pd.read_csv(output_path)

    result = run_case(source_test, "original")
    sample = source_sample
    if list(result.columns[:2]) != ["row_id", "control_success"]:
        raise RuntimeError(f"Invalid V80 smoke columns: {result.columns.tolist()}")
    if len(result) != len(sample) or result.row_id.tolist() != sample.row_id.tolist():
        raise RuntimeError("V80 smoke row_id/order mismatch")
    probability = result.control_success.to_numpy(np.float64)
    if not np.isfinite(probability).all() or not (
        (probability >= 0.0) & (probability <= 1.0)
    ).all():
        raise RuntimeError("V80 smoke probabilities are invalid")

    baseline = result.set_index("row_id").control_success
    shuffled = run_case(
        source_test.sample(frac=1.0, random_state=80).reset_index(drop=True),
        "shuffled",
    ).set_index("row_id").control_success
    if not np.allclose(
        baseline.loc[shuffled.index].to_numpy(), shuffled.to_numpy(), atol=1e-10
    ):
        raise RuntimeError("V80 inference changes when test rows are shuffled")
    # Verify that an individual row receives the same result without seeing
    # any of the other evaluation rows.
    if len(source_test):
        one_id = source_test.iloc[0].row_id
        single = run_case(source_test.iloc[[0]].copy(), "single-row")
        single_value = float(
            single.loc[single.row_id.eq(one_id), "control_success"].iloc[0]
        )
        if not np.isclose(float(baseline.loc[one_id]), single_value, atol=1e-10):
            raise RuntimeError("V80 single-row/chunk inference is not invariant")


def main():
    args = parse_args()
    started = time.time()
    metrics = json.loads(args.validation_metrics.read_text(encoding="utf-8"))
    config = validate_configuration(metrics)
    required_base = {
        args.base_submit_dir / "script.py",
        args.base_submit_dir / "requirements.txt",
        args.base_submit_dir / "model" / "v30_residual.cbm",
        args.base_submit_dir / "model" / "v30_metadata.json",
    }
    missing = [str(path) for path in required_base if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete exact V30 base: {missing}")
    base_metadata = json.loads(
        (args.base_submit_dir / "model" / "v30_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    validated_recipe = metrics.get("exact_v30_recipe", {})
    if (
        not np.isclose(
            float(base_metadata.get("blend_weight", -1.0)),
            float(validated_recipe.get("submission_blend_weight", -2.0)),
            atol=1e-12,
        )
        or not np.isclose(
            float(base_metadata.get("residual_scale", -1.0)),
            float(validated_recipe.get("submission_residual_scale", -2.0)),
            atol=1e-12,
        )
    ):
        raise RuntimeError(
            "--base-submit-dir is not the exact V30 base audited by V80"
        )
    if not (args.data_dir / "train.csv").exists():
        raise FileNotFoundError(args.data_dir / "train.csv")
    if not args.aligned_path.exists():
        raise FileNotFoundError(args.aligned_path)
    verify_shared_helpers(args.base_submit_dir)

    safe_reset(args.work_dir)
    shutil.copytree(
        args.base_submit_dir, args.work_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    model_dir = args.work_dir / "model"
    raw = pd.read_csv(
        args.data_dir / "train.csv", encoding="utf-8-sig", low_memory=False
    )
    auxiliary = build_auxiliary_table(raw)
    aligned = load_v33_aligned(args.data_dir, args.aligned_path, raw)
    season_state = fit_v14_inference_state(raw)
    enriched = add_v14_current_season_features(raw)

    all_columns = list(dict.fromkeys([
        *config["base_columns"],
        *(column for stage in STAGES for column in config["stage_columns"][stage]),
    ]))
    all_categories = [column for column in CAT_COLUMNS if column in all_columns]
    blocks = []
    targets = []
    v41_baselines = []
    weights = []
    stage_targets = {stage: [] for stage in STAGES}
    stage_risks = {stage: [] for stage in STAGES}
    stage_baselines = {stage: [] for stage in STAGES}
    for year in (2020, 2021, 2022, 2023, 2024):
        block = build_year_block(raw, enriched, aligned, auxiliary, year)
        features = ensure_v41_schema(
            block["features"], all_columns, all_categories
        )
        blocks.append(features)
        targets.append(block["target"].astype(np.int8))
        v41_baselines.append(logit(block["v41_anchor"]).astype(np.float32))
        weights.append(np.full(
            len(block["target"]), SEASON_WEIGHT[year], np.float32
        ))
        for position, stage in enumerate(STAGES):
            stage_targets[stage].append(block["causes"][stage].astype(np.int8))
            stage_risks[stage].append(
                block["causes"][f"risk_{stage}"].astype(bool)
            )
            stage_baselines[stage].append(cause_logit(
                block["cause_anchor_hazards"][:, position]
            ).astype(np.float32))
        print(
            f"V80 final target={year} rows={len(features):,} "
            f"weight={SEASON_WEIGHT[year]:.3f} "
            f"v41_anchor={block['v41_anchor'].mean():.5f}", flush=True,
        )
        del block
        gc.collect()

    train = pd.concat(blocks, ignore_index=True)
    target = np.concatenate(targets)
    v41_baseline = np.concatenate(v41_baselines)
    sample_weight = np.concatenate(weights)
    stage_targets = {
        stage: np.concatenate(values) for stage, values in stage_targets.items()
    }
    stage_risks = {
        stage: np.concatenate(values) for stage, values in stage_risks.items()
    }
    stage_baselines = {
        stage: np.concatenate(values) for stage, values in stage_baselines.items()
    }
    del blocks, targets, v41_baselines, weights, enriched
    gc.collect()

    print(
        f"Train final exact V41 rows={len(train):,} "
        f"features={len(config['base_columns'])} "
        f"iterations={config['v41_iterations']}", flush=True,
    )
    direct_pool = Pool(
        train[config["base_columns"]], target, weight=sample_weight,
        baseline=v41_baseline, cat_features=config["base_categories"],
    )
    direct_model = CatBoostClassifier(**v41_model_params(
        # Preserve the exact V41 leaderboard model recipe.  V41's released
        # final builder used the base seed, while its forward folds used
        # seed+year; changing this would replace the known 1115-point expert.
        args, config["v41_iterations"], args.seed, verbose=50
    ))
    direct_model.fit(direct_pool)
    direct_model.save_model(str(model_dir / "v80_v41_offset.cbm"))
    del direct_pool, direct_model, v41_baseline
    gc.collect()

    for position, stage in enumerate(STAGES):
        risk = stage_risks[stage]
        count = config["stage_iterations"][stage]
        columns = config["stage_columns"][stage]
        print(
            f"Train final V80 cause={stage} rows={risk.sum():,} "
            f"features={len(columns)} iterations={count}", flush=True,
        )
        pool = Pool(
            train.loc[risk, columns], stage_targets[stage][risk],
            weight=sample_weight[risk], baseline=stage_baselines[stage][risk],
            cat_features=config["stage_categories"][stage],
        )
        model = CatBoostClassifier(**cause_model_params(
            args, count, args.seed + 1000 * (position + 1) + 2025, verbose=50
        ))
        model.fit(pool)
        model.save_model(str(model_dir / f"v80_cause_{stage}.cbm"))
        del pool, model, risk
        gc.collect()

    del train, target, sample_weight, stage_targets, stage_risks, stage_baselines
    gc.collect()

    # Final inference states may learn from 2024 labels, but never 2025 labels
    # or the distribution of evaluation rows.
    state30 = build_v30_state(raw, aligned, 2025)
    state32 = build_v32_state(aligned, 2025)
    state33 = build_v33_state(aligned, 2025)
    mechanics_state = build_v79_state(aligned, 2025)
    cause_state = build_cause_prior_state(raw, auxiliary, 2025)
    joblib.dump(
        season_state, model_dir / "v80_current_season_state.joblib", compress=3
    )
    joblib.dump(
        state30, model_dir / "v80_forward_state_2025.joblib", compress=3
    )
    joblib.dump(
        mechanics_state, model_dir / "v80_mechanics_state_2025.joblib", compress=3
    )
    joblib.dump(
        cause_state, model_dir / "v80_cause_prior_state_2025.joblib", compress=3
    )
    save_v32_state(model_dir / "v80_state32_2025.npz", state32)
    save_v33_state(model_dir / "v80_state33_2025.npz", state33)
    del raw, auxiliary, aligned, season_state, state30, state32, state33
    del mechanics_state, cause_state
    gc.collect()

    helper_files = (
        "v14_features.py", "v27_features.py", "v28_features.py",
        "v30_features.py", "v32_features.py", "v33_features.py",
        "v34_features.py", "v41_features.py", "v79_features.py",
        "v80_targets.py",
    )
    for filename in helper_files:
        shutil.copy2(SOURCE_DIR / filename, model_dir / filename)

    metadata = {
        "version": "v80_v30_replacement_fixed25_final_2",
        "validation_version": metrics["version"],
        "base": "exact_leaderboard_v30",
        "blend_weight": config["blend_weight"], "alpha": config["alpha"],
        "v41_temperature": config["v41_temperature"],
        "v41_iterations": config["v41_iterations"],
        "stage_order": list(STAGES),
        "stage_calibration": config["stage_calibration"],
        "stage_iterations": config["stage_iterations"],
        "base_feature_columns": config["base_columns"],
        "base_cat_columns": config["base_categories"],
        "stage_feature_columns": config["stage_columns"],
        "stage_cat_columns": config["stage_categories"],
        "season_weights": {str(key): value for key, value in SEASON_WEIGHT.items()},
        "go_no_go": metrics["go_no_go"],
        "uses_2025_labels": False,
        "uses_test_distribution": False,
        "uses_test_rows_independently": True,
    }
    (model_dir / "v80_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    build_script(args.base_submit_dir / "script.py", args.work_dir / "script.py")
    (args.work_dir / "requirements.txt").write_text(
        "catboost==1.2.10\n", encoding="utf-8"
    )

    # Smoke the working tree, then the independently extracted ZIP.
    smoke_test(args.work_dir, args.data_dir)
    shutil.rmtree(args.work_dir / "data")
    shutil.rmtree(args.work_dir / "output")
    expected = archive_workdir(args.work_dir, args.zip_path)
    with zipfile.ZipFile(args.zip_path) as archive:
        bad = archive.testzip()
        names = set(archive.namelist())
        unsafe = [
            name for name in names
            if name.startswith("/") or ".." in Path(name).parts
        ]
    if bad is not None or names != expected or unsafe:
        raise RuntimeError(
            f"Invalid V80 zip: bad={bad} missing={sorted(expected - names)} "
            f"extra={sorted(names - expected)} unsafe={unsafe}"
        )
    with tempfile.TemporaryDirectory(
        prefix="v80_zip_smoke_", dir=args.work_dir.parent
    ) as temporary:
        extracted = Path(temporary)
        with zipfile.ZipFile(args.zip_path) as archive:
            archive.extractall(extracted)
        smoke_test(extracted, args.data_dir)

    print(
        f"READY: {args.zip_path} "
        f"size={args.zip_path.stat().st_size / 1024**2:.2f} MB "
        f"elapsed={time.time() - started:.1f}s", flush=True,
    )


if __name__ == "__main__":
    main()
