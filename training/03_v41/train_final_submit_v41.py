"""Train V41 through 2024 and append its fixed 25% correction to exact V30."""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from train_rank_v41_offset import build_year_block, logit, model_params
from v14_features import add_v14_current_season_features, fit_v14_inference_state
from v30_features import build_v30_state
from v32_features import build_v32_state, save_v32_state
from v33_features import TARGET, build_v33_state, load_v33_aligned, save_v33_state
from v41_features import ensure_v41_schema


SOURCE_DIR = Path(__file__).resolve().parent
FIXED_BLEND_WEIGHT = 0.25
SEASON_WEIGHT = {2020: 0.16, 2021: 0.238328, 2022: 0.3844, 2023: 0.62, 2024: 1.0}


INFERENCE_SOURCE = r'''
def apply_v41_offset(rows, current_prediction, model_dir):
    import importlib
    import json
    import sys
    import joblib
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier

    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    with open(os.path.join(model_dir, "v41_metadata.json"), "r", encoding="utf-8") as file:
        metadata = json.load(file)

    module14 = importlib.import_module("v14_features")
    module30 = importlib.import_module("v30_features")
    module32 = importlib.import_module("v32_features")
    module33 = importlib.import_module("v33_features")
    module34 = importlib.import_module("v34_features")
    module41 = importlib.import_module("v41_features")

    season_state = joblib.load(
        os.path.join(model_dir, "v41_current_season_state.joblib")
    )
    state32 = module32.load_v32_state(
        os.path.join(model_dir, "v41_state32_2025.npz")
    )
    state33 = module33.load_v33_state(
        os.path.join(model_dir, "v41_state33_2025.npz")
    )
    forward_state = joblib.load(
        os.path.join(model_dir, "v41_forward_state_2025.joblib")
    )

    enriched = module14.apply_v14_inference_features(rows, season_state)
    common = module32.build_v32_row_features(enriched, state32)
    common = pd.concat(
        [common, module33.transform_v33(common, state33)], axis=1
    )
    common = module30.transform_v30(common, forward_state)
    global_rate = float(forward_state["global_rate"])
    anchor30 = module30.make_v30_anchor(common, global_rate)
    common, dynamic_anchor = module34.build_v34_anchor_features(common, global_rate)
    common, anchor = module41.add_v41_offset_features(
        common, anchor30, dynamic_anchor
    )
    features = module32.select_v32_features(common)
    features = module41.ensure_v41_schema(
        features, metadata["feature_columns"], metadata["cat_columns"]
    )

    model = CatBoostClassifier()
    model.load_model(os.path.join(model_dir, "v41_offset_logloss.cbm"))
    raw = np.asarray(
        model.predict(features, prediction_type="RawFormulaVal"), np.float64
    ).reshape(-1)
    anchor = np.clip(np.asarray(anchor, np.float64), 0.02, 0.98)
    baseline = np.log(anchor)-np.log1p(-anchor)
    logits = np.clip(
        baseline+float(metadata["temperature"])*raw, -20.0, 20.0
    )
    expert = 1.0/(1.0+np.exp(-logits))

    base = np.asarray(current_prediction, np.float64)
    weight = float(metadata["blend_weight"])
    result = np.clip(base+weight*(expert-base), 1e-5, 1-1e-5)
    print(
        f"V41 offset: fixed_weight={weight:.2f} "
        f"temperature={metadata['temperature']:.3f} "
        f"base={base.mean():.5f} expert={expert.mean():.5f} "
        f"result={result.mean():.5f}"
    )
    return result
'''


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-submit-dir", type=Path, default=SOURCE_DIR/"base_v30"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--aligned-path", type=Path,
        default=SOURCE_DIR/"v26_aligned_mechanics_2019_2024.csv",
    )
    parser.add_argument(
        "--validation-metrics", type=Path, default=SOURCE_DIR/"metrics_v41.json"
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--task-type", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--seed", type=int, default=4141)
    return parser.parse_args()


def safe_reset(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"Unsafe output path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def build_script(base_path: Path, output_path: Path) -> None:
    source = base_path.read_text(encoding="utf-8")
    marker = "def add_features(df: pd.DataFrame) -> pd.DataFrame:"
    if marker not in source:
        raise RuntimeError("V30 feature insertion marker not found")
    source = source.replace(marker, INFERENCE_SOURCE+"\n\n"+marker, 1)
    call = (
        "    final = apply_v30_forward_residual(test, final, model_dir)\n\n"
        "    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))"
    )
    replacement = (
        "    final = apply_v30_forward_residual(test, final, model_dir)\n"
        "    final = apply_v41_offset(test, final, model_dir)\n\n"
        "    pred_map = dict(zip(ids, np.clip(final, 1e-5, 1 - 1e-5)))"
    )
    if call not in source:
        raise RuntimeError("The base directory must be the exact V30 submission")
    source = source.replace(call, replacement, 1)
    compile(source, str(output_path), "exec")
    output_path.write_text(source, encoding="utf-8")


def build_zip(work: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(work/"script.py", "script.py")
        archive.write(work/"requirements.txt", "requirements.txt")
        for path in sorted((work/"model").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                archive.write(path, path.relative_to(work).as_posix())


def validate_configuration(metrics: dict) -> tuple[list[str], list[str], int, float]:
    if metrics.get("version") != "v41_offset_logloss_1":
        raise ValueError("Use metrics_v41.json produced by the validated V41 code")
    columns = list(metrics["feature_columns"])
    categories = list(metrics["cat_columns"])
    iterations = int(metrics["final_iterations"])
    temperature = float(metrics["frozen_temperature"])
    if len(columns) != 220:
        raise ValueError(f"Unexpected V41 feature count: {len(columns)}")
    if not 100 <= iterations <= 600:
        raise ValueError(f"Unsafe V41 iteration count: {iterations}")
    if not 0.40 <= temperature <= 1.20:
        raise ValueError(f"Unsafe V41 temperature: {temperature}")
    return columns, categories, iterations, temperature


def main() -> None:
    args = parse_args()
    started = time.time()
    metrics = json.loads(args.validation_metrics.read_text(encoding="utf-8"))
    columns, categories, iterations, temperature = validate_configuration(metrics)
    required_base = {
        args.base_submit_dir/"script.py",
        args.base_submit_dir/"requirements.txt",
        args.base_submit_dir/"model"/"v30_residual.cbm",
        args.base_submit_dir/"model"/"v30_metadata.json",
    }
    missing = [str(path) for path in required_base if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete exact V30 base: {missing}")

    safe_reset(args.work_dir)
    shutil.copytree(
        args.base_submit_dir, args.work_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    raw = pd.read_csv(
        args.data_dir/"train.csv", encoding="utf-8-sig", low_memory=False
    )
    aligned = load_v33_aligned(args.data_dir, args.aligned_path, raw)
    season_state = fit_v14_inference_state(raw)
    enriched = add_v14_current_season_features(raw)

    blocks = []
    targets = []
    baselines = []
    weights = []
    for year in (2020, 2021, 2022, 2023, 2024):
        block = build_year_block(raw, enriched, aligned, year)
        features = ensure_v41_schema(block["features"], columns, categories)
        blocks.append(features)
        targets.append(block["target"].astype(np.int8))
        baselines.append(logit(block["anchor"]).astype(np.float32))
        weights.append(
            np.full(len(block["target"]), SEASON_WEIGHT[year], np.float32)
        )
        print(
            f"V41 final target={year} rows={len(features):,} "
            f"weight={SEASON_WEIGHT[year]:.3f} anchor={block['anchor'].mean():.5f}"
        )
        del block
        gc.collect()

    train = pd.concat(blocks, ignore_index=True)
    y = np.concatenate(targets)
    baseline = np.concatenate(baselines)
    sample_weight = np.concatenate(weights)
    del blocks, targets, baselines, weights, enriched
    gc.collect()
    print(
        f"Train final V41 rows={len(train):,} features={len(columns)} "
        f"iterations={iterations} fixed_blend={FIXED_BLEND_WEIGHT:.2f}"
    )
    pool = Pool(
        train, y, weight=sample_weight, baseline=baseline,
        cat_features=categories,
    )
    model = CatBoostClassifier(**model_params(args, iterations, args.seed))
    model.fit(pool)
    model_dir = args.work_dir/"model"
    model.save_model(str(model_dir/"v41_offset_logloss.cbm"))
    del train, y, baseline, sample_weight, pool, model
    gc.collect()

    state32 = build_v32_state(aligned, 2025)
    state33 = build_v33_state(aligned, 2025)
    forward_state = build_v30_state(raw, aligned, 2025)
    joblib.dump(
        season_state, model_dir/"v41_current_season_state.joblib", compress=3
    )
    joblib.dump(
        forward_state, model_dir/"v41_forward_state_2025.joblib", compress=3
    )
    save_v32_state(model_dir/"v41_state32_2025.npz", state32)
    save_v33_state(model_dir/"v41_state33_2025.npz", state33)
    for filename in (
        "v14_features.py", "v27_features.py", "v28_features.py",
        "v30_features.py", "v32_features.py", "v33_features.py",
        "v34_features.py", "v41_features.py",
    ):
        shutil.copy2(SOURCE_DIR/filename, model_dir/filename)
    metadata = {
        "version": "v41_v30_fixed25_final_1",
        "base": "exact_leaderboard_v30",
        "blend_weight": FIXED_BLEND_WEIGHT,
        "temperature": temperature,
        "iterations": iterations,
        "feature_columns": columns,
        "cat_columns": categories,
        "season_weights": {str(k): v for k, v in SEASON_WEIGHT.items()},
        "uses_test_distribution": False,
        "uses_test_rows_independently": True,
    }
    (model_dir/"v41_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    build_script(args.base_submit_dir/"script.py", args.work_dir/"script.py")
    (args.work_dir/"requirements.txt").write_text(
        "catboost==1.2.10\n", encoding="utf-8"
    )
    data_dir = args.work_dir/"data"
    data_dir.mkdir(exist_ok=True)
    shutil.copy2(args.data_dir/"test.csv", data_dir/"test.csv")
    shutil.copy2(
        args.data_dir/"sample_submission.csv", data_dir/"sample_submission.csv"
    )
    smoke = subprocess.run(
        [sys.executable, "script.py"], cwd=args.work_dir,
        text=True, capture_output=True,
    )
    print(smoke.stdout)
    if smoke.returncode:
        print(smoke.stderr)
        raise RuntimeError("Packaged V41 smoke test failed")
    shutil.rmtree(data_dir)
    if (args.work_dir/"output").exists():
        shutil.rmtree(args.work_dir/"output")

    build_zip(args.work_dir, args.zip_path)
    with zipfile.ZipFile(args.zip_path) as archive:
        bad = archive.testzip()
        names = set(archive.namelist())
    required = {
        "script.py", "requirements.txt",
        "model/v30_residual.cbm", "model/v30_metadata.json",
        "model/v41_offset_logloss.cbm", "model/v41_metadata.json",
        "model/v41_current_season_state.joblib",
        "model/v41_forward_state_2025.joblib",
        "model/v41_state32_2025.npz", "model/v41_state33_2025.npz",
    }
    if bad is not None or not required.issubset(names):
        raise RuntimeError(
            f"Invalid V41 submission zip: bad={bad} "
            f"missing={sorted(required-names)}"
        )
    print(
        f"READY: {args.zip_path} "
        f"size={args.zip_path.stat().st_size/1024**2:.2f} MB "
        f"elapsed={time.time()-started:.1f}s"
    )


if __name__ == "__main__":
    main()

