"""Retrain the promoted V111 symmetric overlay and build submit.zip.

The input base must be an extracted V85/V111 package containing the frozen
V85 model family.  This program does not reuse either V111 expert: it rebuilds
the R-game V95 empirical-Bayes state and the F-game V91 CatBoost specialist
from official 2024 training labels, then emits the exact row-local V111
symmetric inference recipe.

Only official train.csv and the TrackMan alignment derived from the official
train.csv + trackman_history.csv are read.  Test rows are never pooled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from catboost import CatBoostRegressor

import v111_components as components


ID = "row_id"
TARGET = "control_success"
HERE = Path(__file__).resolve().parent

FROZEN_F_SPEC = {
    "name": "hier_prior_ids_d4",
    "use_prior_f": True,
    "use_tm": False,
    "use_ids": True,
    "iterations": 450,
    "depth": 4,
    "learning_rate": 0.03,
    "l2_leaf_reg": 50.0,
    "random_strength": 1.0,
    "random_seed": 91,
}
V95 = {
    "type_strength": 80.0,
    "state_context_strength": 80.0,
    "current_strength": 160.0,
    "context_gate": 30.0,
    "scale": 0.45,
}
V91_BLEND_WEIGHT = 0.60
V85_EXPERT_WEIGHT = 0.40
EXCLUDED_BASE_NAMES = {
    "v35_targets.py",
    "v36_metadata.json",
    "v36_v33_residual.cbm",
    "v36_v35_multifailure.cbm",
    "v86_metadata.json",
}
REQUIRED_BASE_FILES = {
    "feature_state.joblib",
    "v24_compact_only_state.npz",
    "v30_metadata.json",
    "v30_residual.cbm",
    "v80_metadata.json",
    "v80_v41_offset.cbm",
    "v80_cause_middle.cbm",
    "v80_cause_reverse.cbm",
    "v80_cause_outside.cbm",
    "v14_features.py",
    "v27_features.py",
    "v28_features.py",
    "v30_features.py",
    "v32_features.py",
    "v33_features.py",
    "v34_features.py",
    "v41_features.py",
    "v79_features.py",
    "v80_targets.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-submit-dir",
        type=Path,
        required=True,
        help="Extracted V85 w40 symmetric or V111 directory (script.py + model/).",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--aligned-path",
        type=Path,
        required=True,
        help="Output of alignment/prepare_aligned_trackman.py.",
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--zip-path", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--skip-inference-smoke",
        action="store_true",
        help="Skip five-row full/shuffle/singleton package checks.",
    )
    return parser.parse_args()


def safe_reset(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"Unsafe work directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def validate_inputs(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    base = args.base_submit_dir.resolve()
    data = args.data_dir.resolve()
    aligned = args.aligned_path.resolve()
    for path in (data / "train.csv", data / "test.csv", data / "sample_submission.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not aligned.is_file():
        raise FileNotFoundError(aligned)
    if not (base / "script.py").is_file() or not (base / "model").is_dir():
        raise FileNotFoundError(
            "--base-submit-dir must contain script.py and model/ at its root"
        )
    missing = sorted(
        name for name in REQUIRED_BASE_FILES if not (base / "model" / name).is_file()
    )
    if missing:
        raise FileNotFoundError(f"V85 base is missing model files: {missing}")
    metadata = json.loads((base / "model" / "v80_metadata.json").read_text(encoding="utf-8"))
    if not str(metadata.get("version", "")).startswith("v80_v30_replacement"):
        raise ValueError("Base does not contain the frozen V80/V85 model family")
    return base, data, aligned


def copy_base(base: Path, work: Path) -> None:
    (work / "model").mkdir(parents=True)
    for source in sorted((base / "model").iterdir()):
        if not source.is_file():
            continue
        if source.name in EXCLUDED_BASE_NAMES or source.name.startswith("v111_"):
            continue
        shutil.copy2(source, work / "model" / source.name)
    shutil.copy2(HERE / "v111_components.py", work / "model" / "v111_components.py")
    shutil.copy2(
        HERE / "inference_script_v111_symmetric.py", work / "script.py"
    )
    (work / "requirements.txt").write_text("catboost==1.2.10\n", encoding="utf-8")

    # The actual leaderboard-best base used the bounded w40 arm.  Changing
    # this JSON value is the same no-retrain repack used for that V85 package.
    metadata_path = work / "model" / "v80_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["blend_weight"] = V85_EXPERT_WEIGHT
    metadata["v111_restore"] = {
        "base": "V85 w40 symmetric",
        "expert_weight": V85_EXPERT_WEIGHT,
        "recent_profile": "symmetric",
        "uses_test_distribution": False,
    }
    write_json(metadata_path, metadata)


def load_official_f_rows(train_path: Path) -> pd.DataFrame:
    columns = list(dict.fromkeys([
        ID,
        "season",
        "game_type",
        TARGET,
        *components.RAW_NUMERIC,
        *components.RAW_CATEGORICAL,
        *components.ID_CATEGORICAL,
    ]))
    pieces: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        train_path,
        encoding="utf-8-sig",
        usecols=columns,
        chunksize=200_000,
        low_memory=False,
    ):
        keep = chunk["season"].isin([2023, 2024]) & chunk["game_type"].eq("F")
        if keep.any():
            pieces.append(chunk.loc[keep].copy())
    if not pieces:
        raise RuntimeError("No 2023/2024 F-game rows in official train.csv")
    frame = pd.concat(pieces, ignore_index=True)
    frame[ID] = frame[ID].astype(str)
    counts = frame.groupby("season", sort=True).size().to_dict()
    if set(int(value) for value in counts) != {2023, 2024}:
        raise RuntimeError(f"Unexpected F-game seasons: {counts}")
    if frame[ID].duplicated().any():
        raise RuntimeError("Official F-game row_id is not unique")
    return frame


def make_prior_f_state(source: pd.DataFrame, target_season: int) -> dict:
    source_season = int(target_season) - 1
    prior = source.loc[pd.to_numeric(source["season"], errors="coerce").eq(source_season)]
    if prior.empty or not prior["game_type"].eq("F").all():
        raise RuntimeError(f"Missing official {source_season} F-game history")
    global_rate = float(pd.to_numeric(prior[TARGET], errors="raise").mean())
    output: dict = {
        "version": "v111_prior_f_state_1",
        "source_season": source_season,
        "target_season": int(target_season),
        "global_rate": global_rate,
    }
    for entity in ("pitcher", "batter"):
        key = f"{entity}_id"
        grouped = prior.groupby(key, sort=True)[TARGET].agg(["count", "sum"]).reset_index()
        count = grouped["count"].to_numpy(np.float64)
        smooth = (grouped["sum"].to_numpy(np.float64) + 80.0 * global_rate) / (
            count + 80.0
        )
        output[entity] = {
            str(value): (
                float(np.log1p(n_value)),
                float(n_value / (n_value + 160.0)),
                float(rate - global_rate),
            )
            for value, n_value, rate in zip(grouped[key], count, smooth, strict=True)
        }
    return output


def normalise_pitch_type(values: pd.Series) -> np.ndarray:
    text = values.fillna("other").astype(str).str.lower()
    return np.select(
        [
            text.str.contains("fast"),
            text.str.contains("break"),
            text.str.contains("off"),
        ],
        list(components.V95_TYPES[:3]),
        default="other",
    )


def build_v95_state(
    train_path: Path,
    aligned_path: Path,
) -> tuple[dict, dict]:
    context = pd.read_csv(
        train_path,
        encoding="utf-8-sig",
        usecols=[ID, "balls_before", "strikes_before", "pitcher_id", TARGET],
        low_memory=False,
    )
    context[ID] = context[ID].astype(str)
    aligned = pd.read_csv(
        aligned_path,
        usecols=[ID, "season", "pitcher_id", "pitch_type_group", TARGET],
        low_memory=False,
    )
    aligned[ID] = aligned[ID].astype(str)
    prior = aligned.loc[
        pd.to_numeric(aligned["season"], errors="coerce").eq(2024)
    ].copy()
    if prior.empty:
        raise RuntimeError("Aligned TrackMan file has no 2024 rows")

    official = context.set_index(ID)[["pitcher_id", TARGET]].reindex(prior[ID])
    if official.isna().any().any():
        raise RuntimeError("Aligned 2024 rows are not a subset of official train.csv")
    target_delta = np.abs(
        pd.to_numeric(official[TARGET], errors="raise").to_numpy(np.float64)
        - pd.to_numeric(prior[TARGET], errors="raise").to_numpy(np.float64)
    )
    pitcher_match = (
        official["pitcher_id"].astype(str).to_numpy()
        == prior["pitcher_id"].astype(str).to_numpy()
    )
    if float(target_delta.max(initial=0.0)) != 0.0 or not pitcher_match.all():
        raise RuntimeError("Aligned TrackMan rows disagree with official train.csv")

    prior["pitch_type"] = normalise_pitch_type(prior["pitch_type_group"])
    prior = prior.merge(
        context[[ID, "balls_before", "strikes_before"]],
        on=ID,
        how="left",
        validate="one_to_one",
    )
    prior["count_state"] = (
        pd.to_numeric(prior["balls_before"], errors="coerce").fillna(0).clip(0, 3) * 3
        + pd.to_numeric(prior["strikes_before"], errors="coerce").fillna(0).clip(0, 2)
    ).astype(int)

    pitchers = np.asarray(sorted(prior["pitcher_id"].astype(str).unique()), dtype=str)
    pmap = {value: position for position, value in enumerate(pitchers)}
    tmap = {value: position for position, value in enumerate(components.V95_TYPES)}
    p = prior["pitcher_id"].astype(str).map(pmap).to_numpy(int)
    t = pd.Series(prior["pitch_type"]).map(tmap).fillna(3).to_numpy(int)
    c = prior["count_state"].to_numpy(int)
    y = pd.to_numeric(prior[TARGET], errors="raise").to_numpy(np.float64)
    count = np.zeros((len(pitchers), len(components.V95_TYPES)), np.float64)
    success = np.zeros_like(count)
    context_count = np.zeros((len(pitchers), 12, len(components.V95_TYPES)), np.float64)
    np.add.at(count, (p, t), 1.0)
    np.add.at(success, (p, t), y)
    np.add.at(context_count, (p, c, t), 1.0)

    pitcher_count = count.sum(axis=1)
    pitcher_success = success.sum(axis=1)
    global_type = (success.sum(axis=0) + 1.0) / (count.sum(axis=0) + 2.0)
    overall = (pitcher_success + 200.0 * float(y.mean())) / (pitcher_count + 200.0)
    prior_rate = 0.72 * overall[:, None] + 0.28 * global_type[None, :]
    type_rate = (success + V95["type_strength"] * prior_rate) / (
        count + V95["type_strength"]
    )
    global_mix = (count.sum(axis=0) + 1.0) / (
        count.sum() + len(components.V95_TYPES)
    )
    pitch_mix = (count + 80.0 * global_mix) / (pitcher_count[:, None] + 80.0)
    context_mix = (
        context_count + V95["state_context_strength"] * pitch_mix[:, None, :]
    ) / (context_count.sum(axis=2, keepdims=True) + V95["state_context_strength"])
    state = {
        "pitchers": pitchers,
        "pmap": pmap,
        "count": count,
        "type_rate": type_rate,
        "pmix": pitch_mix,
        "context_mix": context_mix,
        "context_n": context_count.sum(axis=2),
        "overall": overall,
        "global_mix": global_mix,
        "global_rate": float(y.mean()),
    }
    audit = {
        "aligned_2024_rows": int(len(prior)),
        "pitchers": int(len(pitchers)),
        "official_target_max_abs_difference": float(target_delta.max(initial=0.0)),
        "official_pitcher_matches": bool(pitcher_match.all()),
    }
    return state, audit


def train_experts(
    train_path: Path,
    aligned_path: Path,
    model_dir: Path,
    threads: int,
) -> dict:
    official_f = load_official_f_rows(train_path)
    state_2024 = make_prior_f_state(official_f, 2024)
    state_2025 = make_prior_f_state(official_f, 2025)
    rows = official_f.loc[official_f["season"].eq(2024)].copy()
    features = components.build_f_features(rows, state_2024)
    matrix, categorical = components.model_matrix(features, FROZEN_F_SPEC)
    target = pd.to_numeric(features[TARGET], errors="raise").to_numpy(np.float64)

    started = time.perf_counter()
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=FROZEN_F_SPEC["iterations"],
        depth=FROZEN_F_SPEC["depth"],
        learning_rate=FROZEN_F_SPEC["learning_rate"],
        l2_leaf_reg=FROZEN_F_SPEC["l2_leaf_reg"],
        random_strength=FROZEN_F_SPEC["random_strength"],
        random_seed=FROZEN_F_SPEC["random_seed"],
        allow_writing_files=False,
        verbose=50,
        thread_count=threads,
        task_type="CPU",
    )
    model.fit(matrix, target, cat_features=categorical)
    elapsed = time.perf_counter() - started
    model.save_model(str(model_dir / "v111_f_specialist_2025.cbm"))
    joblib.dump(
        state_2025,
        model_dir / "v111_prior_f_state_2025.joblib",
        compress=3,
    )

    v95_state, v95_audit = build_v95_state(train_path, aligned_path)
    joblib.dump(v95_state, model_dir / "v111_v95_state_2025.joblib", compress=3)
    return {
        "f_rows": int(len(rows)),
        "f_target_rate": float(target.mean()),
        "f_model_seconds": float(elapsed),
        "v95": v95_audit,
    }


def build_metadata(
    train_path: Path,
    aligned_path: Path,
    training: dict,
) -> dict:
    return {
        "version": "v111_symmetric_retrained_2025_1",
        "canonical_base": {
            "name": "V85 w40 symmetric",
            "expert_weight": V85_EXPERT_WEIGHT,
            "recent_profile": "symmetric",
            "recent_alpha": -0.27466459492740136,
        },
        "v95": {
            **V95,
            "application": "R rows only",
            "state_source": "official aligned 2024 rows only",
        },
        "v91": {
            "spec": FROZEN_F_SPEC,
            "blend_weight": V91_BLEND_WEIGHT,
            "fit_rows": "official 2024 F rows only",
            "prior_lookup_source": "official 2024 F labels only",
            "application": "F rows only",
        },
        "training": training,
        "row_independence": {
            "test_aggregates": False,
            "test_distribution_statistics": False,
            "test_order_features": False,
            "other_test_rows_used": False,
        },
        "source_hashes": {
            "official_train_csv": sha256(train_path),
            "aligned_official_trackman": sha256(aligned_path),
        },
    }


def build_zip(work: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(work / "script.py", "script.py")
        archive.write(work / "requirements.txt", "requirements.txt")
        for path in sorted((work / "model").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                archive.write(path, path.relative_to(work).as_posix())
    with zipfile.ZipFile(output) as archive:
        names = archive.namelist()
        bad = [name for name in names if name.startswith("model/model/")]
        required = {
            "script.py",
            "requirements.txt",
            "model/v111_metadata.json",
            "model/v111_f_specialist_2025.cbm",
            "model/v111_prior_f_state_2025.joblib",
            "model/v111_v95_state_2025.joblib",
        }
        missing = sorted(required - set(names))
        if bad or missing:
            raise RuntimeError(f"Invalid ZIP structure: nested={bad}, missing={missing}")
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")


def run_package(work: Path, data: Path, rows: pd.DataFrame, label: str) -> pd.Series:
    runtime = Path(tempfile.mkdtemp(prefix=f"v111_{label}_"))
    try:
        shutil.copytree(work / "model", runtime / "model")
        shutil.copy2(work / "script.py", runtime / "script.py")
        shutil.copy2(work / "requirements.txt", runtime / "requirements.txt")
        (runtime / "data").mkdir()
        rows.to_csv(runtime / "data" / "test.csv", index=False, encoding="utf-8-sig")
        template = pd.DataFrame({ID: rows[ID].astype(str), TARGET: 0.5})
        template.to_csv(
            runtime / "data" / "sample_submission.csv", index=False, encoding="utf-8-sig"
        )
        environment = dict(os.environ)
        environment.update(
            {
                "CUDA_VISIBLE_DEVICES": "-1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "2",
                "NUMEXPR_NUM_THREADS": "2",
                "V111_TORCH_THREADS": "2",
            }
        )
        completed = subprocess.run(
            [sys.executable, "script.py"],
            cwd=runtime,
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if completed.returncode:
            raise RuntimeError(f"Inference smoke {label} failed:\n{completed.stdout}")
        output = pd.read_csv(runtime / "output" / "submission.csv")
        if output[TARGET].isna().any() or not output[TARGET].between(0, 1).all():
            raise RuntimeError(f"Invalid smoke predictions: {label}")
        return output.set_index(ID)[TARGET].sort_index()
    finally:
        shutil.rmtree(runtime, ignore_errors=True)


def smoke_invariance(work: Path, data: Path) -> dict:
    rows = pd.read_csv(data / "test.csv", encoding="utf-8-sig", low_memory=False)
    if rows.empty:
        raise RuntimeError("Official sample test.csv is empty")
    base = run_package(work, data, rows, "full")
    shuffled = run_package(work, data, rows.sample(frac=1.0, random_state=111), "shuffle")
    shuffle_difference = float(np.max(np.abs(base.loc[shuffled.index] - shuffled)))
    singleton_difference = 0.0
    for position in range(len(rows)):
        one = run_package(work, data, rows.iloc[[position]].copy(), f"single_{position}")
        singleton_difference = max(
            singleton_difference,
            float(np.max(np.abs(base.loc[one.index] - one))),
        )
    tolerance = 5e-7
    if max(shuffle_difference, singleton_difference) > tolerance:
        raise RuntimeError(
            "Prediction depends on other test rows: "
            f"shuffle={shuffle_difference}, singleton={singleton_difference}"
        )
    return {
        "rows": int(len(rows)),
        "shuffle_max_abs_difference": shuffle_difference,
        "singleton_max_abs_difference": singleton_difference,
        "tolerance": tolerance,
        "passes": True,
    }


def main() -> None:
    args = parse_args()
    if args.threads < 1:
        raise ValueError("--threads must be positive")
    base, data, aligned = validate_inputs(args)
    work = args.work_dir.resolve()
    output = args.zip_path.resolve()
    safe_reset(work)
    copy_base(base, work)

    print("Retrain V111 R/F experts from official 2024 labels", flush=True)
    training = train_experts(
        data / "train.csv", aligned, work / "model", args.threads
    )
    metadata = build_metadata(data / "train.csv", aligned, training)
    write_json(work / "model" / "v111_metadata.json", metadata)
    compile(
        (work / "script.py").read_text(encoding="utf-8"),
        str(work / "script.py"),
        "exec",
    )

    audit = {"skipped": bool(args.skip_inference_smoke)}
    if not args.skip_inference_smoke:
        print("Run full/shuffle/singleton row-independence smoke", flush=True)
        audit = smoke_invariance(work, data)
    build_zip(work, output)
    record = {
        "version": "v111_symmetric_training_bundle_1",
        "zip": str(output),
        "zip_bytes": int(output.stat().st_size),
        "zip_sha256": sha256(output),
        "training": training,
        "row_independence_smoke": audit,
    }
    write_json(work / "training_report.json", record)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
