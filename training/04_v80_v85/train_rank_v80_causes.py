"""V80: separately calibrated conditional causes on top of exact V41.

V80 fixes V79's non-identifiable joint calibration.  Middle, reverse-only,
and outside-residual hazards are trained on their own risk sets with row-local
as-of anchors.  Each fold's calibrator is fitted only on earlier OOF seasons.
The cause expert contributes only a bounded logit residual to the exact V41
expert.  An untouched 2024 audit decides whether a final model may be built.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from v14_features import add_v14_current_season_features
from v30_features import V30_EXTRA_CATS, build_v30_state, make_v30_anchor, transform_v30
from v32_features import (
    V32_CAT_COLUMNS, build_v32_row_features, build_v32_state,
    select_v32_features,
)
from v33_features import (
    ID, TARGET, V33_CAT_COLUMNS, build_v33_state, load_v33_aligned,
    transform_v33,
)
from v34_features import V34_CAT_COLUMNS, build_v34_anchor_features
from v41_features import V41_CAT_COLUMNS, add_v41_offset_features, ensure_v41_schema
from v79_features import V79_FEATURE_COLUMNS, build_v79_state, transform_v79
from v80_targets import (
    ANCHOR_FEATURES, STAGES, STATE_NAMES, anchor_feature_frame,
    build_auxiliary_table, build_cause_anchors, build_cause_prior_state,
    build_cause_targets, compose_states, compose_success, logit as cause_logit,
)


VERSION = "v80_stage_calibrated_2"
CAT_COLUMNS = tuple(dict.fromkeys(
    (*V32_CAT_COLUMNS, *V33_CAT_COLUMNS, *V30_EXTRA_CATS,
     *V34_CAT_COLUMNS, *V41_CAT_COLUMNS)
))

# V79 showed that feeding every mechanics statistic to every cause only adds
# noise.  V80 keeps a small, cause-specific, predeclared subset.
STAGE_MECHANICS = {
    "middle": (),
    "reverse": (
        "v79_tm_available", "v79_expected_log_n", "v79_expected_reliability",
        "v79_coupling_slot_movement_angle", "v79_coupling_side_hbreak",
        "v79_coupling_height_ivb", "v79_fb_break_release_distance",
        "v79_fb_offspeed_release_distance",
    ),
    "outside": (
        "v79_tm_available", "v79_expected_log_n", "v79_expected_reliability",
        "v79_cloud_log_volume", "v79_cloud_trace", "v79_cloud_anisotropy",
        "v79_cloud_abs_corr", "v79_mahal_q90", "v79_mahal_outlier_rate",
    ),
}
STAGE_ITERATION_RATIOS = {
    "middle": 160.0 / 260.0,
    "reverse": 220.0 / 260.0,
    "outside": 1.0,
}


def sigmoid(value):
    value = np.clip(np.asarray(value, np.float64), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-value))


def logit(probability):
    probability = np.clip(np.asarray(probability, np.float64), 0.02, 0.98)
    return np.log(probability) - np.log1p(-probability)


def score(y, prediction) -> dict[str, float]:
    y = np.asarray(y, np.float64)
    prediction = np.clip(np.asarray(prediction, np.float64), 1e-5, 1.0 - 1e-5)
    brier = float(np.mean((prediction - y) ** 2))
    rate = float(y.mean())
    denominator = max(rate * (1.0 - rate), 1e-12)
    return {
        "rows": int(len(y)), "brier": brier,
        "bss": max(0.0, 100000.0 * (1.0 - brier / denominator)),
        "pred_mean": float(prediction.mean()), "target_mean": rate,
    }


def report(label, y, prediction):
    result = score(y, prediction)
    print(
        f"{label:38s} Brier={result['brier']:.7f} "
        f"BSS={result['bss']:8.2f} mean={result['pred_mean']:.5f} "
        f"target={result['target_mean']:.5f}", flush=True,
    )
    return result


def binary_metrics(target, prediction) -> dict[str, float]:
    target = np.asarray(target, np.int8)
    prediction = np.clip(np.asarray(prediction, np.float64), 1e-5, 1.0 - 1e-5)
    result = {
        "rows": int(len(target)),
        "brier": float(np.mean((prediction - target) ** 2)),
        "pred_mean": float(prediction.mean()),
        "target_mean": float(target.mean()),
    }
    result["auc"] = (
        float(roc_auc_score(target, prediction))
        if np.unique(target).size == 2 else float("nan")
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--aligned-path", type=Path, required=True)
    parser.add_argument("--v41-predictions", type=Path, required=True)
    parser.add_argument("--v41-metrics", type=Path, required=True)
    parser.add_argument(
        "--v30-predictions", type=Path,
        default=Path(__file__).resolve().parent / "v30_validation_predictions.csv",
    )
    parser.add_argument(
        "--v30-validation-metrics", type=Path,
        default=Path(__file__).resolve().parent / "metrics_v30.json",
    )
    parser.add_argument(
        "--v30-submit-metadata", type=Path,
        default=(Path(__file__).resolve().parent / "base_v30" / "model"
                 / "v30_metadata.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-type", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--folds", default="2021,2022,2023,2024")
    parser.add_argument("--iterations", type=int, default=900)
    parser.add_argument("--cause-iterations", type=int, default=260)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--cause-depth", type=int, default=6)
    parser.add_argument("--seed", type=int, default=4141)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def cause_iteration_count(args, stage):
    return max(40, int(round(
        args.cause_iterations * STAGE_ITERATION_RATIOS[stage]
    )))


def v41_model_params(args, iterations, seed, verbose=50):
    params = {
        "iterations": int(iterations), "depth": int(args.depth),
        "learning_rate": 0.032, "loss_function": "Logloss",
        "eval_metric": "Logloss", "l2_leaf_reg": 55.0,
        "random_strength": 0.15, "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.20, "border_count": 64,
        "max_ctr_complexity": 2, "one_hot_max_size": 16,
        "random_seed": int(seed), "allow_writing_files": False,
        "thread_count": 6, "verbose": verbose, "task_type": args.task_type,
    }
    if args.task_type == "GPU":
        params.update({"devices": "0", "gpu_ram_part": 0.85})
    return params


def cause_model_params(args, iterations, seed, verbose=50):
    params = {
        "iterations": int(iterations), "depth": int(args.cause_depth),
        "learning_rate": 0.03, "loss_function": "Logloss",
        "eval_metric": "BrierScore", "l2_leaf_reg": 80.0,
        "random_strength": 0.10, "bootstrap_type": "Bayesian",
        "bagging_temperature": 0.15, "border_count": 64,
        "max_ctr_complexity": 2, "one_hot_max_size": 16,
        "random_seed": int(seed), "allow_writing_files": False,
        "thread_count": 6, "verbose": verbose, "task_type": args.task_type,
    }
    if args.task_type == "GPU":
        params.update({"devices": "0", "gpu_ram_part": 0.85})
    return params


def signature(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_year_block(raw, enriched, aligned, auxiliary, year):
    print(f"Build V80 target={year}...", flush=True)
    rows = enriched.loc[enriched.season.eq(year)].copy().reset_index(drop=True)
    features = build_v32_row_features(rows, build_v32_state(aligned, year))
    features = pd.concat(
        [features, transform_v33(features, build_v33_state(aligned, year))], axis=1
    )
    forward_state = build_v30_state(raw, aligned, year)
    features = transform_v30(features, forward_state)
    anchor30 = make_v30_anchor(features, float(forward_state["global_rate"]))
    features, dynamic_anchor = build_v34_anchor_features(
        features, float(forward_state["global_rate"])
    )
    features, v41_anchor = add_v41_offset_features(
        features, anchor30, dynamic_anchor
    )
    features = select_v32_features(features)

    cause_state = build_cause_prior_state(raw, auxiliary, year)
    cause_anchors = build_cause_anchors(rows, cause_state)
    features = pd.concat(
        [
            features,
            anchor_feature_frame(cause_anchors, features.index),
            transform_v79(features, build_v79_state(aligned, year)),
        ],
        axis=1,
    )
    target = rows[TARGET].to_numpy(np.float32)
    causes = build_cause_targets(rows, auxiliary)
    valid = causes["valid"]
    actual_states = np.column_stack([
        causes["success"], causes["middle"], causes["reverse"], causes["outside"],
    ]).astype(np.float32)
    print(
        f"V80 target={year} rows={len(rows):,} cols={features.shape[1]} "
        f"v41_anchor={v41_anchor.mean():.5f} target={target.mean():.5f} "
        f"valid_causes={valid.mean():.4f} tm={features.v33_tm_available.mean():.4f}",
        flush=True,
    )
    return {
        "features": features, "target": target, "v41_anchor": v41_anchor,
        "ids": rows[ID].astype(str).to_numpy(),
        "month": rows.game_month.to_numpy(np.int16),
        "causes": causes, "actual_states": actual_states,
        "cause_anchor_hazards": cause_anchors["hazards"],
        "cause_anchor_states": cause_anchors["states"],
    }


def fit_v41_fold(args, blocks, columns, valid_year, output_dir):
    cache = output_dir / f"v80_v41_{valid_year}.npz"
    meta_path = output_dir / f"v80_v41_{valid_year}.json"
    expected = signature({
        "version": VERSION, "kind": "v41", "year": valid_year,
        "columns": columns, "iterations": args.iterations,
        "depth": args.depth, "seed": args.seed,
        "inputs": args.cache_fingerprint,
    })
    if args.resume and cache.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved = np.load(cache)
        if meta.get("signature") == expected and len(saved["raw"]) == len(blocks[valid_year]["target"]):
            print(f"Reused exact V41 fold {valid_year}", flush=True)
            return {
                "raw_correction": saved["raw"].astype(np.float32),
                "prediction": saved["prediction"].astype(np.float32),
                "best_iteration": int(meta["best_iteration"]),
            }

    train_years = [year for year in sorted(blocks) if year < valid_year]
    train = pd.concat([
        ensure_v41_schema(blocks[year]["features"], columns, list(CAT_COLUMNS))
        for year in train_years
    ], ignore_index=True)
    valid = ensure_v41_schema(
        blocks[valid_year]["features"], columns, list(CAT_COLUMNS)
    )
    target = np.concatenate([blocks[year]["target"] for year in train_years]).astype(np.int8)
    train_baseline = np.concatenate([
        logit(blocks[year]["v41_anchor"]) for year in train_years
    ]).astype(np.float32)
    season_weight = {year: max(0.16, 0.62 ** (valid_year - 1 - year)) for year in train_years}
    weights = np.concatenate([
        np.full(len(blocks[year]["target"]), season_weight[year], np.float32)
        for year in train_years
    ])
    valid_baseline = logit(blocks[valid_year]["v41_anchor"]).astype(np.float32)
    cats = [column for column in CAT_COLUMNS if column in columns]
    train_pool = Pool(
        train, target, weight=weights, baseline=train_baseline, cat_features=cats
    )
    valid_pool = Pool(
        valid, blocks[valid_year]["target"].astype(np.int8),
        baseline=valid_baseline, cat_features=cats,
    )
    model = CatBoostClassifier(**v41_model_params(
        args, args.iterations, args.seed + valid_year
    ))
    print(f"[V80 exact V41 {valid_year}] train={len(train):,}", flush=True)
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True, early_stopping_rounds=100)
    raw = np.asarray(
        model.predict(valid, prediction_type="RawFormulaVal"), np.float64
    ).reshape(-1)
    prediction = sigmoid(valid_baseline + raw)
    best_iteration = int(model.get_best_iteration())
    model.save_model(str(output_dir / f"v80_v41_{valid_year}.cbm"))
    np.savez_compressed(cache, raw=raw.astype(np.float32), prediction=prediction.astype(np.float32))
    meta_path.write_text(json.dumps({
        "signature": expected, "best_iteration": best_iteration,
    }, indent=2), encoding="utf-8")
    del train, valid, target, train_baseline, valid_baseline, weights
    del train_pool, valid_pool, model
    gc.collect()
    return {
        "raw_correction": raw.astype(np.float32),
        "prediction": prediction.astype(np.float32),
        "best_iteration": best_iteration,
    }


def fit_cause_fold(args, blocks, stage_columns, valid_year, output_dir):
    train_years = [year for year in sorted(blocks) if year < valid_year]
    output = {}
    for position, stage in enumerate(STAGES):
        columns = stage_columns[stage]
        fixed_iterations = cause_iteration_count(args, stage)
        cache = output_dir / f"v80_{stage}_{valid_year}.npz"
        meta_path = output_dir / f"v80_{stage}_{valid_year}.json"
        expected = signature({
            "version": VERSION, "kind": stage, "year": valid_year,
            "columns": columns, "iterations": fixed_iterations,
            "depth": args.cause_depth, "seed": args.seed,
            "inputs": args.cache_fingerprint,
        })
        if args.resume and cache.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            saved = np.load(cache)
            if meta.get("signature") == expected and len(saved["raw"]) == len(blocks[valid_year]["target"]):
                print(f"Reused V80 cause={stage} fold={valid_year}", flush=True)
                output[stage] = {
                    "raw_correction": saved["raw"].astype(np.float32),
                    "best_iteration": int(meta["best_iteration"]),
                    "metadata": meta,
                }
                continue

        train = pd.concat([
            ensure_v41_schema(blocks[year]["features"], columns, list(CAT_COLUMNS))
            for year in train_years
        ], ignore_index=True)
        valid = ensure_v41_schema(
            blocks[valid_year]["features"], columns, list(CAT_COLUMNS)
        )
        target = np.concatenate([
            blocks[year]["causes"][stage] for year in train_years
        ]).astype(np.int8)
        risk = np.concatenate([
            blocks[year]["causes"][f"risk_{stage}"] for year in train_years
        ]).astype(bool)
        anchor = np.concatenate([
            blocks[year]["cause_anchor_hazards"][:, position] for year in train_years
        ])
        season_weight = {
            year: max(0.16, 0.62 ** (valid_year - 1 - year)) for year in train_years
        }
        weights = np.concatenate([
            np.full(len(blocks[year]["target"]), season_weight[year], np.float32)
            for year in train_years
        ])
        valid_target = blocks[valid_year]["causes"][stage].astype(np.int8)
        valid_risk = blocks[valid_year]["causes"][f"risk_{stage}"].astype(bool)
        valid_anchor = blocks[valid_year]["cause_anchor_hazards"][:, position]
        cats = [column for column in CAT_COLUMNS if column in columns]
        train_pool = Pool(
            train.loc[risk], target[risk], weight=weights[risk],
            baseline=cause_logit(anchor[risk]).astype(np.float32), cat_features=cats,
        )
        model = CatBoostClassifier(**cause_model_params(
            args, fixed_iterations,
            args.seed + 1000 * (position + 1) + valid_year,
        ))
        print(
            f"[V80 cause={stage} {valid_year}] train={risk.sum():,} "
            f"valid={valid_risk.sum():,} features={len(columns)}", flush=True,
        )
        # The target year is never used for iteration selection.  These fixed
        # per-stage counts were declared before any V80 validation result.
        model.fit(train_pool)
        raw = np.asarray(
            model.predict(valid, prediction_type="RawFormulaVal"), np.float64
        ).reshape(-1)
        best_iteration = fixed_iterations - 1
        model.save_model(str(output_dir / f"v80_{stage}_{valid_year}.cbm"))
        pd.DataFrame({
            "feature": columns,
            "importance": model.get_feature_importance(),
        }).sort_values("importance", ascending=False).to_csv(
            output_dir / f"v80_{stage}_{valid_year}_importance.csv", index=False
        )
        meta = {
            "signature": expected, "best_iteration": best_iteration,
            "train_rows": int(risk.sum()), "valid_rows": int(valid_risk.sum()),
            "feature_count": len(columns), "fixed_iterations": fixed_iterations,
        }
        np.savez_compressed(cache, raw=raw.astype(np.float32))
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        output[stage] = {
            "raw_correction": raw.astype(np.float32),
            "best_iteration": best_iteration, "metadata": meta,
        }
        del train, valid, target, risk, anchor, weights, valid_target, valid_risk
        del valid_anchor, train_pool, model
        gc.collect()
    return output


def fit_stage_calibration(cause_results, blocks, fit_years):
    calibration = {"fit_years": list(fit_years), "stages": {}}
    if not fit_years:
        for stage in STAGES:
            calibration["stages"][stage] = {
                "temperature": 1.0, "bias": 0.0, "success": True,
                "objective": None,
            }
        return calibration

    for position, stage in enumerate(STAGES):
        def objective(values):
            temperature, bias = values
            losses = []
            for year in fit_years:
                risk = blocks[year]["causes"][f"risk_{stage}"].astype(bool)
                target = blocks[year]["causes"][stage][risk].astype(float)
                anchor = blocks[year]["cause_anchor_hazards"][risk, position]
                correction = cause_results[year][stage]["raw_correction"][risk]
                prediction = sigmoid(cause_logit(anchor) + temperature * correction + bias)
                losses.append(float(np.mean((prediction - target) ** 2)))
            penalty = 2e-5 * ((temperature - 1.0) ** 2 + 0.5 * bias ** 2)
            return float(np.mean(losses) + penalty)

        fitted = minimize(
            objective, np.asarray([1.0, 0.0]), method="L-BFGS-B",
            bounds=[(0.00, 1.40), (-0.15, 0.15)],
            options={"maxiter": 80, "ftol": 1e-13},
        )
        calibration["stages"][stage] = {
            "temperature": float(fitted.x[0]), "bias": float(fitted.x[1]),
            "objective": float(fitted.fun), "success": bool(fitted.success),
        }
    return calibration


def apply_stage_calibration(block, result, calibration):
    hazards = np.empty((len(block["target"]), len(STAGES)), np.float64)
    for position, stage in enumerate(STAGES):
        params = calibration["stages"][stage]
        anchor = block["cause_anchor_hazards"][:, position]
        correction = result[stage]["raw_correction"]
        hazards[:, position] = sigmoid(
            cause_logit(anchor)
            + float(params["temperature"]) * correction
            + float(params["bias"])
        )
    return hazards, compose_states(hazards)


def evaluate_causes(block, hazards, label):
    states = compose_states(hazards)
    metrics = {"conditional": {}, "marginal": {}}
    for position, stage in enumerate(STAGES):
        risk = block["causes"][f"risk_{stage}"].astype(bool)
        target = block["causes"][stage][risk]
        metrics["conditional"][stage] = binary_metrics(target, hazards[risk, position])
        metrics["conditional"][stage]["anchor_brier"] = float(np.mean(
            (block["cause_anchor_hazards"][risk, position] - target) ** 2
        ))
        item = metrics["conditional"][stage]
        print(
            f"{label} {stage:8s} risk={item['rows']:,} "
            f"Brier={item['brier']:.7f} anchor={item['anchor_brier']:.7f} "
            f"mean={item['pred_mean']:.5f}/{item['target_mean']:.5f} "
            f"AUC={item['auc']:.4f}", flush=True,
        )
    valid = block["causes"]["valid"].astype(bool)
    actual = block["actual_states"][valid]
    predicted = states[valid]
    for position, state in enumerate(STATE_NAMES):
        metrics["marginal"][state] = {
            "pred_mean": float(predicted[:, position].mean()),
            "target_mean": float(actual[:, position].mean()),
            "absolute_error": float(abs(
                predicted[:, position].mean() - actual[:, position].mean()
            )),
        }
    metrics["success"] = score(block["target"], states[:, 0])
    return metrics


def apply_cause_residual(reference, expert, cause_delta, alpha, weight=0.25):
    """Replace only ``weight`` of an expert, matching final inference exactly."""
    expert = np.asarray(expert, np.float64)
    corrected = sigmoid(logit(expert) + float(alpha) * cause_delta)
    return np.clip(
        np.asarray(reference, np.float64) + float(weight) * (corrected - expert),
        1e-5, 1.0 - 1e-5,
    )


def select_alpha(fit_years, reference_by_year, expert_by_year, delta_by_year, blocks):
    """Select alpha in the same 25% expert-replacement geometry as submission."""
    grid = {}
    best = None
    for alpha in np.arange(0.0, 0.801, 0.05):
        year_scores = {}
        losses = []
        for year in fit_years:
            prediction = apply_cause_residual(
                reference_by_year[year], expert_by_year[year],
                delta_by_year[year], alpha,
            )
            result = score(blocks[year]["target"], prediction)
            year_scores[str(year)] = result
            losses.append(result["brier"])
        mean_brier = float(np.mean(losses))
        grid[f"a{alpha:.2f}"] = {
            "equal_year_mean_brier": mean_brier,
            "years": year_scores,
        }
        candidate = (mean_brier, float(alpha))
        if best is None or candidate < best:
            best = candidate
    return best[1], grid


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    requested_folds = tuple(
        int(value) for value in args.folds.split(",") if value.strip()
    )
    folds = tuple(sorted(set(requested_folds)))
    if folds != (2021, 2022, 2023, 2024):
        raise ValueError("V80 requires exactly --folds 2021,2022,2023,2024")
    required_inputs = {
        "train": args.data_dir / "train.csv",
        "aligned": args.aligned_path,
        "v41_predictions": args.v41_predictions,
        "v41_metrics": args.v41_metrics,
        "v30_predictions": args.v30_predictions,
        "v30_validation_metrics": args.v30_validation_metrics,
        "v30_submit_metadata": args.v30_submit_metadata,
        "source": Path(__file__).resolve(),
        "targets_source": Path(__file__).resolve().parent / "v80_targets.py",
    }
    missing_inputs = [str(path) for path in required_inputs.values() if not path.exists()]
    if missing_inputs:
        raise FileNotFoundError(f"Missing V80 inputs: {missing_inputs}")
    print("Fingerprint V80 inputs for safe resume...", flush=True)
    args.cache_fingerprint = signature({
        name: file_hash(path) for name, path in required_inputs.items()
    })
    reference_metrics = json.loads(args.v41_metrics.read_text(encoding="utf-8"))
    if reference_metrics.get("version") != "v41_offset_logloss_1":
        raise ValueError("V80 requires the exact metrics_v41.json reference")

    raw = pd.read_csv(args.data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    auxiliary = build_auxiliary_table(raw)
    aligned = load_v33_aligned(args.data_dir, args.aligned_path, raw)
    enriched = add_v14_current_season_features(raw)
    print("Build exact V41 rows and V80 immutable cause/mechanics priors...", flush=True)
    blocks = {
        year: build_year_block(raw, enriched, aligned, auxiliary, year)
        for year in range(2020, 2025)
    }
    del enriched, aligned, auxiliary
    gc.collect()

    base_columns = list(reference_metrics["feature_columns"])
    base_categories = list(reference_metrics["cat_columns"])
    if not set(base_categories).issubset(base_columns):
        raise RuntimeError("Invalid V41 category schema")
    available = set(blocks[2020]["features"].columns.astype(str))
    if not set(ANCHOR_FEATURES).issubset(available):
        raise RuntimeError("Missing V80 anchor features")
    stage_columns = {}
    for stage in STAGES:
        extras = [column for column in STAGE_MECHANICS[stage] if column in available]
        if len(extras) != len(STAGE_MECHANICS[stage]):
            missing = sorted(set(STAGE_MECHANICS[stage]).difference(extras))
            raise RuntimeError(f"Missing V80 {stage} mechanics: {missing}")
        stage_columns[stage] = list(dict.fromkeys([
            *base_columns, *ANCHOR_FEATURES, *extras,
        ]))
    for year in blocks:
        blocks[year]["features"] = ensure_v41_schema(
            blocks[year]["features"],
            list(dict.fromkeys([
                *base_columns,
                *(column for stage in STAGES for column in stage_columns[stage]),
            ])),
            list(CAT_COLUMNS),
        )

    metrics = {
        "version": VERSION,
        "folds": list(folds),
        "reference": "exact V41 actual-LB-best family",
        "stage_order": list(STAGES), "state_order": list(STATE_NAMES),
        "stage_mechanics": {key: list(value) for key, value in STAGE_MECHANICS.items()},
        "forward": {},
        "cache_fingerprint": args.cache_fingerprint,
    }

    cause_results = {}
    for year in folds:
        print(f"\n========== V80 cause fold {year} ==========", flush=True)
        cause_results[year] = fit_cause_fold(
            args, blocks, stage_columns, year, args.output_dir
        )
        calibration_years = tuple(candidate for candidate in folds if candidate < year)
        calibration = fit_stage_calibration(
            cause_results, blocks, calibration_years
        )
        hazards, states = apply_stage_calibration(
            blocks[year], cause_results[year], calibration
        )
        metrics["forward"][str(year)] = {
            "calibration": calibration,
            "cause_models": {
                stage: cause_results[year][stage]["metadata"] for stage in STAGES
            },
            "cause_metrics": evaluate_causes(blocks[year], hazards, f"V80 {year}"),
        }
        cause_results[year]["hazards"] = hazards.astype(np.float32)
        cause_results[year]["states"] = states.astype(np.float32)

    # Exact V41 folds are needed only for architecture selection/screening.
    v41_results = {}
    v41_temperature = float(reference_metrics["frozen_temperature"])
    for year in (2021, 2022, 2023):
        result = fit_v41_fold(args, blocks, base_columns, year, args.output_dir)
        v41_results[year] = result
        raw_metric = score(blocks[year]["target"], result["prediction"])
        v41_results[year]["calibrated"] = sigmoid(
            logit(blocks[year]["v41_anchor"])
            + v41_temperature * result["raw_correction"]
        )
        if year in (2022, 2023):
            expected_brier = float(
                reference_metrics["forward"][str(year)]["raw"]["brier"]
            )
            parity_error = raw_metric["brier"] - expected_brier
            # GPU CatBoost is not bitwise identical across hardware.  Keep a
            # structural guard, but do not abort a valid run for harmless
            # last-decimal drift after the expensive cause folds finish.
            if abs(parity_error) > 2e-4:
                raise RuntimeError(
                    f"Exact V41 parity failed for {year}: "
                    f"brier delta={parity_error:.9f}"
                )
            metrics["forward"][str(year)]["v41_parity"] = {
                "computed_raw": raw_metric,
                "expected_raw": reference_metrics["forward"][str(year)]["raw"],
                "brier_delta": float(parity_error),
            }

    # Alpha is re-selected only from seasons preceding each target year.
    cause_delta = {}
    for year in (2021, 2022, 2023, 2024):
        cause_success = cause_results[year]["states"][:, 0].astype(float)
        anchor_success = blocks[year]["cause_anchor_states"][:, 0].astype(float)
        cause_delta[year] = np.clip(
            cause_logit(cause_success) - cause_logit(anchor_success), -0.35, 0.35
        )
    v41_calibrated = {
        year: v41_results[year]["calibrated"] for year in (2021, 2022, 2023)
    }
    alpha_schedule = {}
    metrics["alpha_grids"] = {}
    for target_year in (2022, 2023, 2024):
        fit_years = tuple(range(2021, target_year))
        selected, grid = select_alpha(
            fit_years, v41_calibrated, v41_calibrated, cause_delta, blocks
        )
        alpha_schedule[target_year] = selected
        metrics["alpha_grids"][str(target_year)] = {
            "fit_years": list(fit_years), "grid": grid,
            "selected_alpha": selected,
        }
        print(
            f"Frozen V80 alpha for {target_year}={selected:.3f} "
            f"from {fit_years}", flush=True,
        )
    validation_alpha = alpha_schedule[2024]
    metrics["validation_alpha_2024"] = validation_alpha

    forward_deltas = {}
    stage_anchor_pass = True
    for year in (2022, 2023):
        base = v41_results[year]["calibrated"]
        alpha = alpha_schedule[year]
        candidate = apply_cause_residual(
            base, base, cause_delta[year], alpha,
        )
        base_metric = report(f"V41 direct {year}", blocks[year]["target"], base)
        candidate_metric = report(f"V80 cause residual {year}", blocks[year]["target"], candidate)
        delta = candidate_metric["brier"] - base_metric["brier"]
        forward_deltas[str(year)] = float(delta)
        metrics["forward"][str(year)]["v41_calibrated"] = base_metric
        metrics["forward"][str(year)]["v80_residual"] = candidate_metric
        metrics["forward"][str(year)]["v80_minus_v41_brier"] = float(delta)
        for stage in STAGES:
            item = metrics["forward"][str(year)]["cause_metrics"]["conditional"][stage]
            stage_anchor_pass &= item["brier"] < item["anchor_brier"]
    mean_delta = float(np.mean(list(forward_deltas.values())))
    forward_pass = (
        all(alpha_schedule[year] > 0.0 for year in (2022, 2023, 2024))
        and all(value < 0.0 for value in forward_deltas.values())
        and mean_delta <= -5e-6
        and stage_anchor_pass
    )
    metrics["forward_screen"] = {
        "alpha_schedule": {
            str(year): float(alpha_schedule[year]) for year in alpha_schedule
        },
        "brier_delta_v80_minus_v41": forward_deltas,
        "equal_year_mean_delta": mean_delta,
        "minimum_equal_year_mean_gain_brier": 5e-6,
        "all_stages_beat_anchor_2022_2023": bool(stage_anchor_pass),
        "passes": bool(forward_pass),
    }
    print(f"V80 forward screen: {metrics['forward_screen']}", flush=True)

    # Untouched 2024 final audit.  Both the V41 reference and V80 candidate are
    # rebuilt on the exact V30 validation prediction used by final inference.
    # This removes the old V37-phase-base versus V30-base parity mismatch.
    reference = pd.read_csv(
        args.v41_predictions,
        usecols=[ID, "v41_expert", "v37_phase_base", "v41_fixed_25"],
    )
    v30_reference = pd.read_csv(
        args.v30_predictions,
        usecols=[
            ID, "v24_base", "v30_anchor", "v30_expert", "v30_selected",
        ],
    )
    validation = pd.DataFrame({
        ID: blocks[2024]["ids"], "target": blocks[2024]["target"],
        "game_month": blocks[2024]["month"],
    }).merge(
        reference, on=ID, how="left", validate="one_to_one"
    ).merge(
        v30_reference, on=ID, how="left", validate="one_to_one"
    )
    required_validation = [
        "v41_expert", "v37_phase_base", "v41_fixed_25", "v24_base",
        "v30_anchor", "v30_expert", "v30_selected",
    ]
    if validation[required_validation].isna().any().any():
        raise RuntimeError("Missing exact V30/V41 2024 validation rows")
    phase_base = validation.v37_phase_base.to_numpy(float)
    legacy_v41_fixed = validation.v41_fixed_25.to_numpy(float)
    v41_expert = validation.v41_expert.to_numpy(float)
    reconstructed_legacy = phase_base + 0.25 * (v41_expert - phase_base)
    if float(np.max(np.abs(reconstructed_legacy - legacy_v41_fixed))) > 2e-7:
        raise RuntimeError("Supplied V41 expert/fixed predictions are inconsistent")
    v30_validation_metrics = json.loads(
        args.v30_validation_metrics.read_text(encoding="utf-8")
    )
    v30_submit_metadata = json.loads(
        args.v30_submit_metadata.read_text(encoding="utf-8")
    )
    source_scale = float(v30_validation_metrics["residual_scale_from_2022_2023"])
    submit_scale = float(v30_submit_metadata["residual_scale"])
    submit_weight = float(v30_submit_metadata["blend_weight"])
    if not 0.25 <= source_scale <= 1.25:
        raise RuntimeError(f"Invalid V30 OOF residual scale: {source_scale}")
    if not 0.25 <= submit_scale <= 1.25 or not 0.0 < submit_weight <= 0.5:
        raise RuntimeError("Invalid exact V30 submission metadata")
    stored_expert = validation.v30_expert.to_numpy(float)
    v30_anchor = validation.v30_anchor.to_numpy(float)
    raw_residual = (stored_expert - v30_anchor) / source_scale
    exact_v30_expert = np.clip(
        v30_anchor + submit_scale * raw_residual, 1e-5, 1.0 - 1e-5
    )
    v24_base = validation.v24_base.to_numpy(float)
    exact_base = np.clip(
        v24_base + submit_weight * (exact_v30_expert - v24_base),
        1e-5, 1.0 - 1e-5,
    )
    metrics["exact_v30_recipe"] = {
        "oof_residual_scale": source_scale,
        "submission_residual_scale": submit_scale,
        "submission_blend_weight": submit_weight,
        "legacy_selected_mean": float(validation.v30_selected.mean()),
        "exact_recipe_mean": float(exact_base.mean()),
    }
    v41_fixed = np.clip(
        exact_base + 0.25 * (v41_expert - exact_base), 1e-5, 1.0 - 1e-5
    )
    v80_expert = sigmoid(
        logit(v41_expert) + validation_alpha * cause_delta[2024]
    )
    candidate = apply_cause_residual(
        v41_fixed, v41_expert, cause_delta[2024], validation_alpha,
    )
    y = validation.target.to_numpy(float)
    month = validation.game_month.to_numpy(np.int16)
    masks = {
        "full": np.ones(len(y), bool),
        "mar_jun": month <= 6,
        "jul_aug": (month >= 7) & (month <= 8),
        "sep_plus": month > 8,
    }
    print("\n========== V80 untouched 2024 audit ==========", flush=True)
    metrics["legacy_v41_reference_2024"] = {}
    metrics["v41_reference_2024"] = {}
    metrics["v80_candidate_2024"] = {}
    for name, mask in masks.items():
        metrics["legacy_v41_reference_2024"][name] = report(
            f"Legacy V37-base V41 {name}", y[mask], legacy_v41_fixed[mask]
        )
        metrics["v41_reference_2024"][name] = report(
            f"Exact V30-base V41 {name}", y[mask], v41_fixed[mask]
        )
        metrics["v80_candidate_2024"][name] = report(
            f"V80 candidate {name}", y[mask], candidate[mask]
        )

    full_gain = (
        metrics["v80_candidate_2024"]["full"]["bss"]
        - metrics["v41_reference_2024"]["full"]["bss"]
    )
    phase_gains = {
        name: (
            metrics["v80_candidate_2024"][name]["bss"]
            - metrics["v41_reference_2024"][name]["bss"]
        ) for name in ("mar_jun", "jul_aug", "sep_plus")
    }
    cause_2024 = metrics["forward"]["2024"]["cause_metrics"]
    max_marginal_error = max(
        item["absolute_error"] for item in cause_2024["marginal"].values()
    )
    max_conditional_mean_error = max(
        abs(item["pred_mean"] - item["target_mean"])
        for item in cause_2024["conditional"].values()
    )
    row_change = candidate - v41_fixed
    passes_full = full_gain >= 20.0
    passes_phases = min(phase_gains.values()) >= -3.0
    passes_calibration = (
        max_marginal_error <= 0.012
        and max_conditional_mean_error <= 0.008
    )
    passes_shift = (
        abs(float(row_change.mean())) < 0.0015
        and float(np.max(np.abs(row_change))) < 0.015
    )
    metrics["go_no_go"] = {
        "minimum_full_gain": 20.0, "maximum_phase_loss": 3.0,
        "full_gain_bss": float(full_gain),
        "phase_gain_bss": {key: float(value) for key, value in phase_gains.items()},
        "max_cause_marginal_error": float(max_marginal_error),
        "max_cause_conditional_mean_error": float(max_conditional_mean_error),
        "maximum_allowed_marginal_error": 0.012,
        "maximum_allowed_conditional_mean_error": 0.008,
        "passes_forward_screen": bool(forward_pass),
        "passes_full": bool(passes_full), "passes_phases": bool(passes_phases),
        "passes_cause_calibration": bool(passes_calibration),
        "mean_change_vs_v41": float(row_change.mean()),
        "max_abs_change_vs_v41": float(np.max(np.abs(row_change))),
        "passes_shift_guard": bool(passes_shift),
        "submit": bool(
            forward_pass and passes_full and passes_phases
            and passes_calibration and passes_shift and validation_alpha > 0.0
        ),
    }
    print(f"V80 preliminary GO/NO-GO: {metrics['go_no_go']}", flush=True)

    hazards_2024 = cause_results[2024]["hazards"].astype(float)
    states_2024 = cause_results[2024]["states"].astype(float)
    validation["v30_exact_base"] = exact_base
    validation["v41_legacy_fixed_25"] = legacy_v41_fixed
    validation["v41_exact_fixed_25"] = v41_fixed
    validation["v41_expert"] = v41_expert
    validation["v80_cause_anchor_success"] = blocks[2024]["cause_anchor_states"][:, 0]
    validation["v80_cause_success"] = states_2024[:, 0]
    validation["v80_cause_delta"] = cause_delta[2024]
    validation["v80_expert"] = v80_expert
    validation["v80_candidate"] = candidate
    for position, stage in enumerate(STAGES):
        validation[f"v80_h_{stage}"] = hazards_2024[:, position]
        validation[f"v80_p_{stage}"] = states_2024[:, position + 1]
    validation.to_csv(args.output_dir / "v80_validation_predictions.csv", index=False)

    metrics["base_feature_columns"] = base_columns
    metrics["base_cat_columns"] = base_categories
    metrics["stage_feature_columns"] = stage_columns
    metrics["stage_cat_columns"] = {
        stage: [column for column in CAT_COLUMNS if column in stage_columns[stage]]
        for stage in STAGES
    }
    metrics["v41_temperature"] = v41_temperature
    metrics["v41_final_iterations"] = int(reference_metrics["final_iterations"])

    # The final 2025 alpha may use all completed forward OOF seasons.  The
    # untouched 2024 decision above remains based only on the 2021--2023 alpha.
    final_references = dict(v41_calibrated)
    final_experts = dict(v41_calibrated)
    final_references[2024] = v41_fixed
    final_experts[2024] = v41_expert
    final_alpha, final_alpha_grid = select_alpha(
        (2021, 2022, 2023, 2024), final_references, final_experts,
        cause_delta, blocks,
    )
    metrics["final_alpha_2025"] = float(final_alpha)
    metrics["alpha_grids"]["2025"] = {
        "fit_years": [2021, 2022, 2023, 2024],
        "grid": final_alpha_grid,
        "selected_alpha": float(final_alpha),
    }
    metrics["go_no_go"]["final_alpha_2025"] = float(final_alpha)
    if final_alpha <= 0.0:
        metrics["go_no_go"]["submit"] = False
    print(f"Frozen V80 final alpha for 2025={final_alpha:.3f}", flush=True)
    print(f"V80 final GO/NO-GO: {metrics['go_no_go']}", flush=True)
    metrics["final_stage_calibration_2025"] = fit_stage_calibration(
        cause_results, blocks, (2021, 2022, 2023, 2024)
    )
    metrics["final_stage_iterations"] = {
        stage: max(1, int(cause_results[2024][stage]["best_iteration"]) + 1)
        for stage in STAGES
    }
    metrics["elapsed_seconds"] = float(time.time() - started)
    (args.output_dir / "metrics_v80.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved V80 artifacts to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
