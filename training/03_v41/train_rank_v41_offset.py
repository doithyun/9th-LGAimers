"""V41: one offset-logloss CatBoost with frozen temporal feature selection."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from v14_features import add_v14_current_season_features
from v30_features import V30_EXTRA_CATS, build_v30_state, make_v30_anchor, transform_v30
from v32_features import V32_CAT_COLUMNS, build_v32_row_features, build_v32_state, select_v32_features
from v33_features import (
    ID, TARGET, V33_CAT_COLUMNS, build_v33_state, ensure_v33_schema,
    load_v33_aligned, transform_v33,
)
from v34_features import V34_CAT_COLUMNS, build_v34_anchor_features
from v41_features import V41_CAT_COLUMNS, add_v41_offset_features, ensure_v41_schema


CAT_COLUMNS = tuple(dict.fromkeys(
    (*V32_CAT_COLUMNS, *V33_CAT_COLUMNS, *V30_EXTRA_CATS, *V34_CAT_COLUMNS, *V41_CAT_COLUMNS)
))


def sigmoid(value):
    value = np.clip(np.asarray(value, np.float64), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-value))


def logit(probability):
    probability = np.clip(np.asarray(probability, np.float64), 0.02, 0.98)
    return np.log(probability) - np.log1p(-probability)


def score(y, prediction) -> dict[str, float]:
    y = np.asarray(y, np.float64)
    prediction = np.clip(np.asarray(prediction, np.float64), 1e-5, 1-1e-5)
    brier = float(np.mean((prediction-y)**2))
    rate = float(y.mean())
    return {
        "rows": int(len(y)), "brier": brier,
        "bss": max(0.0, 100000.0*(1.0-brier/(rate*(1.0-rate)))),
        "pred_mean": float(prediction.mean()), "target_mean": rate,
    }


def report(label, y, prediction):
    result = score(y, prediction)
    print(
        f"{label:35s} Brier={result['brier']:.7f} BSS={result['bss']:8.2f} "
        f"mean={result['pred_mean']:.5f} target={result['target_mean']:.5f}"
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--aligned-path", type=Path, required=True)
    parser.add_argument("--v37-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-type", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--folds", default="2022,2023,2024")
    parser.add_argument("--iterations", type=int, default=900)
    parser.add_argument("--selector-iterations", type=int, default=220)
    parser.add_argument("--top-features", type=int, default=220)
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--seed", type=int, default=4141)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def model_params(args, iterations, seed, verbose=50):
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


def build_year_block(raw, enriched, aligned, year):
    print(f"Build V41 target={year}...", flush=True)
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
    features, anchor = add_v41_offset_features(features, anchor30, dynamic_anchor)
    features = select_v32_features(features)
    y = rows[TARGET].to_numpy(np.float32)
    print(
        f"V41 target={year} rows={len(rows):,} cols={features.shape[1]} "
        f"anchor={anchor.mean():.5f} target={y.mean():.5f} "
        f"tm={features.v33_tm_available.mean():.4f}"
    )
    return {
        "features": features, "target": y, "anchor": anchor,
        "ids": rows[ID].to_numpy(),
        "month": rows.game_month.to_numpy(np.int16),
    }


def freeze_feature_set(args, blocks, all_columns, raw_columns, output_dir):
    selected_path = output_dir/"v41_selected_features.json"
    importance_path = output_dir/"v41_selector_importance.csv"
    if args.resume and selected_path.exists() and importance_path.exists():
        selected = json.loads(selected_path.read_text(encoding="utf-8"))["feature_columns"]
        print(f"Reused frozen V41 feature set: {len(selected)} columns")
        return selected
    years = [2020, 2021]
    train = pd.concat(
        [ensure_v33_schema(blocks[y]["features"], all_columns, list(CAT_COLUMNS)) for y in years],
        ignore_index=True,
    )
    target = np.concatenate([blocks[y]["target"] for y in years]).astype(np.int8)
    baseline = np.concatenate([logit(blocks[y]["anchor"]) for y in years]).astype(np.float32)
    weight = np.concatenate([
        np.full(len(blocks[2020]["target"]), 0.62, np.float32),
        np.ones(len(blocks[2021]["target"]), np.float32),
    ])
    pool = Pool(
        train, target, weight=weight, baseline=baseline,
        cat_features=[c for c in CAT_COLUMNS if c in all_columns],
    )
    model = CatBoostClassifier(**model_params(
        args, args.selector_iterations, args.seed+11, verbose=50
    ))
    print(f"V41 frozen feature selector rows={len(train):,}")
    model.fit(pool)
    importance = pd.DataFrame({
        "feature": all_columns,
        "importance": model.get_feature_importance(),
    }).sort_values("importance", ascending=False)
    importance.to_csv(importance_path, index=False)
    mandatory = set(CAT_COLUMNS)
    mandatory.update(c for c in raw_columns if c not in {ID, TARGET, "season"})
    mandatory.update(c for c in all_columns if c.startswith("v41_"))
    ranked = importance.feature.astype(str).tolist()
    chosen = set(c for c in mandatory if c in all_columns)
    for column in ranked:
        if len(chosen) >= args.top_features:
            break
        chosen.add(column)
    selected = [column for column in all_columns if column in chosen]
    selected_path.write_text(json.dumps(
        {"feature_columns": selected, "selection_years": years,
         "top_features": int(args.top_features)}, ensure_ascii=False, indent=2
    ), encoding="utf-8")
    print(f"Frozen V41 features={len(selected)} from years={years}")
    del train, target, baseline, weight, pool, model, importance
    gc.collect()
    return selected


def fit_fold(args, blocks, columns, valid_year, output_dir):
    train_years = [year for year in sorted(blocks) if year < valid_year]
    train = pd.concat(
        [ensure_v41_schema(blocks[y]["features"], columns, list(CAT_COLUMNS)) for y in train_years],
        ignore_index=True,
    )
    valid = ensure_v41_schema(blocks[valid_year]["features"], columns, list(CAT_COLUMNS))
    y_train = np.concatenate([blocks[y]["target"] for y in train_years]).astype(np.int8)
    train_baseline = np.concatenate([logit(blocks[y]["anchor"]) for y in train_years]).astype(np.float32)
    season_weight = {y: max(0.16, 0.62**(valid_year-1-y)) for y in train_years}
    weight = np.concatenate([
        np.full(len(blocks[y]["target"]), season_weight[y], np.float32)
        for y in train_years
    ])
    valid_baseline = logit(blocks[valid_year]["anchor"]).astype(np.float32)
    cats = [c for c in CAT_COLUMNS if c in columns]
    train_pool = Pool(
        train, y_train, weight=weight, baseline=train_baseline, cat_features=cats
    )
    valid_pool = Pool(
        valid, blocks[valid_year]["target"].astype(np.int8),
        baseline=valid_baseline, cat_features=cats,
    )
    model = CatBoostClassifier(**model_params(
        args, args.iterations, args.seed+valid_year
    ))
    print(f"[V41 offset-logloss {valid_year}] train={len(train):,}")
    model.fit(train_pool, eval_set=valid_pool, use_best_model=True, early_stopping_rounds=100)
    # Predict without Pool baseline: the model output is the learned log-odds
    # correction.  Add the row-local baseline explicitly for transparent parity.
    raw_correction = np.asarray(
        model.predict(valid, prediction_type="RawFormulaVal"), np.float64
    ).reshape(-1)
    prediction = sigmoid(valid_baseline+raw_correction)
    best_iteration = int(model.get_best_iteration())
    model.save_model(str(output_dir/f"v41_fold_{valid_year}.cbm"))
    pd.DataFrame({
        "feature": columns, "importance": model.get_feature_importance(),
    }).sort_values("importance", ascending=False).to_csv(
        output_dir/f"v41_importance_{valid_year}.csv", index=False
    )
    del train, valid, y_train, train_baseline, valid_baseline, weight
    del train_pool, valid_pool, model
    gc.collect()
    return {
        "best_iteration": best_iteration,
        "raw_correction": raw_correction.astype(np.float32),
        "prediction": prediction.astype(np.float32),
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    folds = tuple(int(v) for v in args.folds.split(",") if v.strip())
    if not {2022, 2023, 2024}.issubset(folds):
        raise ValueError("V41 requires folds 2022,2023,2024")
    raw = pd.read_csv(args.data_dir/"train.csv", encoding="utf-8-sig", low_memory=False)
    aligned = load_v33_aligned(args.data_dir, args.aligned_path, raw)
    print("Build row-local V41 offset features...")
    enriched = add_v14_current_season_features(raw)
    blocks = {
        year: build_year_block(raw, enriched, aligned, year)
        for year in range(2020, 2025)
    }
    del enriched, aligned
    gc.collect()
    all_columns = blocks[2020]["features"].columns.astype(str).tolist()
    for year in blocks:
        blocks[year]["features"] = ensure_v41_schema(
            blocks[year]["features"], all_columns, list(CAT_COLUMNS)
        )
    columns = freeze_feature_set(
        args, blocks, all_columns, raw.columns.astype(str).tolist(), args.output_dir
    )
    for year in blocks:
        blocks[year]["features"] = ensure_v41_schema(
            blocks[year]["features"], columns, list(CAT_COLUMNS)
        )

    results = {}
    metrics = {
        "version": "v41_offset_logloss_1", "folds": list(folds),
        "feature_selection_years": [2020, 2021], "forward": {},
        "temperature_grid_2022_2023": {}, "blend_diagnostics": {},
    }
    for year in folds:
        cache = args.output_dir/f"v41_fold_{year}_predictions.csv"
        meta = args.output_dir/f"v41_fold_{year}_meta.json"
        if args.resume and cache.exists() and meta.exists():
            frame = pd.read_csv(cache)
            info = json.loads(meta.read_text(encoding="utf-8"))
            if len(frame) != len(blocks[year]["target"]):
                raise RuntimeError(f"Invalid V41 cache for {year}")
            result = {
                "best_iteration": int(info["best_iteration"]),
                "raw_correction": frame.v41_raw_correction.to_numpy(np.float32),
                "prediction": frame.v41_raw.to_numpy(np.float32),
            }
            print(f"Reused V41 fold {year}")
        else:
            print(f"\n========== V41 forward {year} ==========")
            result = fit_fold(args, blocks, columns, year, args.output_dir)
        results[year] = result
        y = blocks[year]["target"]
        metrics["forward"][str(year)] = {
            "anchor": report(f"V41 anchor {year}", y, blocks[year]["anchor"]),
            "raw": report(f"V41 raw {year}", y, result["prediction"]),
            "best_iteration": int(result["best_iteration"]),
        }
        pd.DataFrame({
            ID: blocks[year]["ids"], "target": y,
            "game_month": blocks[year]["month"],
            "v41_anchor": blocks[year]["anchor"],
            "v41_raw_correction": result["raw_correction"],
            "v41_raw": result["prediction"],
        }).to_csv(cache, index=False)
        meta.write_text(json.dumps(
            {"best_iteration": int(result["best_iteration"])}, indent=2
        ), encoding="utf-8")

    calibration_years = (2022, 2023)
    truth = np.concatenate([blocks[y]["target"].astype(float) for y in calibration_years])
    baselines = np.concatenate([logit(blocks[y]["anchor"]) for y in calibration_years])
    corrections = np.concatenate([
        results[y]["raw_correction"].astype(float) for y in calibration_years
    ])
    best = None
    for temperature in np.arange(0.40, 1.201, 0.025):
        prediction = sigmoid(baselines+temperature*corrections)
        result = score(truth, prediction)
        metrics["temperature_grid_2022_2023"][f"t{temperature:.3f}"] = result
        candidate = (result["brier"], float(temperature))
        if best is None or candidate < best:
            best = candidate
    temperature = best[1]
    metrics["frozen_temperature"] = temperature
    print(f"\nFrozen V41 correction temperature={temperature:.3f} from 2022/2023")

    year = 2024
    y = blocks[year]["target"].astype(float)
    expert = sigmoid(
        logit(blocks[year]["anchor"])+temperature*results[year]["raw_correction"]
    )
    validation = pd.DataFrame({
        ID: blocks[year]["ids"], "target": y,
        "game_month": blocks[year]["month"], "v41_expert": expert,
    })
    base = pd.read_csv(args.v37_predictions, usecols=[
        ID, "v37_local_best", "v37_stable"
    ])
    validation = validation.merge(base, on=ID, how="left", validate="one_to_one")
    if validation[["v37_local_best", "v37_stable"]].isna().any().any():
        raise RuntimeError("Missing V37 validation rows")
    month = validation.game_month.to_numpy(np.int16)
    phase_base = np.where(
        month > 8, validation.v37_stable.to_numpy(float),
        validation.v37_local_best.to_numpy(float),
    )
    early = month <= 6
    tune = (month >= 7)&(month <= 8)
    late = month > 8
    print("\n========== V41 honest 2024 ==========")
    metrics["expert_2024"] = {
        "full": report("V41 expert full", y, expert),
        "mar_jun": report("V41 expert Mar-Jun", y[early], expert[early]),
        "jul_aug": report("V41 expert Jul-Aug", y[tune], expert[tune]),
        "sep_plus": report("V41 expert Sep+", y[late], expert[late]),
    }
    metrics["v37_phase_base"] = {
        "full": report("V37 phase base full", y, phase_base),
        "mar_jun": report("V37 phase base Mar-Jun", y[early], phase_base[early]),
        "jul_aug": report("V37 phase base Jul-Aug", y[tune], phase_base[tune]),
        "sep_plus": report("V37 phase base Sep+", y[late], phase_base[late]),
    }
    blends = {}
    for weight in (0.15, 0.25, 0.35, 0.50):
        prediction = np.clip(
            phase_base+weight*(expert-phase_base), 1e-5, 1-1e-5
        )
        key = f"w{weight:.2f}"
        blends[key] = prediction
        metrics["blend_diagnostics"][key] = {
            "full": report(f"V41 blend {weight:.2f} full", y, prediction),
            "mar_jun": score(y[early], prediction[early]),
            "jul_aug": score(y[tune], prediction[tune]),
            "sep_plus": score(y[late], prediction[late]),
        }
    # This weight is declared in code, not selected on the 2024 answers.
    fixed_weight = 0.25
    candidate = blends[f"w{fixed_weight:.2f}"]
    base_scores = metrics["v37_phase_base"]
    candidate_scores = metrics["blend_diagnostics"][f"w{fixed_weight:.2f}"]
    passes_full = candidate_scores["full"]["bss"] >= base_scores["full"]["bss"]+15.0
    passes_phases = all(
        candidate_scores[name]["bss"] >= base_scores[name]["bss"]-5.0
        for name in ("mar_jun", "jul_aug", "sep_plus")
    )
    metrics["go_no_go"] = {
        "fixed_weight": fixed_weight, "minimum_full_gain": 15.0,
        "maximum_phase_loss": 5.0, "passes_full": bool(passes_full),
        "passes_phases": bool(passes_phases),
        "submit": bool(passes_full and passes_phases),
    }
    print(f"V41 GO/NO-GO: {metrics['go_no_go']}")
    validation["v37_phase_base"] = phase_base
    validation["v41_fixed_25"] = candidate
    validation.to_csv(args.output_dir/"v41_validation_predictions.csv", index=False)
    metrics["feature_columns"] = columns
    metrics["cat_columns"] = [c for c in CAT_COLUMNS if c in columns]
    metrics["final_iterations"] = max(100, results[2024]["best_iteration"]+1)
    metrics["elapsed_seconds"] = float(time.time()-started)
    (args.output_dir/"metrics_v41.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved V41 artifacts to {args.output_dir}")


if __name__ == "__main__":
    main()

