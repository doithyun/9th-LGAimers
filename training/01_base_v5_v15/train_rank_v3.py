"""Offline ranking V3: temporal target encoding + HistGB + embedding MLP.

All target encodings are strictly season-forward:
- a training row in season S is encoded only with rows from seasons < S;
- a validation row is encoded only with rows from seasons < validation season.

No test rows, Trackman rows, or future-season targets are used. The script runs
forward folds 2022/2023/2024 and evaluates an honest 2024 blend/calibrator whose
settings are fitted only on 2022/2023 OOF predictions.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from train_initial import (
    BASE_CAT_COLS,
    ENTITY_COLS,
    ID_COL,
    SEED,
    TARGET_COL,
    add_features,
    brier_metrics,
    encode_categories,
    fit_category_maps,
    prepare_numeric,
    print_metrics,
    resolve_data_dir,
    seed_everything,
)
from train_forward_v2 import (
    ANALYSIS_COLS,
    apply_logit_calibration,
    calibration_bins,
    fit_blend_weight,
    fit_logit_calibration,
    recency_weights,
    train_weighted_embedding,
)


FORWARD_SEASONS = (2022, 2023, 2024)

# (feature name, grouping columns, Bayesian smoothing strength)
# Sparse/high-cardinality interactions receive stronger smoothing.
TE_SPECS = [
    ("pitcher", ["pitcher_id"], 250.0),
    ("batter", ["batter_id"], 350.0),
    ("pitcher_count", ["pitcher_id", "count_state"], 500.0),
    ("pitcher_batter_hand", ["pitcher_id", "batter_hand"], 400.0),
    ("pitcher_base", ["pitcher_id", "base_state"], 650.0),
    ("pitcher_inning", ["pitcher_id", "inning_bucket"], 500.0),
    ("pitcher_month", ["pitcher_id", "game_month"], 650.0),
    ("batter_count", ["batter_id", "count_state"], 650.0),
    ("pitcher_team", ["pitcher_team_id"], 300.0),
    ("hand_count", ["pitcher_hand", "batter_hand", "count_state"], 150.0),
    ("count", ["count_state"], 100.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("baseball/artifacts_v3"))
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--recency-decay", type=float, default=0.50)
    parser.add_argument("--min-season-weight", type=float, default=0.15)
    parser.add_argument("--hgb-iterations", type=int, default=350)
    parser.add_argument("--hgb-learning-rate", type=float, default=0.05)
    parser.add_argument("--hgb-leaves", type=int, default=63)
    parser.add_argument("--sample-frac", type=float, default=1.0)
    return parser.parse_args()


def add_v3_row_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["inning_bucket"] = pd.cut(
        out["inning"], bins=[-np.inf, 3, 6, np.inf], labels=["early", "middle", "late"]
    ).astype(str)
    out["pitcher_sample_bucket"] = pd.cut(
        out["asof_pitcher_n"],
        bins=[-np.inf, 99, 499, 1499, 3999, np.inf],
        labels=["p_lt100", "p_100_499", "p_500_1499", "p_1500_3999", "p_4000_plus"],
    ).astype(str)
    out["batter_sample_bucket"] = pd.cut(
        out["asof_batter_n"],
        bins=[-np.inf, 99, 499, 1499, 3999, np.inf],
        labels=["b_lt100", "b_100_499", "b_500_1499", "b_1500_3999", "b_4000_plus"],
    ).astype(str)
    out["log_pitcher_n"] = np.log1p(out["asof_pitcher_n"].clip(lower=0))
    out["log_batter_n"] = np.log1p(out["asof_batter_n"].clip(lower=0))
    out["log_pitchmix_n"] = np.log1p(out["asof_pitcher_pitchmix_n"].clip(lower=0))
    return out


def _aggregate_lookup(
    source: pd.DataFrame,
    destination: pd.DataFrame,
    group_cols: list[str],
    prior: float,
    smoothing: float,
) -> tuple[np.ndarray, np.ndarray]:
    grouped = source.groupby(group_cols, dropna=False, observed=True)[TARGET_COL].agg(["sum", "count"])
    if len(group_cols) == 1:
        keys = destination[group_cols[0]]
        sums = keys.map(grouped["sum"]).fillna(0.0).to_numpy(dtype=np.float64)
        counts = keys.map(grouped["count"]).fillna(0.0).to_numpy(dtype=np.float64)
    else:
        keys = pd.MultiIndex.from_frame(destination[group_cols])
        sums = grouped["sum"].reindex(keys, fill_value=0.0).to_numpy(dtype=np.float64)
        counts = grouped["count"].reindex(keys, fill_value=0.0).to_numpy(dtype=np.float64)
    rates = (sums + smoothing * prior) / (counts + smoothing)
    return rates.astype(np.float32), counts.astype(np.float32)


def add_smoothed_asof_features(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    prior: float,
) -> None:
    """Explicit shrinkage for row-provided pre-pitch rates, especially cold starts."""
    rate_specs = [
        ("asof_pitcher_success_rate", "asof_pitcher_n", 100.0, prior),
        ("asof_pitcher_success_rate", "asof_pitcher_n", 500.0, prior),
        ("asof_batter_success_rate", "asof_batter_n", 150.0, prior),
        ("asof_batter_success_rate", "asof_batter_n", 500.0, prior),
    ]
    for rate_col, n_col, strength, fallback in rate_specs:
        output_col = f"smooth_{rate_col}_{int(strength)}"
        for frame in (fit, valid):
            n = frame[n_col].fillna(0).clip(lower=0).to_numpy(dtype=np.float64)
            rate = frame[rate_col].fillna(fallback).to_numpy(dtype=np.float64)
            frame[output_col] = ((n * rate + strength * fallback) / (n + strength)).astype(
                np.float32
            )
            frame[f"reliability_{n_col}_{int(strength)}"] = (n / (n + strength)).astype(
                np.float32
            )


def add_temporal_target_encodings(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    valid_season: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Create season-forward OOF encodings for fit and past-only encodings for valid."""
    fit = fit.copy()
    valid = valid.copy()
    global_prior = float(fit[TARGET_COL].mean())
    add_smoothed_asof_features(fit, valid, global_prior)
    metadata = {"global_prior": global_prior, "specs": []}

    fit_seasons = sorted(int(x) for x in fit["season"].unique())
    for name, group_cols, smoothing in TE_SPECS:
        rate_col = f"te_{name}_rate"
        count_col = f"te_{name}_log_count"
        fit[rate_col] = np.float32(global_prior)
        fit[count_col] = np.float32(0.0)

        # Each training season sees target history only from strictly earlier seasons.
        for season in fit_seasons:
            destination_mask = fit["season"] == season
            source = fit.loc[fit["season"] < season, group_cols + [TARGET_COL]]
            if source.empty:
                continue
            season_prior = float(source[TARGET_COL].mean())
            rates, counts = _aggregate_lookup(
                source, fit.loc[destination_mask], group_cols, season_prior, smoothing
            )
            fit.loc[destination_mask, rate_col] = rates
            fit.loc[destination_mask, count_col] = np.log1p(counts).astype(np.float32)

        # Validation sees every available fit season and no validation targets.
        rates, counts = _aggregate_lookup(
            fit[group_cols + [TARGET_COL]], valid, group_cols, global_prior, smoothing
        )
        valid[rate_col] = rates
        valid[count_col] = np.log1p(counts).astype(np.float32)
        metadata["specs"].append(
            {"name": name, "group_cols": group_cols, "smoothing": smoothing}
        )
        print(
            f"TE {valid_season} {name:20s} valid_count_coverage="
            f"{float(np.mean(counts > 0)):.4f}"
        )
    return fit, valid, metadata


def make_hgb_matrix(
    fit: pd.DataFrame, valid: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, list[int], dict]:
    cat_cols = ENTITY_COLS + BASE_CAT_COLS + [
        "count_state",
        "hand_matchup",
        "inning_bucket",
        "pitcher_sample_bucket",
        "batter_sample_bucket",
    ]
    cat_maps = fit_category_maps(fit, cat_cols)
    fit_cat = encode_categories(fit, cat_maps).astype(np.float32)
    valid_cat = encode_categories(valid, cat_maps).astype(np.float32)
    excluded = {ID_COL, TARGET_COL, "season", *cat_cols}
    fit_num, valid_num, numeric_cols, means, stds = prepare_numeric(fit, valid, excluded)
    # Standardization is unnecessary for trees but harmless and keeps a compact float32 matrix.
    x_fit = np.column_stack([fit_num, fit_cat]).astype(np.float32)
    x_valid = np.column_stack([valid_num, valid_cat]).astype(np.float32)
    cat_indices = list(range(len(numeric_cols), len(numeric_cols) + len(cat_cols)))
    state = {
        "cat_cols": cat_cols,
        "cat_maps": cat_maps,
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
        "cat_indices": cat_indices,
    }
    return x_fit, x_valid, cat_indices, state


def main() -> None:
    args = parse_args()
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}")
    print(f"output_dir={output_dir}")
    print(
        f"V3 folds={FORWARD_SEASONS} recency_decay={args.recency_decay} "
        f"min_weight={args.min_season_weight}"
    )

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    if args.sample_frac < 1.0:
        raw = (
            raw.groupby("season", group_keys=False)
            .sample(frac=args.sample_frac, random_state=SEED)
            .sort_index()
        )
    data = add_v3_row_features(add_features(raw))
    del raw
    fold_frames = []
    fold_metrics = {}

    for valid_season in FORWARD_SEASONS:
        fold_name = f"v3_valid_{valid_season}"
        print(f"\n{'=' * 18} {fold_name} {'=' * 18}")
        fit = data.loc[data["season"] < valid_season].reset_index(drop=True)
        valid = data.loc[data["season"] == valid_season].reset_index(drop=True)
        y_fit = fit[TARGET_COL].to_numpy(dtype=np.int8)
        y_valid = valid[TARGET_COL].to_numpy(dtype=np.int8)
        weights = recency_weights(
            fit["season"].to_numpy(),
            valid_season - 1,
            args.recency_decay,
            args.min_season_weight,
        )
        print(
            f"fit={len(fit):,} valid={len(valid):,} raw_rate={y_fit.mean():.5f} "
            f"weighted_rate={np.average(y_fit, weights=weights):.5f} "
            f"valid_rate={y_valid.mean():.5f}"
        )
        fit, valid, te_metadata = add_temporal_target_encodings(fit, valid, valid_season)

        print("[HistGradientBoosting: no external package]")
        x_fit, x_valid, cat_indices, hgb_state = make_hgb_matrix(fit, valid)
        model = HistGradientBoostingClassifier(
            learning_rate=args.hgb_learning_rate,
            max_iter=args.hgb_iterations,
            max_leaf_nodes=args.hgb_leaves,
            min_samples_leaf=300,
            l2_regularization=4.0,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=30,
            random_state=SEED,
        )
        started = time.time()
        model.fit(x_fit, y_fit, sample_weight=weights)
        hgb_pred = np.clip(model.predict_proba(x_valid)[:, 1], 1e-6, 1 - 1e-6)
        print(
            f"HistGB seconds={time.time()-started:.1f} "
            f"iterations={getattr(model, 'n_iter_', '?')}"
        )
        joblib.dump(
            {
                "model": model,
                "preprocessor": hgb_state,
                "temporal_encoding": te_metadata,
                "valid_season": valid_season,
            },
            output_dir / f"{fold_name}_hgb.joblib",
            compress=3,
        )
        del x_fit, x_valid
        gc.collect()

        print("[Embedding MLP with temporal encodings]")
        mlp_pred = train_weighted_embedding(
            fit, valid, weights, args, output_dir, fold_name
        )
        fold_weight = fit_blend_weight(y_valid, mlp_pred, hgb_pred)
        fold_blend = fold_weight * mlp_pred + (1.0 - fold_weight) * hgb_pred
        fold_metrics[str(valid_season)] = {
            "fit_rows": len(fit),
            "valid_rows": len(valid),
            "fit_rate": float(y_fit.mean()),
            "weighted_fit_rate": float(np.average(y_fit, weights=weights)),
            "valid_rate": float(y_valid.mean()),
            "hgb": brier_metrics(y_valid, hgb_pred),
            "embedding_mlp": brier_metrics(y_valid, mlp_pred),
            "diagnostic_fold_embedding_weight": fold_weight,
            "diagnostic_fold_blend": brier_metrics(y_valid, fold_blend),
        }
        print_metrics("HistGB", fold_metrics[str(valid_season)]["hgb"])
        print_metrics("Embedding MLP", fold_metrics[str(valid_season)]["embedding_mlp"])
        print_metrics(
            f"fold blend {fold_weight:.2f}", fold_metrics[str(valid_season)]["diagnostic_fold_blend"]
        )

        analysis_cols = [c for c in ANALYSIS_COLS if c in valid.columns]
        frame = valid[analysis_cols].copy()
        frame["target"] = y_valid
        frame["hgb"] = hgb_pred
        frame["embedding_mlp"] = mlp_pred
        fold_frames.append(frame)
        del fit, valid, model
        gc.collect()

    oof = pd.concat(fold_frames, ignore_index=True)
    tuning = oof[oof["season"] < 2024].copy()
    honest = oof[oof["season"] == 2024].copy()
    honest_weight = fit_blend_weight(
        tuning["target"].to_numpy(),
        tuning["embedding_mlp"].to_numpy(),
        tuning["hgb"].to_numpy(),
    )
    tuning_blend = (
        honest_weight * tuning["embedding_mlp"].to_numpy()
        + (1.0 - honest_weight) * tuning["hgb"].to_numpy()
    )
    scale, bias = fit_logit_calibration(tuning["target"].to_numpy(), tuning_blend)
    honest["blend_prior_folds"] = (
        honest_weight * honest["embedding_mlp"]
        + (1.0 - honest_weight) * honest["hgb"]
    )
    honest["calibrated_prior_folds"] = apply_logit_calibration(
        honest["blend_prior_folds"].to_numpy(), scale, bias
    )
    honest_metrics = {
        "settings_fitted_only_on_seasons": [2022, 2023],
        "embedding_blend_weight": honest_weight,
        "calibration_scale": scale,
        "calibration_bias": bias,
        "uncalibrated": brier_metrics(
            honest["target"].to_numpy(), honest["blend_prior_folds"].to_numpy()
        ),
        "calibrated": brier_metrics(
            honest["target"].to_numpy(), honest["calibrated_prior_folds"].to_numpy()
        ),
        "calibration_bins": calibration_bins(
            honest["target"].to_numpy(), honest["calibrated_prior_folds"].to_numpy()
        ),
    }
    print("\n[HONEST V3 2024: blend/calibration fitted on 2022/2023]")
    print(f"embedding_weight={honest_weight:.4f} scale={scale:.4f} bias={bias:.4f}")
    print_metrics("V3 uncalibrated", honest_metrics["uncalibrated"])
    print_metrics("V3 calibrated", honest_metrics["calibrated"])

    final_weight = fit_blend_weight(
        oof["target"].to_numpy(),
        oof["embedding_mlp"].to_numpy(),
        oof["hgb"].to_numpy(),
    )
    final_blend = (
        final_weight * oof["embedding_mlp"].to_numpy()
        + (1.0 - final_weight) * oof["hgb"].to_numpy()
    )
    final_scale, final_bias = fit_logit_calibration(
        oof["target"].to_numpy(), final_blend
    )
    oof["blend_all_oof"] = final_blend
    oof["calibrated_all_oof"] = apply_logit_calibration(
        final_blend, final_scale, final_bias
    )
    oof = oof.merge(
        honest[[ID_COL, "blend_prior_folds", "calibrated_prior_folds"]],
        on=ID_COL,
        how="left",
    )
    oof.to_csv(output_dir / "v3_forward_oof_predictions.csv", index=False)
    summary = {
        "forward_seasons": list(FORWARD_SEASONS),
        "sample_frac": args.sample_frac,
        "recency_decay": args.recency_decay,
        "min_season_weight": args.min_season_weight,
        "temporal_target_encoding_specs": [
            {"name": n, "columns": c, "smoothing": s} for n, c, s in TE_SPECS
        ],
        "fold_metrics": fold_metrics,
        "honest_2024": honest_metrics,
        "all_oof_diagnostic": {
            "warning": "Diagnostic only: settings and score use the same OOF rows.",
            "embedding_blend_weight": final_weight,
            "calibration_scale": final_scale,
            "calibration_bias": final_bias,
            "uncalibrated": brier_metrics(oof["target"].to_numpy(), final_blend),
            "calibrated": brier_metrics(
                oof["target"].to_numpy(), oof["calibrated_all_oof"].to_numpy()
            ),
        },
    }
    with (output_dir / "metrics_v3.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved V3 artifacts to {output_dir}")


if __name__ == "__main__":
    main()
