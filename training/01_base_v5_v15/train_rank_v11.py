"""V11: isolate current-season pitcher state from cumulative official as-of data.

For every row, the player's latest snapshot from a strictly earlier season is
subtracted from the row-provided cumulative counts/rates. This produces a
current-season-only state without reading any other validation/test row. The
same construction can therefore be reproduced in code submission inference
using the official 2019--2024 train history plus each independent 2025 row.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_initial import ID_COL, SEED, TARGET_COL, brier_metrics, print_metrics, resolve_data_dir, seed_everything
from train_forward_v2 import recency_weights
from train_rank_v3 import add_temporal_target_encodings
from train_rank_v10 import (
    CAREER_ANCHOR,
    STATE_ANCHOR,
    add_multi_horizon_encodings,
    add_v10_anchors,
    add_v10_row_features,
    fit_simplex,
    safe_rate,
    train_v10_model,
)


V11_ANCHOR = "v11_current_season_anchor"

PITCHER_RATE_COLS = [
    "asof_pitcher_success_rate",
    "asof_pitcher_reverse_rate",
    "asof_pitcher_middle_rate",
    "asof_pitcher_ball_rate",
    "asof_pitcher_strike_rate",
]
PITCHMIX_RATE_COLS = [
    "asof_pitcher_fastball_rate",
    "asof_pitcher_breaking_rate",
    "asof_pitcher_offspeed_rate",
]
BATTER_RATE_COLS = [
    "asof_batter_success_rate",
    "asof_batter_middle_rate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("baseball_artifacts_v11"))
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=8e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--recency-decay", type=float, default=0.50)
    parser.add_argument("--min-season-weight", type=float, default=0.12)
    parser.add_argument("--brier-loss-weight", type=float, default=0.35)
    parser.add_argument("--seeds", type=str, default="314,2718")
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument(
        "--previous-predictions", type=Path, default=None,
        help="V10 validation CSV containing blend_v10_50 or v5_prediction.",
    )
    return parser.parse_args()


def previous_snapshot_lookup(
    frame: pd.DataFrame,
    entity_col: str,
    snapshot_cols: list[str],
    prefix: str,
) -> pd.DataFrame:
    """Latest observed row from any season strictly before each destination season."""
    last = frame.groupby([entity_col, "season"], sort=False, observed=True).tail(1)
    last = last[[entity_col, "season", *snapshot_cols]].copy()
    seasons = sorted(int(value) for value in frame["season"].unique())
    pieces = []
    for destination_season in seasons:
        source = last.loc[last["season"] < destination_season].sort_values("season")
        if source.empty:
            continue
        source = source.drop_duplicates(entity_col, keep="last").copy()
        source[f"{prefix}_source_season"] = source["season"].astype(np.int16)
        source["season"] = destination_season
        rename = {column: f"{prefix}_{column}" for column in snapshot_cols}
        source = source.rename(columns=rename)
        pieces.append(source)
    if not pieces:
        columns = [entity_col, "season", f"{prefix}_source_season"] + [
            f"{prefix}_{column}" for column in snapshot_cols
        ]
        return pd.DataFrame(columns=columns)
    return pd.concat(pieces, ignore_index=True)


def add_rate_block(
    frame: pd.DataFrame,
    n_col: str,
    rate_cols: list[str],
    prefix: str,
    prior_prefix: str,
    smooth_strengths: tuple[float, ...],
) -> None:
    current_n = pd.to_numeric(frame[n_col], errors="coerce").fillna(0).clip(lower=0)
    prior_n_col = f"{prior_prefix}_{n_col}"
    prior_n = pd.to_numeric(frame[prior_n_col], errors="coerce")
    has_prior = prior_n.notna() & current_n.ge(prior_n)
    season_n = (current_n - prior_n.fillna(current_n)).where(has_prior, 0.0).clip(lower=0)
    frame[f"{prefix}_n"] = season_n.astype(np.float32)
    frame[f"{prefix}_log_n"] = np.log1p(season_n).astype(np.float32)
    for strength in smooth_strengths:
        frame[f"{prefix}_reliability_{int(strength)}"] = (
            season_n / (season_n + strength)
        ).astype(np.float32)

    for rate_col in rate_cols:
        short_name = rate_col.removeprefix("asof_").removesuffix("_rate")
        current_rate = safe_rate(frame, rate_col, 0.5)
        prior_rate = pd.to_numeric(
            frame[f"{prior_prefix}_{rate_col}"], errors="coerce"
        ).clip(0.0, 1.0)
        current_sum = current_n * current_rate
        prior_sum = prior_n * prior_rate
        season_sum = (current_sum - prior_sum).where(has_prior, 0.0)
        # Rounded official rates can make a difference slightly negative or
        # larger than n. Clipping restores valid Bernoulli sufficient statistics.
        season_sum = season_sum.clip(lower=0.0).clip(upper=season_n)
        raw_rate = (season_sum / season_n.replace(0, np.nan)).fillna(current_rate)
        frame[f"{prefix}_{short_name}_raw"] = raw_rate.astype(np.float32)
        frame[f"{prefix}_{short_name}_delta"] = (raw_rate - current_rate).astype(np.float32)
        for strength in smooth_strengths:
            smoothed = (season_sum + strength * current_rate) / (season_n + strength)
            frame[f"{prefix}_{short_name}_smooth_{int(strength)}"] = smoothed.astype(np.float32)


def add_current_season_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive current-season-only pitcher, pitch-mix and batter histories."""
    out = frame.copy()
    pitcher_snapshot_cols = list(dict.fromkeys([
        "asof_pitcher_n", *PITCHER_RATE_COLS,
        "asof_pitcher_pitchmix_n", *PITCHMIX_RATE_COLS,
    ]))
    batter_snapshot_cols = ["asof_batter_n", *BATTER_RATE_COLS]
    pitcher_lookup = previous_snapshot_lookup(
        out, "pitcher_id", pitcher_snapshot_cols, "prior_pitcher"
    )
    batter_lookup = previous_snapshot_lookup(
        out, "batter_id", batter_snapshot_cols, "prior_batter"
    )
    out = out.merge(
        pitcher_lookup, on=["pitcher_id", "season"], how="left", validate="many_to_one"
    )
    out = out.merge(
        batter_lookup, on=["batter_id", "season"], how="left", validate="many_to_one"
    )
    out["pitcher_previous_season_gap"] = (
        out["season"] - out["prior_pitcher_source_season"]
    ).fillna(99).clip(0, 99).astype(np.float32)
    out["batter_previous_season_gap"] = (
        out["season"] - out["prior_batter_source_season"]
    ).fillna(99).clip(0, 99).astype(np.float32)

    add_rate_block(
        out, "asof_pitcher_n", PITCHER_RATE_COLS,
        "current_season_pitcher", "prior_pitcher", (30.0, 100.0),
    )
    add_rate_block(
        out, "asof_pitcher_pitchmix_n", PITCHMIX_RATE_COLS,
        "current_season_pitchmix", "prior_pitcher", (50.0, 150.0),
    )
    add_rate_block(
        out, "asof_batter_n", BATTER_RATE_COLS,
        "current_season_batter", "prior_batter", (50.0, 150.0),
    )
    prior_cols = [column for column in out.columns if column.startswith("prior_pitcher_") or column.startswith("prior_batter_")]
    out = out.drop(columns=prior_cols)
    return out


def add_v11_anchor(fit: pd.DataFrame, valid: pd.DataFrame) -> None:
    for frame in (fit, valid):
        state = safe_rate(frame, STATE_ANCHOR, safe_rate(frame, CAREER_ANCHOR, 0.5))
        season_rate = safe_rate(
            frame, "current_season_pitcher_pitcher_success_smooth_30", state
        )
        season_n = pd.to_numeric(
            frame["current_season_pitcher_n"], errors="coerce"
        ).fillna(0).clip(lower=0)
        season_weight = 0.55 * season_n / (season_n + 80.0)
        frame[V11_ANCHOR] = (
            (1.0 - season_weight) * state + season_weight * season_rate
        ).clip(0.03, 0.97).astype(np.float32)


def main() -> None:
    args = parse_args()
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    if len(seeds) < 2:
        seeds = (seeds[0] if seeds else 314, 2718)
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}")
    print(f"output_dir={output_dir}")
    print(f"V11 current-season seeds={seeds[:2]}")

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    if args.sample_frac < 1.0:
        raw = (
            raw.groupby("season", group_keys=False)
            .sample(frac=args.sample_frac, random_state=SEED)
            .sort_index()
        )
    current_season = add_current_season_features(raw)
    data = add_v10_row_features(current_season)
    del raw, current_season
    fit_raw = data.loc[data["season"] < 2024].reset_index(drop=True)
    valid_raw = data.loc[data["season"] == 2024].reset_index(drop=True)
    del data

    fit, valid, career_metadata = add_temporal_target_encodings(fit_raw, valid_raw, 2024)
    del fit_raw, valid_raw
    fit, valid, horizon_metadata = add_multi_horizon_encodings(fit, valid, 2024)
    add_v10_anchors(fit, valid)
    add_v11_anchor(fit, valid)

    y_fit = fit[TARGET_COL].to_numpy(np.float32)
    y_valid = valid[TARGET_COL].to_numpy(np.float32)
    weights = recency_weights(
        fit["season"].to_numpy(), 2023, args.recency_decay, args.min_season_weight
    )
    valid_season_n = valid["current_season_pitcher_n"].to_numpy(np.float32)
    print(
        f"fit={len(fit):,} weighted_rate={np.average(y_fit, weights=weights):.5f} "
        f"valid={len(valid):,} rate={y_valid.mean():.5f} "
        f"season_n_mean={valid_season_n.mean():.1f} "
        f"season_n_positive={np.mean(valid_season_n>0):.4f} cols={len(fit.columns)}"
    )

    definitions = [
        ("state_features", STATE_ANCHOR, seeds[0]),
        ("season_anchor", V11_ANCHOR, seeds[1]),
    ]
    names, predictions, metrics = [], [], {}
    for label, anchor_col, seed in definitions:
        print(f"\n[V11 {label} seed={seed}]")
        prediction = train_v10_model(
            fit, valid, weights, anchor_col, seed, label, args, output_dir,
        )
        names.append(label)
        predictions.append(prediction)
        metrics[label] = brier_metrics(y_valid, prediction)
        print_metrics(label, metrics[label])

    matrix = np.column_stack(predictions)
    equal = matrix.mean(axis=1)
    tuned_weights = fit_simplex(y_valid, matrix)
    tuned = matrix @ tuned_weights
    metrics["v11_equal"] = brier_metrics(y_valid, equal)
    metrics["v11_tuned_diagnostic"] = brier_metrics(y_valid, tuned)
    print("\n[V11 ensemble]")
    print(f"diagnostic_weights={dict(zip(names, tuned_weights.round(4)))}")
    print_metrics("V11 equal", metrics["v11_equal"])
    print_metrics("V11 tuned", metrics["v11_tuned_diagnostic"])

    output = pd.DataFrame({ID_COL: valid[ID_COL], "target": y_valid})
    for index, name in enumerate(names):
        output[name] = matrix[:, index]
    output["v11_equal"] = equal
    output["v11_tuned_diagnostic"] = tuned

    previous_blends = {}
    if args.previous_predictions is not None and args.previous_predictions.exists():
        previous = pd.read_csv(args.previous_predictions)
        previous_col = next(
            (column for column in ("blend_v10_50", "v10_equal", "v5_prediction") if column in previous),
            None,
        )
        if previous_col is None:
            raise ValueError("Previous predictions have no recognized model column")
        previous = previous[[ID_COL, previous_col]].rename(columns={previous_col: "previous_base"})
        output = output.merge(previous, on=ID_COL, how="left", validate="one_to_one")
        if output["previous_base"].isna().any():
            raise RuntimeError("Some validation rows are missing previous predictions")
        base = output["previous_base"].to_numpy()
        metrics["previous_base"] = brier_metrics(y_valid, base)
        print(f"\n[Previous base={previous_col} and V11 fixed blends]")
        print_metrics("previous base", metrics["previous_base"])
        for v11_weight in (0.25, 0.50, 0.75):
            name = f"blend_v11_{int(v11_weight*100)}"
            prediction = (1.0 - v11_weight) * base + v11_weight * equal
            output[name] = prediction
            metrics[name] = brier_metrics(y_valid, prediction)
            previous_blends[name] = {"v11_weight": v11_weight, **metrics[name]}
            print_metrics(name, metrics[name])

    output.to_csv(output_dir / "v11_validation_predictions.csv", index=False)
    summary = {
        "fit_seasons": sorted(int(value) for value in fit["season"].unique()),
        "valid_season": 2024,
        "feature_rule": "row cumulative minus latest snapshot from a strictly earlier season",
        "recency_decay": args.recency_decay,
        "min_season_weight": args.min_season_weight,
        "brier_loss_weight": args.brier_loss_weight,
        "valid_current_season_n_mean": float(valid_season_n.mean()),
        "valid_current_season_n_positive_rate": float(np.mean(valid_season_n > 0)),
        "diagnostic_weights": tuned_weights.tolist(),
        "career_te_metadata": career_metadata,
        "horizon_te_metadata": horizon_metadata,
        "previous_blends": previous_blends,
        "metrics": metrics,
    }
    with (output_dir / "metrics_v11.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved V11 artifacts to {output_dir}")


if __name__ == "__main__":
    main()
