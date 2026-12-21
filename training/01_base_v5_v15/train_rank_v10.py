"""V10: multi-horizon pitcher-state model optimized for Brier score.

This experiment keeps every feature time-safe for a 2024 forward validation:

* career target encodings use all seasons strictly before the row season,
* last-1-season and last-2-season encodings use only those prior windows,
* row-local recent-form columns are the official pre-pitch ``asof_*`` values,
* player-ID residuals remain gated by pitcher-history reliability, and
* training combines BCE with a scale-matched Brier loss.

The script trains a conservative career-anchor model and a pitcher-state-anchor
model.  It can optionally evaluate fixed blends with saved V5 predictions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from torch import nn
from torch.utils.data import DataLoader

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
from train_forward_v2 import recency_weights
from train_rank_v3 import (
    _aggregate_lookup,
    add_temporal_target_encodings,
    add_v3_row_features,
)
from train_rank_v5 import AnchoredDataset, AnchoredDeepFMMoE, predict_anchored


CAREER_ANCHOR = "smooth_asof_pitcher_success_rate_500"
STATE_ANCHOR = "v10_state_anchor"
GATE_COL = "v10_pitcher_gate"

V10_CAT_COLS = ENTITY_COLS + BASE_CAT_COLS + [
    "count_state",
    "hand_matchup",
    "inning_bucket",
    "pitcher_sample_bucket",
    "batter_sample_bucket",
    "pressure_bucket",
    "count_pressure",
    "pitcher_form_bucket",
]

# Sparse interactions deliberately receive stronger shrinkage.  Each spec gets
# a previous-season and previous-two-season version in addition to V3 career TE.
HORIZON_TE_SPECS = [
    ("pitcher", ["pitcher_id"], 180.0, 260.0),
    ("pitcher_count", ["pitcher_id", "count_state"], 450.0, 600.0),
    ("pitcher_batter_hand", ["pitcher_id", "batter_hand"], 380.0, 500.0),
    ("pitcher_base", ["pitcher_id", "base_state"], 600.0, 800.0),
    ("pitcher_pressure", ["pitcher_id", "pressure_bucket"], 650.0, 850.0),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("baseball_artifacts_v10"))
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=8e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--recency-decay", type=float, default=0.50)
    parser.add_argument("--min-season-weight", type=float, default=0.12)
    parser.add_argument(
        "--brier-loss-weight", type=float, default=0.35,
        help="Hybrid-loss share; Brier is multiplied by four to match BCE scale.",
    )
    parser.add_argument("--seeds", type=str, default="42,137")
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--v5-predictions", type=Path, default=None)
    return parser.parse_args()


def safe_rate(frame: pd.DataFrame, column: str, fallback: pd.Series | float) -> pd.Series:
    value = pd.to_numeric(frame[column], errors="coerce")
    if isinstance(fallback, pd.Series):
        value = value.fillna(fallback)
    else:
        value = value.fillna(float(fallback))
    return value.clip(0.001, 0.999)


def add_v10_row_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Official row-local pitcher state and interpretable failure-profile features."""
    out = add_v3_row_features(add_features(frame))
    career = safe_rate(out, "asof_pitcher_success_rate", 0.5)
    recent_success = []
    recent_middle = []
    for window in (1, 3, 5):
        success = safe_rate(out, f"asof_pitcher_prev{window}_game_success_rate", career)
        middle = safe_rate(
            out, f"asof_pitcher_prev{window}_game_middle_rate",
            safe_rate(out, "asof_pitcher_middle_rate", 0.25),
        )
        recent_success.append(success)
        recent_middle.append(middle)

    # Longer windows receive more weight because their variance is lower.
    out["recent_success_blend"] = (
        0.15 * recent_success[0] + 0.30 * recent_success[1] + 0.55 * recent_success[2]
    ).astype(np.float32)
    out["recent_middle_blend"] = (
        0.15 * recent_middle[0] + 0.30 * recent_middle[1] + 0.55 * recent_middle[2]
    ).astype(np.float32)
    out["success_form_acceleration"] = (
        recent_success[0] - 2.0 * recent_success[1] + recent_success[2]
    ).astype(np.float32)
    out["middle_form_acceleration"] = (
        recent_middle[0] - 2.0 * recent_middle[1] + recent_middle[2]
    ).astype(np.float32)
    out["success_form_range"] = (
        pd.concat(recent_success, axis=1).max(axis=1)
        - pd.concat(recent_success, axis=1).min(axis=1)
    ).astype(np.float32)
    out["middle_form_range"] = (
        pd.concat(recent_middle, axis=1).max(axis=1)
        - pd.concat(recent_middle, axis=1).min(axis=1)
    ).astype(np.float32)
    out["recent_vs_career_success"] = (out["recent_success_blend"] - career).astype(np.float32)

    reverse = safe_rate(out, "asof_pitcher_reverse_rate", 0.0)
    middle = safe_rate(out, "asof_pitcher_middle_rate", 0.0)
    ball = safe_rate(out, "asof_pitcher_ball_rate", 0.5)
    strike = safe_rate(out, "asof_pitcher_strike_rate", 0.5)
    out["historical_failure_load"] = (reverse + middle + ball).astype(np.float32)
    out["location_safety_margin"] = (career - middle - reverse).astype(np.float32)
    out["strike_ball_margin"] = (strike - ball).astype(np.float32)
    out["success_strike_gap"] = (career - strike).astype(np.float32)

    # Log-odds make small probability changes around the league rate easier for
    # the shallow residual network to model.
    logit_columns = [
        "asof_pitcher_success_rate", "asof_pitcher_reverse_rate",
        "asof_pitcher_middle_rate", "asof_pitcher_ball_rate",
        "asof_pitcher_strike_rate", "recent_success_blend", "recent_middle_blend",
    ]
    for column in logit_columns:
        probability = safe_rate(out, column, 0.5)
        out[f"logit_{column}"] = np.log(probability / (1.0 - probability)).astype(np.float32)

    out["pressure_bucket"] = pd.cut(
        pd.to_numeric(out["li"], errors="coerce"),
        bins=[-np.inf, 0.7, 1.3, 2.0, np.inf],
        labels=["low", "normal", "high", "extreme"],
    ).astype(str)
    conditions = [
        out["balls_before"].eq(3),
        out["strikes_before"].eq(2),
        out["balls_before"].lt(out["strikes_before"]),
    ]
    out["count_pressure"] = np.select(
        conditions, ["must_strike", "putaway", "pitcher_ahead"], default="neutral"
    )
    out["pitcher_form_bucket"] = pd.cut(
        out["recent_vs_career_success"],
        bins=[-np.inf, -0.04, -0.015, 0.015, 0.04, np.inf],
        labels=["down_big", "down", "stable", "up", "up_big"],
    ).astype(str)
    return out


def add_multi_horizon_encodings(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    valid_season: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Add previous-one-season and previous-two-season Bayesian encodings."""
    fit = fit.copy()
    valid = valid.copy()
    metadata = []
    fit_seasons = sorted(int(value) for value in fit["season"].unique())
    fallback_prior = 0.5

    for name, group_cols, smooth_last1, smooth_last2 in HORIZON_TE_SPECS:
        for horizon, smoothing in ((1, smooth_last1), (2, smooth_last2)):
            rate_col = f"te_{name}_last{horizon}_rate"
            count_col = f"te_{name}_last{horizon}_log_count"
            fit[rate_col] = np.float32(fallback_prior)
            fit[count_col] = np.float32(0.0)

            for season in fit_seasons:
                destination_mask = fit["season"].eq(season)
                source_mask = fit["season"].between(season - horizon, season - 1)
                source = fit.loc[source_mask, group_cols + [TARGET_COL]]
                if source.empty:
                    continue
                prior = float(source[TARGET_COL].mean())
                rates, counts = _aggregate_lookup(
                    source, fit.loc[destination_mask], group_cols, prior, smoothing
                )
                fit.loc[destination_mask, rate_col] = rates
                fit.loc[destination_mask, count_col] = np.log1p(counts).astype(np.float32)

            valid_source = fit.loc[
                fit["season"].between(valid_season - horizon, valid_season - 1),
                group_cols + [TARGET_COL],
            ]
            if valid_source.empty:
                valid[rate_col] = np.float32(fallback_prior)
                valid[count_col] = np.float32(0.0)
                coverage = 0.0
            else:
                prior = float(valid_source[TARGET_COL].mean())
                rates, counts = _aggregate_lookup(
                    valid_source, valid, group_cols, prior, smoothing
                )
                valid[rate_col] = rates
                valid[count_col] = np.log1p(counts).astype(np.float32)
                coverage = float(np.mean(counts > 0))
            metadata.append({
                "name": name, "group_cols": group_cols, "horizon": horizon,
                "smoothing": smoothing, "valid_coverage": coverage,
            })
            print(
                f"V10 TE {name:22s} last{horizon} coverage={coverage:.4f}"
            )
    return fit, valid, metadata


def add_v10_anchors(fit: pd.DataFrame, valid: pd.DataFrame) -> None:
    for frame in (fit, valid):
        career = safe_rate(frame, CAREER_ANCHOR, 0.5)
        recent = safe_rate(frame, "recent_success_blend", career)
        last1 = safe_rate(frame, "te_pitcher_last1_rate", career)
        last2 = safe_rate(frame, "te_pitcher_last2_rate", career)
        frame[STATE_ANCHOR] = (
            0.55 * career + 0.25 * recent + 0.15 * last1 + 0.05 * last2
        ).clip(0.03, 0.97).astype(np.float32)
        n = pd.to_numeric(frame["asof_pitcher_n"], errors="coerce").fillna(0).clip(lower=0)
        career_gate = n / (n + 500.0)
        last1_count = np.expm1(
            pd.to_numeric(frame["te_pitcher_last1_log_count"], errors="coerce").fillna(0)
        ).clip(lower=0)
        recent_gate = last1_count / (last1_count + 250.0)
        frame[GATE_COL] = np.sqrt(career_gate * (0.70 + 0.30 * recent_gate)).astype(np.float32)


def build_inputs(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    anchor_col: str,
) -> tuple[dict, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    cat_maps = fit_category_maps(fit, V10_CAT_COLS)
    fit_cats = encode_categories(fit, cat_maps)
    valid_cats = encode_categories(valid, cat_maps)
    excluded = {ID_COL, TARGET_COL, "season", anchor_col, GATE_COL, *V10_CAT_COLS}
    fit_nums, valid_nums, numeric_cols, means, stds = prepare_numeric(
        fit, valid, excluded
    )

    def anchor_gate(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        probability = np.clip(frame[anchor_col].to_numpy(np.float32), 0.03, 0.97)
        anchor = np.log(probability / (1.0 - probability)).astype(np.float32)
        gate = np.clip(frame[GATE_COL].to_numpy(np.float32), 0.0, 1.0)
        return anchor, gate

    fit_anchor, fit_gate = anchor_gate(fit)
    valid_anchor, valid_gate = anchor_gate(valid)
    state = {
        "cat_cols": V10_CAT_COLS,
        "cat_maps": cat_maps,
        "cardinalities": [len(cat_maps[column]) + 1 for column in V10_CAT_COLS],
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
        "anchor_col": anchor_col,
        "gate_col": GATE_COL,
    }
    return state, (fit_cats, fit_nums, fit_anchor, fit_gate), (
        valid_cats, valid_nums, valid_anchor, valid_gate,
    )


def train_v10_model(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    sample_weight: np.ndarray,
    anchor_col: str,
    seed: int,
    label: str,
    args: argparse.Namespace,
    output_dir: Path,
    file_prefix: str = "v10",
) -> np.ndarray:
    seed_everything(seed)
    state, fit_inputs, valid_inputs = build_inputs(fit, valid, anchor_col)
    y_fit = fit[TARGET_COL].to_numpy(np.float32)
    y_valid = valid[TARGET_COL].to_numpy(np.float32)
    train_ds = AnchoredDataset(*fit_inputs, y_fit, sample_weight)
    valid_ds = AnchoredDataset(*valid_inputs)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnchoredDeepFMMoE(
        V10_CAT_COLS, state["cardinalities"], len(state["numeric_cols"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    bce_loss = nn.BCEWithLogitsLoss(reduction="none")
    brier_weight = float(np.clip(args.brier_loss_weight, 0.0, 1.0))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint = output_dir / f"{file_prefix}_{label}.pt"
    if getattr(args, "resume_weights", False) and checkpoint.exists():
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        print(f"{label}: resumed saved epoch weights from {checkpoint.name}")
    best_brier, best_epoch, stale = float("inf"), 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        started = time.time()
        progress_every = max(1, len(train_loader) // 4)
        for batch_index, (cats, nums, anchor, gate, target, weight) in enumerate(
            train_loader, start=1
        ):
            cats, nums = cats.to(device), nums.to(device)
            anchor, gate = anchor.to(device), gate.to(device)
            target, weight = target.to(device), weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(cats, nums, anchor, gate)
                probability = torch.sigmoid(logits)
                bce = bce_loss(logits, target)
                brier = (probability - target).square()
                hybrid = (1.0 - brier_weight) * bce + brier_weight * 4.0 * brier
                residual_penalty = 2e-5 * (logits - anchor).square()
                losses = hybrid + residual_penalty
                loss = (losses * weight).sum() / weight.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float((losses.detach() * weight).sum())
            weight_sum += float(weight.sum())
            if batch_index % progress_every == 0 or batch_index == len(train_loader):
                print(
                    f"{label} epoch={epoch:02d} progress="
                    f"{batch_index}/{len(train_loader)}",
                    flush=True,
                )

        prediction = predict_anchored(model, valid_loader, device)
        metric = brier_metrics(y_valid, prediction)
        scheduler.step(metric["brier"])
        print(
            f"{label} epoch={epoch:02d} hybrid_loss={loss_sum/weight_sum:.6f} "
            f"val_brier={metric['brier']:.7f} seconds={time.time()-started:.1f}"
        )
        if metric["brier"] < best_brier - 1e-7:
            best_brier, best_epoch, stale = metric["brier"], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"{label}: early stopping")
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    prediction = predict_anchored(model, valid_loader, device)
    state.update({"best_epoch": best_epoch, "seed": seed, "label": label})
    joblib.dump(state, output_dir / f"{file_prefix}_{label}_preprocessor.joblib", compress=3)
    return prediction


def fit_simplex(y: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    def objective(weights: np.ndarray) -> float:
        return float(np.mean((matrix @ weights - y) ** 2))

    n_models = matrix.shape[1]
    result = minimize(
        objective, np.full(n_models, 1.0 / n_models), method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def main() -> None:
    args = parse_args()
    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    if len(seeds) < 2:
        seeds = (seeds[0] if seeds else 42, 137)
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}")
    print(f"output_dir={output_dir}")
    print(
        f"V10 seeds={seeds[:2]} recency_decay={args.recency_decay} "
        f"brier_loss_weight={args.brier_loss_weight}"
    )

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    if args.sample_frac < 1.0:
        raw = (
            raw.groupby("season", group_keys=False)
            .sample(frac=args.sample_frac, random_state=SEED)
            .sort_index()
        )
    data = add_v10_row_features(raw)
    del raw
    fit_raw = data.loc[data["season"] < 2024].reset_index(drop=True)
    valid_raw = data.loc[data["season"] == 2024].reset_index(drop=True)
    del data

    # Existing V3 encodings are career/all-prior-seasons features.
    fit, valid, career_metadata = add_temporal_target_encodings(
        fit_raw, valid_raw, 2024
    )
    del fit_raw, valid_raw
    fit, valid, horizon_metadata = add_multi_horizon_encodings(fit, valid, 2024)
    add_v10_anchors(fit, valid)

    y_fit = fit[TARGET_COL].to_numpy(np.float32)
    y_valid = valid[TARGET_COL].to_numpy(np.float32)
    weights = recency_weights(
        fit["season"].to_numpy(), 2023, args.recency_decay, args.min_season_weight
    )
    print(
        f"fit={len(fit):,} weighted_rate={np.average(y_fit, weights=weights):.5f} "
        f"valid={len(valid):,} rate={y_valid.mean():.5f} "
        f"numeric_candidate_cols={len(fit.columns)}"
    )

    definitions = [
        ("career_anchor", CAREER_ANCHOR, seeds[0]),
        ("state_anchor", STATE_ANCHOR, seeds[1]),
    ]
    names, predictions, metrics = [], [], {}
    for label, anchor_col, seed in definitions:
        print(f"\n[V10 {label} seed={seed}]")
        prediction = train_v10_model(
            fit, valid, weights, anchor_col, seed, label, args, output_dir
        )
        names.append(label)
        predictions.append(prediction)
        metrics[label] = brier_metrics(y_valid, prediction)
        print_metrics(label, metrics[label])

    matrix = np.column_stack(predictions)
    equal = matrix.mean(axis=1)
    tuned_weights = fit_simplex(y_valid, matrix)
    tuned = matrix @ tuned_weights
    metrics["v10_equal"] = brier_metrics(y_valid, equal)
    metrics["v10_tuned_diagnostic"] = brier_metrics(y_valid, tuned)
    print("\n[V10 ensemble]")
    print(f"models={names}")
    print(f"diagnostic_weights={dict(zip(names, tuned_weights.round(4)))}")
    print_metrics("V10 equal", metrics["v10_equal"])
    print_metrics("V10 tuned", metrics["v10_tuned_diagnostic"])

    output = pd.DataFrame({ID_COL: valid[ID_COL], "target": y_valid})
    for index, name in enumerate(names):
        output[name] = matrix[:, index]
    output["v10_equal"] = equal
    output["v10_tuned_diagnostic"] = tuned

    v5_blends = {}
    if args.v5_predictions is not None and args.v5_predictions.exists():
        old = pd.read_csv(args.v5_predictions)
        old_col = "equal_ensemble" if "equal_ensemble" in old.columns else "diagnostic_tuned_ensemble"
        old = old[[ID_COL, old_col]].rename(columns={old_col: "v5_prediction"})
        output = output.merge(old, on=ID_COL, how="left", validate="one_to_one")
        if output["v5_prediction"].isna().any():
            raise RuntimeError("Some 2024 rows are missing from V5 predictions")
        metrics["v5_reference"] = brier_metrics(y_valid, output["v5_prediction"].to_numpy())
        print("\n[Fixed V5/V10 blends]")
        print_metrics("V5 reference", metrics["v5_reference"])
        for v10_weight in (0.25, 0.50, 0.75):
            name = f"blend_v10_{int(v10_weight*100)}"
            prediction = (
                (1.0 - v10_weight) * output["v5_prediction"].to_numpy()
                + v10_weight * equal
            )
            output[name] = prediction
            metrics[name] = brier_metrics(y_valid, prediction)
            v5_blends[name] = {"v10_weight": v10_weight, **metrics[name]}
            print_metrics(name, metrics[name])

    output.to_csv(output_dir / "v10_validation_predictions.csv", index=False)
    summary = {
        "fit_seasons": sorted(int(value) for value in fit["season"].unique()),
        "valid_season": 2024,
        "recency_decay": args.recency_decay,
        "min_season_weight": args.min_season_weight,
        "brier_loss_weight": args.brier_loss_weight,
        "model_names": names,
        "diagnostic_weights_warning": "Weights use the same 2024 validation labels.",
        "diagnostic_weights": tuned_weights.tolist(),
        "career_te_metadata": career_metadata,
        "horizon_te_metadata": horizon_metadata,
        "v5_blends": v5_blends,
        "metrics": metrics,
    }
    with (output_dir / "metrics_v10.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved V10 artifacts to {output_dir}")


if __name__ == "__main__":
    main()
