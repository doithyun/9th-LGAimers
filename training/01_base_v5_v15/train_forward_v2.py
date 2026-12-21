"""Forward-validation v2 experiment with recency weighting and calibration.

This script extends the initial experiment without using Trackman or test-set
statistics. It trains the same two model families for validation seasons 2022,
2023, and 2024. Only earlier seasons are used in each fold.

Honest 2024 evaluation:
- blend weight and probability calibrator are fitted on 2022/2023 OOF predictions;
- those frozen settings are then applied to 2024 predictions.

The all-OOF settings are also saved for later final-training experiments, but
their score is clearly labelled diagnostic rather than an unbiased estimate.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_initial import (
    BASE_CAT_COLS,
    ENTITY_COLS,
    ID_COL,
    SEED,
    TARGET_COL,
    PitcherEmbeddingMLP,
    add_features,
    brier_metrics,
    encode_categories,
    fit_category_maps,
    make_hgb_matrix,
    predict_torch,
    prepare_numeric,
    print_metrics,
    resolve_data_dir,
    seed_everything,
)


FORWARD_SEASONS = (2022, 2023, 2024)
ANALYSIS_COLS = [
    ID_COL,
    "season",
    "game_month",
    "pitcher_id",
    "batter_id",
    "asof_pitcher_n",
    "asof_pitcher_success_rate",
    "balls_before",
    "strikes_before",
    "outs_before",
    "base_state",
    "inning",
    "li",
    "pitcher_hand",
    "batter_hand",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("baseball/artifacts_v2"))
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--hgb-iterations", type=int, default=250)
    parser.add_argument("--hgb-leaves", type=int, default=31)
    parser.add_argument(
        "--recency-decay",
        type=float,
        default=0.65,
        help="Each older season receives this multiplier; 1 disables weighting.",
    )
    parser.add_argument(
        "--min-season-weight",
        type=float,
        default=0.20,
        help="Lower bound for old-season sample weights.",
    )
    parser.add_argument("--sample-frac", type=float, default=1.0)
    return parser.parse_args()


def recency_weights(
    seasons: np.ndarray, latest_fit_season: int, decay: float, minimum: float
) -> np.ndarray:
    age = latest_fit_season - seasons.astype(np.int64)
    weights = np.power(decay, np.maximum(age, 0)).astype(np.float32)
    return np.maximum(weights, minimum).astype(np.float32)


class WeightedTabularDataset(Dataset):
    def __init__(
        self,
        cats: np.ndarray,
        nums: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
    ):
        self.cats = torch.from_numpy(cats.astype(np.int64, copy=False))
        self.nums = torch.from_numpy(nums.astype(np.float32, copy=False))
        self.targets = torch.from_numpy(targets.astype(np.float32, copy=False))
        self.weights = torch.from_numpy(weights.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return self.cats[index], self.nums[index], self.targets[index], self.weights[index]


class InferenceTabularDataset(Dataset):
    def __init__(self, cats: np.ndarray, nums: np.ndarray):
        self.cats = torch.from_numpy(cats.astype(np.int64, copy=False))
        self.nums = torch.from_numpy(nums.astype(np.float32, copy=False))

    def __len__(self) -> int:
        return len(self.cats)

    def __getitem__(self, index: int):
        return self.cats[index], self.nums[index]


def train_weighted_embedding(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    sample_weight: np.ndarray,
    args: argparse.Namespace,
    output_dir: Path,
    fold_name: str,
) -> np.ndarray:
    cat_cols = ENTITY_COLS + BASE_CAT_COLS + ["count_state", "hand_matchup"]
    cat_maps = fit_category_maps(fit, cat_cols)
    fit_cat = encode_categories(fit, cat_maps)
    valid_cat = encode_categories(valid, cat_maps)
    excluded = {ID_COL, TARGET_COL, "season", *cat_cols}
    fit_num, valid_num, numeric_cols, means, stds = prepare_numeric(fit, valid, excluded)
    y_fit = fit[TARGET_COL].to_numpy(dtype=np.float32)
    y_valid = valid[TARGET_COL].to_numpy(dtype=np.float32)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        WeightedTabularDataset(fit_cat, fit_num, y_fit, sample_weight),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin,
    )
    valid_loader = DataLoader(
        InferenceTabularDataset(valid_cat, valid_num),
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=pin,
    )
    cardinalities = [len(cat_maps[c]) + 1 for c in cat_cols]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PitcherEmbeddingMLP(cat_cols, cardinalities, fit_num.shape[1]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint = output_dir / f"{fold_name}_embedding_mlp.pt"
    best_brier, best_epoch, stale = float("inf"), 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        weighted_loss_sum = 0.0
        weight_sum = 0.0
        started = time.time()
        for cats, nums, target, weight in train_loader:
            cats = cats.to(device, non_blocking=True)
            nums = nums.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            weight = weight.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(cats, nums)
                losses = criterion(logits, target)
                loss = (losses * weight).sum() / weight.sum()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            weighted_loss_sum += float((losses.detach() * weight).sum())
            weight_sum += float(weight.sum())

        pred = predict_torch(model, valid_loader, device)
        metrics = brier_metrics(y_valid, pred)
        scheduler.step(metrics["brier"])
        print(
            f"{fold_name} epoch={epoch:02d} weighted_loss={weighted_loss_sum/weight_sum:.6f} "
            f"val_brier={metrics['brier']:.7f} seconds={time.time()-started:.1f}"
        )
        if metrics["brier"] < best_brier - 1e-7:
            best_brier = metrics["brier"]
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"{fold_name}: early stopping")
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    pred = predict_torch(model, valid_loader, device)
    preprocessor = {
        "model_class": "PitcherEmbeddingMLP",
        "cat_cols": cat_cols,
        "cat_maps": cat_maps,
        "cardinalities": cardinalities,
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
        "best_epoch": best_epoch,
        "recency_decay": args.recency_decay,
        "min_season_weight": args.min_season_weight,
    }
    joblib.dump(
        preprocessor, output_dir / f"{fold_name}_embedding_preprocessor.joblib", compress=3
    )
    return pred


def fit_blend_weight(y: np.ndarray, mlp: np.ndarray, hgb: np.ndarray) -> float:
    # Analytic least-squares solution for p = hgb + w * (mlp - hgb).
    delta = mlp - hgb
    denominator = float(np.dot(delta, delta))
    if denominator <= 0:
        return 0.5
    weight = float(np.dot(y - hgb, delta) / denominator)
    return float(np.clip(weight, 0.0, 1.0))


def apply_logit_calibration(p: np.ndarray, scale: float, bias: float) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1 - 1e-5)
    logits = np.log(clipped / (1.0 - clipped))
    adjusted = np.clip(scale * logits + bias, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-adjusted))


def fit_logit_calibration(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y, dtype=np.float64)

    def objective(params: np.ndarray) -> float:
        calibrated = apply_logit_calibration(p, float(params[0]), float(params[1]))
        return float(np.mean((calibrated - y) ** 2))

    result = minimize(
        objective,
        x0=np.array([1.0, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.20, 2.50), (-1.0, 1.0)],
    )
    if not result.success:
        raise RuntimeError(f"Calibration optimization failed: {result.message}")
    return float(result.x[0]), float(result.x[1])


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    frame = pd.DataFrame({"target": y, "prediction": p})
    # Fixed probability bins are easier to interpret and compare between folds.
    frame["bin"] = pd.cut(
        frame["prediction"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True
    )
    grouped = frame.groupby("bin", observed=True)
    output = []
    for label, group in grouped:
        output.append(
            {
                "bin": str(label),
                "count": int(len(group)),
                "prediction_mean": float(group["prediction"].mean()),
                "target_mean": float(group["target"].mean()),
            }
        )
    return output


def main() -> None:
    args = parse_args()
    if not 0 < args.recency_decay <= 1:
        raise ValueError("recency-decay must be in (0, 1]")
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}")
    print(f"output_dir={output_dir}")
    print(
        f"forward_seasons={FORWARD_SEASONS} recency_decay={args.recency_decay} "
        f"min_weight={args.min_season_weight}"
    )

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    if args.sample_frac < 1.0:
        raw = (
            raw.groupby("season", group_keys=False)
            .sample(frac=args.sample_frac, random_state=SEED)
            .sort_index()
        )
    data = add_features(raw)
    del raw
    all_predictions = []
    fold_metrics: dict[str, dict] = {}

    for valid_season in FORWARD_SEASONS:
        fold_name = f"valid_{valid_season}"
        print(f"\n{'=' * 20} {fold_name} {'=' * 20}")
        fit = data.loc[data["season"] < valid_season].reset_index(drop=True)
        valid = data.loc[data["season"] == valid_season].reset_index(drop=True)
        if fit.empty or valid.empty:
            raise ValueError(f"Empty fit/validation data for {valid_season}")
        y_fit = fit[TARGET_COL].to_numpy(dtype=np.int8)
        y_valid = valid[TARGET_COL].to_numpy(dtype=np.int8)
        weights = recency_weights(
            fit["season"].to_numpy(), valid_season - 1, args.recency_decay, args.min_season_weight
        )
        season_weights = {
            str(int(season)): float(weights[fit["season"].to_numpy() == season][0])
            for season in sorted(fit["season"].unique())
        }
        weighted_rate = float(np.average(y_fit, weights=weights))
        print(
            f"fit={len(fit):,} valid={len(valid):,} raw_rate={y_fit.mean():.5f} "
            f"weighted_rate={weighted_rate:.5f} valid_rate={y_valid.mean():.5f}"
        )
        print(f"season_weights={season_weights}")

        x_fit, x_valid, hgb_state = make_hgb_matrix(fit, valid)
        hgb = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=args.hgb_iterations,
            max_leaf_nodes=args.hgb_leaves,
            min_samples_leaf=200,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=25,
            random_state=SEED,
        )
        hgb.fit(x_fit, y_fit, sample_weight=weights)
        hgb_pred = hgb.predict_proba(x_valid)[:, 1]
        joblib.dump(
            {"model": hgb, "preprocessor": hgb_state, "season_weights": season_weights},
            output_dir / f"{fold_name}_hgb.joblib",
            compress=3,
        )
        del x_fit, x_valid

        mlp_pred = train_weighted_embedding(
            fit, valid, weights, args, output_dir, fold_name
        )
        # A fold-specific blend is diagnostic only. Honest 2024 settings are fitted below.
        fold_weight = fit_blend_weight(y_valid, mlp_pred, hgb_pred)
        fold_blend = fold_weight * mlp_pred + (1.0 - fold_weight) * hgb_pred
        fold_metrics[str(valid_season)] = {
            "fit_rows": len(fit),
            "valid_rows": len(valid),
            "fit_rate": float(y_fit.mean()),
            "weighted_fit_rate": weighted_rate,
            "valid_rate": float(y_valid.mean()),
            "season_weights": season_weights,
            "hgb": brier_metrics(y_valid, hgb_pred),
            "embedding_mlp": brier_metrics(y_valid, mlp_pred),
            "diagnostic_fold_blend_weight": fold_weight,
            "diagnostic_fold_blend": brier_metrics(y_valid, fold_blend),
        }
        print_metrics("HistGB weighted", fold_metrics[str(valid_season)]["hgb"])
        print_metrics("MLP weighted", fold_metrics[str(valid_season)]["embedding_mlp"])
        print_metrics(
            f"fold blend {fold_weight:.2f}", fold_metrics[str(valid_season)]["diagnostic_fold_blend"]
        )

        columns = [c for c in ANALYSIS_COLS if c in valid.columns]
        fold_frame = valid[columns].copy()
        fold_frame["target"] = y_valid
        fold_frame["hgb"] = hgb_pred
        fold_frame["embedding_mlp"] = mlp_pred
        all_predictions.append(fold_frame)
        del fit, valid, hgb, hgb_state

    oof = pd.concat(all_predictions, ignore_index=True)
    tuning = oof[oof["season"] < 2024].copy()
    honest = oof[oof["season"] == 2024].copy()

    honest_blend_weight = fit_blend_weight(
        tuning["target"].to_numpy(),
        tuning["embedding_mlp"].to_numpy(),
        tuning["hgb"].to_numpy(),
    )
    tuning_blend = (
        honest_blend_weight * tuning["embedding_mlp"].to_numpy()
        + (1.0 - honest_blend_weight) * tuning["hgb"].to_numpy()
    )
    scale, bias = fit_logit_calibration(tuning["target"].to_numpy(), tuning_blend)
    honest["blend_prior_folds"] = (
        honest_blend_weight * honest["embedding_mlp"]
        + (1.0 - honest_blend_weight) * honest["hgb"]
    )
    honest["calibrated_prior_folds"] = apply_logit_calibration(
        honest["blend_prior_folds"].to_numpy(), scale, bias
    )
    honest_metrics = {
        "settings_fitted_only_on_seasons": [2022, 2023],
        "embedding_blend_weight": honest_blend_weight,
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
    print("\n[Honest 2024: settings fitted on 2022/2023 only]")
    print(f"embedding_blend_weight={honest_blend_weight:.4f} scale={scale:.4f} bias={bias:.4f}")
    print_metrics("uncalibrated", honest_metrics["uncalibrated"])
    print_metrics("calibrated", honest_metrics["calibrated"])

    # Diagnostic all-OOF settings are the candidate defaults for final retraining.
    final_weight = fit_blend_weight(
        oof["target"].to_numpy(),
        oof["embedding_mlp"].to_numpy(),
        oof["hgb"].to_numpy(),
    )
    final_blend = (
        final_weight * oof["embedding_mlp"].to_numpy()
        + (1.0 - final_weight) * oof["hgb"].to_numpy()
    )
    final_scale, final_bias = fit_logit_calibration(oof["target"].to_numpy(), final_blend)
    oof["blend_all_oof"] = final_blend
    oof["calibrated_all_oof"] = apply_logit_calibration(final_blend, final_scale, final_bias)
    all_oof_metrics = {
        "warning": "Diagnostic: settings and score use the same OOF rows.",
        "embedding_blend_weight": final_weight,
        "calibration_scale": final_scale,
        "calibration_bias": final_bias,
        "uncalibrated": brier_metrics(oof["target"].to_numpy(), final_blend),
        "calibrated": brier_metrics(
            oof["target"].to_numpy(), oof["calibrated_all_oof"].to_numpy()
        ),
    }

    # Merge honest columns back for convenient analysis without losing other folds.
    oof = oof.merge(
        honest[[ID_COL, "blend_prior_folds", "calibrated_prior_folds"]],
        on=ID_COL,
        how="left",
    )
    oof.to_csv(output_dir / "forward_oof_predictions.csv", index=False)
    summary = {
        "forward_seasons": list(FORWARD_SEASONS),
        "sample_frac": args.sample_frac,
        "recency_decay": args.recency_decay,
        "min_season_weight": args.min_season_weight,
        "fold_metrics": fold_metrics,
        "honest_2024": honest_metrics,
        "all_oof_diagnostic": all_oof_metrics,
    }
    with (output_dir / "metrics_v2.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved v2 artifacts to {output_dir}")


if __name__ == "__main__":
    main()
