"""Initial time-split experiment for the KBO control-success competition.

Models
------
1. HistGradientBoosting: stable sklearn baseline without high-cardinality IDs.
2. PyTorch embedding MLP: pitcher-centric model with player/team/context IDs.
3. Validation-selected convex blend of the two probability predictions.

The script only uses information available in each row. Encoders, medians, means,
and standard deviations are fitted on seasons before 2024, never on validation.
Trackman is intentionally excluded because no reliable row/player mapping exists.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn
from torch.utils.data import DataLoader, Dataset


ID_COL = "row_id"
TARGET_COL = "control_success"
VALID_SEASON = 2024
SEED = 42

# High-cardinality identity variables are embedded by the neural model. They are
# deliberately omitted from HistGB because integer ID order has no meaning.
ENTITY_COLS = [
    "pitcher_id",
    "batter_id",
    "pitcher_team_id",
    "batter_team_id",
]

# These variables are also represented as embeddings in the neural model.
BASE_CAT_COLS = [
    "top_bottom",
    "game_type",
    "base_state",
    "pitcher_hand",
    "batter_hand",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing train.csv. Auto-detects open/data or data.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("baseball/artifacts"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--hgb-iterations", type=int, default=250)
    parser.add_argument("--hgb-leaves", type=int, default=31)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional per-season fraction for a quick smoke experiment.",
    )
    parser.add_argument("--skip-hgb", action="store_true")
    parser.add_argument("--skip-torch", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(6, os.cpu_count() or 1))


def resolve_data_dir(given: Path | None) -> Path:
    candidates = [given] if given else [Path("open/data"), Path("data"), Path("../open/data")]
    for candidate in candidates:
        if candidate is not None and (candidate / "train.csv").exists():
            return candidate.resolve()
    checked = ", ".join(str(x) for x in candidates if x is not None)
    raise FileNotFoundError(f"train.csv not found. Checked: {checked}")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-local feature engineering; no statistics from other rows are used."""
    out = df.copy()
    out["count_state"] = (
        out["balls_before"].astype(str) + "-" + out["strikes_before"].astype(str)
    )
    out["hand_matchup"] = (
        out["pitcher_hand"].astype(str) + "-" + out["batter_hand"].astype(str)
    )
    out["count_diff"] = out["balls_before"] - out["strikes_before"]
    out["is_two_strike"] = (out["strikes_before"] == 2).astype("int8")
    out["is_three_ball"] = (out["balls_before"] == 3).astype("int8")
    out["is_full_count"] = (
        (out["balls_before"] == 3) & (out["strikes_before"] == 2)
    ).astype("int8")
    out["pitcher_ahead"] = (out["strikes_before"] > out["balls_before"]).astype("int8")
    out["batter_ahead"] = (out["balls_before"] > out["strikes_before"]).astype("int8")
    out["is_risp"] = ((out["runner_on_2b"] == 1) | (out["runner_on_3b"] == 1)).astype("int8")
    out["is_bases_loaded"] = (out["num_runners_on"] == 3).astype("int8")
    out["late_inning"] = (out["inning"] >= 7).astype("int8")
    out["close_game"] = (out["score_diff_pitcher_team"].abs() <= 1).astype("int8")

    # Recent form relative to the pitcher's pre-pitch cumulative history.
    for window in (1, 3, 5):
        out[f"success_form_{window}"] = (
            out[f"asof_pitcher_prev{window}_game_success_rate"]
            - out["asof_pitcher_success_rate"]
        )
        out[f"middle_form_{window}"] = (
            out[f"asof_pitcher_prev{window}_game_middle_rate"]
            - out["asof_pitcher_middle_rate"]
        )
    out["success_trend_1v5"] = (
        out["asof_pitcher_prev1_game_success_rate"]
        - out["asof_pitcher_prev5_game_success_rate"]
    )
    return out


def brier_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    rate = float(y.mean())
    reference = rate * (1.0 - rate)
    score = max(0.0, 100000.0 * (1.0 - brier / reference)) if reference > 0 else 0.0
    return {"brier": brier, "bss_score": score, "pred_mean": float(p.mean()), "target_mean": rate}


def print_metrics(name: str, metrics: dict[str, float]) -> None:
    print(
        f"{name:>18s} | Brier={metrics['brier']:.7f} "
        f"BSS={metrics['bss_score']:.2f} pred_mean={metrics['pred_mean']:.5f} "
        f"target_mean={metrics['target_mean']:.5f}"
    )


def fit_category_maps(fit: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for col in columns:
        values = fit[col].fillna("__MISSING__").astype(str).unique().tolist()
        maps[col] = {value: i + 1 for i, value in enumerate(values)}  # 0 = unknown
    return maps


def encode_categories(df: pd.DataFrame, maps: dict[str, dict[str, int]]) -> np.ndarray:
    encoded = []
    for col, mapping in maps.items():
        values = df[col].fillna("__MISSING__").astype(str)
        encoded.append(values.map(mapping).fillna(0).astype("int64").to_numpy())
    return np.column_stack(encoded)


def prepare_numeric(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    excluded: set[str],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    numeric_cols = [
        col
        for col in fit.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(fit[col])
    ]
    fit_num = fit[numeric_cols].replace([np.inf, -np.inf], np.nan)
    valid_num = valid[numeric_cols].replace([np.inf, -np.inf], np.nan)
    medians = fit_num.median().fillna(0.0).to_numpy(dtype=np.float32)
    x_fit = fit_num.to_numpy(dtype=np.float32)
    x_valid = valid_num.to_numpy(dtype=np.float32)
    x_fit = np.where(np.isnan(x_fit), medians, x_fit)
    x_valid = np.where(np.isnan(x_valid), medians, x_valid)
    means = x_fit.mean(axis=0, dtype=np.float64).astype(np.float32)
    stds = x_fit.std(axis=0, dtype=np.float64).astype(np.float32)
    stds[stds < 1e-6] = 1.0
    return (x_fit - means) / stds, (x_valid - means) / stds, numeric_cols, means, stds


def make_hgb_matrix(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict]:
    # No season: a tree cannot meaningfully extrapolate 2019..2024 to 2025.
    cat_cols = BASE_CAT_COLS + ["count_state", "hand_matchup"]
    cat_maps = fit_category_maps(fit, cat_cols)
    fit_cat = encode_categories(fit, cat_maps).astype(np.float32)
    valid_cat = encode_categories(valid, cat_maps).astype(np.float32)
    excluded = {ID_COL, TARGET_COL, "season", *ENTITY_COLS, *cat_cols}
    x_fit_num, x_valid_num, numeric_cols, means, stds = prepare_numeric(fit, valid, excluded)
    x_fit = np.column_stack([fit_cat, x_fit_num]).astype(np.float32)
    x_valid = np.column_stack([valid_cat, x_valid_num]).astype(np.float32)
    state = {
        "cat_cols": cat_cols,
        "cat_maps": cat_maps,
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
    }
    return x_fit, x_valid, state


class TabularDataset(Dataset):
    def __init__(self, cats: np.ndarray, nums: np.ndarray, targets: np.ndarray | None):
        self.cats = torch.from_numpy(cats.astype(np.int64, copy=False))
        self.nums = torch.from_numpy(nums.astype(np.float32, copy=False))
        self.targets = None if targets is None else torch.from_numpy(targets.astype(np.float32))

    def __len__(self) -> int:
        return len(self.cats)

    def __getitem__(self, index: int):
        if self.targets is None:
            return self.cats[index], self.nums[index]
        return self.cats[index], self.nums[index], self.targets[index]


def embedding_dim(column: str, cardinality: int) -> int:
    # Pitcher gets the largest representation; batter is intentionally smaller.
    if column == "pitcher_id":
        return min(24, max(8, round(math.sqrt(cardinality))))
    if column == "batter_id":
        return min(12, max(4, round(math.sqrt(cardinality) / 2)))
    if column in {"pitcher_team_id", "batter_team_id"}:
        return 4
    return min(6, max(2, round(math.sqrt(cardinality))))


class PitcherEmbeddingMLP(nn.Module):
    def __init__(self, cat_columns: list[str], cardinalities: list[int], n_numeric: int):
        super().__init__()
        dims = [embedding_dim(c, n) for c, n in zip(cat_columns, cardinalities)]
        self.embeddings = nn.ModuleList(
            [nn.Embedding(n, dim, padding_idx=0) for n, dim in zip(cardinalities, dims)]
        )
        total = sum(dims) + n_numeric
        self.network = nn.Sequential(
            nn.Linear(total, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(192, 96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, cats: torch.Tensor, nums: torch.Tensor) -> torch.Tensor:
        embedded = [layer(cats[:, i]) for i, layer in enumerate(self.embeddings)]
        return self.network(torch.cat([*embedded, nums], dim=1)).squeeze(1)


@torch.no_grad()
def predict_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = []
    for batch in loader:
        cats, nums = batch[:2]
        logits = model(cats.to(device, non_blocking=True), nums.to(device, non_blocking=True))
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs)


def train_torch_model(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[np.ndarray, dict]:
    cat_cols = ENTITY_COLS + BASE_CAT_COLS + ["count_state", "hand_matchup"]
    cat_maps = fit_category_maps(fit, cat_cols)
    fit_cat = encode_categories(fit, cat_maps)
    valid_cat = encode_categories(valid, cat_maps)
    excluded = {ID_COL, TARGET_COL, "season", *cat_cols}
    fit_num, valid_num, numeric_cols, means, stds = prepare_numeric(fit, valid, excluded)
    y_fit = fit[TARGET_COL].to_numpy(dtype=np.float32)
    y_valid = valid[TARGET_COL].to_numpy(dtype=np.float32)

    train_ds = TabularDataset(fit_cat, fit_num, y_fit)
    valid_ds = TabularDataset(valid_cat, valid_num, None)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin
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
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_brier = float("inf")
    best_epoch = 0
    stale = 0
    checkpoint_path = output_dir / "embedding_mlp.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        started = time.time()
        for cats, nums, target in train_loader:
            cats = cats.to(device, non_blocking=True)
            nums = nums.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(cats, nums)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach()) * len(target)
            seen += len(target)

        pred = predict_torch(model, valid_loader, device)
        metrics = brier_metrics(y_valid, pred)
        scheduler.step(metrics["brier"])
        print(
            f"epoch={epoch:02d} loss={loss_sum/seen:.6f} "
            f"val_brier={metrics['brier']:.7f} seconds={time.time()-started:.1f}"
        )
        if metrics["brier"] < best_brier - 1e-7:
            best_brier = metrics["brier"]
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping")
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    pred = predict_torch(model, valid_loader, device)
    state = {
        "model_class": "PitcherEmbeddingMLP",
        "cat_cols": cat_cols,
        "cat_maps": cat_maps,
        "cardinalities": cardinalities,
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
        "best_epoch": best_epoch,
    }
    joblib.dump(state, output_dir / "embedding_preprocessor.joblib", compress=3)
    return pred, state


def best_convex_blend(y: np.ndarray, first: np.ndarray, second: np.ndarray):
    best = (float("inf"), 0.0, first)
    for weight_first in np.linspace(0.0, 1.0, 101):
        pred = weight_first * first + (1.0 - weight_first) * second
        brier = float(np.mean((pred - y) ** 2))
        if brier < best[0]:
            best = (brier, float(weight_first), pred)
    return best[1], best[2]


def main() -> None:
    args = parse_args()
    if args.skip_hgb and args.skip_torch:
        raise ValueError("At least one model must be enabled")
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}")
    print(f"output_dir={output_dir}")

    started = time.time()
    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    if args.sample_frac < 1.0:
        raw = (
            raw.groupby("season", group_keys=False)
            .sample(frac=args.sample_frac, random_state=SEED)
            .sort_index()
        )
    data = add_features(raw)
    del raw
    fit = data.loc[data["season"] < VALID_SEASON].reset_index(drop=True)
    valid = data.loc[data["season"] == VALID_SEASON].reset_index(drop=True)
    if fit.empty or valid.empty:
        raise ValueError("Expected seasons before 2024 for fit and season 2024 for validation")
    y_fit = fit[TARGET_COL].to_numpy(dtype=np.int8)
    y_valid = valid[TARGET_COL].to_numpy(dtype=np.int8)
    print(
        f"fit={len(fit):,} valid={len(valid):,} "
        f"fit_rate={y_fit.mean():.5f} valid_rate={y_valid.mean():.5f}"
    )

    results: dict[str, dict[str, float]] = {}
    predictions: dict[str, np.ndarray] = {}
    constant_pred = np.full(len(valid), y_fit.mean(), dtype=np.float64)
    results["train_rate_constant"] = brier_metrics(y_valid, constant_pred)
    print_metrics("train-rate", results["train_rate_constant"])

    if not args.skip_hgb:
        print("\n[HistGradientBoosting]")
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
        hgb.fit(x_fit, y_fit)
        predictions["hgb"] = hgb.predict_proba(x_valid)[:, 1]
        results["hgb"] = brier_metrics(y_valid, predictions["hgb"])
        print_metrics("HistGB", results["hgb"])
        joblib.dump({"model": hgb, "preprocessor": hgb_state}, output_dir / "hgb.joblib", compress=3)
        del x_fit, x_valid

    if not args.skip_torch:
        print("\n[Pitcher embedding MLP]")
        predictions["embedding_mlp"], _ = train_torch_model(fit, valid, args, output_dir)
        results["embedding_mlp"] = brier_metrics(y_valid, predictions["embedding_mlp"])
        print_metrics("Embedding MLP", results["embedding_mlp"])

    blend_weight = None
    if {"hgb", "embedding_mlp"}.issubset(predictions):
        blend_weight, predictions["blend"] = best_convex_blend(
            y_valid, predictions["embedding_mlp"], predictions["hgb"]
        )
        results["blend"] = brier_metrics(y_valid, predictions["blend"])
        print_metrics(f"Blend MLP={blend_weight:.2f}", results["blend"])

    pred_frame = pd.DataFrame({"row_id": valid[ID_COL], "target": y_valid, **predictions})
    pred_frame.to_csv(output_dir / "validation_predictions.csv", index=False)
    summary = {
        "fit_seasons": sorted(int(x) for x in fit["season"].unique()),
        "valid_season": VALID_SEASON,
        "fit_rows": len(fit),
        "valid_rows": len(valid),
        "sample_frac": args.sample_frac,
        "blend_embedding_weight": blend_weight,
        "metrics": results,
        "elapsed_seconds": time.time() - started,
        "note": "Blend weight is selected on 2024 and should be confirmed with additional forward folds.",
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved artifacts to {output_dir}")


if __name__ == "__main__":
    main()
