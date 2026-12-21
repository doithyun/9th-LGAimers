"""V13: reliability-gated DCN with 2022/2023/2024 forward OOF validation.

Every fold trains on seasons strictly earlier than its validation season.
The 2024 meta blend is fitted only on 2022/2023 OOF predictions.  No
validation/test row contributes a target statistic to its own features.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_initial import (
    ID_COL, SEED, TARGET_COL, brier_metrics, print_metrics,
    resolve_data_dir, seed_everything,
)
from train_forward_v2 import recency_weights
from train_rank_v3 import add_temporal_target_encodings
from train_rank_v3 import _aggregate_lookup
from train_rank_v10 import (
    V10_CAT_COLS, add_multi_horizon_encodings, add_v10_anchors,
    add_v10_row_features, build_inputs as build_v10_inputs,
    train_v10_model,
)
from train_rank_v11 import V11_ANCHOR, add_current_season_features, add_v11_anchor


FORWARD_SEASONS = (2022, 2023, 2024)
V13_CODE_VERSION = "v13_context_dcn_2"

# Stable player-independent context effects.  We store log-odds differences
# from the source-season prior, not absolute rates, so league-wide rate drift
# does not become a false signal.
V13_CONTEXT_SPECS = [
    ("hand_inning", ["pitcher_hand", "batter_hand", "inning_bucket"], 220.0),
    ("hand_base", ["pitcher_hand", "batter_hand", "base_state"], 240.0),
    ("count_inning", ["count_state", "inning_bucket"], 220.0),
    ("count_pressure", ["count_state", "pressure_bucket"], 220.0),
    ("count_outs", ["count_state", "outs_before"], 180.0),
    ("count_base", ["count_state", "base_state"], 250.0),
]


def add_v13_context_encodings(fit, valid, valid_season):
    fit = fit.copy()
    valid = valid.copy()
    fit_seasons = sorted(int(value) for value in fit["season"].unique())
    metadata = []
    for name, group_cols, smoothing in V13_CONTEXT_SPECS:
        delta_col = f"v13_ctx_{name}_logit_delta"
        count_col = f"v13_ctx_{name}_log_count"
        fit[delta_col] = np.float32(0.0)
        fit[count_col] = np.float32(0.0)
        for season in fit_seasons:
            destination = fit["season"].eq(season)
            source = fit.loc[fit["season"].lt(season), [*group_cols, TARGET_COL]]
            if source.empty:
                continue
            prior = float(source[TARGET_COL].mean())
            rate, counts = _aggregate_lookup(
                source, fit.loc[destination], group_cols, prior, smoothing
            )
            prior_logit = math.log(prior / (1.0 - prior))
            rate = np.clip(rate.astype(np.float64), 0.001, 0.999)
            fit.loc[destination, delta_col] = (
                np.log(rate / (1.0 - rate)) - prior_logit
            ).astype(np.float32)
            fit.loc[destination, count_col] = np.log1p(counts).astype(np.float32)

        source = fit[[*group_cols, TARGET_COL]]
        prior = float(source[TARGET_COL].mean())
        rate, counts = _aggregate_lookup(source, valid, group_cols, prior, smoothing)
        prior_logit = math.log(prior / (1.0 - prior))
        rate = np.clip(rate.astype(np.float64), 0.001, 0.999)
        valid[delta_col] = (
            np.log(rate / (1.0 - rate)) - prior_logit
        ).astype(np.float32)
        valid[count_col] = np.log1p(counts).astype(np.float32)
        coverage = float(np.mean(counts > 0))
        metadata.append({
            "name": name, "group_cols": group_cols,
            "smoothing": smoothing, "valid_coverage": coverage,
        })
        print(f"V13 context {valid_season} {name:16s} coverage={coverage:.4f}")
    return fit, valid, metadata


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("baseball_artifacts_v13"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--baseline-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--brier-loss-weight", type=float, default=0.40)
    parser.add_argument("--recency-decay", type=float, default=0.50)
    parser.add_argument("--min-season-weight", type=float, default=0.10)
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--previous-v11", type=Path, default=None)
    parser.add_argument(
        "--folds", type=str, default="2022,2023,2024",
        help="Comma-separated folds to train. Existing other fold CSVs are reused for meta.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip a requested fold when v13_fold_<season>_predictions.csv already exists.",
    )
    return parser.parse_args()


class V13Dataset(Dataset):
    def __init__(
        self, cats, nums, anchor, career_gate, season_gate,
        targets=None, weights=None,
    ):
        self.cats = torch.from_numpy(cats.astype(np.int64, copy=False))
        self.nums = torch.from_numpy(nums.astype(np.float32, copy=False))
        self.anchor = torch.from_numpy(anchor.astype(np.float32, copy=False))
        self.career_gate = torch.from_numpy(career_gate.astype(np.float32, copy=False))
        self.season_gate = torch.from_numpy(season_gate.astype(np.float32, copy=False))
        self.targets = None if targets is None else torch.from_numpy(targets.astype(np.float32))
        self.weights = None if weights is None else torch.from_numpy(weights.astype(np.float32))

    def __len__(self):
        return len(self.cats)

    def __getitem__(self, index):
        values = (
            self.cats[index], self.nums[index], self.anchor[index],
            self.career_gate[index], self.season_gate[index],
        )
        if self.targets is None:
            return values
        return (*values, self.targets[index], self.weights[index])


class LowRankCrossLayer(nn.Module):
    def __init__(self, width: int, rank: int = 32):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x0, x):
        interaction = self.up(torch.tanh(self.down(x)))
        return x + x0 * interaction + self.bias


class ReliabilityGatedDCN(nn.Module):
    """Anchor residual model with global, career-ID and current-season branches."""

    def __init__(self, cat_cols, cardinalities, numeric_cols, embedding_dim=10):
        super().__init__()
        n_numeric = len(numeric_cols)
        self.cat_cols = cat_cols
        self.pitcher_index = cat_cols.index("pitcher_id")
        self.batter_index = cat_cols.index("batter_id")
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, embedding_dim, padding_idx=0)
            for cardinality in cardinalities
        ])
        self.global_indices = [
            index for index, column in enumerate(cat_cols)
            if column not in {"pitcher_id", "batter_id"}
        ]
        # The global branch deliberately cannot memorize player histories.
        # It learns transferable count/base/inning/score/hand effects for rookies.
        entity_tokens = (
            "pitcher", "batter", "asof_", "te_", "current_season_",
            "recent_", "success_form", "middle_form",
        )
        global_numeric_indices = [
            index for index, column in enumerate(numeric_cols)
            if not any(token in column for token in entity_tokens)
        ]
        # The season branch sees only time-local state and short-window signals.
        season_tokens = (
            "current_season_", "recent_", "success_form", "middle_form",
            "_last1_", "_last2_", "form_range", "form_acceleration",
        )
        season_numeric_indices = [
            index for index, column in enumerate(numeric_cols)
            if any(token in column for token in season_tokens)
        ]
        if not global_numeric_indices or not season_numeric_indices:
            raise ValueError("V13 numeric feature routing produced an empty branch")
        self.register_buffer(
            "global_numeric_indices",
            torch.tensor(global_numeric_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "season_numeric_indices",
            torch.tensor(season_numeric_indices, dtype=torch.long),
            persistent=False,
        )
        full_width = len(cat_cols) * embedding_dim + n_numeric
        global_width = len(self.global_indices) * embedding_dim + len(global_numeric_indices)
        season_width = len(season_numeric_indices)

        self.cross_layers = nn.ModuleList([
            LowRankCrossLayer(full_width, 32),
            LowRankCrossLayer(full_width, 32),
        ])
        self.cross_head = nn.Sequential(
            nn.LayerNorm(full_width), nn.Linear(full_width, 128), nn.SiLU(),
            nn.Dropout(0.18), nn.Linear(128, 1),
        )
        self.global_head = nn.Sequential(
            nn.Linear(global_width, 192), nn.BatchNorm1d(192), nn.SiLU(),
            nn.Dropout(0.14), nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1),
        )
        self.season_head = nn.Sequential(
            nn.Linear(season_width, 160), nn.BatchNorm1d(160), nn.SiLU(),
            nn.Dropout(0.12), nn.Linear(160, 48), nn.SiLU(), nn.Linear(48, 1),
        )
        self.global_scale = nn.Parameter(torch.tensor(0.08))
        self.career_scale = nn.Parameter(torch.tensor(0.08))
        self.season_scale = nn.Parameter(torch.tensor(0.08))
        for head in (self.cross_head, self.global_head, self.season_head):
            final = head[-1]
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    def forward(self, cats, nums, anchor, career_gate, season_gate):
        fields = [embedding(cats[:, i]) for i, embedding in enumerate(self.embeddings)]

        # Rare-pitcher dropout prevents a handful of rows from creating an
        # overconfident ID residual. Veteran embeddings are retained more often.
        if self.training:
            keep_probability = (0.35 + 0.65 * career_gate).clamp(0.35, 1.0)
            keep = torch.bernoulli(keep_probability).div(keep_probability)
            fields[self.pitcher_index] = fields[self.pitcher_index] * keep.unsqueeze(1)

        flat = torch.cat([*fields, nums], dim=1)
        crossed = flat
        for layer in self.cross_layers:
            crossed = layer(flat, crossed)
        career_delta = self.cross_head(crossed).squeeze(1)
        global_numbers = nums.index_select(1, self.global_numeric_indices)
        season_numbers = nums.index_select(1, self.season_numeric_indices)
        global_input = torch.cat(
            [*[fields[i] for i in self.global_indices], global_numbers], dim=1
        )
        global_delta = self.global_head(global_input).squeeze(1)
        season_delta = self.season_head(season_numbers).squeeze(1)
        return (
            anchor
            + self.global_scale * global_delta
            + career_gate * self.career_scale * career_delta
            + season_gate * self.season_scale * season_delta
        )


def add_medians(state, frame):
    numeric = frame[state["numeric_cols"]].replace([np.inf, -np.inf], np.nan)
    state["numeric_medians"] = numeric.median().fillna(0).to_numpy(np.float32)
    return state


def season_gate(frame):
    n = pd.to_numeric(
        frame["current_season_pitcher_n"], errors="coerce"
    ).fillna(0).clip(lower=0).to_numpy(np.float32)
    return (n / (n + 80.0)).astype(np.float32)


@torch.no_grad()
def predict_v13(model, loader, device):
    model.eval()
    output = []
    for cats, nums, anchor, career_gate, current_gate in loader:
        logits = model(
            cats.to(device, non_blocking=True),
            nums.to(device, non_blocking=True),
            anchor.to(device, non_blocking=True),
            career_gate.to(device, non_blocking=True),
            current_gate.to(device, non_blocking=True),
        )
        output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def train_v13_model(fit, valid, sample_weight, seed, label, args, output_dir):
    seed_everything(seed)
    state, fit_inputs, valid_inputs = build_v10_inputs(fit, valid, V11_ANCHOR)
    add_medians(state, fit)
    fit_cats, fit_nums, fit_anchor, fit_career_gate = fit_inputs
    valid_cats, valid_nums, valid_anchor, valid_career_gate = valid_inputs
    fit_season_gate = season_gate(fit)
    valid_season_gate = season_gate(valid)
    train_ds = V13Dataset(
        fit_cats, fit_nums, fit_anchor, fit_career_gate, fit_season_gate,
        fit[TARGET_COL].to_numpy(np.float32), sample_weight,
    )
    valid_ds = V13Dataset(
        valid_cats, valid_nums, valid_anchor, valid_career_gate, valid_season_gate,
    )
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=0, pin_memory=pin
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReliabilityGatedDCN(
        V10_CAT_COLS, state["cardinalities"], state["numeric_cols"]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    brier_weight = float(np.clip(args.brier_loss_weight, 0, 1))
    checkpoint = output_dir / f"v13_{label}.pt"
    best_brier, best_epoch, stale = float("inf"), 0, 0
    y_valid = valid[TARGET_COL].to_numpy(np.float32)

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        started = time.time()
        for cats, nums, anchor, career_gate, current_gate, target, weight in train_loader:
            cats, nums = cats.to(device), nums.to(device)
            anchor, career_gate = anchor.to(device), career_gate.to(device)
            current_gate = current_gate.to(device)
            target, weight = target.to(device), weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(cats, nums, anchor, career_gate, current_gate)
                probability = torch.sigmoid(logits)
                losses = (
                    (1.0 - brier_weight) * criterion(logits, target)
                    + brier_weight * 4.0 * (probability - target).square()
                    + 2e-5 * (logits - anchor).square()
                )
                loss = (losses * weight).sum() / weight.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float((losses.detach() * weight).sum())
            weight_sum += float(weight.sum())

        prediction = predict_v13(model, valid_loader, device)
        metric = brier_metrics(y_valid, prediction)
        scheduler.step(metric["brier"])
        print(
            f"{label} epoch={epoch:02d} loss={loss_sum/weight_sum:.6f} "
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
    prediction = predict_v13(model, valid_loader, device)
    state.update({"best_epoch": best_epoch, "seed": seed, "label": label})
    joblib.dump(state, output_dir / f"v13_{label}_preprocessor.joblib", compress=3)
    return prediction


def weighted_simplex(y, matrix, sample_weight, step=0.02):
    """Deterministic three-model simplex search for anchor/baseline/V13."""
    best = (float("inf"), None)
    for first in np.arange(0.0, 1.0 + step / 2, step):
        for second in np.arange(0.0, 1.0 - first + step / 2, step):
            third = 1.0 - first - second
            if third < -1e-9:
                continue
            weights = np.array([first, second, max(0.0, third)], dtype=np.float64)
            prediction = matrix @ weights
            loss = float(np.average((prediction - y) ** 2, weights=sample_weight))
            if loss < best[0]:
                best = (loss, weights)
    return best[1] / best[1].sum()


def previous_v11_prediction(path, frame):
    previous = pd.read_csv(path)
    required = {"previous_base", "state_features", "season_anchor"}
    if not required.issubset(previous.columns):
        raise ValueError(f"V11 CSV lacks columns: {sorted(required - set(previous.columns))}")
    previous["v11_fixed"] = (
        0.50 * previous["previous_base"]
        + 0.15 * previous["state_features"]
        + 0.35 * previous["season_anchor"]
    )
    merged = frame[[ID_COL]].merge(
        previous[[ID_COL, "v11_fixed"]], on=ID_COL, how="left", validate="one_to_one"
    )
    if merged["v11_fixed"].isna().any():
        raise RuntimeError("V11 predictions do not cover the 2024 validation rows")
    return merged["v11_fixed"].to_numpy(np.float64)


def main():
    args = parse_args()
    requested_folds = tuple(
        int(value.strip()) for value in args.folds.split(",") if value.strip()
    )
    invalid_folds = sorted(set(requested_folds) - set(FORWARD_SEASONS))
    if invalid_folds:
        raise ValueError(f"Unsupported folds: {invalid_folds}; allowed={FORWARD_SEASONS}")
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}\noutput_dir={output_dir}")
    print(
        f"V13 forward seasons={FORWARD_SEASONS} requested={requested_folds} "
        f"resume={args.resume}"
    )

    fold_paths = {
        season: output_dir / f"v13_fold_{season}_predictions.csv"
        for season in FORWARD_SEASONS
    }
    folds_to_train = [
        season for season in requested_folds
        if not (args.resume and fold_paths[season].exists())
    ]
    data = None
    if folds_to_train:
        raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
        if args.sample_frac < 1.0:
            raw = (
                raw.groupby("season", group_keys=False)
                .sample(frac=args.sample_frac, random_state=SEED)
                .sort_index()
            )
        current = add_current_season_features(raw)
        data = add_v10_row_features(current)
        del raw, current

    fold_outputs, fold_metrics, context_metadata_by_fold = [], {}, {}
    for fold_index, valid_season in enumerate(requested_folds):
        if args.resume and fold_paths[valid_season].exists():
            print(f"\nResume: reuse {fold_paths[valid_season]}")
            resumed = pd.read_csv(fold_paths[valid_season])
            if (
                "model_version" not in resumed
                or not resumed["model_version"].eq(V13_CODE_VERSION).all()
                or "sample_frac" not in resumed
                or not np.allclose(
                resumed["sample_frac"].to_numpy(float), args.sample_frac
                )
            ):
                raise RuntimeError(
                    f"Resume fold {valid_season} belongs to a different V13 code/sample version"
                )
            fold_outputs.append(resumed)
            continue
        print(f"\n================ V13 valid_{valid_season} ================")
        if data is None:
            raise RuntimeError("Training data were not initialized for a missing fold")
        fit_raw = data.loc[data["season"].lt(valid_season)].reset_index(drop=True)
        valid_raw = data.loc[data["season"].eq(valid_season)].reset_index(drop=True)
        fit, valid, _ = add_temporal_target_encodings(fit_raw, valid_raw, valid_season)
        del fit_raw, valid_raw
        fit, valid, _ = add_multi_horizon_encodings(fit, valid, valid_season)
        fit, valid, context_metadata = add_v13_context_encodings(
            fit, valid, valid_season
        )
        context_metadata_by_fold[str(valid_season)] = context_metadata
        add_v10_anchors(fit, valid)
        add_v11_anchor(fit, valid)
        sample_weight = recency_weights(
            fit["season"].to_numpy(), valid_season - 1,
            args.recency_decay, args.min_season_weight,
        )
        y = valid[TARGET_COL].to_numpy(np.float32)
        anchor = valid[V11_ANCHOR].to_numpy(np.float64)
        print(
            f"fit={len(fit):,} valid={len(valid):,} "
            f"weighted_rate={np.average(fit[TARGET_COL], weights=sample_weight):.5f} "
            f"valid_rate={y.mean():.5f}"
        )

        baseline_args = argparse.Namespace(**vars(args))
        baseline_args.epochs = args.baseline_epochs
        baseline = train_v10_model(
            fit, valid, sample_weight, V11_ANCHOR,
            5000 + valid_season, f"baseline_{valid_season}",
            baseline_args, output_dir, file_prefix="v13",
        )
        v13 = train_v13_model(
            fit, valid, sample_weight, 9000 + valid_season,
            f"dcn_{valid_season}", args, output_dir,
        )
        fold_metrics[str(valid_season)] = {
            "anchor": brier_metrics(y, anchor),
            "baseline": brier_metrics(y, baseline),
            "v13_dcn": brier_metrics(y, v13),
            "correlation_baseline_v13": float(np.corrcoef(baseline, v13)[0, 1]),
        }
        print_metrics("V11 anchor", fold_metrics[str(valid_season)]["anchor"])
        print_metrics("fold baseline", fold_metrics[str(valid_season)]["baseline"])
        print_metrics("V13 DCN", fold_metrics[str(valid_season)]["v13_dcn"])
        print(
            f"correlation baseline/V13="
            f"{fold_metrics[str(valid_season)]['correlation_baseline_v13']:.5f}"
        )
        fold_output = pd.DataFrame({
            ID_COL: valid[ID_COL].to_numpy(),
            "season": valid_season,
            "model_version": V13_CODE_VERSION,
            "sample_frac": float(args.sample_frac),
            "target": y,
            "game_month": valid["game_month"].to_numpy(),
            "asof_pitcher_n": pd.to_numeric(
                valid["asof_pitcher_n"], errors="coerce"
            ).fillna(0).to_numpy(np.float32),
            "current_season_pitcher_n": pd.to_numeric(
                valid["current_season_pitcher_n"], errors="coerce"
            ).fillna(0).to_numpy(np.float32),
            "anchor": anchor,
            "baseline": baseline,
            "v13_dcn": v13,
        })
        fold_output.to_csv(fold_paths[valid_season], index=False)
        print(f"Saved fold immediately: {fold_paths[valid_season]}")
        fold_outputs.append(fold_output)
        del fit, valid
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Include fold files produced by earlier invocations, even when those folds
    # were not requested in the current command.
    loaded_seasons = {
        int(frame["season"].iloc[0]) for frame in fold_outputs if len(frame)
    }
    for season in FORWARD_SEASONS:
        if season not in loaded_seasons and fold_paths[season].exists():
            persisted = pd.read_csv(fold_paths[season])
            if (
                "model_version" not in persisted
                or not persisted["model_version"].eq(V13_CODE_VERSION).all()
                or "sample_frac" not in persisted
                or not np.allclose(
                persisted["sample_frac"].to_numpy(float), args.sample_frac
                )
            ):
                raise RuntimeError(
                    f"Persisted fold {season} belongs to a different V13 code/sample version"
                )
            fold_outputs.append(persisted)
            loaded_seasons.add(season)
    missing = [season for season in FORWARD_SEASONS if season not in loaded_seasons]
    if missing:
        print(
            f"\nFold training saved successfully. Meta analysis waits for missing folds={missing}. "
            "Run the script again with those --folds and --resume."
        )
        return

    oof = pd.concat(fold_outputs, ignore_index=True).sort_values(
        ["season", ID_COL]
    ).reset_index(drop=True)
    # Rebuild metrics from persisted predictions so resumed runs have a complete
    # and authoritative three-fold summary.
    fold_metrics = {}
    for season in FORWARD_SEASONS:
        block = oof.loc[oof["season"].eq(season)]
        block_y = block["target"].to_numpy(np.float64)
        block_baseline = block["baseline"].to_numpy(np.float64)
        block_v13 = block["v13_dcn"].to_numpy(np.float64)
        fold_metrics[str(season)] = {
            "anchor": brier_metrics(block_y, block["anchor"].to_numpy(np.float64)),
            "baseline": brier_metrics(block_y, block_baseline),
            "v13_dcn": brier_metrics(block_y, block_v13),
            "correlation_baseline_v13": float(
                np.corrcoef(block_baseline, block_v13)[0, 1]
            ),
        }
    meta_train = oof["season"].isin([2022, 2023]).to_numpy()
    meta_valid = oof["season"].eq(2024).to_numpy()
    matrix = oof[["anchor", "baseline", "v13_dcn"]].to_numpy(np.float64)
    y_all = oof["target"].to_numpy(np.float64)
    meta_recency = np.where(oof.loc[meta_train, "season"].to_numpy() == 2023, 1.0, 0.35)
    honest_weights = weighted_simplex(
        y_all[meta_train], matrix[meta_train], meta_recency, step=0.02
    )
    honest_prediction = matrix @ honest_weights
    final_recency = np.power(0.35, 2024 - oof["season"].to_numpy(np.int64))
    final_weights = weighted_simplex(y_all, matrix, final_recency, step=0.02)
    final_oof_prediction = matrix @ final_weights

    print("\n================ V13 honest meta ================")
    print(
        f"honest weights fitted on 2022/2023: "
        f"anchor={honest_weights[0]:.2f} baseline={honest_weights[1]:.2f} "
        f"v13={honest_weights[2]:.2f}"
    )
    honest_2024 = brier_metrics(y_all[meta_valid], honest_prediction[meta_valid])
    print_metrics("honest meta 2024", honest_2024)
    early_2024 = meta_valid & oof["game_month"].le(8).to_numpy()
    late_2024 = meta_valid & oof["game_month"].gt(8).to_numpy()
    honest_2024_early = brier_metrics(
        y_all[early_2024], honest_prediction[early_2024]
    )
    honest_2024_late = brier_metrics(
        y_all[late_2024], honest_prediction[late_2024]
    )
    print_metrics("honest meta <=Aug", honest_2024_early)
    print_metrics("honest meta >Aug", honest_2024_late)
    print(
        f"final weights fitted on all OOF: anchor={final_weights[0]:.2f} "
        f"baseline={final_weights[1]:.2f} v13={final_weights[2]:.2f}"
    )
    print_metrics("all OOF meta", brier_metrics(y_all, final_oof_prediction))
    oof["honest_meta"] = honest_prediction
    oof["final_oof_meta"] = final_oof_prediction

    previous_comparison = {}
    if args.previous_v11 is not None and args.previous_v11.exists():
        rows_2024 = oof.loc[meta_valid].reset_index(drop=True)
        previous = previous_v11_prediction(args.previous_v11, rows_2024)
        previous_calibrated = 1.0 / (
            1.0 + np.exp(-(
                0.9027 * np.log(
                    np.clip(previous, 1e-5, 1 - 1e-5)
                    / (1.0 - np.clip(previous, 1e-5, 1 - 1e-5))
                ) - 0.0256
            ))
        )
        y_2024 = rows_2024["target"].to_numpy(np.float64)
        honest = rows_2024["honest_meta"].to_numpy(np.float64)
        late_mask = rows_2024["game_month"].gt(8).to_numpy()
        print("\n[V13 diagnostic blends with current V11C]")
        previous_comparison["v11c"] = brier_metrics(y_2024, previous_calibrated)
        previous_comparison["v11c_late"] = brier_metrics(
            y_2024[late_mask], previous_calibrated[late_mask]
        )
        print_metrics("V11C", previous_comparison["v11c"])
        print_metrics("V11C late", previous_comparison["v11c_late"])
        for weight in (0.10, 0.20, 0.30, 0.40):
            prediction = (1.0 - weight) * previous_calibrated + weight * honest
            name = f"v11c_v13_{int(weight*100)}"
            previous_comparison[name] = brier_metrics(y_2024, prediction)
            previous_comparison[f"{name}_late"] = brier_metrics(
                y_2024[late_mask], prediction[late_mask]
            )
            print_metrics(name, previous_comparison[name])
            print_metrics(f"{name} late", previous_comparison[f"{name}_late"])
        print(f"correlation V11C/honest={np.corrcoef(previous_calibrated, honest)[0,1]:.5f}")

    oof.to_csv(output_dir / "v13_oof_predictions.csv", index=False)
    summary = {
        "forward_seasons": list(FORWARD_SEASONS),
        "time_safety": "each fold uses target history strictly before validation season",
        "honest_meta_train_seasons": [2022, 2023],
        "honest_meta_valid_season": 2024,
        "honest_weights": honest_weights.tolist(),
        "final_oof_weights": final_weights.tolist(),
        "honest_2024": honest_2024,
        "honest_2024_early": honest_2024_early,
        "honest_2024_late": honest_2024_late,
        "fold_metrics": fold_metrics,
        "context_metadata_by_fold": context_metadata_by_fold,
        "previous_v11_comparison": previous_comparison,
    }
    with (output_dir / "metrics_v13.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved V13 artifacts to {output_dir}")


if __name__ == "__main__":
    main()
