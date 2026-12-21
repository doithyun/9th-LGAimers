"""V5 offline ranking experiment: anchored DeepFM mixture-of-experts.

The model starts from a smoothed pre-pitch pitcher control probability and learns
only residual adjustments. A global context expert is always active; an ID/FM
expert is gated by pitcher-history reliability, so cold-start players fall back
to shared league patterns. All temporal target encodings use prior seasons only.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from torch import nn
from torch.utils.data import DataLoader, Dataset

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
from train_forward_v2 import recency_weights, train_weighted_embedding
from train_rank_v3 import add_temporal_target_encodings, add_v3_row_features


CAT_COLS = ENTITY_COLS + BASE_CAT_COLS + [
    "count_state",
    "hand_matchup",
    "inning_bucket",
    "pitcher_sample_bucket",
    "batter_sample_bucket",
]
ANCHOR_COL = "smooth_asof_pitcher_success_rate_500"
GATE_COL = "reliability_asof_pitcher_n_500"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("baseball/artifacts_v5"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=7e-4)
    parser.add_argument("--weight-decay", type=float, default=8e-5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--recency-decay", type=float, default=0.50)
    parser.add_argument("--min-season-weight", type=float, default=0.12)
    parser.add_argument("--seeds", type=str, default="42,137")
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--skip-baseline", action="store_true")
    return parser.parse_args()


class AnchoredDataset(Dataset):
    def __init__(
        self,
        cats: np.ndarray,
        nums: np.ndarray,
        anchors: np.ndarray,
        gates: np.ndarray,
        targets: np.ndarray | None = None,
        weights: np.ndarray | None = None,
    ):
        self.cats = torch.from_numpy(cats.astype(np.int64, copy=False))
        self.nums = torch.from_numpy(nums.astype(np.float32, copy=False))
        self.anchors = torch.from_numpy(anchors.astype(np.float32, copy=False))
        self.gates = torch.from_numpy(gates.astype(np.float32, copy=False))
        self.targets = None if targets is None else torch.from_numpy(targets.astype(np.float32))
        self.weights = None if weights is None else torch.from_numpy(weights.astype(np.float32))

    def __len__(self) -> int:
        return len(self.cats)

    def __getitem__(self, index: int):
        base = (self.cats[index], self.nums[index], self.anchors[index], self.gates[index])
        if self.targets is None:
            return base
        return (*base, self.targets[index], self.weights[index])


class AnchoredDeepFMMoE(nn.Module):
    def __init__(
        self,
        cat_cols: list[str],
        cardinalities: list[int],
        n_numeric: int,
        embedding_dim: int = 12,
    ):
        super().__init__()
        self.cat_cols = cat_cols
        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, embedding_dim, padding_idx=0) for cardinality in cardinalities]
        )
        self.linear_embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, 1, padding_idx=0) for cardinality in cardinalities]
        )
        self.global_indices = [
            i for i, col in enumerate(cat_cols) if col not in {"pitcher_id", "batter_id"}
        ]
        global_width = len(self.global_indices) * embedding_dim + n_numeric
        full_width = len(cat_cols) * embedding_dim + n_numeric
        self.global_expert = nn.Sequential(
            nn.Linear(global_width, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.id_expert = nn.Sequential(
            nn.Linear(full_width, 192),
            nn.BatchNorm1d(192),
            nn.SiLU(),
            nn.Dropout(0.22),
            nn.Linear(192, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.fm_scale = nn.Parameter(torch.tensor(0.02))
        self.linear_scale = nn.Parameter(torch.tensor(0.02))
        self.global_scale = nn.Parameter(torch.tensor(0.10))
        self.id_scale = nn.Parameter(torch.tensor(0.10))
        # Begin near the anchored probability and learn conservative residuals.
        nn.init.zeros_(self.global_expert[-1].weight)
        nn.init.zeros_(self.global_expert[-1].bias)
        nn.init.zeros_(self.id_expert[-1].weight)
        nn.init.zeros_(self.id_expert[-1].bias)

    def forward(
        self,
        cats: torch.Tensor,
        nums: torch.Tensor,
        anchor_logit: torch.Tensor,
        reliability: torch.Tensor,
    ) -> torch.Tensor:
        fields = [layer(cats[:, i]) for i, layer in enumerate(self.embeddings)]
        stacked = torch.stack(fields, dim=1)
        flat_all = stacked.flatten(1)
        flat_global = torch.cat([fields[i] for i in self.global_indices], dim=1)
        global_delta = self.global_expert(torch.cat([flat_global, nums], dim=1)).squeeze(1)
        id_delta = self.id_expert(torch.cat([flat_all, nums], dim=1)).squeeze(1)

        summed = stacked.sum(dim=1)
        fm_vector = 0.5 * (summed.square() - stacked.square().sum(dim=1))
        fm_term = fm_vector.sum(dim=1) / math.sqrt(stacked.shape[2])
        linear_term = torch.stack(
            [layer(cats[:, i]).squeeze(1) for i, layer in enumerate(self.linear_embeddings)], dim=1
        ).sum(dim=1)
        id_residual = self.id_scale * id_delta + self.fm_scale * fm_term + self.linear_scale * linear_term
        return anchor_logit + self.global_scale * global_delta + reliability * id_residual


def build_inputs(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
) -> tuple[dict, tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    cat_maps = fit_category_maps(fit, CAT_COLS)
    fit_cats = encode_categories(fit, cat_maps)
    valid_cats = encode_categories(valid, cat_maps)
    excluded = {ID_COL, TARGET_COL, "season", ANCHOR_COL, GATE_COL, *CAT_COLS}
    fit_nums, valid_nums, numeric_cols, means, stds = prepare_numeric(fit, valid, excluded)

    def anchor_gate(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        probability = np.clip(frame[ANCHOR_COL].to_numpy(dtype=np.float32), 0.03, 0.97)
        anchor = np.log(probability / (1.0 - probability)).astype(np.float32)
        gate = np.clip(frame[GATE_COL].to_numpy(dtype=np.float32), 0.0, 1.0)
        return anchor, gate

    fit_anchor, fit_gate = anchor_gate(fit)
    valid_anchor, valid_gate = anchor_gate(valid)
    state = {
        "cat_cols": CAT_COLS,
        "cat_maps": cat_maps,
        "cardinalities": [len(cat_maps[c]) + 1 for c in CAT_COLS],
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
        "anchor_col": ANCHOR_COL,
        "gate_col": GATE_COL,
    }
    return state, (fit_cats, fit_nums, fit_anchor, fit_gate), (
        valid_cats,
        valid_nums,
        valid_anchor,
        valid_gate,
    )


@torch.no_grad()
def predict_anchored(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    output = []
    for cats, nums, anchor, gate in loader:
        logits = model(
            cats.to(device, non_blocking=True),
            nums.to(device, non_blocking=True),
            anchor.to(device, non_blocking=True),
            gate.to(device, non_blocking=True),
        )
        output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output)


def train_anchored(
    fit: pd.DataFrame,
    valid: pd.DataFrame,
    sample_weight: np.ndarray,
    seed: int,
    args: argparse.Namespace,
    output_dir: Path,
) -> np.ndarray:
    seed_everything(seed)
    state, fit_inputs, valid_inputs = build_inputs(fit, valid)
    y_fit = fit[TARGET_COL].to_numpy(dtype=np.float32)
    y_valid = valid[TARGET_COL].to_numpy(dtype=np.float32)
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
        CAT_COLS, state["cardinalities"], len(state["numeric_cols"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint = output_dir / f"v5_anchored_seed_{seed}.pt"
    best_brier, best_epoch, stale = float("inf"), 0, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        started = time.time()
        for cats, nums, anchor, gate, target, weight in train_loader:
            cats, nums = cats.to(device), nums.to(device)
            anchor, gate = anchor.to(device), gate.to(device)
            target, weight = target.to(device), weight.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(cats, nums, anchor, gate)
                losses = criterion(logits, target)
                # Small residual penalty discourages unstable player memorization.
                penalty = 2e-5 * (logits - anchor).square()
                loss = ((losses + penalty) * weight).sum() / weight.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float((losses.detach() * weight).sum())
            weight_sum += float(weight.sum())

        pred = predict_anchored(model, valid_loader, device)
        metrics = brier_metrics(y_valid, pred)
        scheduler.step(metrics["brier"])
        print(
            f"anchored seed={seed} epoch={epoch:02d} loss={loss_sum/weight_sum:.6f} "
            f"val_brier={metrics['brier']:.7f} seconds={time.time()-started:.1f}"
        )
        if metrics["brier"] < best_brier - 1e-7:
            best_brier, best_epoch, stale = metrics["brier"], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"anchored seed={seed}: early stopping")
                break

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    pred = predict_anchored(model, valid_loader, device)
    state["best_epoch"] = best_epoch
    state["seed"] = seed
    joblib.dump(state, output_dir / f"v5_anchored_seed_{seed}_preprocessor.joblib", compress=3)
    return pred


def fit_simplex(y: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    n_models = matrix.shape[1]

    def objective(weights: np.ndarray) -> float:
        return float(np.mean((matrix @ weights - y) ** 2))

    result = minimize(
        objective,
        np.full(n_models, 1.0 / n_models),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.clip(result.x, 0.0, 1.0)
    return weights / weights.sum()


def main() -> None:
    args = parse_args()
    seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"data_dir={data_dir}")
    print(f"output_dir={output_dir}")
    print(f"V5 anchored seeds={seeds}")

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    if args.sample_frac < 1.0:
        raw = (
            raw.groupby("season", group_keys=False)
            .sample(frac=args.sample_frac, random_state=SEED)
            .sort_index()
        )
    data = add_v3_row_features(add_features(raw))
    del raw
    fit_raw = data.loc[data["season"] < 2024].reset_index(drop=True)
    valid_raw = data.loc[data["season"] == 2024].reset_index(drop=True)
    fit, valid, _ = add_temporal_target_encodings(fit_raw, valid_raw, 2024)
    y_fit = fit[TARGET_COL].to_numpy(dtype=np.float32)
    y_valid = valid[TARGET_COL].to_numpy(dtype=np.float32)
    weights = recency_weights(
        fit["season"].to_numpy(), 2023, args.recency_decay, args.min_season_weight
    )
    print(
        f"fit={len(fit):,} weighted_rate={np.average(y_fit, weights=weights):.5f} "
        f"valid={len(valid):,} rate={y_valid.mean():.5f}"
    )

    names, predictions, metrics = [], [], {}
    if not args.skip_baseline:
        print("\n[V3-compatible baseline MLP]")
        seed_everything(SEED)
        baseline = train_weighted_embedding(
            fit, valid, weights, args, output_dir, "v5_baseline"
        )
        names.append("baseline_mlp")
        predictions.append(baseline)
        metrics["baseline_mlp"] = brier_metrics(y_valid, baseline)
        print_metrics("baseline MLP", metrics["baseline_mlp"])

    for seed in seeds:
        print(f"\n[Anchored DeepFM-MoE seed={seed}]")
        pred = train_anchored(fit, valid, weights, seed, args, output_dir)
        name = f"anchored_{seed}"
        names.append(name)
        predictions.append(pred)
        metrics[name] = brier_metrics(y_valid, pred)
        print_metrics(name, metrics[name])

    matrix = np.column_stack(predictions)
    equal = matrix.mean(axis=1)
    tuned_weights = fit_simplex(y_valid, matrix)
    tuned = matrix @ tuned_weights
    metrics["equal_ensemble"] = brier_metrics(y_valid, equal)
    metrics["diagnostic_tuned_ensemble"] = brier_metrics(y_valid, tuned)
    print("\n[V5 ensemble]")
    print(f"models={names}")
    print(f"diagnostic_weights={dict(zip(names, tuned_weights.round(4)))}")
    print_metrics("equal ensemble", metrics["equal_ensemble"])
    print_metrics("tuned diagnostic", metrics["diagnostic_tuned_ensemble"])

    output = pd.DataFrame({ID_COL: valid[ID_COL], "target": y_valid})
    for index, name in enumerate(names):
        output[name] = matrix[:, index]
    output["equal_ensemble"] = equal
    output["diagnostic_tuned_ensemble"] = tuned
    output.to_csv(output_dir / "v5_validation_predictions.csv", index=False)
    summary = {
        "fit_seasons": sorted(int(x) for x in fit["season"].unique()),
        "valid_season": 2024,
        "recency_decay": args.recency_decay,
        "min_season_weight": args.min_season_weight,
        "model_names": names,
        "diagnostic_weights_warning": "Weights were fitted on the same 2024 validation rows.",
        "diagnostic_weights": tuned_weights.tolist(),
        "metrics": metrics,
    }
    with (output_dir / "metrics_v5.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved V5 artifacts to {output_dir}")


if __name__ == "__main__":
    main()
