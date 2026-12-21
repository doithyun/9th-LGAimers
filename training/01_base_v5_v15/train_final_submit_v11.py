"""Train the fixed V5/V10/V11 ensemble on 2019-2024 and create submit.zip."""

from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from submission_script_v11 import apply_current_season_features
from train_forward_v2 import WeightedTabularDataset, recency_weights
from train_initial import (
    ID_COL,
    SEED,
    TARGET_COL,
    PitcherEmbeddingMLP,
    add_features,
    encode_categories,
    fit_category_maps,
    prepare_numeric,
    resolve_data_dir,
    seed_everything,
)
from train_rank_v3 import TE_SPECS, add_temporal_target_encodings, add_v3_row_features
from train_rank_v5 import (
    CAT_COLS as V5_CAT_COLS,
    AnchoredDataset,
    AnchoredDeepFMMoE,
    build_inputs as build_v5_inputs,
)
from train_rank_v10 import (
    CAREER_ANCHOR,
    GATE_COL,
    HORIZON_TE_SPECS,
    STATE_ANCHOR,
    V10_CAT_COLS,
    add_multi_horizon_encodings,
    add_v10_anchors,
    add_v10_row_features,
    build_inputs as build_v10_inputs,
)
from train_rank_v11 import (
    BATTER_RATE_COLS,
    PITCHER_RATE_COLS,
    PITCHMIX_RATE_COLS,
    V11_ANCHOR,
    add_current_season_features,
    add_v11_anchor,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("final_submit_v11"))
    parser.add_argument("--zip-path", type=Path, default=Path("baseball_submit_v11.zip"))
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--recency-decay", type=float, default=0.50)
    parser.add_argument("--min-season-weight", type=float, default=0.12)
    parser.add_argument("--brier-loss-weight", type=float, default=0.35)
    parser.add_argument("--v5-baseline-epochs", type=int, default=3)
    parser.add_argument("--v5-anchored-epochs", type=int, default=2)
    parser.add_argument("--v10-career-epochs", type=int, default=3)
    parser.add_argument("--v10-state-epochs", type=int, default=1)
    parser.add_argument("--v11-state-epochs", type=int, default=2)
    parser.add_argument("--v11-season-epochs", type=int, default=2)
    return parser.parse_args()


def reset_work_dir(path: Path) -> None:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"Unsafe work directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)
    (resolved / "model").mkdir(parents=True)


def add_preprocessor_medians(state: dict, frame: pd.DataFrame) -> dict:
    numeric = frame[state["numeric_cols"]].replace([np.inf, -np.inf], np.nan)
    state["numeric_medians"] = numeric.median().fillna(0).to_numpy(np.float32)
    return state


def latest_snapshot(
    raw: pd.DataFrame, entity_col: str, columns: list[str], prefix: str
) -> pd.DataFrame:
    by_season = raw.groupby([entity_col, "season"], sort=False, observed=True).tail(1)
    latest = by_season.sort_values("season").drop_duplicates(entity_col, keep="last")
    latest = latest[[entity_col, "season", *columns]].copy()
    latest = latest.rename(
        columns={
            "season": f"{prefix}_source_season",
            **{column: f"{prefix}_{column}" for column in columns},
        }
    )
    return latest


def base_feature_state(raw: pd.DataFrame) -> dict:
    pitcher_cols = list(dict.fromkeys([
        "asof_pitcher_n", *PITCHER_RATE_COLS,
        "asof_pitcher_pitchmix_n", *PITCHMIX_RATE_COLS,
    ]))
    batter_cols = ["asof_batter_n", *BATTER_RATE_COLS]
    return {
        "global_prior": float(raw[TARGET_COL].mean()),
        "smooth_specs": [
            ("asof_pitcher_success_rate", "asof_pitcher_n", 100.0),
            ("asof_pitcher_success_rate", "asof_pitcher_n", 500.0),
            ("asof_batter_success_rate", "asof_batter_n", 150.0),
            ("asof_batter_success_rate", "asof_batter_n", 500.0),
        ],
        "pitcher_snapshot": latest_snapshot(raw, "pitcher_id", pitcher_cols, "prior_pitcher"),
        "batter_snapshot": latest_snapshot(raw, "batter_id", batter_cols, "prior_batter"),
    }


def add_career_state(state: dict, frame: pd.DataFrame) -> None:
    specs = []
    for name, group_cols, smoothing in TE_SPECS:
        table = frame.groupby(
            group_cols, dropna=False, observed=True
        )[TARGET_COL].agg(["sum", "count"])
        specs.append({
            "name": name,
            "group_cols": group_cols,
            "smoothing": float(smoothing),
            "table": table,
        })
    state["career_specs"] = specs


def add_horizon_state(state: dict, frame: pd.DataFrame, valid_season: int = 2025) -> None:
    specs = []
    for name, group_cols, smooth_last1, smooth_last2 in HORIZON_TE_SPECS:
        for horizon, smoothing in ((1, smooth_last1), (2, smooth_last2)):
            source = frame.loc[
                frame["season"].between(valid_season - horizon, valid_season - 1),
                [*group_cols, TARGET_COL],
            ]
            prior = float(source[TARGET_COL].mean()) if len(source) else 0.5
            table = source.groupby(
                group_cols, dropna=False, observed=True
            )[TARGET_COL].agg(["sum", "count"])
            specs.append({
                "name": name,
                "group_cols": group_cols,
                "horizon": int(horizon),
                "smoothing": float(smoothing),
                "prior": prior,
                "table": table,
            })
    state["horizon_specs"] = specs


def weighted_bce_epoch(model, loader, optimizer, device, anchored=False):
    model.train()
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_sum, weight_sum = 0.0, 0.0
    for batch in loader:
        batch = [value.to(device, non_blocking=True) for value in batch]
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            if anchored:
                cats, nums, anchor, gate, target, weight = batch
                logits = model(cats, nums, anchor, gate)
            else:
                cats, nums, target, weight = batch
                logits = model(cats, nums)
            losses = criterion(logits, target)
            loss = (losses * weight).sum() / weight.sum()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float((losses.detach() * weight).sum())
        weight_sum += float(weight.sum())
    return loss_sum / weight_sum


def hybrid_epoch(model, loader, optimizer, device, brier_weight):
    model.train()
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    loss_sum, weight_sum = 0.0, 0.0
    for cats, nums, anchor, gate, target, weight in loader:
        cats, nums = cats.to(device), nums.to(device)
        anchor, gate = anchor.to(device), gate.to(device)
        target, weight = target.to(device), weight.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(cats, nums, anchor, gate)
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
    return loss_sum / weight_sum


def train_v5_baseline(frame, weights, epochs, args, model_dir):
    stem = "v5_baseline"
    seed_everything(42)
    cat_cols = [
        "pitcher_id", "batter_id", "pitcher_team_id", "batter_team_id",
        "top_bottom", "game_type", "base_state", "pitcher_hand", "batter_hand",
        "count_state", "hand_matchup",
    ]
    cat_maps = fit_category_maps(frame, cat_cols)
    cats = encode_categories(frame, cat_maps)
    excluded = {ID_COL, TARGET_COL, "season", *cat_cols}
    nums, _, numeric_cols, means, stds = prepare_numeric(frame, frame.iloc[:1], excluded)
    state = {
        "cat_cols": cat_cols,
        "cat_maps": cat_maps,
        "cardinalities": [len(cat_maps[column]) + 1 for column in cat_cols],
        "numeric_cols": numeric_cols,
        "numeric_means": means,
        "numeric_stds": stds,
    }
    add_preprocessor_medians(state, frame)
    dataset = WeightedTabularDataset(
        cats, nums, frame[TARGET_COL].to_numpy(np.float32), weights
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PitcherEmbeddingMLP(cat_cols, state["cardinalities"], len(numeric_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=5e-5)
    for epoch in range(1, epochs + 1):
        loss = weighted_bce_epoch(model, loader, optimizer, device)
        print(f"{stem} epoch={epoch} loss={loss:.6f}")
    torch.save(model.state_dict(), model_dir / f"{stem}.pt")
    joblib.dump(state, model_dir / f"{stem}_preprocessor.joblib", compress=3)
    del model, loader, dataset, cats, nums
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_v5_anchored(frame, weights, seed, epochs, args, model_dir):
    stem = f"v5_anchored_{seed}"
    seed_everything(seed)
    state, inputs, _ = build_v5_inputs(frame, frame.iloc[:1])
    add_preprocessor_medians(state, frame)
    dataset = AnchoredDataset(
        *inputs, frame[TARGET_COL].to_numpy(np.float32), weights
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnchoredDeepFMMoE(
        V5_CAT_COLS, state["cardinalities"], len(state["numeric_cols"])
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=8e-5)
    for epoch in range(1, epochs + 1):
        loss = weighted_bce_epoch(model, loader, optimizer, device, anchored=True)
        print(f"{stem} epoch={epoch} loss={loss:.6f}")
    torch.save(model.state_dict(), model_dir / f"{stem}.pt")
    joblib.dump(state, model_dir / f"{stem}_preprocessor.joblib", compress=3)
    del model, loader, dataset, inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_hybrid_anchored(
    frame, weights, anchor_col, seed, epochs, stem, args, model_dir
):
    seed_everything(seed)
    state, inputs, _ = build_v10_inputs(frame, frame.iloc[:1], anchor_col)
    add_preprocessor_medians(state, frame)
    dataset = AnchoredDataset(
        *inputs, frame[TARGET_COL].to_numpy(np.float32), weights
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AnchoredDeepFMMoE(
        V10_CAT_COLS, state["cardinalities"], len(state["numeric_cols"])
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=8e-5)
    for epoch in range(1, epochs + 1):
        loss = hybrid_epoch(
            model, loader, optimizer, device, float(args.brier_loss_weight)
        )
        print(f"{stem} epoch={epoch} hybrid_loss={loss:.6f}")
    torch.save(model.state_dict(), model_dir / f"{stem}.pt")
    joblib.dump(state, model_dir / f"{stem}_preprocessor.joblib", compress=3)
    del model, loader, dataset, inputs
    if device.type == "cuda":
        torch.cuda.empty_cache()


def build_zip(root: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(root / "script.py", arcname="script.py")
        archive.write(root / "requirements.txt", arcname="requirements.txt")
        for path in sorted((root / "model").rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(root).as_posix())


def main():
    args = parse_args()
    seed_everything(SEED)
    data_dir = resolve_data_dir(args.data_dir)
    work = args.work_dir.resolve()
    reset_work_dir(work)
    model_dir = work / "model"
    print(f"data_dir={data_dir}\nwork_dir={work}")

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig", low_memory=False)
    history = base_feature_state(raw)
    weights = recency_weights(
        raw["season"].to_numpy(), 2024, args.recency_decay, args.min_season_weight
    )
    print(
        f"train={len(raw):,} rate={raw[TARGET_COL].mean():.6f} "
        f"weighted_rate={np.average(raw[TARGET_COL], weights=weights):.6f}"
    )

    print("\n========== V5 family ==========")
    v5_raw = add_v3_row_features(add_features(raw))
    add_career_state(history, v5_raw)
    v5_test = add_v3_row_features(add_features(test))
    v5_train, _, _ = add_temporal_target_encodings(v5_raw, v5_test, 2025)
    del v5_raw, v5_test
    train_v5_baseline(v5_train, weights, args.v5_baseline_epochs, args, model_dir)
    train_v5_anchored(v5_train, weights, 42, args.v5_anchored_epochs, args, model_dir)
    train_v5_anchored(v5_train, weights, 137, args.v5_anchored_epochs, args, model_dir)
    del v5_train
    gc.collect()

    print("\n========== V10 family ==========")
    v10_raw = add_v10_row_features(raw)
    add_horizon_state(history, v10_raw, 2025)
    v10_test = add_v10_row_features(test)
    v10_train, v10_test, _ = add_temporal_target_encodings(v10_raw, v10_test, 2025)
    v10_train, v10_test, _ = add_multi_horizon_encodings(v10_train, v10_test, 2025)
    add_v10_anchors(v10_train, v10_test)
    train_hybrid_anchored(
        v10_train, weights, CAREER_ANCHOR, 42, args.v10_career_epochs,
        "v10_career", args, model_dir,
    )
    train_hybrid_anchored(
        v10_train, weights, STATE_ANCHOR, 137, args.v10_state_epochs,
        "v10_state", args, model_dir,
    )
    del v10_raw, v10_train, v10_test
    gc.collect()

    print("\n========== V11 family ==========")
    current_train = add_current_season_features(raw)
    current_test = apply_current_season_features(test, history)
    del raw
    v11_raw = add_v10_row_features(current_train)
    v11_test = add_v10_row_features(current_test)
    del current_train, current_test
    v11_train, v11_test, _ = add_temporal_target_encodings(v11_raw, v11_test, 2025)
    del v11_raw
    v11_train, v11_test, _ = add_multi_horizon_encodings(v11_train, v11_test, 2025)
    add_v10_anchors(v11_train, v11_test)
    add_v11_anchor(v11_train, v11_test)
    train_hybrid_anchored(
        v11_train, weights, STATE_ANCHOR, 314, args.v11_state_epochs,
        "v11_state", args, model_dir,
    )
    train_hybrid_anchored(
        v11_train, weights, V11_ANCHOR, 2718, args.v11_season_epochs,
        "v11_season", args, model_dir,
    )
    del v11_train, v11_test, test, weights
    gc.collect()

    history["ensemble_weights"] = {
        "v5_family": 0.25,
        "v10_family": 0.25,
        "v11_state": 0.15,
        "v11_season": 0.35,
    }
    history["feature_cutoff"] = "official train through 2024 only"
    joblib.dump(history, model_dir / "feature_state.joblib", compress=3)

    shutil.copy2(Path(__file__).with_name("submission_script_v11.py"), work / "script.py")
    (work / "requirements.txt").write_text("", encoding="utf-8")

    # Run the exact packaged entry point on the distributed five-row sample.
    (work / "data").mkdir()
    shutil.copy2(data_dir / "test.csv", work / "data" / "test.csv")
    shutil.copy2(data_dir / "sample_submission.csv", work / "data" / "sample_submission.csv")
    result = subprocess.run(
        [sys.executable, "script.py"], cwd=work, text=True, capture_output=True
    )
    print(result.stdout)
    if result.returncode:
        print(result.stderr)
        raise RuntimeError("Packaged smoke inference failed")
    check = pd.read_csv(work / "output" / "submission.csv")
    if not (
        len(check) == len(pd.read_csv(data_dir / "sample_submission.csv"))
        and check[TARGET_COL].between(0, 1).all()
        and check[TARGET_COL].notna().all()
    ):
        raise RuntimeError("Invalid smoke submission")
    shutil.rmtree(work / "data")
    shutil.rmtree(work / "output")

    zip_path = args.zip_path.resolve()
    build_zip(work, zip_path)
    print(f"READY: {zip_path} size={zip_path.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
