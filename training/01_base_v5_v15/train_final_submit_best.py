"""Train the promoted V12+V13+V14+V15 stack and build submit.zip.

Fixed forward-validation recipe:
  1. calibrated V12 specialists over the V5/V10/V11 base,
  2. 10% V13 DCN globally,
  3. 30% V14 honest meta only for current-season n in [30, 1200],
  4. 50% V15 multitask only for current-season n > 1500.

The packaged inference is row-independent and uses no test-frame aggregate.
"""
from __future__ import annotations

import argparse
import copy
import gc
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from submission_script_v11 import apply_current_season_features
from train_final_submit_v11 import add_preprocessor_medians, train_hybrid_anchored
from train_final_submit_v13 import context_state, train_full_dcn
from train_forward_v2 import recency_weights
from train_initial import ID_COL, TARGET_COL, resolve_data_dir, seed_everything
from train_rank_v3 import add_temporal_target_encodings
from train_rank_v10 import (
    V10_CAT_COLS,
    add_multi_horizon_encodings,
    add_v10_anchors,
    add_v10_row_features,
    build_inputs as build_v10_inputs,
)
from train_rank_v11 import V11_ANCHOR, add_current_season_features, add_v11_anchor
from train_rank_v13 import add_v13_context_encodings
from train_rank_v15_multitask import (
    AUX_NAMES,
    AUX_RATE_COLS,
    MultiTaskAnchoredModel,
    MultiTaskDataset,
    aux_anchor_logits,
    derive_auxiliary_labels,
)
import v14_features as v14f


VERSION = "best_v12_v13_v14_v15_1"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/final_submit_best"))
    parser.add_argument("--zip-path", type=Path, default=Path("/content/baseball_submit_best.zip"))
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--v12-brier-loss-weight", type=float, default=0.35)
    parser.add_argument("--v13-brier-loss-weight", type=float, default=0.40)
    parser.add_argument("--v14-brier-loss-weight", type=float, default=0.45)
    parser.add_argument("--v12-recent-epochs", type=int, default=2)
    parser.add_argument("--v12-cold-epochs", type=int, default=2)
    parser.add_argument("--v13-epochs", type=int, default=1)
    parser.add_argument("--v14-epochs", type=int, default=2)
    parser.add_argument("--v15-epochs", type=int, default=1)
    parser.add_argument(
        "--skip-base",
        action="store_true",
        help="Reuse an already completed V11 work-dir after an interrupted augmentation.",
    )
    return parser.parse_args()


def safe_reset(path):
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"unsafe path: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def build_zip(root, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(root / "script.py", "script.py")
        archive.write(root / "requirements.txt", "requirements.txt")
        for path in sorted((root / "model").rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())


def build_base(args, data_dir, work):
    if args.skip_base:
        state = work / "model" / "feature_state.joblib"
        if not state.exists():
            raise FileNotFoundError(f"--skip-base requested but missing {state}")
        history = joblib.load(state)
        if history.get("best_stack") or history.get("specialists"):
            raise RuntimeError("--skip-base requires an unmodified completed V11 work-dir")
        print("Reuse completed V11 base:", work)
        return
    temporary_zip = work.parent / "_temporary_v11_base.zip"
    command = [
        sys.executable,
        str(Path(__file__).with_name("train_final_submit_v11.py")),
        "--data-dir", str(data_dir),
        "--work-dir", str(work),
        "--zip-path", str(temporary_zip),
        "--batch-size", str(args.batch_size),
    ]
    print("\n========== Build V11 base ==========")
    subprocess.run(command, check=True)
    if temporary_zip.exists():
        temporary_zip.unlink()


def train_v15_full(frame, auxiliary_table, weights, args, model_dir):
    seed_everything(1515)
    stem = "best_v15_final"
    state, inputs, _ = build_v10_inputs(frame, frame.iloc[:1], v14f.V14_TRUE_ANCHOR)
    add_preprocessor_medians(state, frame)
    selected = auxiliary_table.loc[frame[ID_COL].astype(str)]
    auxiliary = np.column_stack([
        selected[f"aux_{name}"] for name in AUX_NAMES
    ]).astype(np.float32)
    masks = np.column_stack([
        selected[f"aux_{name}_mask"] for name in AUX_NAMES
    ]).astype(np.float32)
    dataset = MultiTaskDataset(
        *inputs,
        aux_anchor_logits(frame),
        frame[TARGET_COL].to_numpy(np.float32),
        auxiliary,
        masks,
        weights,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskAnchoredModel(
        V10_CAT_COLS, state["cardinalities"], len(state["numeric_cols"])
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for epoch in range(1, args.v15_epochs + 1):
        model.train()
        loss_sum = weight_sum = 0.0
        for batch in loader:
            cats, nums, anchor, gate, aux_anchor, target, aux_target, aux_mask, weight = [
                value.to(device, non_blocking=True) for value in batch
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                main, auxiliary_logits = model(cats, nums, anchor, gate, aux_anchor)
                probability = torch.sigmoid(main)
                main_loss = (
                    0.55 * bce(main, target)
                    + 0.45 * 4.0 * (probability - target).square()
                    + 2e-5 * (main - anchor).square()
                )
                auxiliary_raw = bce(auxiliary_logits, aux_target)
                auxiliary_loss = (
                    (auxiliary_raw * aux_mask).sum(1) / aux_mask.sum(1).clamp_min(1)
                )
                losses = main_loss + 0.15 * auxiliary_loss
                loss = (losses * weight).sum() / weight.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float((losses.detach() * weight).sum())
            weight_sum += float(weight.sum())
        print(f"{stem} epoch={epoch} loss={loss_sum/weight_sum:.6f}")
    torch.save(model.state_dict(), model_dir / f"{stem}.pt")
    state.update({
        "version": "v15_asof_multitask_1",
        "aux_rate_cols": AUX_RATE_COLS,
        "epochs": args.v15_epochs,
        "seed": 1515,
    })
    joblib.dump(state, model_dir / f"{stem}_preprocessor.joblib", compress=3)
    del model, loader, dataset
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stem


def main():
    args = parse_args()
    seed_everything(42)
    data_dir = resolve_data_dir(args.data_dir)
    work = args.work_dir.resolve()
    zip_path = args.zip_path.resolve()
    if not args.skip_base:
        safe_reset(work)
    build_base(args, data_dir, work)
    model_dir = work / "model"
    history = joblib.load(model_dir / "feature_state.joblib")

    print("\n========== V12 + V13 final ==========")
    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig", low_memory=False)
    current_train = add_current_season_features(raw)
    current_test = apply_current_season_features(test, history)
    train_raw = add_v10_row_features(current_train)
    test_raw = add_v10_row_features(current_test)
    history["v13_context_specs"] = context_state(train_raw)
    del current_train, current_test, raw
    train, test_features, _ = add_temporal_target_encodings(train_raw, test_raw, 2025)
    del train_raw, test_raw
    train, test_features, _ = add_multi_horizon_encodings(train, test_features, 2025)
    add_v10_anchors(train, test_features)
    add_v11_anchor(train, test_features)
    weights = recency_weights(train.season.to_numpy(), 2024, 0.50, 0.10)
    v12_args = copy.copy(args)
    v12_args.brier_loss_weight = args.v12_brier_loss_weight

    recent = train.loc[train.season.isin([2023, 2024])].reset_index(drop=True)
    recent_weights = recency_weights(recent.season.to_numpy(), 2024, 0.35, 0.05)
    train_hybrid_anchored(
        recent, recent_weights, V11_ANCHOR, 811, args.v12_recent_epochs,
        "best_v12_recent", v12_args, model_dir,
    )
    del recent, recent_weights
    gc.collect()
    history_n = pd.to_numeric(train.asof_pitcher_n, errors="coerce").fillna(0)
    cold = train.loc[train.season.between(2022, 2024) & history_n.lt(1500)].reset_index(drop=True)
    cold_weights = recency_weights(cold.season.to_numpy(), 2024, 0.45, 0.08)
    train_hybrid_anchored(
        cold, cold_weights, V11_ANCHOR, 1618, args.v12_cold_epochs,
        "best_v12_cold", v12_args, model_dir,
    )
    del cold, cold_weights
    gc.collect()
    history["specialists"] = {
        "recent_stem": "best_v12_recent",
        "cold_stem": "best_v12_cold",
        "recent_weight": 0.50,
        "cold_weight": 0.45,
        "gate_center": 800.0,
        "gate_scale": 280.0,
    }
    history["calibration"] = {
        "scale": 0.9027,
        "bias": -0.0256,
        "uses_test_distribution": False,
    }

    train13, test13, _ = add_v13_context_encodings(train, test_features, 2025)
    v13_args = copy.copy(args)
    v13_args.brier_loss_weight = args.v13_brier_loss_weight
    train_full_dcn(train13, weights, args.v13_epochs, v13_args, model_dir)
    del train13, test13, train, test_features, weights, test
    gc.collect()

    print("\n========== V14 + V15 final ==========")
    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig", low_memory=False)
    auxiliary_table, auxiliary_meta = derive_auxiliary_labels(raw)
    v14_feature_state = v14f.fit_v14_inference_state(raw)
    train0 = add_v10_row_features(v14f.add_v14_current_season_features(raw))
    test0 = add_v10_row_features(v14f.apply_v14_inference_features(test, v14_feature_state))
    del raw, test
    train, test_features, _ = add_temporal_target_encodings(train0, test0, 2025)
    del train0, test0
    train, test_features, _ = add_multi_horizon_encodings(train, test_features, 2025)
    add_v10_anchors(train, test_features)
    v14f.add_v14_anchors(train, test_features)
    weights = recency_weights(train.season.to_numpy(), 2024, 0.50, 0.10)
    v14_args = copy.copy(args)
    v14_args.brier_loss_weight = args.v14_brier_loss_weight
    train_hybrid_anchored(
        train, weights, v14f.V14_TRUE_ANCHOR, 4242, args.v14_epochs,
        "best_v14_true", v14_args, model_dir,
    )
    train_hybrid_anchored(
        train, weights, v14f.V14_BLEND_ANCHOR, 7319, args.v14_epochs,
        "best_v14_blend", v14_args, model_dir,
    )
    v15_stem = train_v15_full(train, auxiliary_table, weights, args, model_dir)
    del train, test_features, weights, auxiliary_table
    gc.collect()

    history["best_stack"] = {
        "version": VERSION,
        "v13_stem": "v13_dcn_final",
        "v13_weight": 0.10,
        "v14_feature_state": v14_feature_state,
        "v14_true_stem": "best_v14_true",
        "v14_blend_stem": "best_v14_blend",
        "v14_meta_weights": [0.44, 0.36, 0.20],
        "v14_gate_lower": 30.0,
        "v14_gate_upper": 1200.0,
        "v14_weight": 0.30,
        "v15_stem": v15_stem,
        "v15_gate_lower": 1500.0,
        "v15_weight": 0.50,
        "auxiliary_metadata": auxiliary_meta,
        "uses_test_distribution": False,
    }
    history["best_stack_formula"] = (
        "V12 calibrated; V13=.10 global; V14=.30 for 30<=season_n<=1200; "
        "V15=.50 for season_n>1500"
    )
    joblib.dump(history, model_dir / "feature_state.joblib", compress=3)
    shutil.copy2(Path(__file__).with_name("submission_script_best.py"), work / "script.py")
    (work / "requirements.txt").write_text("", encoding="utf-8")

    print("\n========== Exact packaged smoke test ==========")
    (work / "data").mkdir(exist_ok=True)
    shutil.copy2(data_dir / "test.csv", work / "data" / "test.csv")
    shutil.copy2(data_dir / "sample_submission.csv", work / "data" / "sample_submission.csv")
    started = time.time()
    result = subprocess.run(
        [sys.executable, "script.py"], cwd=work, text=True, capture_output=True
    )
    print(result.stdout)
    if result.returncode:
        print(result.stderr)
        raise RuntimeError("best-stack packaged smoke inference failed")
    submission = pd.read_csv(work / "output" / "submission.csv")
    if (
        len(submission) == 0
        or submission[TARGET_COL].isna().any()
        or not submission[TARGET_COL].between(0, 1).all()
    ):
        raise RuntimeError("invalid smoke submission")
    baseline = submission.set_index(ID_COL)[TARGET_COL].sort_index()

    # Row-order and subset invariance: predictions for one test row must not
    # depend on any other evaluation row or on the evaluation-frame order.
    sample_test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig")
    sample_submission = pd.read_csv(
        data_dir / "sample_submission.csv", encoding="utf-8-sig"
    )
    sample_test.iloc[::-1].to_csv(work / "data" / "test.csv", index=False)
    second = subprocess.run(
        [sys.executable, "script.py"], cwd=work, text=True, capture_output=True
    )
    if second.returncode:
        print(second.stdout, second.stderr)
        raise RuntimeError("row-order smoke inference failed")
    reordered = pd.read_csv(work / "output" / "submission.csv").set_index(ID_COL)[TARGET_COL].sort_index()
    if not np.allclose(baseline.to_numpy(), reordered.to_numpy(), atol=1e-7, rtol=0):
        raise RuntimeError("prediction changed when test row order changed")

    subset_ids = sample_test[ID_COL].iloc[:2]
    sample_test.loc[sample_test[ID_COL].isin(subset_ids)].to_csv(
        work / "data" / "test.csv", index=False
    )
    sample_submission.loc[sample_submission[ID_COL].isin(subset_ids)].to_csv(
        work / "data" / "sample_submission.csv", index=False
    )
    third = subprocess.run(
        [sys.executable, "script.py"], cwd=work, text=True, capture_output=True
    )
    if third.returncode:
        print(third.stdout, third.stderr)
        raise RuntimeError("row-subset smoke inference failed")
    subset = pd.read_csv(work / "output" / "submission.csv").set_index(ID_COL)[TARGET_COL].sort_index()
    expected_subset = baseline.loc[subset.index]
    if not np.allclose(expected_subset.to_numpy(), subset.to_numpy(), atol=1e-7, rtol=0):
        raise RuntimeError("prediction changed when unrelated test rows were removed")
    print("row-order/subset invariance: PASS")
    print(f"smoke seconds={time.time()-started:.2f}")
    shutil.rmtree(work / "data")
    shutil.rmtree(work / "output")
    build_zip(work, zip_path)
    print(f"READY: {zip_path} size={zip_path.stat().st_size/1024**2:.2f} MB")


if __name__ == "__main__":
    main()
