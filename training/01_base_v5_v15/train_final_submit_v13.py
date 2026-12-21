"""Build a final V13 submission only after the independent OOF audit passes."""

from __future__ import annotations

import argparse
import gc
import json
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
from train_final_submit_v11 import add_preprocessor_medians, train_hybrid_anchored
from train_forward_v2 import recency_weights
from train_initial import TARGET_COL, resolve_data_dir, seed_everything
from train_rank_v3 import add_temporal_target_encodings
from train_rank_v10 import (
    V10_CAT_COLS, add_multi_horizon_encodings, add_v10_anchors,
    add_v10_row_features, build_inputs as build_v10_inputs,
)
from train_rank_v11 import V11_ANCHOR, add_current_season_features, add_v11_anchor
from train_rank_v13 import (
    V13_CONTEXT_SPECS, V13Dataset, ReliabilityGatedDCN,
    add_v13_context_encodings, season_gate,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--source-work", type=Path, default=Path("/content/final_submit_v11"))
    parser.add_argument("--v13-artifacts", type=Path, default=Path("/content/baseball_artifacts_v13_context"))
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--audit", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("/content/final_submit_v13"))
    parser.add_argument("--zip-path", type=Path, default=Path("/content/baseball_submit_v13.zip"))
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--brier-loss-weight", type=float, default=0.40)
    parser.add_argument("--baseline-epochs", type=int, default=0, help="0=median fold best epoch")
    parser.add_argument("--dcn-epochs", type=int, default=0, help="0=median fold best epoch")
    parser.add_argument("--min-audit-bss", type=float, default=900.0)
    return parser.parse_args()


def safe_reset(path):
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or len(resolved.parts) < 3:
        raise ValueError(f"Unsafe output directory: {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def build_zip(root, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(root / "script.py", arcname="script.py")
        archive.write(root / "requirements.txt", arcname="requirements.txt")
        for path in sorted((root / "model").rglob("*")):
            if path.is_file():
                archive.write(path, arcname=path.relative_to(root).as_posix())


def inferred_epochs(artifacts, pattern, fallback):
    values = []
    for path in sorted(artifacts.glob(pattern)):
        state = joblib.load(path)
        if int(state.get("best_epoch", 0)) > 0:
            values.append(int(state["best_epoch"]))
    if not values:
        return fallback
    return max(1, int(round(float(np.median(values)))))


def context_state(frame):
    prior = float(frame[TARGET_COL].mean())
    specs = []
    for name, group_cols, smoothing in V13_CONTEXT_SPECS:
        table = frame.groupby(
            group_cols, dropna=False, observed=True
        )[TARGET_COL].agg(["sum", "count"])
        specs.append({
            "name": name, "group_cols": group_cols,
            "smoothing": float(smoothing), "prior": prior, "table": table,
        })
    return specs


def train_full_dcn(frame, sample_weight, epochs, args, model_dir):
    seed_everything(11024)
    state, fit_inputs, _ = build_v10_inputs(frame, frame.iloc[:1], V11_ANCHOR)
    add_preprocessor_medians(state, frame)
    cats, nums, anchor, career_gate = fit_inputs
    current_gate = season_gate(frame)
    dataset = V13Dataset(
        cats, nums, anchor, career_gate, current_gate,
        frame[TARGET_COL].to_numpy(np.float32), sample_weight,
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ReliabilityGatedDCN(
        V10_CAT_COLS, state["cardinalities"], state["numeric_cols"]
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    brier_weight = float(np.clip(args.brier_loss_weight, 0, 1))
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, weight_sum = 0.0, 0.0
        for cats_b, nums_b, anchor_b, career_b, current_b, target_b, weight_b in loader:
            cats_b, nums_b = cats_b.to(device), nums_b.to(device)
            anchor_b, career_b = anchor_b.to(device), career_b.to(device)
            current_b = current_b.to(device)
            target_b, weight_b = target_b.to(device), weight_b.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(cats_b, nums_b, anchor_b, career_b, current_b)
                probability = torch.sigmoid(logits)
                losses = (
                    (1 - brier_weight) * criterion(logits, target_b)
                    + brier_weight * 4.0 * (probability - target_b).square()
                    + 2e-5 * (logits - anchor_b).square()
                )
                loss = (losses * weight_b).sum() / weight_b.sum()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float((losses.detach() * weight_b).sum())
            weight_sum += float(weight_b.sum())
        print(f"v13_dcn_final epoch={epoch} loss={loss_sum/weight_sum:.6f}")
    torch.save(model.state_dict(), model_dir / "v13_dcn_final.pt")
    state.update({"epochs": epochs, "seed": 11024, "label": "v13_dcn_final"})
    joblib.dump(state, model_dir / "v13_dcn_final_preprocessor.joblib", compress=3)


def main():
    args = parse_args()
    artifacts = args.v13_artifacts.resolve()
    metrics_path = (args.metrics or artifacts / "metrics_v13.json").resolve()
    audit_path = (args.audit or artifacts / "v13_audit.json").resolve()
    with metrics_path.open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    if audit.get("status") != "pass" or audit.get("selected") is None:
        raise RuntimeError("V13 audit did not pass; final submission is intentionally blocked")
    selected_bss = float(audit["selected"]["full"]["bss"])
    if selected_bss < args.min_audit_bss:
        raise RuntimeError(
            f"Audited BSS {selected_bss:.2f} is below required {args.min_audit_bss:.2f}"
        )
    meta_weights = np.asarray(metrics["final_oof_weights"], dtype=np.float64)
    if len(meta_weights) != 3 or not np.isclose(meta_weights.sum(), 1.0):
        raise RuntimeError("Invalid final OOF meta weights")
    external_weight = float(audit["selected"]["weight"])

    data_dir = resolve_data_dir(args.data_dir)
    source = args.source_work.resolve()
    work = args.work_dir.resolve()
    if not (source / "model" / "feature_state.joblib").exists():
        raise FileNotFoundError(f"Missing V11 source artifacts: {source}")
    safe_reset(work)
    shutil.copytree(source, work)
    model_dir = work / "model"
    history = joblib.load(model_dir / "feature_state.joblib")
    if "specialists" in history:
        raise RuntimeError("V13 audit uses V11C base; use unmodified final_submit_v11 as source")

    baseline_epochs = args.baseline_epochs or inferred_epochs(
        artifacts, "v13_baseline_*_preprocessor.joblib", 2
    )
    dcn_epochs = args.dcn_epochs or inferred_epochs(
        artifacts, "v13_dcn_*_preprocessor.joblib", 2
    )
    print(
        f"audited_bss={selected_bss:.2f} external_weight={external_weight:.2f} "
        f"meta={meta_weights.round(3).tolist()} epochs=({baseline_epochs},{dcn_epochs})"
    )

    raw = pd.read_csv(data_dir / "train.csv", encoding="utf-8-sig", low_memory=False)
    test = pd.read_csv(data_dir / "test.csv", encoding="utf-8-sig", low_memory=False)
    current_train = add_current_season_features(raw)
    current_test = apply_current_season_features(test, history)
    del raw
    train_raw = add_v10_row_features(current_train)
    test_features = add_v10_row_features(current_test)
    del current_train, current_test
    history["v13_context_specs"] = context_state(train_raw)
    train, test_features, _ = add_temporal_target_encodings(train_raw, test_features, 2025)
    del train_raw
    train, test_features, _ = add_multi_horizon_encodings(train, test_features, 2025)
    train, test_features, _ = add_v13_context_encodings(train, test_features, 2025)
    add_v10_anchors(train, test_features)
    add_v11_anchor(train, test_features)
    del test_features, test
    gc.collect()
    sample_weight = recency_weights(
        train["season"].to_numpy(), 2024, decay=0.50, minimum=0.10
    )

    baseline_args = argparse.Namespace(**vars(args))
    baseline_args.brier_loss_weight = args.brier_loss_weight
    train_hybrid_anchored(
        train, sample_weight, V11_ANCHOR, 7024, baseline_epochs,
        "v13_baseline_final", baseline_args, model_dir,
    )
    train_full_dcn(train, sample_weight, dcn_epochs, args, model_dir)
    del train, sample_weight
    gc.collect()

    history["calibration"] = {
        "scale": 0.9027, "bias": -0.0256,
        "fit_rule": "2024 months<=8; checked on months>8",
        "uses_test_distribution": False,
    }
    history["v13"] = {
        "baseline_stem": "v13_baseline_final",
        "dcn_stem": "v13_dcn_final",
        "meta_weights": meta_weights.tolist(),
        "external_weight": external_weight,
        "audit_bss": selected_bss,
        "audit_status": "pass",
    }
    joblib.dump(history, model_dir / "feature_state.joblib", compress=3)
    shutil.copy2(Path(__file__).with_name("submission_script_v11.py"), work / "script.py")

    (work / "data").mkdir(exist_ok=True)
    shutil.copy2(data_dir / "test.csv", work / "data" / "test.csv")
    shutil.copy2(data_dir / "sample_submission.csv", work / "data" / "sample_submission.csv")
    result = subprocess.run(
        [sys.executable, "script.py"], cwd=work, text=True, capture_output=True
    )
    print(result.stdout)
    if result.returncode:
        print(result.stderr)
        raise RuntimeError("V13 packaged smoke inference failed")
    check = pd.read_csv(work / "output" / "submission.csv")
    if check[TARGET_COL].isna().any() or not check[TARGET_COL].between(0, 1).all():
        raise RuntimeError("Invalid V13 smoke submission")
    shutil.rmtree(work / "data")
    shutil.rmtree(work / "output")
    output = args.zip_path.resolve()
    build_zip(work, output)
    print(f"READY: {output} size={output.stat().st_size / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()
