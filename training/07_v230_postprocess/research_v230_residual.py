from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "train.csv"


def clip(value, low, high):
    return low if value < low else high if value > high else value


def sigmoid(value):
    value = clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-value))


def logit(value):
    value = clip(value, 1e-6, 1.0 - 1e-6)
    return math.log(value / (1.0 - value))


def fnum(row, name, default=0.0):
    try:
        value = float(row.get(name, ""))
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def load_map(name, column):
    out = {}
    with (ROOT / name).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["row_id"]] = float(row[column])
    return out


def reconstruct_r1():
    print("Load component OOF files...", flush=True)
    seed = load_map("v113_f_seed_predictions.csv", "seed_2026")
    d4 = load_map("v120_noids_seed2026_predictions.csv", "reg_d4_noids_s2026")
    d5 = load_map("v121_noids_family_predictions.csv", "noids_d5")
    predictions = {}
    with (ROOT / "v112_component_oof.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            row_id = row["row_id"]
            game_type = row["game_type"]
            month = int(row["game_month"])
            base = float(row["base"])
            if game_type == "R":
                p = sigmoid(logit(clip(base, 0.02, 0.98)) + 0.45 * float(row["r_signal"]))
                p = sigmoid(logit(p) + 0.008)
            else:
                id_expert = 0.5 * (float(row["f_expert"]) + seed[row_id])
                noid_expert = 0.5 * (d4[row_id] + d5[row_id])
                gate = 0.75 if month <= 6 else (0.50 if month <= 8 else 0.0)
                expert = (1.0 - gate) * id_expert + gate * noid_expert
                p = 0.4 * base + 0.6 * expert
            predictions[row_id] = (float(row["control_success"]), p)
    return predictions


def fixed_bin(value, cuts):
    for index, cut in enumerate(cuts):
        if value < cut:
            return str(index)
    return str(len(cuts))


def make_features(row, prediction):
    balls = row["balls_before"]
    strikes = row["strikes_before"]
    inning = fnum(row, "inning")
    pitcher_n = fnum(row, "asof_pitcher_n")
    batter_n = fnum(row, "asof_batter_n")
    p_rate = fnum(row, "asof_pitcher_success_rate", 0.487)
    p1 = fnum(row, "asof_pitcher_prev1_game_success_rate", p_rate)
    p3 = fnum(row, "asof_pitcher_prev3_game_success_rate", p_rate)
    p5 = fnum(row, "asof_pitcher_prev5_game_success_rate", p_rate)
    fast = fnum(row, "asof_pitcher_fastball_rate")
    breaking = fnum(row, "asof_pitcher_breaking_rate")
    offspeed = fnum(row, "asof_pitcher_offspeed_rate")
    mix = "fast" if fast >= breaking and fast >= offspeed else "break" if breaking >= offspeed else "off"
    runners = int(fnum(row, "num_runners_on"))
    steal = (
        row["runner_on_1b"] == "1"
        and row["runner_on_2b"] == "0"
        and int(fnum(row, "outs_before")) < 2
    )
    return {
        "game_type": row["game_type"],
        "pitcher": row["pitcher_id"],
        "batter": row["batter_id"],
        "pitcher_team": row["pitcher_team_id"],
        "batter_team": row["batter_team_id"],
        "hands": row["pitcher_hand"] + "_" + row["batter_hand"],
        "count": balls + "_" + strikes,
        "outs": row["outs_before"],
        "base": row["base_state"],
        "runners": str(runners),
        "steal_hand": ("steal_" if steal else "normal_") + row["pitcher_hand"],
        "inning": "early" if inning <= 3 else "mid" if inning <= 6 else "late",
        "score": fixed_bin(fnum(row, "score_diff_pitcher_team"), [-3, -1, 0, 1, 3, 5]),
        "li": fixed_bin(fnum(row, "li", 1.0), [0.5, 0.8, 1.1, 1.5, 2.5]),
        "win": fixed_bin(fnum(row, "home_win_expectancy", 0.5), [0.2, 0.35, 0.5, 0.65, 0.8]),
        "pitcher_n": fixed_bin(pitcher_n, [50, 150, 400, 1000, 2000, 4000]),
        "batter_n": fixed_bin(batter_n, [30, 100, 300, 700, 1500]),
        "p_rate": fixed_bin(p_rate, [0.42, 0.45, 0.47, 0.49, 0.51, 0.54, 0.58]),
        "recent1": fixed_bin(p1 - p_rate, [-0.08, -0.04, -0.015, 0.015, 0.04, 0.08]),
        "recent3": fixed_bin(p3 - p_rate, [-0.06, -0.03, -0.01, 0.01, 0.03, 0.06]),
        "recent5": fixed_bin(p5 - p_rate, [-0.05, -0.025, -0.008, 0.008, 0.025, 0.05]),
        "mix": mix,
        "pred20": fixed_bin(prediction, [0.30 + 0.025 * i for i in range(17)]),
        "pred10": fixed_bin(prediction, [0.30 + 0.05 * i for i in range(9)]),
    }


def joined_rows(predictions):
    print("Stream official train.csv and join 2024 OOF rows...", flush=True)
    rows = []
    with DATA.open(encoding="utf-8-sig", newline="") as handle:
        for source in csv.DictReader(handle):
            item = predictions.get(source["row_id"])
            if item is None:
                continue
            target, prediction = item
            month = int(source["game_month"])
            rows.append((month, target, prediction, make_features(source, prediction)))
    rows.sort(key=lambda item: item[0])
    print(f"Joined {len(rows):,} rows", flush=True)
    return rows


def group_key(features, spec):
    return "|".join(features[name] for name in spec)


def fit_group(rows, train_months, spec, shrink):
    sums = defaultdict(float)
    counts = defaultdict(int)
    global_sum = 0.0
    global_n = 0
    for month, target, prediction, features in rows:
        if month not in train_months:
            continue
        key = group_key(features, spec)
        residual = target - prediction
        sums[key] += residual
        counts[key] += 1
        global_sum += residual
        global_n += 1
    global_residual = global_sum / max(global_n, 1)
    state = {}
    for key, total in sums.items():
        count = counts[key]
        state[key] = (total - count * global_residual) / (count + shrink)
    return state


def brier(rows, corrections=None, scale=1.0, selected_months=None):
    error = 0.0
    target_sum = 0.0
    count = 0
    for index, (month, target, prediction, _) in enumerate(rows):
        if selected_months is not None and month not in selected_months:
            continue
        correction = 0.0 if corrections is None else corrections[index]
        value = clip(prediction + scale * correction, 1e-5, 1.0 - 1e-5)
        error += (value - target) ** 2
        target_sum += target
        count += 1
    rate = target_sum / count
    mse = error / count
    return mse, 100000.0 * (1.0 - mse / (rate * (1.0 - rate)))


FOLDS = [
    ({3, 4, 5}, {6}, "to_jun"),
    ({3, 4, 5, 6}, {7, 8}, "to_julaug"),
    ({3, 4, 5, 6, 7, 8}, {9, 10, 11}, "to_late"),
]


SPECS = [
    ("gt_pred20", ("game_type", "pred20")),
    ("gt_pred10_count", ("game_type", "pred10", "count")),
    ("gt_pitcher", ("game_type", "pitcher")),
    ("gt_pitcher_count", ("game_type", "pitcher", "count")),
    ("gt_batter", ("game_type", "batter")),
    ("gt_hands", ("game_type", "hands")),
    ("gt_teams", ("game_type", "pitcher_team", "batter_team")),
    ("gt_count", ("game_type", "count")),
    ("gt_base_out", ("game_type", "base", "outs")),
    ("gt_steal_hand", ("game_type", "steal_hand")),
    ("gt_inning_li", ("game_type", "inning", "li")),
    ("gt_score_li", ("game_type", "score", "li")),
    ("gt_pitcher_n", ("game_type", "pitcher_n")),
    ("gt_p_rate", ("game_type", "p_rate")),
    ("gt_recent1", ("game_type", "recent1")),
    ("gt_recent3", ("game_type", "recent3")),
    ("gt_recent5", ("game_type", "recent5")),
    ("gt_mix", ("game_type", "mix")),
    ("gt_mix_count", ("game_type", "mix", "count")),
    ("gt_hands_steal", ("game_type", "hands", "steal_hand")),
]


def rolling_corrections(rows, spec, shrink):
    corrections = [0.0] * len(rows)
    fold_metrics = []
    for train_months, val_months, fold_name in FOLDS:
        state = fit_group(rows, train_months, spec, shrink)
        indices = []
        for index, (month, _, _, features) in enumerate(rows):
            if month in val_months:
                corrections[index] = state.get(group_key(features, spec), 0.0)
                indices.append(index)
        fold_metrics.append((fold_name, val_months))
    return corrections, fold_metrics


def evaluate_specs(rows):
    result_rows = []
    base_all = brier(rows, selected_months={6, 7, 8, 9, 10, 11})[1]
    candidates = []
    for name, spec in SPECS:
        for shrink in (50.0, 150.0, 500.0, 1500.0):
            corr, _ = rolling_corrections(rows, spec, shrink)
            for scale in (0.25, 0.5, 0.75, 1.0):
                gains = []
                for _, val_months, fold_name in FOLDS:
                    before = brier(rows, selected_months=val_months)[1]
                    after = brier(rows, corr, scale, val_months)[1]
                    gains.append(after - before)
                after_all = brier(rows, corr, scale, {6, 7, 8, 9, 10, 11})[1]
                row = {
                    "name": name,
                    "spec": "+".join(spec),
                    "shrink": shrink,
                    "scale": scale,
                    "gain_all": after_all - base_all,
                    "gain_jun": gains[0],
                    "gain_julaug": gains[1],
                    "gain_late": gains[2],
                    "min_gain": min(gains),
                }
                result_rows.append(row)
                if min(gains) >= -0.30 and row["gain_all"] > 0:
                    candidates.append((row["gain_all"] + 0.2 * min(gains), row, corr))
    result_rows.sort(key=lambda row: (row["min_gain"], row["gain_all"]), reverse=True)
    with (ROOT / "v230_residual_single_report.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)
    candidates.sort(key=lambda item: item[0], reverse=True)
    return result_rows, candidates


def greedy_blends(rows, candidates):
    selected = []
    total = [0.0] * len(rows)
    current = brier(rows, total, 1.0, {6, 7, 8, 9, 10, 11})[1]
    log = []
    used_names = set()
    for step in range(5):
        best = None
        for _, row, corr in candidates[:60]:
            if row["name"] in used_names:
                continue
            for weight in (0.25, 0.5, 0.75, 1.0):
                trial = [a + weight * b for a, b in zip(total, corr)]
                fold_gains = []
                for _, val_months, _ in FOLDS:
                    before = brier(rows, total, 1.0, val_months)[1]
                    after = brier(rows, trial, 1.0, val_months)[1]
                    fold_gains.append(after - before)
                score = brier(rows, trial, 1.0, {6, 7, 8, 9, 10, 11})[1]
                objective = score + 0.15 * min(fold_gains)
                if min(fold_gains) >= -0.35 and (best is None or objective > best[0]):
                    best = (objective, score, row, corr, weight, fold_gains, trial)
        if best is None or best[1] <= current + 0.05:
            break
        _, current, row, corr, weight, fold_gains, total = best
        used_names.add(row["name"])
        item = dict(row)
        item.update({"blend_weight": weight, "fold_incremental_gains": fold_gains, "rolling_score": current})
        selected.append((item, corr, weight))
        log.append(item)
    with (ROOT / "v230_residual_blend_report.json").open("w", encoding="utf-8") as handle:
        json.dump(log, handle, ensure_ascii=False, indent=2)
    return selected, total


def main():
    started = time.time()
    predictions = reconstruct_r1()
    rows = joined_rows(predictions)
    base_mse, base_score = brier(rows)
    rolling_base = brier(rows, selected_months={6, 7, 8, 9, 10, 11})[1]
    print(f"R1 reconstructed 2024 all: mse={base_mse:.9f} score={base_score:.6f}")
    print(f"R1 rolling validation union base: {rolling_base:.6f}")
    reports, candidates = evaluate_specs(rows)
    print("Top stable single signals:")
    for row in reports[:15]:
        print(row)
    selected, total = greedy_blends(rows, candidates)
    blend_score = brier(rows, total, 1.0, {6, 7, 8, 9, 10, 11})[1]
    print("Selected blend:")
    for item, _, weight in selected:
        print(item)
    print(f"rolling union gain={blend_score - rolling_base:+.6f}")
    print(f"seconds={time.time() - started:.1f}")


if __name__ == "__main__":
    main()
