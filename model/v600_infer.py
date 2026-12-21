from __future__ import annotations
import numpy as np
import pandas as pd


def featurize(df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, list[str]]:
    """자기 행만 본다.  spec 의 상수는 train 에서 얼린 값이다."""
    X = pd.DataFrame(index=df.index)
    med = spec["med"]
    num = lambda c, d=0.0: (pd.to_numeric(df[c], errors="coerce")
                            .fillna(med.get(c, d)).to_numpy(np.float64)
                            if c in df.columns else np.full(len(df), d))

    passthru = ["game_month", "game_dayofweek", "inning", "balls_before",
                "strikes_before", "outs_before", "run_top_before",
                "run_bot_before", "run_total_before", "score_diff_home",
                "score_diff_pitcher_team", "runner_on_1b", "runner_on_2b",
                "runner_on_3b", "num_runners_on", "home_win_expectancy",
                "away_win_expectancy", "li", "asof_pitcher_n", "asof_batter_n",
                "asof_pitcher_pitchmix_n", "asof_pitcher_success_rate",
                "asof_pitcher_reverse_rate", "asof_pitcher_middle_rate",
                "asof_pitcher_ball_rate", "asof_pitcher_strike_rate",
                "asof_batter_success_rate", "asof_batter_middle_rate",
                "asof_pitcher_fastball_rate", "asof_pitcher_breaking_rate",
                "asof_pitcher_offspeed_rate",
                "asof_pitcher_prev1_game_success_rate",
                "asof_pitcher_prev3_game_success_rate",
                "asof_pitcher_prev5_game_success_rate",
                "asof_pitcher_prev1_game_middle_rate",
                "asof_pitcher_prev3_game_middle_rate",
                "asof_pitcher_prev5_game_middle_rate"]
    for c in passthru:
        X[c] = num(c)

    # (2) 수축 문턱을 다섯 개 다 준다 — 모델이 고른다
    pn = num("asof_pitcher_n")
    m0 = med.get("asof_pitcher_success_rate", 0.5)
    dev = num("asof_pitcher_success_rate", m0) - m0
    for k in spec["ks"]:
        X[f"pit_k{int(k)}"] = (pn / (pn + k)) * dev
    bn = num("asof_batter_n")
    b0 = med.get("asof_batter_success_rate", 0.5)
    X["bat_k120"] = (bn / (bn + 120.0)) * (num("asof_batter_success_rate", b0) - b0)

    # (3) 최근 창 - 통산  (ABS 로 통산이 오염된 2025 에서 이게 더 깨끗하다)
    car = num("asof_pitcher_success_rate", m0)
    carm = num("asof_pitcher_middle_rate", med.get("asof_pitcher_middle_rate", .5))
    for w in (1, 3, 5):
        X[f"rec{w}_vs_car"] = num(f"asof_pitcher_prev{w}_game_success_rate", m0) - car
        X[f"rec{w}m_vs_car"] = num(f"asof_pitcher_prev{w}_game_middle_rate",
                                   med.get("asof_pitcher_middle_rate", .5)) - carm
    X["rec_slope"] = (num("asof_pitcher_prev1_game_success_rate", m0)
                      - num("asof_pitcher_prev5_game_success_rate", m0))

    # (4) 월 구간 + 선형 추세
    mo = num("game_month")
    X["mon_group"] = np.where(mo <= 6, 0.0, np.where(mo <= 9, 1.0, 2.0))
    X["mon_linear"] = mo

    # (5) 명시적 상호작용
    ph = num("pitcher_hand"); bh = num("batter_hand")
    X["hand_matchup"] = ph * 2 + bh
    X["count_state"] = num("balls_before") * 3 + num("strikes_before")
    X["pit_x_F"] = X["pit_k120"] * (df.get("game_type", "R").astype(str)
                                    .to_numpy() == "F")

    # (6) ID 는 범주로만.  0 = 미지/기타.
    #     범주 목록을 spec 에 **고정**한다.  프레임마다 astype("category") 를
    #     하면 그 프레임에 있는 값만으로 코드를 다시 매겨서, 학습과 추론에서
    #     같은 pitcher_id 가 다른 코드를 받는다.  에러 없이 조용히 틀린다.
    #     pandas 의 category dtype 은 쓰지 않는다.  LightGBM 이 그 dtype 을
    #     자기 방식(pandas_categorical)으로 따로 관리해서 학습/추론 정합성을
    #     다시 검사하는데, 프레임마다 어긋나면 조용히 틀리거나 터진다.
    #     대신 **정수 코드**로 넘기고, 어느 열이 범주인지는 인덱스로 알린다.
    cat_cols = []
    for c, levels in spec["cats"].items():
        if c not in df.columns:
            continue
        idx = {v: i + 1 for i, v in enumerate(levels)}
        X[c] = df[c].astype(str).map(idx).fillna(0).astype(np.int32)
        cat_cols.append(c)
    return X, cat_cols

