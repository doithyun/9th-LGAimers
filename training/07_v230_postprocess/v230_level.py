"""V230 frozen level + sharpness transform.  Row-local: reads only game_type."""
import json
import os

import numpy as np
import pandas as pd

_CFG = None


def _cfg(model_dir):
    global _CFG
    if _CFG is None:
        path = os.path.join(model_dir, "v230_level.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            _CFG = json.load(handle)
    return _CFG


def apply_v230_level(rows, prediction, model_dir):
    cfg = _cfg(model_dir)
    prediction = np.asarray(prediction, np.float64)
    if cfg is None or not len(prediction):
        return prediction

    # ---- V270: 투수 유리 카운트(s>b) 고정 보정 -----------------------------
    # 중심화된 더미에 얼린 계수를 곱해 확률에 더한다.  절편은 없다(레벨은 shift 담당).
    ahead_r = float(cfg.get("ahead_r", 0.0))
    ahead_f = float(cfg.get("ahead_f", 0.0))
    if ahead_r or ahead_f:
        _b = pd.to_numeric(rows["balls_before"], errors="coerce").fillna(0.0)
        _s = pd.to_numeric(rows["strikes_before"], errors="coerce").fillna(0.0)
        _ahead = (_s.to_numpy() > _b.to_numpy()).astype(np.float64)
        _isF = rows["game_type"].astype(str).to_numpy() == "F"
        _mean = np.where(_isF, float(cfg.get("ahead_mean_f", 0.2704)),
                         float(cfg.get("ahead_mean_r", 0.2856)))
        _beta = np.where(_isF, ahead_f, ahead_r)
        _adj = _beta * (_ahead - _mean)
        prediction = np.clip(prediction + _adj, 1e-5, 1 - 1e-5)
        print(f"V270 ahead: R {ahead_r:+.5f} F {ahead_f:+.5f} "
              f"frac {_ahead.mean():.4f} mean_delta {float(np.mean(_adj)):+.6f}")
    shift = np.where(rows["game_type"].astype(str).to_numpy() == "F",
                     float(cfg["f_shift"]), float(cfg["r_shift"]))
    slope = float(cfg.get("slope", 1.0))
    centre = float(cfg.get("centre_logit", 0.0))
    p = np.clip(prediction, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p))
    z = centre + slope * (z - centre) + shift          # frozen centre, no test stats
    out = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    print(f"V230: slope {slope:.4f} centre {centre:+.5f} "
          f"F {cfg['f_shift']:+.4f} R {cfg['r_shift']:+.4f} "
          f"mean_delta {float(np.mean(out - prediction)):+.6f} "
          f"sd {float(np.std(prediction)):.5f} -> {float(np.std(out)):.5f}")
    return np.clip(out, 1e-5, 1 - 1e-5)
