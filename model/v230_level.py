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
    # ---- V470: 월 3구간 + 투수 이력 수축 (중심화, 레벨 불변) --------------
    _v470 = 0.0
    _c470 = cfg.get("v470", None)
    if _c470 and any(abs(float(_x)) > 0.0 for _x in _c470.get("beta", {}).values()):
        _miss = [_c for _c in ("game_type", "game_month", "asof_pitcher_n",
                               "asof_pitcher_success_rate") if _c not in rows.columns]
        if _miss:
            raise KeyError(f"V470 requires columns {_miss}")
        _b470 = _c470["beta"]
        _a470 = _c470["anchor"]
        _isF470 = (rows["game_type"].astype(str).to_numpy() == "F")
        _mo470 = pd.to_numeric(rows["game_month"], errors="coerce").fillna(0).to_numpy()
        _g1470 = (_mo470 <= 6).astype(np.float64)
        _g2470 = ((_mo470 >= 7) & (_mo470 <= 9)).astype(np.float64)
        _pn470 = pd.to_numeric(rows["asof_pitcher_n"],
                               errors="coerce").fillna(0.0).to_numpy(np.float64)
        _m0470 = float(_c470["pitcher_m0"])
        _ps470 = pd.to_numeric(rows["asof_pitcher_success_rate"],
                               errors="coerce").fillna(_m0470).to_numpy(np.float64)
        _dv470 = _ps470 - _m0470
        _lo470 = (_pn470 / (_pn470 + float(_c470["k_low"]))) * _dv470
        _hi470 = (_pn470 / (_pn470 + float(_c470["k_high"]))) * _dv470
        _v470 = np.zeros(len(rows), dtype=np.float64)
        for _sg, _mk in (("r", ~_isF470), ("f", _isF470)):
            _t = (float(_b470.get("month_early_" + _sg, 0.0))
                  * (_g1470 - float(_a470["g1_" + _sg]))
                  + float(_b470.get("month_mid_" + _sg, 0.0))
                  * (_g2470 - float(_a470["g2_" + _sg]))
                  + float(_b470.get("pitcher_" + _sg, 0.0))
                  * ((_lo470 - float(_a470["lo_m_" + _sg]))
                     / float(_a470["lo_s_" + _sg]))
                  + float(_b470.get("pitchhi_" + _sg, 0.0))
                  * ((_hi470 - float(_a470["hi_m_" + _sg]))
                     / float(_a470["hi_s_" + _sg])))
            _v470 = _v470 + _mk * _t
        print(f"V470 active  mean {float(np.mean(_v470)):+.6f}  "
              f"sd {float(np.std(_v470)):.6f}")
    # ---- V600: 2025 겨냥 전문가 블렌드 (w=0 이면 항이 사라진다) -----------
    _v600 = 0.0
    _c600 = cfg.get("v600", None)
    if _c600 and any(abs(float(_c600.get(_k, 0.0))) > 0.0 for _k in
                     ("blend_weight", "blend_weight_r", "blend_weight_f")):
        import importlib.util as _il600, pickle as _pk600, json as _js600
        from pathlib import Path as _P600
        _wg600 = float(_c600.get("blend_weight", 0.0))
        _box600 = globals().get("_V600_BOX")
        if _box600 is None:
            _d600 = _P600(__file__).resolve().parent
            _ld600 = _il600.spec_from_file_location(
                "v600_infer", str(_d600 / "v600_infer.py"))
            _mo600 = _il600.module_from_spec(_ld600)
            _ld600.loader.exec_module(_mo600)
            _sp600 = _js600.loads((_d600 / "v600_spec.json").read_text("utf-8"))
            if _sp600.get("backend") == "lightgbm":
                import lightgbm as _lgb600
                _md600 = _lgb600.Booster(model_file=str(_d600 / "v600_model.txt"))
            else:
                _md600 = _pk600.loads((_d600 / "v600_model.pkl").read_bytes())
            _box600 = (_sp600, _md600, _mo600)
            globals()["_V600_BOX"] = _box600
        _sp600, _md600, _mo600 = _box600
        _X600, _cc600 = _mo600.featurize(rows, _sp600)
        _fo600 = _sp600.get("feature_order")
        if _fo600:
            _X600 = _X600[_fo600]              # 열 순서를 학습과 정확히 맞춘다
        if _sp600.get("backend") == "lightgbm":
            _p600 = _md600.predict(_X600.to_numpy(float))
        else:
            _p600 = _md600.predict_proba(_X600)[:, 1]
        _p600 = np.clip(np.asarray(_p600, dtype=float), 1e-6, 1 - 1e-6)
        _zn600 = np.log(_p600 / (1 - _p600))
        _sg600 = rows["game_type"].astype(str).to_numpy()
        _an600 = _sp600["anchor_new"]
        _ao600 = _c600["anchor_old"]
        _dflt = float(np.mean(list(_an600.values())))
        _a1 = np.array([float(_an600.get(s, _dflt)) for s in _sg600])
        _a0 = np.array([float(_ao600.get(s, 0.0)) for s in _sg600])
        # 세그먼트별 가중치.  R 과 F 는 같은 값을 쓸 이유가 없다.
        _wr600 = float(_c600.get("blend_weight_r", 0.0)) + _wg600
        _wf600 = float(_c600.get("blend_weight_f", 0.0)) + _wg600
        _w600 = np.where(_sg600 == "F", _wf600, _wr600)
        _v600 = _w600 * ((_zn600 - _a1) - (np.asarray(z, dtype=float) - _a0))
        print(f"V600 w_R={_wr600:.4f} w_F={_wf600:.4f} "
              f"mean_shift {float(np.mean(_v600)):+.6f} "
              f"sd {float(np.std(_v600)):.6f}")
    # ---- V710: 세그먼트별 날카로움 + 중앙띠 (계수 0 이면 항이 사라진다) ----
    _v710 = 0.0
    _c710 = cfg.get("v710", None)
    if _c710 and any(abs(float(_x)) > 0.0 for _x in _c710.get("beta", {}).values()):
        _b710 = _c710["beta"]
        _a710 = _c710["anchor"]
        _z710 = np.asarray(z, dtype=float)
        _p710 = 1.0 / (1.0 + np.exp(-np.clip(_z710, -30, 30)))
        _u710 = 4.0 * _p710 * (1.0 - _p710)
        _ce710 = float(cfg["centre_logit"])
        _d710 = _z710 - _ce710
        _sg710 = rows["game_type"].astype(str).to_numpy()
        _v710 = np.zeros(len(rows), dtype=np.float64)
        for _s710, _m710 in (("r", _sg710 != "F"), ("f", _sg710 == "F")):
            _t710 = (float(_b710.get("sharp_" + _s710, 0.0))
                     * (_d710 - float(_a710["sharp_" + _s710]))
                     + float(_b710.get("midsharp_" + _s710, 0.0))
                     * (_u710 * _d710 - float(_a710["midsharp_" + _s710]))
                     + float(_b710.get("midlevel_" + _s710, 0.0))
                     * (_u710 - float(_a710["midlevel_" + _s710])))
            _v710 = _v710 + _m710 * _t710
        print(f"V710 mean {float(np.mean(_v710)):+.6f} sd {float(np.std(_v710)):.6f}")
    z = centre + slope * (z + _v600 - centre) + shift + _v470 + _v710  # frozen centre, no test stats
    out = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    print(f"V230: slope {slope:.4f} centre {centre:+.5f} "
          f"F {cfg['f_shift']:+.4f} R {cfg['r_shift']:+.4f} "
          f"mean_delta {float(np.mean(out - prediction)):+.6f} "
          f"sd {float(np.std(prediction)):.5f} -> {float(np.std(out)):.5f}")
    return np.clip(out, 1e-5, 1 - 1e-5)
