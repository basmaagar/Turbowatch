import numpy as np
import pandas as pd

from src.data.load import load_cmapss
from src.features.build import build_features, constant_sensors, feature_columns
from src.models.metrics import nasa_score, rmse
from src.models.predict import Predictor


def test_constant_sensors_detected(trained_env):
    train = load_cmapss("train", raw_dir=trained_env["raw"])
    const = constant_sensors(train)
    assert {"sensor_1", "sensor_5", "sensor_6", "sensor_10", "sensor_16", "sensor_18", "sensor_19"} <= set(const)


def test_features_are_causal(trained_env):
    """Changing FUTURE cycles must not change past features."""
    train = load_cmapss("train", raw_dir=trained_env["raw"])
    sensors = trained_env["meta"]["sensors"]
    eng = train[train.unit_id == 1].copy()
    full = build_features(eng, sensors)
    modified = eng.copy()
    modified.loc[modified.cycle > 50, sensors] += 1000
    f2 = build_features(modified, sensors)
    cols = feature_columns(full)
    pd.testing.assert_frame_equal(full[full.cycle <= 50][cols], f2[f2.cycle <= 50][cols])


def test_training_serving_equivalence(trained_env):
    """Features of the last row computed on the full history == computed on the last 30 cycles only
    (this is what the API receives)."""
    train = load_cmapss("train", raw_dir=trained_env["raw"])
    sensors = trained_env["meta"]["sensors"]
    eng = train[train.unit_id == 3]
    full_last = build_features(eng, sensors).tail(1)
    tail_last = build_features(eng.tail(30), sensors).tail(1)
    cols = feature_columns(full_last)
    np.testing.assert_allclose(full_last[cols].to_numpy(), tail_last[cols].to_numpy(), rtol=1e-9, atol=1e-9)


def test_no_engine_overlap_in_cv():
    from sklearn.model_selection import GroupKFold
    units = np.repeat(np.arange(1, 21), 10)
    for tr, va in GroupKFold(5).split(np.zeros((200, 1)), groups=units):
        assert set(units[tr]).isdisjoint(units[va])


def test_metrics():
    assert rmse([1, 2], [1, 2]) == 0
    assert nasa_score([10], [20]) > nasa_score([10], [0])  # late predictions cost more


def test_predictor_outputs(trained_env):
    p = Predictor(trained_env["models"])
    eng = load_cmapss("test", raw_dir=trained_env["raw"])
    r = p.predict_engine(eng[eng.unit_id == 1].drop(columns="unit_id"))
    assert 0 <= r["rul_cycles"] <= 125 and 0 <= r["failure_probability"] <= 1
    assert r["risk_level"] in {"green", "orange", "red"}
