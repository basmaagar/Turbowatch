import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.data.load import load_cmapss
from src.models.narrative import build_text, describe_feature
from src.models.predict import Predictor


def test_describe_feature():
    long, short = describe_feature("sensor_2_slope_10")
    assert "T24" in long and "évolution sur 10 cycles" in long and "T24" in short
    assert describe_feature("cycle")[0].startswith("l'âge")
    assert describe_feature("weird_name") == ("weird_name", "weird_name")


def test_text_mentions_level_and_cycles():
    res = {"risk_level": "orange", "rul_cycles": 48.0, "failure_probability": 0.31}
    paras = build_text(res, [{"feature": "sensor_7_mean_30", "value": 1.0, "contribution": -9.0}], 30, 12.4)
    text = " ".join(paras)
    assert "À surveiller" in text and "48 cycles" in text and "raccourcit" in text and "±12" in text


def test_shap_additivity(trained_env):
    """base value + sum of all SHAP values must equal the model output (SHAP's defining property)."""
    p = Predictor(trained_env["models"])
    eng = load_cmapss("test", raw_dir=trained_env["raw"])
    readings = eng[eng.unit_id == 1].drop(columns="unit_id")
    x = p._features_row(readings)
    xs = p.rul_model.named_steps["scaler"].transform(x)
    ex = p._explainer()
    sv = np.asarray(ex.shap_values(xs))[0]
    base = float(np.ravel(ex.expected_value)[0])
    pred = float(p.rul_model.named_steps["model"].predict(xs)[0])
    assert base + sv.sum() == pytest.approx(pred, abs=1e-2)


def test_explain_endpoint(trained_env):
    from api.main import app

    df = load_cmapss("test", raw_dir=trained_env["raw"])
    eng = df[df.unit_id == 2].tail(40).drop(columns="unit_id")
    with TestClient(app) as c:
        r = c.post("/explain", json={"unit_id": 2, "readings": eng.to_dict("records")})
    assert r.status_code == 200
    body = r.json()
    assert len(body["factors"]) == 5 and all("label" in f for f in body["factors"])
    assert "cycles" in " ".join(body["paragraphs"]) and body["risk_level"] in {"green", "orange", "red"}