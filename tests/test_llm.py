import pytest
from fastapi.testclient import TestClient

from src.data.load import load_cmapss
from src.models import llm

RES = {"risk_level": "orange", "rul_cycles": 55.0, "failure_probability": 0.12}
FACTORS = [{"feature": "sensor_7_mean_30", "value": 1.0, "contribution": -9.0}]


def _ask(monkeypatch, output=None, raises=False):
    monkeypatch.setenv("GEMINI_API_KEY", "test")

    def fake(prompt):
        if raises:
            raise RuntimeError("boom")
        return output

    monkeypatch.setattr(llm, "_generate", fake)
    return llm.rephrase(RES, FACTORS, 30, 12.4)


def test_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert llm.rephrase(RES, FACTORS, 30, 12.4) == (None, "no_key")


def test_accepts_text_with_known_numbers(monkeypatch):
    out = "Le moteur est à surveiller : environ 55 cycles restants (±12), risque de 12 % sur 30 cycles."
    assert _ask(monkeypatch, out) == (out, "ok")


def test_rejects_invented_numbers(monkeypatch):
    assert _ask(monkeypatch, "La panne surviendra dans 87 cycles.") == (None, "rejected")


def test_ignores_digits_inside_sensor_names(monkeypatch):
    out = "Le capteur P30 et T24 pèsent le plus, avec 55 cycles restants."
    assert _ask(monkeypatch, out)[1] == "ok"


def test_api_error_falls_back(monkeypatch):
    assert _ask(monkeypatch, raises=True) == (None, "error")


def test_endpoint_llm_and_fallback(trained_env, monkeypatch):
    from api.main import app

    df = load_cmapss("test", raw_dir=trained_env["raw"])
    body = {"readings": df[df.unit_id == 2].tail(40).drop(columns="unit_id").to_dict("records")}
    with TestClient(app) as c:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert "llm" not in c.post("/explain", json=body).json()
        assert c.post("/explain?use_llm=true", json=body).json()["llm"]["status"] == "no_key"
        monkeypatch.setenv("GEMINI_API_KEY", "test")
        monkeypatch.setattr(llm, "_generate", lambda p: "Reformulation sans chiffres. La décision revient au technicien.")
        r = c.post("/explain?use_llm=true", json=body).json()
        assert r["llm"] == {"text": "Reformulation sans chiffres. La décision revient au technicien.", "status": "ok"}
        assert r["paragraphs"]  # rule-based text is always present