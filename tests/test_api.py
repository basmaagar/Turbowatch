import pytest
from fastapi.testclient import TestClient

from src.data.load import load_cmapss


@pytest.fixture()
def client(trained_env):
    from api.main import app
    with TestClient(app) as c:
        yield c


def _payload(trained_env, unit=1, n=40):
    df = load_cmapss("test", raw_dir=trained_env["raw"])
    eng = df[df.unit_id == unit].tail(n).drop(columns="unit_id")
    return {"unit_id": unit, "readings": eng.to_dict("records")}


def test_health_and_info(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["models_loaded"] is True and "llm_configured" in health
    assert "test" in client.get("/model/info").json()


def test_predict_rul_and_failure(client, trained_env):
    r = client.post("/predict/rul", json=_payload(trained_env))
    assert r.status_code == 200 and "rul_cycles" in r.json() and "disclaimer" in r.json()
    f = client.post("/predict/failure", json=_payload(trained_env))
    assert f.status_code == 200 and 0 <= f.json()["failure_probability"] <= 1


def test_batch(client, trained_env):
    body = {"engines": [_payload(trained_env, 1), _payload(trained_env, 2)]}
    r = client.post("/predict/batch", json=body)
    assert r.status_code == 200 and len(r.json()["predictions"]) == 2


def test_validation_errors_422(client, trained_env):
    bad = _payload(trained_env)
    del bad["readings"][0]["sensor_2"]
    assert client.post("/predict/rul", json=bad).status_code == 422
    assert client.post("/predict/rul", json={"readings": []}).status_code == 422
    bad2 = _payload(trained_env)
    bad2["readings"][0]["sensor_2"] = "abc"
    assert client.post("/predict/rul", json=bad2).status_code == 422


def test_short_history_warns(client, trained_env):
    r = client.post("/predict/rul", json=_payload(trained_env, n=5))
    assert r.status_code == 200 and "warning" in r.json()