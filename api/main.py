"""FastAPI service. Run: uvicorn api.main:app --reload"""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

from src.config import SENSOR_COLS, SETTING_COLS
from src.models.predict import Predictor

_float = (float, Field(allow_inf_nan=False))
Reading = create_model(
    "Reading",
    cycle=(int, Field(ge=1)),
    **{c: _float for c in SETTING_COLS + SENSOR_COLS},
)


class EngineRequest(BaseModel):
    unit_id: int | None = None
    readings: list[Reading] = Field(min_length=1, max_length=1000,
                                    description="Recent cycles of one engine (>= 30 recommended).")


class BatchRequest(BaseModel):
    engines: list[EngineRequest] = Field(min_length=1, max_length=200)


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["predictor"] = Predictor()
    except FileNotFoundError:
        state["predictor"] = None  # /health will report it
    yield
    state.clear()


app = FastAPI(title="Predictive Maintenance API", version="1.0.0", lifespan=lifespan)


def _predictor() -> Predictor:
    p = state.get("predictor")
    if p is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Run `python -m src.models.train` first.")
    return p


def _predict(req: EngineRequest) -> dict:
    df = pd.DataFrame([r.model_dump() for r in req.readings])
    res = _predictor().predict_engine(df)
    if req.unit_id is not None:
        res["unit_id"] = req.unit_id
    return res


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": state.get("predictor") is not None}


@app.get("/model/info")
def model_info():
    m = _predictor().meta
    return {k: m[k] for k in ("best_regressor", "best_classifier", "alert_threshold", "failure_horizon",
                              "rul_cap", "windows", "cv", "test")}


@app.post("/predict/rul")
def predict_rul(req: EngineRequest):
    r = _predict(req)
    return {k: r[k] for k in r if k not in ("failure_probability", "imminent_failure")}


@app.post("/predict/failure")
def predict_failure(req: EngineRequest):
    r = _predict(req)
    return {k: r[k] for k in r if k != "rul_cycles"}


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    return {"predictions": [_predict(e) for e in req.engines]}
