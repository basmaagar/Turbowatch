"""Serving logic shared by the API and the app. Reuses build_features, so preprocessing is
identical to training (tested in tests/test_features.py)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CMAPSS_COLUMNS, get_model_dir
from src.features.build import build_features

DISCLAIMER = "Decision-support tool only: the final decision belongs to the maintenance technician."


class Predictor:
    def __init__(self, model_dir: Path | None = None):
        d = Path(model_dir or get_model_dir())
        self.meta = json.loads((d / "meta.json").read_text())
        self.rul_model = joblib.load(d / "rul_model.joblib")
        self.failure_model = joblib.load(d / "failure_model.joblib")
        self._expl = None

    def risk_level(self, rul: float, proba: float) -> str:
        if rul <= self.meta["failure_horizon"] or proba >= self.meta["alert_threshold"]:
            return "red"
        if rul <= self.meta["risk_orange"]:
            return "orange"
        return "green"

    def _features_row(self, readings: pd.DataFrame) -> pd.DataFrame:
        df = readings.copy()
        df["unit_id"] = 1
        df = df[CMAPSS_COLUMNS].sort_values("cycle")
        feats = build_features(df, self.meta["sensors"], tuple(self.meta["windows"]))
        return feats[self.meta["features"]].tail(1)

    def predict_engine(self, readings: pd.DataFrame) -> dict:
        """`readings`: the engine's recent cycles (columns of CMAPSS_COLUMNS minus unit_id)."""
        x = self._features_row(readings)
        n = len(readings)
        rul = float(max(0.0, min(self.rul_model.predict(x)[0], self.meta["rul_cap"])))
        proba = float(self.failure_model.predict_proba(x)[0, 1])
        out = {
            "rul_cycles": round(rul, 1),
            "failure_probability": round(proba, 4),
            "imminent_failure": proba >= self.meta["alert_threshold"],
            "risk_level": self.risk_level(rul, proba),
            "n_cycles_used": int(n),
            "disclaimer": DISCLAIMER,
        }
        if n < max(self.meta["windows"]):
            out["warning"] = (
                f"Only {n} cycles provided; at least {max(self.meta['windows'])} are recommended "
                "for reliable rolling features."
            )
        return out

    def _explainer(self):
        if self._expl is None:
            import shap  # imported lazily: heavy, only needed for explanations

            self._expl = shap.TreeExplainer(self.rul_model.named_steps["model"])
        return self._expl

    def local_factors(self, readings: pd.DataFrame, top: int = 5) -> list[dict]:
        """Top features driving THIS RUL prediction (SHAP, in cycles; negative = shortens the RUL)."""
        x = self._features_row(readings)
        xs = self.rul_model.named_steps["scaler"].transform(x)
        sv = np.asarray(self._explainer().shap_values(xs))[0]
        cols = self.meta["features"]
        idx = np.argsort(np.abs(sv))[::-1][:top]
        return [{"feature": cols[i], "value": float(x.iloc[0, i]), "contribution": float(sv[i])} for i in idx]