"""Feature engineering. Everything here is CAUSAL: a row's features only use that
engine's current and past cycles, so the same function is valid in training and serving."""
import numpy as np
import pandas as pd

from src.config import SENSOR_COLS, SETTING_COLS, WINDOWS


def constant_sensors(train_df: pd.DataFrame, tol: float = 1e-8) -> list[str]:
    """Sensors with (almost) no variance on the TRAIN set."""
    return [c for c in SENSOR_COLS if train_df[c].std() <= tol]


def _slope(y: np.ndarray) -> float:
    n = len(y)
    if n < 2:
        return 0.0
    x = np.arange(n)
    return (n * (x * y).sum() - x.sum() * y.sum()) / (n * (x * x).sum() - x.sum() ** 2)


def build_features(df: pd.DataFrame, sensors: list[str], windows=WINDOWS) -> pd.DataFrame:
    """Return unit_id + cycle + settings + raw sensors + rolling mean/std/slope per window."""
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    parts = [df[["unit_id", "cycle", *SETTING_COLS, *sensors]]]
    g = df.groupby("unit_id")[sensors]
    for w in windows:
        mean = g.rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
        std = g.rolling(w, min_periods=1).std().reset_index(level=0, drop=True).fillna(0.0)
        slope = (
            g.rolling(w, min_periods=2).apply(_slope, raw=True).reset_index(level=0, drop=True).fillna(0.0)
        )
        parts.append(mean.add_suffix(f"_mean_{w}"))
        parts.append(std.add_suffix(f"_std_{w}"))
        parts.append(slope.add_suffix(f"_slope_{w}"))
    return pd.concat(parts, axis=1)


def feature_columns(feats: pd.DataFrame) -> list[str]:
    """Model input columns (everything except the engine identifier)."""
    return [c for c in feats.columns if c != "unit_id"]
