"""Central configuration: paths, seeds, and target parameters."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
RUL_CAP = 125          # RUL is capped (piecewise-linear degradation)
FAILURE_HORIZON = 30   # N: imminent failure if RUL <= N cycles (configurable)
RISK_ORANGE = 2 * FAILURE_HORIZON  # predicted RUL <= 60 -> orange, <= N -> red
WINDOWS = (5, 10, 30)  # rolling windows (cycles)
MIN_RECALL = 0.80      # recall target used to choose the alert threshold

# C-MAPSS column names
INDEX_COLS = ["unit_id", "cycle"]
SETTING_COLS = [f"setting_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
CMAPSS_COLUMNS = INDEX_COLS + SETTING_COLS + SENSOR_COLS


def get_raw_dir() -> Path:
    return Path(os.getenv("PMX_RAW_DIR", ROOT / "data" / "raw"))


def get_model_dir() -> Path:
    return Path(os.getenv("PMX_MODEL_DIR", ROOT / "models"))


# kept for backward compatibility with download.py
RAW_DIR = get_raw_dir()
PROCESSED_DIR = ROOT / "data" / "processed"
