"""Loading C-MAPSS and building the targets (RUL, imminent failure)."""
from pathlib import Path

import pandas as pd

from src.config import CMAPSS_COLUMNS, FAILURE_HORIZON, RUL_CAP, get_raw_dir


def load_cmapss(split: str = "train", subset: str = "FD001", raw_dir: Path | None = None) -> pd.DataFrame:
    """Read train_FDxxx.txt / test_FDxxx.txt (space-separated, no header)."""
    path = Path(raw_dir or get_raw_dir()) / f"{split}_{subset}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data.download`, place the real files in data/raw/, "
            "or generate demo data with `python scripts/make_synthetic.py`."
        )
    return pd.read_csv(path, sep=r"\s+", header=None, names=CMAPSS_COLUMNS)


def load_test_rul(subset: str = "FD001", raw_dir: Path | None = None) -> pd.Series:
    """Official true RUL for the last cycle of each test engine (index = unit_id)."""
    s = pd.read_csv(Path(raw_dir or get_raw_dir()) / f"RUL_{subset}.txt", header=None)[0]
    s.index = range(1, len(s) + 1)
    s.name = "RUL_true"
    return s


def add_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """RUL = max cycle of the engine - current cycle, capped at `cap`.

    Only valid for TRAIN data (engines run to failure).
    """
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["RUL"] = (max_cycle - out["cycle"]).clip(upper=cap)
    return out


def add_failure_label(df: pd.DataFrame, horizon: int = FAILURE_HORIZON) -> pd.DataFrame:
    """imminent_failure = 1 if RUL <= horizon else 0. Requires the RUL column."""
    out = df.copy()
    out["imminent_failure"] = (out["RUL"] <= horizon).astype(int)
    return out
