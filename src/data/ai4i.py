"""AI4I 2020 Predictive Maintenance dataset (UCI): loading, cleaning, leakage guard."""
from pathlib import Path

import pandas as pd

from src.config import get_raw_dir

RENAME = {
    "UDI": "udi", "Product ID": "product_id", "Type": "type", "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k", "Rotational speed [rpm]": "rot_speed_rpm",
    "Torque [Nm]": "torque_nm", "Tool wear [min]": "tool_wear_min", "Machine failure": "machine_failure",
}
# Machine failure is the OR of these five failure modes: using them as inputs would leak the target.
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]
IDENTIFIERS = ["udi", "product_id"]


def load_ai4i(raw_dir: Path | None = None) -> pd.DataFrame:
    path = Path(raw_dir or get_raw_dir()) / "ai4i2020.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data.download` or place ai4i2020.csv in data/raw/.")
    return pd.read_csv(path).rename(columns=RENAME)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features without identifiers and WITHOUT the failure-mode columns (leakage guard); type is one-hot encoded."""
    X = df.drop(columns=IDENTIFIERS + FAILURE_MODES + ["machine_failure"])
    return pd.get_dummies(X, columns=["type"], dtype=int), df["machine_failure"]