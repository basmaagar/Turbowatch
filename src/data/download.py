"""Download the datasets into data/raw.

Usage: python -m src.data.download

If a download fails (NASA links move often), download manually and place:
  - C-MAPSS: train_FD001.txt, test_FD001.txt, RUL_FD001.txt in data/raw/
  - AI4I:    ai4i2020.csv in data/raw/
"""
import io
import zipfile

import requests

from src.config import RAW_DIR

SOURCES = {
    "cmapss": "https://data.nasa.gov/download/ff5v-kuh6/application%2Fzip",
    "ai4i": "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip",
}


def fetch_and_extract(name: str, url: str) -> None:
    print(f"Downloading {name} ...")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(RAW_DIR)
    print(f"  extracted to {RAW_DIR}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        try:
            fetch_and_extract(name, url)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED ({exc}). Download '{name}' manually, see module docstring.")


if __name__ == "__main__":
    main()
