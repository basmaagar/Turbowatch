"""Download the datasets into data/raw.  Usage: python -m src.data.download"""
import io
import shutil
import zipfile

import requests

from src.config import get_raw_dir

CMAPSS_URLS = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
]
AI4I_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"


def _extract(content: bytes) -> None:
    raw = get_raw_dir()
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        zf.extractall(raw)
    for inner in list(raw.rglob("*.zip")):  # zips nested inside the zip
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(raw)
        inner.unlink()
    for f in list(raw.rglob("*.txt")) + list(raw.rglob("*.csv")):  # flatten subfolders
        if f.parent != raw:
            shutil.move(str(f), raw / f.name)


def _get(url: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def main() -> None:
    raw = get_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    if (raw / "train_FD001.txt").exists():
        print("C-MAPSS already present, skipping.")
    else:
        for url in CMAPSS_URLS:
            try:
                print(f"Downloading C-MAPSS from {url}")
                _extract(_get(url))
                if (raw / "train_FD001.txt").exists():
                    print("  OK")
                    break
            except Exception as exc:  # noqa: BLE001
                print(f"  failed: {exc}")
        else:
            print("C-MAPSS download failed: place train/test/RUL_FD001.txt in data/raw/ manually.")
    if (raw / "ai4i2020.csv").exists():
        print("AI4I already present, skipping.")
    else:
        try:
            _extract(_get(AI4I_URL))
            print("AI4I OK")
        except Exception as exc:  # noqa: BLE001
            print(f"AI4I failed (not needed for the current pipeline): {exc}")


if __name__ == "__main__":
    main()