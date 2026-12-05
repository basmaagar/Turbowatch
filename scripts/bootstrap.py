"""One-shot bootstrap used by `docker compose up` (idempotent).

1. makes sure the C-MAPSS files exist in data/raw (downloads them if not),
2. makes sure trained models exist in models/ (trains if not) and writes the SHAP figure.

Env: PMX_QUICK=1 -> small fast models (demo / smoke test); FORCE_RETRAIN=1 -> retrain even if models exist.
"""
import os
import sys

from src.config import get_model_dir, get_raw_dir
from src.data import download

NEEDED = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]


def have_data() -> bool:
    return all((get_raw_dir() / f).exists() for f in NEEDED)


def _train(quick: bool) -> None:
    from src.models.train import train

    train(quick=quick)


def _explain() -> None:
    from src.models import explain

    explain.main()


def main() -> None:
    if not have_data():
        print("C-MAPSS files not found: trying to download them...")
        download.main()
        if not have_data():
            sys.exit(
                "ERROR: could not get the C-MAPSS files. Download CMAPSSData.zip from NASA and put "
                f"{', '.join(NEEDED)} in ./data/raw/, then run again."
            )
    if (get_model_dir() / "meta.json").exists() and os.getenv("FORCE_RETRAIN") != "1":
        print("Trained models found: skipping training.")
        return
    quick = os.getenv("PMX_QUICK") == "1"
    print(f"Training models ({'quick' if quick else 'full'} mode), this can take several minutes...")
    _train(quick)
    try:
        _explain()
    except Exception as exc:  # noqa: BLE001 - the figure is optional
        print(f"[warn] SHAP figure skipped: {exc}")
    print("Bootstrap done.")


if __name__ == "__main__":
    main()