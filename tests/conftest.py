"""Session fixture: synthetic data + a quick training run, shared by feature and API tests."""
import pytest

from src.data.synthetic import make_cmapss


@pytest.fixture(scope="session")
def trained_env(tmp_path_factory):
    import os

    base = tmp_path_factory.mktemp("pmx")
    raw, models = base / "raw", base / "models"
    make_cmapss(raw, n_train=25, n_test=15, seed=1)
    os.environ["PMX_RAW_DIR"], os.environ["PMX_MODEL_DIR"] = str(raw), str(models)
    from src.models.train import train

    meta = train(model_dir=models, raw_dir=raw, quick=True, tracking_uri=f"sqlite:///{base / 'mlflow.db'}")
    yield {"raw": raw, "models": models, "meta": meta}
    os.environ.pop("PMX_RAW_DIR", None)
    os.environ.pop("PMX_MODEL_DIR", None)
