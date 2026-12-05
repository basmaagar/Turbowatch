import pytest

from scripts import bootstrap


@pytest.fixture()
def dirs(tmp_path, monkeypatch):
    raw, models = tmp_path / "raw", tmp_path / "models"
    raw.mkdir(); models.mkdir()
    monkeypatch.setenv("PMX_RAW_DIR", str(raw))
    monkeypatch.setenv("PMX_MODEL_DIR", str(models))
    monkeypatch.delenv("FORCE_RETRAIN", raising=False)
    monkeypatch.delenv("PMX_QUICK", raising=False)
    calls = []
    monkeypatch.setattr(bootstrap, "_train", lambda quick: calls.append(("train", quick)))
    monkeypatch.setattr(bootstrap, "_explain", lambda: calls.append(("explain",)))
    return raw, models, calls


def _add_data(raw):
    for f in bootstrap.NEEDED:
        (raw / f).write_text("x")


def test_trains_when_models_missing(dirs):
    raw, models, calls = dirs
    _add_data(raw)
    bootstrap.main()
    assert calls == [("train", False), ("explain",)]


def test_skips_when_models_exist(dirs):
    raw, models, calls = dirs
    _add_data(raw); (models / "meta.json").write_text("{}")
    bootstrap.main()
    assert calls == []


def test_force_retrain_and_quick(dirs, monkeypatch):
    raw, models, calls = dirs
    _add_data(raw); (models / "meta.json").write_text("{}")
    monkeypatch.setenv("FORCE_RETRAIN", "1"); monkeypatch.setenv("PMX_QUICK", "1")
    bootstrap.main()
    assert calls[0] == ("train", True)


def test_missing_data_fails_with_clear_message(dirs, monkeypatch):
    _, _, calls = dirs
    monkeypatch.setattr(bootstrap.download, "main", lambda: None)  # simulate failed download
    with pytest.raises(SystemExit) as e:
        bootstrap.main()
    assert "data/raw" in str(e.value) and calls == []


def test_explain_failure_is_not_fatal(dirs, monkeypatch):
    raw, _, calls = dirs
    _add_data(raw)
    monkeypatch.setattr(bootstrap, "_explain", lambda: (_ for _ in ()).throw(RuntimeError("no shap")))
    bootstrap.main()
    assert calls == [("train", False)]