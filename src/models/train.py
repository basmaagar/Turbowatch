"""Train RUL regressors and imminent-failure classifiers, log everything in MLflow.

Usage: python -m src.models.train            (full)
       python -m src.models.train --quick    (small models, 3 folds; for smoke tests)

Leakage guards: GroupKFold by engine; scaler lives INSIDE the sklearn Pipeline (fit on train folds
only); the official test set is only touched once, at the very end.
"""
import argparse
import json
import os
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, mean_absolute_error, precision_recall_curve,
    precision_score, recall_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from src.config import (
    FAILURE_HORIZON, MIN_RECALL, RISK_ORANGE, ROOT, RUL_CAP, SEED, SENSOR_COLS, WINDOWS, get_model_dir,
    get_raw_dir,
)
from src.data.load import add_failure_label, add_rul, load_cmapss, load_test_rul
from src.features.build import build_features, constant_sensors, feature_columns
from src.models.metrics import nasa_score, rmse

warnings.filterwarnings("ignore")


def _pipe(model):
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def regressors(quick: bool):
    n = 30 if quick else 200
    return {
        "baseline_mean": DummyRegressor(strategy="mean"),
        "random_forest": RandomForestRegressor(n_estimators=n, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "xgboost": XGBRegressor(n_estimators=n, max_depth=5, learning_rate=0.08, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=-1, random_state=SEED),
    }


def classifiers(quick: bool, pos_weight: float):
    n = 30 if quick else 200
    return {
        "baseline_prior": DummyClassifier(strategy="prior"),
        "random_forest": RandomForestClassifier(n_estimators=n, min_samples_leaf=5, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
        "xgboost": XGBClassifier(n_estimators=n, max_depth=5, learning_rate=0.08, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight, n_jobs=-1, random_state=SEED),
    }


BETA = 2.0  # F-beta with beta=2: a missed failure costs more than a false alarm
THRESHOLD_RULE = f"F{BETA:.0f} maximisé sous contrainte de rappel ≥ {MIN_RECALL:.2f} (prédictions hors-pli, validation croisée par moteur)"


def pick_threshold(y_true, proba, min_recall: float = MIN_RECALL, beta: float = BETA) -> float:
    """Threshold maximising F-beta among those reaching `min_recall` on out-of-fold predictions.
    (If none reaches it, the global F-beta maximiser is used.)"""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    p, r = prec[:-1], rec[:-1]
    f = (1 + beta**2) * p * r / np.maximum(beta**2 * p + r, 1e-12)
    ok = np.where(r >= min_recall)[0]
    if len(ok) == 0:
        return float(thr[int(np.argmax(f))])
    return float(thr[ok[np.argmax(f[ok])]])


def threshold_sweep(y_true, proba, grid=None) -> list[dict]:
    """Precision / recall at fixed thresholds: the evidence used to justify the chosen threshold."""
    y, grid = np.asarray(y_true), np.linspace(0.05, 0.95, 19) if grid is None else grid
    rows = []
    for t in grid:
        pred = np.asarray(proba) >= t
        tp = int((pred & (y == 1)).sum())
        rows.append({"threshold": round(float(t), 2), "precision": round(tp / max(int(pred.sum()), 1), 4),
                     "recall": round(tp / max(int((y == 1).sum()), 1), 4)})
    return rows


def confusion(y_true, proba, thr) -> list[list[int]]:
    """[[TN, FP], [FN, TP]]"""
    return confusion_matrix(y_true, (np.asarray(proba) >= thr).astype(int), labels=[0, 1]).tolist()


def clf_metrics(y_true, proba, thr) -> dict:
    pred = (np.asarray(proba) >= thr).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def train(model_dir: Path | None = None, raw_dir: Path | None = None, quick: bool = False,
          tracking_uri: str | None = None, experiment: str = "predictive-maintenance") -> dict:
    model_dir = Path(model_dir or get_model_dir())
    model_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'mlflow.db'}")
    artifact_root = os.getenv("MLFLOW_ARTIFACT_ROOT")  # set in Docker so the MLflow server can serve artifacts
    if artifact_root and mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_root)
    mlflow.set_experiment(experiment)

    # ---- data & targets -------------------------------------------------
    train_df = add_failure_label(add_rul(load_cmapss("train", raw_dir=raw_dir)))
    sensors = [s for s in SENSOR_COLS
               if s not in constant_sensors(train_df)]
    feats = build_features(train_df, sensors)
    cols = feature_columns(feats)
    X, groups = feats[cols], feats["unit_id"].to_numpy()
    y_rul = train_df.sort_values(["unit_id", "cycle"])["RUL"].to_numpy()
    y_fail = train_df.sort_values(["unit_id", "cycle"])["imminent_failure"].to_numpy()
    cv = GroupKFold(n_splits=3 if quick else 5)

    # ---- regression -----------------------------------------------------
    reg_results = {}
    for name, model in regressors(quick).items():
        with mlflow.start_run(run_name=f"rul_{name}"):
            oof = cross_val_predict(_pipe(model), X, y_rul, groups=groups, cv=cv)
            m = {"cv_rmse": rmse(y_rul, oof), "cv_mae": float(mean_absolute_error(y_rul, oof)),
                 "cv_nasa": nasa_score(y_rul, oof)}
            mlflow.log_params({"task": "rul", "model": name, "n_features": len(cols), "rul_cap": RUL_CAP,
                               "cv": "GroupKFold"})
            mlflow.log_metrics(m)
            reg_results[name] = m
    best_reg = min((k for k in reg_results if not k.startswith("baseline")), key=lambda k: reg_results[k]["cv_rmse"])

    # ---- classification -------------------------------------------------
    pos_weight = float((y_fail == 0).sum() / max((y_fail == 1).sum(), 1))
    clf_results, clf_thr, clf_oof = {}, {}, {}
    for name, model in classifiers(quick, pos_weight).items():
        with mlflow.start_run(run_name=f"failure_{name}"):
            proba = cross_val_predict(_pipe(model), X, y_fail, groups=groups, cv=cv, method="predict_proba")[:, 1]
            thr = pick_threshold(y_fail, proba) if not name.startswith("baseline") else 0.5
            m = {f"cv_{k}": v for k, v in clf_metrics(y_fail, proba, thr).items()}
            mlflow.log_params({"task": "failure", "model": name, "horizon": FAILURE_HORIZON, "threshold": thr,
                               "min_recall_target": MIN_RECALL, "imbalance": "class_weight"})
            mlflow.log_metrics(m)
            clf_results[name], clf_thr[name], clf_oof[name] = m, thr, proba
    best_clf = max((k for k in clf_results if not k.startswith("baseline")), key=lambda k: clf_results[k]["cv_pr_auc"])
    sweep = threshold_sweep(y_fail, clf_oof[best_clf])
    cm_cv = confusion(y_fail, clf_oof[best_clf], clf_thr[best_clf])

    # ---- final fit on ALL train engines + one-shot test evaluation -------------
    final_reg = _pipe(regressors(quick)[best_reg]).fit(X, y_rul)
    final_clf = _pipe(classifiers(quick, pos_weight)[best_clf]).fit(X, y_fail)

    test_df = load_cmapss("test", raw_dir=raw_dir)
    test_feats = build_features(test_df, sensors)
    last = test_feats.sort_values(["unit_id", "cycle"]).groupby("unit_id").tail(1).set_index("unit_id")
    true_rul = load_test_rul(raw_dir=raw_dir).loc[last.index].clip(upper=RUL_CAP)
    true_fail = (true_rul <= FAILURE_HORIZON).astype(int)
    pred_rul = final_reg.predict(last[cols])
    proba_test = final_clf.predict_proba(last[cols])[:, 1]
    test_metrics = {
        "rul_rmse": rmse(true_rul, pred_rul), "rul_mae": float(mean_absolute_error(true_rul, pred_rul)),
        "rul_nasa": nasa_score(true_rul, pred_rul),
        **{f"failure_{k}": v for k, v in clf_metrics(true_fail, proba_test, clf_thr[best_clf]).items()},
    }
    cm_test = confusion(true_fail, proba_test, clf_thr[best_clf])
    with mlflow.start_run(run_name="final_test_evaluation"):
        mlflow.log_params({"best_regressor": best_reg, "best_classifier": best_clf})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        for model, name in [(final_reg, "rul_model"), (final_clf, "failure_model")]:
            try:  # registry is optional (needs a backend that supports it)
                mlflow.sklearn.log_model(model, name=name, registered_model_name=f"pmx_{name}",
                                         serialization_format="cloudpickle")
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] MLflow registry skipped for {name}: {exc}")

    # ---- persist serving artifacts ------------------------------------------------------------
    joblib.dump(final_reg, model_dir / "rul_model.joblib")
    joblib.dump(final_clf, model_dir / "failure_model.joblib")
    meta = {
        "features": cols, "sensors": sensors, "windows": list(WINDOWS), "rul_cap": RUL_CAP,
        "failure_horizon": FAILURE_HORIZON, "risk_orange": RISK_ORANGE,
        "alert_threshold": clf_thr[best_clf], "best_regressor": best_reg, "best_classifier": best_clf,
        "cv": {"rul": reg_results, "failure": clf_results}, "test": test_metrics,
        "threshold_rule": THRESHOLD_RULE, "threshold_sweep": sweep,
        "confusion": {"cv": cm_cv, "test": cm_test},
    }
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = train(quick=args.quick)
    print(json.dumps({"best": [out["best_regressor"], out["best_classifier"]], "test": out["test"]}, indent=2))