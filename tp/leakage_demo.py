"""TP / demo: how data leakage inflates RUL performance.

Run: python -m tp.leakage_demo

Setup A (WRONG): random row-level split + scaler fitted on ALL data.
  Rows of the same engine land in train and validation -> the model has seen near-identical
  neighbouring cycles of the validation engines.
Setup B (RIGHT): split BY ENGINE, scaler fitted inside the pipeline on train folds only.

Exercise: explain why A looks better, then find a third leak (hint: fit SMOTE or a feature
selector before splitting; or use the AI4I failure-mode columns TWF/HDF/PWF/OSF/RNF as inputs).
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SENSOR_COLS, SEED
from src.data.load import add_rul, load_cmapss
from src.features.build import build_features, constant_sensors, feature_columns
from src.models.metrics import rmse


def main():
    df = add_rul(load_cmapss("train")).sort_values(["unit_id", "cycle"])
    sensors = [s for s in SENSOR_COLS if s not in constant_sensors(df)]
    feats = build_features(df, sensors)
    X, y, groups = feats[feature_columns(feats)].to_numpy(), df["RUL"].to_numpy(), feats["unit_id"].to_numpy()
    rf = lambda: RandomForestRegressor(n_estimators=25, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=SEED)

    Xs_leaky = StandardScaler().fit_transform(X)  # scaler sees validation rows
    leaky = cross_val_predict(rf(), Xs_leaky, y, cv=KFold(3, shuffle=True, random_state=SEED))
    clean = cross_val_predict(make_pipeline(StandardScaler(), rf()), X, y, groups=groups, cv=GroupKFold(3))
    print(f"A  leaky  (row split + global scaler): RMSE = {rmse(y, leaky):.2f}")
    print(f"B  correct (GroupKFold by engine)      : RMSE = {rmse(y, clean):.2f}")
    print("The gap is the optimism caused by leakage: B is the number to report.")


if __name__ == "__main__":
    main()
