"""SHAP global explanation of the RUL model. Usage: python -m src.models.explain"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.config import ROOT, SEED
from src.data.load import add_rul, load_cmapss
from src.features.build import build_features
from src.models.predict import Predictor


def main(n_samples: int = 500, top: int = 15) -> None:
    p = Predictor()
    train_df = add_rul(load_cmapss("train"))
    feats = build_features(train_df, p.meta["sensors"], tuple(p.meta["windows"]))
    X = feats[p.meta["features"]].sample(n_samples, random_state=SEED)
    scaler, model = p.rul_model.named_steps["scaler"], p.rul_model.named_steps["model"]
    Xs = scaler.transform(X)
    sv = shap.TreeExplainer(model).shap_values(Xs)
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[::-1][:top][::-1]
    plt.figure(figsize=(8, 6))
    plt.barh([p.meta["features"][i] for i in order], imp[order])
    plt.xlabel("mean |SHAP value| (cycles of RUL)")
    plt.title("Top features driving the RUL prediction")
    plt.tight_layout()
    out = ROOT / "docs" / "shap_summary.png"
    plt.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
