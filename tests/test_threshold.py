import numpy as np
import pandas as pd

from src.data.ai4i import FAILURE_MODES, split_xy
from src.models.train import confusion, pick_threshold, threshold_sweep


def _scores(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    return y, np.clip(0.25 + 0.5 * y + rng.normal(0, 0.18, n), 0, 1)


def test_threshold_reaches_recall_target():
    y, p = _scores()
    t = pick_threshold(y, p, min_recall=0.8)
    assert ((p >= t) & (y == 1)).sum() / (y == 1).sum() >= 0.8


def test_f2_is_not_more_conservative_than_precision_rule():
    y, p = _scores(1)
    assert pick_threshold(y, p, min_recall=0.8, beta=2.0) <= pick_threshold(y, p, min_recall=0.8, beta=0.5)


def test_sweep_recall_decreases_with_threshold():
    y, p = _scores(2)
    rec = [r["recall"] for r in threshold_sweep(y, p)]
    assert all(a >= b for a, b in zip(rec, rec[1:]))


def test_confusion_layout_and_total():
    y, p = _scores(3)
    cm = confusion(y, p, 0.5)
    assert sum(map(sum, cm)) == len(y) and cm[1][0] + cm[1][1] == (y == 1).sum()


def test_ai4i_split_drops_leaky_columns():
    df = pd.DataFrame({"udi": [1, 2], "product_id": ["a", "b"], "type": ["L", "M"], "air_temp_k": [300., 301.],
                       "machine_failure": [0, 1], **{m: [0, 1] for m in FAILURE_MODES}})
    X, y = split_xy(df)
    assert not set(FAILURE_MODES) & set(X.columns) and "udi" not in X and list(y) == [0, 1]
    assert {"type_L", "type_M"} <= set(X.columns)