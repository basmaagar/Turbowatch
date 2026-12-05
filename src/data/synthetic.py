"""Synthetic FD001-like data, for tests and demos when the real files are unavailable.

NOT real turbofan data: same file format and a similar structure (7 constant sensors,
monotonic degradation drifting towards failure), so the whole pipeline can be exercised.
"""
from pathlib import Path

import numpy as np

CONSTANT_SENSORS = {1, 5, 6, 10, 16, 18, 19}  # constant in the real FD001


def _engine(rng, life, n_rows, base, drift, noise):
    t = np.arange(1, n_rows + 1)
    frac = (t / life) ** 2
    sens = base + drift * frac[:, None] + rng.normal(0, 1, (n_rows, 21)) * noise
    for s in CONSTANT_SENSORS:
        sens[:, s - 1] = base[s - 1]
    settings = rng.normal(0, [0.002, 0.0003, 1e-9], (n_rows, 3))
    return t, settings, sens


def _fmt(unit, t, settings, sens):
    rows = []
    for i in range(len(t)):
        floats = " ".join(f"{v:.5f}" for v in [*settings[i], *sens[i]])
        rows.append(f"{unit} {int(t[i])} {floats}")
    return rows


def make_cmapss(out_dir: Path, n_train: int = 100, n_test: int = 100, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = rng.uniform(10, 600, 21)
    drift = rng.choice([-1, 1], 21) * rng.uniform(0.5, 4, 21) * np.where(rng.random(21) < 0.5, 1, 0.3)
    noise = rng.uniform(0.1, 0.8, 21)

    train_rows = []
    for u in range(1, n_train + 1):
        life = int(rng.integers(130, 360))
        train_rows += _fmt(u, *_engine(rng, life, life, base, drift, noise))
    (out_dir / "train_FD001.txt").write_text("\n".join(train_rows) + "\n")

    test_rows, true_rul = [], []
    for u in range(1, n_test + 1):
        life = int(rng.integers(130, 360))
        cut = int(rng.integers(31, life - 1))
        t, st, se = _engine(rng, life, cut, base, drift, noise)
        test_rows += _fmt(u, t, st, se)
        true_rul.append(life - cut)
    (out_dir / "test_FD001.txt").write_text("\n".join(test_rows) + "\n")
    (out_dir / "RUL_FD001.txt").write_text("\n".join(str(r) for r in true_rul) + "\n")
