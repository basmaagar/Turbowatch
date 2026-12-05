import pandas as pd

from src.data.load import add_failure_label, add_rul


def _toy():
    # engine 1 lives 5 cycles, engine 2 lives 3 cycles
    return pd.DataFrame({"unit_id": [1] * 5 + [2] * 3, "cycle": [1, 2, 3, 4, 5, 1, 2, 3]})


def test_rul_is_zero_at_last_cycle():
    out = add_rul(_toy(), cap=125)
    assert (out.groupby("unit_id").tail(1)["RUL"] == 0).all()


def test_rul_per_engine_values():
    out = add_rul(_toy(), cap=125)
    assert out.loc[out.unit_id == 1, "RUL"].tolist() == [4, 3, 2, 1, 0]
    assert out.loc[out.unit_id == 2, "RUL"].tolist() == [2, 1, 0]


def test_rul_is_capped():
    assert add_rul(_toy(), cap=2)["RUL"].max() == 2


def test_failure_label_threshold():
    out = add_failure_label(add_rul(_toy(), cap=125), horizon=1)
    assert out.loc[out.unit_id == 1, "imminent_failure"].tolist() == [0, 0, 0, 1, 1]
