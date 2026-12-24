import numpy as np
import pandas as pd

from src.dataset import add_rul, clean
from src.features import build_features


def frame(n=8):
    return pd.DataFrame({"unit": 1, "cycle": range(1, n + 1), "s2": np.arange(n, dtype=float)})


def full(n=8):
    df = frame(n)
    from src.dataset import SENSORS, SETTINGS
    for c in SENSORS + SETTINGS:
        if c not in df:
            df[c] = 1.0
    return df


def test_missing_values_are_filled_from_the_past():
    df = full()
    df.loc[3, "s2"] = np.nan
    assert clean(df).loc[3, "s2"] == 2.0


def test_rolling_and_lag_values():
    X = build_features(frame(), ["s2"], [3, 5], [1])
    assert X.loc[4, "s2_mean3"] == 3.0
    assert X.loc[4, "s2_diff1"] == 1.0


def test_no_future_leakage():
    a = build_features(frame(8), ["s2"], [3, 5], [1])
    b = build_features(frame(5), ["s2"], [3, 5], [1])
    pd.testing.assert_frame_equal(a.iloc[:5], b)


def test_engines_do_not_mix():
    two = pd.concat([frame(), frame().assign(unit=2, s2=100.0)], ignore_index=True)
    X = build_features(two, ["s2"], [3, 5], [1])
    assert X.loc[8, "s2_mean5"] == 100.0


def test_rul():
    assert add_rul(frame(5)).rul.tolist() == [4, 3, 2, 1, 0]
