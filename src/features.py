"""Causal time-series features: each row uses only its own and earlier cycles of the same engine."""
import pandas as pd

from src.dataset import SENSORS


def select_sensors(train_df, min_unique=3):
    """Fit on training engines only: drop constant / near-discrete sensors."""
    return [s for s in SENSORS if train_df[s].nunique() >= min_unique]


def build_features(df, sensors, windows, lags):
    df = df.sort_values(["unit", "cycle"])
    grouped = df.groupby("unit")[sensors]
    parts = [df[sensors]]
    for w in windows:
        roll = grouped.rolling(w, min_periods=1)
        for stat in ("mean", "std", "min", "max"):
            out = getattr(roll, stat)().reset_index(level=0, drop=True)
            if stat == "std":
                out = out.fillna(0.0)
            parts.append(out.add_suffix(f"_{stat}{w}"))
    for lag in lags:
        parts.append((df[sensors] - grouped.shift(lag)).fillna(0.0).add_suffix(f"_diff{lag}"))
    out = pd.concat(parts, axis=1)
    short, long = min(windows), max(windows)
    trend = {f"{s}_trend": out[f"{s}_mean{short}"] - out[f"{s}_mean{long}"] for s in sensors}
    return pd.concat([out, pd.DataFrame(trend, index=out.index)], axis=1)
