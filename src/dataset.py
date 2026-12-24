"""Download, load, validate and clean NASA C-MAPSS FD001."""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS
FILES = ["train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt"]


def load_config():
    return yaml.safe_load((ROOT / "configs/config.yaml").read_text())


def download(cfg):
    raw = ROOT / cfg["data"]["raw_dir"]
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (raw / name).exists():
            urllib.request.urlretrieve(f"{cfg['data']['base_url']}/{name}", raw / name)


def read_cmapss(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"Expected {len(COLUMNS)} columns, found {df.shape[1]}")
    df.columns = COLUMNS
    return df


def clean(df):
    """Drop duplicate (unit, cycle) rows; fill gaps using PAST values only."""
    df = df.drop_duplicates(["unit", "cycle"]).sort_values(["unit", "cycle"]).reset_index(drop=True)
    cols = SETTINGS + SENSORS
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    df[cols] = df.groupby("unit")[cols].ffill()
    return df


def add_rul(df, final_rul=None):
    """RUL = cycles left. final_rul (test set) = cycles left after each engine's last row."""
    df = df.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    extra = df["unit"].map(final_rul) if final_rul is not None else 0
    df["rul"] = last - df["cycle"] + extra
    return df


def load_data(cfg):
    download(cfg)
    raw = ROOT / cfg["data"]["raw_dir"]
    train = add_rul(clean(read_cmapss(raw / FILES[0])))
    final = pd.read_csv(raw / FILES[2], sep=r"\s+", header=None)[0]
    final.index = final.index + 1
    test = add_rul(clean(read_cmapss(raw / FILES[1])), final)
    h = cfg["target"]["horizon_cycles"]
    for frame in (train, test):
        frame["label"] = (frame["rul"] <= h).astype(int)
    return train, test


def quality_report(cfg, train, test):
    q1, q3 = train[SENSORS].quantile(0.25), train[SENSORS].quantile(0.75)
    iqr = q3 - q1
    out = ((train[SENSORS] < q1 - 1.5 * iqr) | (train[SENSORS] > q3 + 1.5 * iqr)).sum()
    constant = [c for c in SETTINGS + SENSORS if train[c].nunique() == 1]
    lines = [
        "# Data quality report", "",
        f"- Train: {len(train)} rows, {train.unit.nunique()} engines",
        f"- Test: {len(test)} rows, {test.unit.nunique()} engines",
        f"- Missing values (train): {int(train[COLUMNS].isna().sum().sum())}",
        f"- Duplicate unit/cycle rows after cleaning: {int(train.duplicated(['unit','cycle']).sum())}",
        f"- Data types: {train[COLUMNS].dtypes.astype(str).value_counts().to_dict()}",
        f"- Constant columns: {constant}",
        f"- Positive class share: train {train.label.mean():.3f}, test {test.label.mean():.3f}",
        "- Timestamps: none. `cycle` is a genuine ordered counter per engine; no resampling needed.",
        "", "## IQR outlier counts (kept, because extremes may be real degradation)", "",
        "| Sensor | Count |", "|---|---|",
    ] + [f"| {s} | {int(n)} |" for s, n in out[out > 0].items()]
    (ROOT / "reports/data_quality_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cfg = load_config()
    train, test = load_data(cfg)
    train.to_csv(ROOT / cfg["data"]["interim_dir"] / "train_clean.csv", index=False)
    test.to_csv(ROOT / cfg["data"]["interim_dir"] / "test_clean.csv", index=False)
    quality_report(cfg, train, test)
    print("train", train.shape, "test", test.shape)
