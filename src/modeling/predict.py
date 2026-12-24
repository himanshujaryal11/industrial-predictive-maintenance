"""Inference. Run: python -m src.modeling.predict path/to/history.csv"""
import json
import sys

import joblib
import pandas as pd

from src.dataset import ROOT, load_config
from src.features import build_features


class Predictor:
    def __init__(self, warning=None, alert=None):
        cfg = load_config()
        self.model = joblib.load(ROOT / cfg["paths"]["model"])
        self.meta = json.loads((ROOT / cfg["paths"]["metadata"]).read_text())
        self.warning = self.meta["warning_threshold"] if warning is None else warning
        self.alert = self.meta["alert_threshold"] if alert is None else alert
        if not 0 <= self.warning <= self.alert <= 1:
            raise ValueError("Need 0 <= warning <= alert <= 1")

    def status(self, p):
        if p >= self.alert:
            return "Maintenance Alert"
        return "Warning" if p >= self.warning else "Normal Operation"

    def predict_history(self, history):
        """history: consecutive cycles of ONE engine. Returns one result per cycle."""
        need = ["unit", "cycle"] + self.meta["sensors"]
        missing = sorted(set(need) - set(history.columns))
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        df = history[need].sort_values("cycle").reset_index(drop=True)
        if df.empty or df.unit.nunique() != 1:
            raise ValueError("Provide readings for exactly one engine")
        if df.isna().any().any():
            raise ValueError("Readings contain missing values")
        if len(df) > 1 and not (df.cycle.diff().iloc[1:] == 1).all():
            raise ValueError("Cycles must be consecutive with no duplicates")
        X = build_features(df, self.meta["sensors"], self.meta["windows"], self.meta["lags"])
        p = self.model.predict_proba(X[self.meta["feature_names"]])[:, 1]
        return pd.DataFrame({"cycle": df.cycle, "probability": p, "status": [self.status(v) for v in p]})

    def predict_latest(self, history):
        row = self.predict_history(history).iloc[-1]
        return {"cycle": int(row.cycle), "failure_probability": float(row.probability),
                "status": row.status, "horizon_cycles": self.meta["horizon_cycles"],
                "limited_history": len(history) < max(self.meta["windows"])}


if __name__ == "__main__":
    print(Predictor().predict_latest(pd.read_csv(sys.argv[1])))
