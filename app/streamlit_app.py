"""Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src.dataset import load_config, load_data
from src.modeling.predict import Predictor

st.set_page_config(page_title="Predictive Maintenance", layout="wide")


@st.cache_resource
def resources():
    return Predictor(), load_data(load_config())[1]


predictor, test = resources()
meta = predictor.meta
st.title("Turbofan Predictive Maintenance")
st.caption(f"Model: {meta['best_model']} | Flags failure within {meta['horizon_cycles']} cycles | "
           "NASA C-MAPSS simulated data")

source = st.sidebar.radio("Data source", ["NASA test engines", "Upload CSV"])
if source == "Upload CSV":
    upload = st.sidebar.file_uploader("History of one engine", type="csv")
    if upload is None:
        st.info("Upload a CSV with unit, cycle and sensor columns (see data/sample_engine.csv).")
        st.stop()
    history = pd.read_csv(upload)
else:
    unit = st.sidebar.selectbox("Engine", sorted(test.unit.unique()))
    history = test[test.unit == unit]
    cycle = st.sidebar.slider("Replay up to cycle", 1, int(history.cycle.max()), int(history.cycle.max()))
    history = history[history.cycle <= cycle]

try:
    out = predictor.predict_history(history)
except ValueError as e:
    st.error(str(e))
    st.stop()

latest = out.iloc[-1]
a, b, c = st.columns(3)
a.metric("Machine status", latest.status)
b.metric("Model failure score", f"{latest.probability:.1%}")
c.metric("Cycle", int(latest.cycle))
{"Maintenance Alert": st.error, "Warning": st.warning}.get(latest.status, st.success)(latest.status)
if len(history) < max(meta["windows"]):
    st.info("Short history: rolling features use fewer cycles than in a full window.")
st.caption(f"Warning at {predictor.warning:.2f}, alert at {predictor.alert:.2f}. "
           "Scores come from a class-weighted model and are not calibrated probabilities.")

monitor, performance = st.tabs(["Monitoring", "Model performance"])
with monitor:
    st.subheader("Score history")
    st.line_chart(out.set_index("cycle")["probability"])
    chosen = st.multiselect("Sensors", meta["sensors"], default=meta["sensors"][:3])
    for s in chosen:
        st.caption(s)
        st.line_chart(history.set_index("cycle")[s], height=180)
    st.subheader("Prediction history (latest 20)")
    st.dataframe(out.tail(20), hide_index=True)
with performance:
    st.subheader("Official test set")
    st.dataframe(pd.DataFrame(meta["test_metrics"]).T.drop(columns="confusion_matrix").astype(float).round(3))
    for name in ["confusion_matrix", "precision_recall", "feature_importance", "shap_summary"]:
        st.image(str(ROOT / "reports/figures" / f"{name}.png"))
