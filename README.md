# Industrial Machinery Predictive Maintenance

## Business problem
Unexpected failures cause downtime and cost. This system flags an engine that is likely to fail within 30 cycles so maintenance can be planned.

## Objectives
Clean sensor data, build time-series features, compare models, explain predictions, serve them through an API and a dashboard.

## Dataset
NASA C-MAPSS FD001 (Saxena et al., 2008, NASA Prognostics Center of Excellence). 100 training engines run to failure, 100 test engines cut off early with true remaining life. Downloaded automatically from a public GitHub mirror (see `configs/config.yaml`); cite NASA as the source. Sensors are anonymised here as s1–s21.

## Stack
Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, MLflow, SHAP, Matplotlib, Seaborn, FastAPI, Streamlit.

## Structure
`src/` pipeline, `api/` service, `app/` dashboard, `notebooks/`, `models/`, `reports/`, `tests/`, `configs/`, `docs/`.

## Method
- Preprocessing: de-duplicate, forward-fill within an engine, drop near-constant sensors (decided on training engines only).
- Features: rolling mean/std/min/max, lag differences and short-minus-long trend, all causal and per engine.
- Models: Logistic Regression, Random Forest, XGBoost, LightGBM with class weights and grouped cross-validation.
- Explainability: feature importance and SHAP (`reports/figures/`).
- Prediction: `src/modeling/predict.py` returns Normal Operation / Warning / Maintenance Alert.

## Results
Selected: **logistic_regression**. Official test set: precision 0.852, recall 0.813, F1 0.832, PR-AUC 0.932, ROC-AUC 0.998, false-positive rate 0.004. TN 12717, FP 47, FN 62, TP 270.
Accuracy is 0.992, but always predicting "healthy" would already score 0.975. Full tables: `reports/model_evaluation_report.md`.

## Setup and reproduction
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.dataset
python -m src.modeling.train
python -m src.modeling.evaluate
python make_notebooks.py
python -m pytest -q
streamlit run app/streamlit_app.py
uvicorn api.main:app --reload     # second terminal; docs at http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## Limitations
- The data is **simulated turbofan engines**, a stand-in for factory machinery.
- Time is measured in cycles, not hours, so there is **no 24-hour warning claim** and no 3/12/24-hour windows. Windows are 5, 15 and 30 cycles.
- There is no high-frequency vibration signal, so **FFT is not implemented**.
- One operating condition and one fault mode (FD001). No validation on real plant data.
- Scores are not calibrated probabilities.
- Thresholds come from 20 validation engines and use no real maintenance costs.
- The test set was reported for all four models; it was not used for selection or thresholds. Choosing a different model because of test scores would break that.
- LSTM/GRU were not tried.

## Future work
Probability calibration, cost-based thresholds, FD002–FD004, RUL regression, sequence models, drift monitoring.
