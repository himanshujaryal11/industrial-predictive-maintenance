# Presentation preparation

**30-second pitch:** I built a system that flags engines likely to fail within 30 cycles, using NASA simulated sensor histories, with an API and dashboard.

**Why predictive maintenance?** Reactive repair causes unplanned downtime; fixed schedules replace healthy parts.

**Why C-MAPSS over AI4I?** AI4I has no real sequence, so rolling windows and early warning would be meaningless.

**Sensor processing?** Forward fill within an engine, drop near-constant sensors, smooth with trailing windows.

**Rolling window / lag?** A window summarises the last N cycles; a lag compares now with k cycles ago. Both look only backwards.

**FFT?** Turns a fast waveform into frequencies. Not used: there is one reading per cycle and no vibration waveform.

**Target?** 1 if remaining life <= 30 cycles.

**Data leakage?** Future information reaching the model. Prevented by engine-level splits, trailing windows, excluding RUL/cycle, and a test that checks adding future rows changes nothing.

**Temporal validation?** Order is preserved inside each engine and whole engines are held out. No calendar dates exist.

**Why did logistic_regression win?** Highest grouped-CV PR-AUC. The likely reason is that degradation trends are close to linear after feature engineering; that is an interpretation, not something I tested.

**What is XGBoost?** Trees added one at a time, each correcting the errors of the ones before.

**Tuning?** Small random search with grouped 3-fold CV. It was deliberately small because of time.

**Precision vs recall?** Precision: how many alerts were right. Recall: how many failing-soon cycles were caught (81% on test). Rows are cycles, not separate failures.

**False-positive rate?** Healthy cycles wrongly alerted: 0.4%.

**Why not accuracy?** Always saying healthy scores 97.5%.

**Thresholds?** Chosen on validation engines, not on test.

**Class imbalance?** Class weights; no synthetic oversampling.

**MLflow?** Records parameters and metrics of each run so results can be compared.

**SHAP?** Shows how much each feature pushed a prediction up or down. It is not proof of cause.

**Serialization?** joblib saves the fitted pipeline; metadata stores sensors, windows and thresholds. Load only trusted pickle files.

**FastAPI / Streamlit?** API for other systems, dashboard for people. Both use the same Predictor class, so preprocessing matches.

**Biggest limitation?** Simulated aircraft engines, not factory machines.

**Did you use AI help?** Answer honestly and follow Axlero's rules. Be ready to run the code and explain each file.
