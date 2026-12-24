# Technical report

## Problem and target
Binary label: remaining useful life <= 30 cycles. RUL is used only to build the label and to evaluate; it is never a feature. Unit ID and cycle number are also excluded.

## Data
See `data_quality_report.md`. No missing values or duplicates were found. Outliers are kept because degradation produces extremes. Noise is reduced with causal rolling means.

## Features
| Feature | Meaning | Why |
|---|---|---|
| raw sensor | current reading | present state |
| mean5/15/30 | rolling average | removes noise |
| std5/15/30 | rolling spread | instability (covers temperature and pressure variation) |
| min/max5/15/30 | rolling extremes | spikes and drops |
| diff1/5 | change from 1 or 5 cycles ago | speed of change |
| trend | mean5 - mean30 | drift direction |

## Validation design
Engines, not rows, are split 80/20, so one engine never appears on both sides. Hyperparameters and model choice use GroupKFold PR-AUC on the 80 training engines. Thresholds use the 20 validation engines: alert maximises F1; warning is the highest threshold with recall >= 0.95 (capped at the alert value). The official test set is used only for reporting. This is a split by engine, not by calendar date, since the data has no dates.

## Results
Selected: **logistic_regression**. Official test set: precision 0.852, recall 0.813, F1 0.832, PR-AUC 0.932, ROC-AUC 0.998, false-positive rate 0.004. TN 12717, FP 47, FN 62, TP 270.
Accuracy is 0.992, but always predicting "healthy" would already score 0.975. Full tables: `reports/model_evaluation_report.md`.

## Early warning
On 20 held-out run-to-failure engines, 20 reached the alert level. The median first alert came 33 cycles before failure.

## Business reading
A false negative is a missed failure; a false positive is an unnecessary inspection. Lowering the threshold trades more inspections for fewer misses. The right point needs the plant's real costs. Feature contributions show association, not the cause of failure.

## Limitations
- The data is **simulated turbofan engines**, a stand-in for factory machinery.
- Time is measured in cycles, not hours, so there is **no 24-hour warning claim** and no 3/12/24-hour windows. Windows are 5, 15 and 30 cycles.
- There is no high-frequency vibration signal, so **FFT is not implemented**.
- One operating condition and one fault mode (FD001). No validation on real plant data.
- Scores are not calibrated probabilities.
- Thresholds come from 20 validation engines and use no real maintenance costs.
- The test set was reported for all four models; it was not used for selection or thresholds. Choosing a different model because of test scores would break that.
- LSTM/GRU were not tried.
