# Model evaluation report

Selected model: **logistic_regression** (highest grouped-CV PR-AUC).
Warning threshold 0.726, alert threshold 0.795 (both chosen on validation engines).

## Validation

| Model | accuracy | precision | recall | f1 | roc_auc | pr_auc | false_positive_rate |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.978 | 0.926 | 0.932 | 0.929 | 0.997 | 0.985 | 0.013 |
| random_forest | 0.976 | 0.917 | 0.929 | 0.923 | 0.996 | 0.981 | 0.015 |
| xgboost | 0.978 | 0.937 | 0.915 | 0.926 | 0.996 | 0.980 | 0.011 |
| lightgbm | 0.978 | 0.925 | 0.934 | 0.929 | 0.997 | 0.985 | 0.014 |

## Official test set

| Model | accuracy | precision | recall | f1 | roc_auc | pr_auc | false_positive_rate |
|---|---|---|---|---|---|---|---|
| logistic_regression | 0.992 | 0.852 | 0.813 | 0.832 | 0.998 | 0.932 | 0.004 |
| random_forest | 0.990 | 0.841 | 0.732 | 0.783 | 0.997 | 0.895 | 0.004 |
| xgboost | 0.990 | 0.844 | 0.765 | 0.803 | 0.997 | 0.900 | 0.004 |
| lightgbm | 0.991 | 0.815 | 0.825 | 0.820 | 0.998 | 0.911 | 0.005 |

Confusion matrix, selected model [[TN, FP], [FN, TP]]: [[12717, 47], [62, 270]]

## Early warning on validation engines

{"engines": 20, "engines_alerted": 20, "median_first_alert_rul": 33.0, "engines_first_alert_before_horizon": 12}

## Top model features

- s11_trend: 0.024
- s14_std30: 0.023
- s20_trend: 0.022
- s13_std30: 0.022
- s8_trend: 0.020
- s7_std30: 0.019
- s9_std30: 0.017
- s11_std30: 0.017
- s13_trend: 0.016
- s4_trend: 0.016
- s12_trend: 0.015
- s2_min15: 0.015
- s11_min30: 0.013
- s7_trend: 0.013
- s14_std15: 0.012

## Strongest absolute correlations with the label (training)

- s11_mean5: 0.697
- s4_mean5: 0.696
- s15_mean5: 0.693
- s3_mean15: 0.693
- s17_mean15: 0.689
- s15_mean15: 0.688
- s21_mean5: 0.688
- s17_mean5: 0.686
- s4_mean15: 0.684
- s21_mean15: 0.684
