# Data quality report

- Train: 20631 rows, 100 engines
- Test: 13096 rows, 100 engines
- Missing values (train): 0
- Duplicate unit/cycle rows after cleaning: 0
- Data types: {'float64': 22, 'int64': 4}
- Constant columns: ['setting_3', 's1', 's5', 's10', 's16', 's18', 's19']
- Positive class share: train 0.150, test 0.025
- Timestamps: none. `cycle` is a genuine ordered counter per engine; no resampling needed.

## IQR outlier counts (kept, because extremes may be real degradation)

| Sensor | Count |
|---|---|
| s2 | 128 |
| s3 | 165 |
| s4 | 120 |
| s6 | 406 |
| s7 | 110 |
| s8 | 320 |
| s9 | 1686 |
| s11 | 167 |
| s12 | 146 |
| s13 | 161 |
| s14 | 1543 |
| s15 | 120 |
| s17 | 81 |
| s20 | 117 |
| s21 | 136 |
