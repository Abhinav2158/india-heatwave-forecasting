# Methodology — Heatwave Definition, Data Splitting & Training Strategy

This document provides the full scientific and engineering rationale behind
the key methodological choices in the India Heatwave Forecasting pipeline.

---

## Table of Contents

1. [Heatwave Definition: Locally-Adaptive Percentile Threshold](#1-heatwave-definition-locally-adaptive-percentile-threshold)
2. [Leakage-Safe Data Split & Normalization](#2-leakage-safe-data-split--normalization)
3. [Class-Imbalance-Aware Loss Weighting](#3-class-imbalance-aware-loss-weighting)
4. [Detection-Style Evaluation Metrics](#4-detection-style-evaluation-metrics)
5. [Lead-Time Degradation Analysis](#5-lead-time-degradation-analysis)
6. [Explainability: Occlusion-Based Feature Importance](#6-explainability-occlusion-based-feature-importance)

---

## 1. Heatwave Definition: Locally-Adaptive Percentile Threshold

### The problem with a fixed national threshold

The India Meteorological Department (IMD) traditionally defines a heatwave
as Tmax ≥ 40 °C (or ≥ 45 °C for a "severe" heatwave) across all stations.
This **single national threshold is climatologically inappropriate** for a
country spanning:

- **Thar Desert (Rajasthan)**: mean pre-monsoon Tmax ~ 42–44 °C — a 40 °C day
  is *below average*, not a heatwave
- **Western Himalayas (Himachal Pradesh)**: mean pre-monsoon Tmax ~ 28–32 °C
  — a 38 °C day would be an extreme, unprecedented event yet falls *below*
  the IMD threshold
- **Coastal Kerala / Tamil Nadu**: Tmax rarely exceeds 38 °C even during the
  hottest periods, so the IMD threshold is virtually never triggered despite
  genuine heat stress events

A fixed threshold systematically **over-counts heatwaves in hot-dry regions**
and **under-counts them in moderate/coastal regions**, producing labels that
are climatologically biased and that a machine learning model will learn to
replicate rather than correct.

### The solution: per-grid-cell 95th percentile

Following WMO Expert Team recommendations and peer-reviewed heatwave
climatologies (Perkins & Alexander, 2013; Russo et al., 2014), this pipeline
defines a heatwave day at grid cell *(i, j)* as:

```
Heatwave(i,j,t) = 1   if   Tmax(i,j,t) > P95(i,j)   AND   anomaly(i,j,t) ≥ 3 °C
                  0   otherwise
```

where:
- **P95(i,j)** is the 95th percentile of daily Tmax at cell *(i,j)*,
  computed over training years only (≤ 2020)
- **anomaly(i,j,t)** = Tmax(i,j,t) − climatological mean Tmax at cell *(i,j)*

The dual condition (percentile exceedance **AND** absolute anomaly ≥ 3 °C)
prevents labeling noisy day-to-day fluctuations near the P95 boundary as
heatwaves — the event must be both statistically rare *and* materially
above the local mean.

### Why this matters for the model

- Labels reflect **genuine local extremes** everywhere on the grid, not just
  in the hottest regions
- The model learns to predict departures from local climatology, which is a
  more generalizable task than predicting whether a fixed temperature
  threshold is crossed
- Evaluation metrics (CSI, POD, FAR) become meaningful across all grid cells,
  not just the ones that happen to sit above 40 °C

---

## 2. Leakage-Safe Data Split & Normalization

### Temporal split driven by a real data gap

The merged NetCDF contains a **natural gap from 2020-07-10 to 2020-12-31**
(a merge artifact between the ERA5 and CERES source records). Rather than
treating this as missing data to impute, the pipeline uses it as a clean
temporal boundary:

| Split | Period | Size |
|---|---|---|
| **Train** | 2001-01-01 to 2020-07-09 | ~7,100 days |
| **Val** | 2021-01-01 to 2022-12-31 | ~730 days |
| **Test** | 2023-01-01 to 2025-12-31 | ~1,095 days |

The ≥6-month gap between train and val ensures there is **no autocorrelation
leakage** across the split boundary — weather observations from late June 2020
cannot influence the validation set starting in January 2021.

### Normalization computed on training data only

All Z-score normalization statistics (mean, standard deviation per channel)
are computed **exclusively on training-period data**. These same statistics
are applied to val and test sets — and critically, to live inference in the
Flask app. This prevents:

- **Direct leakage**: if val/test data were included in the normalization,
  the model would "see" future statistical properties during training
- **Threshold leakage**: the P95 heatwave threshold is also computed on
  training years only — if future years (which may be warmer due to climate
  trends) contributed to the percentile, the threshold would be artificially
  inflated, reducing apparent heatwave counts in the training set

### Practical implication

Every derived quantity — normalization stats, P95 thresholds, climatological
means — is a function of training data only. This is enforced in the pipeline
by computing these values *before* the val/test data is even loaded into
the sequence arrays.

---

## 3. Class-Imbalance-Aware Loss Weighting

### The imbalance problem

Heatwave days constitute roughly **5% of all pixel-days** in the training
set (by construction — they are the top 5th percentile). A model trained
with standard MSE loss can achieve low overall error by simply predicting
near-average temperatures everywhere, effectively ignoring the rare
heatwave events that are the actual prediction target.

### Weighted training loss

During training, the MSE loss is computed with **extra weight on pixel-days
where the true Tmax exceeds the local P95 threshold**:

```
L_train = (1/N) Σ  w(i,j,t) · [ŷ(i,j,t) − y(i,j,t)]²
```

where `w(i,j,t) = hw_weight` if `y(i,j,t) > P95(i,j)`, else `w(i,j,t) = 1`.

The `hw_weight` is set proportional to the inverse class frequency
(typically 3–5×), so the model pays a disproportionate penalty for
under-predicting during genuine heatwave conditions.

### Why validation loss stays unweighted

The validation loss used for **early stopping** is standard (unweighted) MSE.
This is critical:

- If validation loss were also HW-weighted, the "best epoch" would be
  selected based on a loss function dominated by rare events, making
  the selection **high-variance** and sensitive to the specific heatwave
  days that happen to fall in the validation set
- Unweighted validation loss selects the epoch with the best *overall*
  temperature prediction skill, which empirically also produces good
  heatwave detection (because accurately predicting Tmax inherently
  improves threshold-exceedance detection)
- This separation follows the standard practice of using a clean,
  unmodified loss for model selection while using a task-specific loss
  for gradient updates

---

## 4. Detection-Style Evaluation Metrics

### Beyond RMSE / R²

Regression metrics (RMSE, MAE, R²) measure how close the predicted Tmax
is to the observed Tmax in absolute terms. They are necessary but not
sufficient — a model with RMSE = 1.2 °C and R² = 0.954 might still
systematically fail to predict the specific days/locations where heatwave
thresholds are crossed.

### Binary detection metrics

For each pixel-day, the predicted Tmax is compared against the local P95
threshold to produce a binary heatwave prediction. This is evaluated with:

| Metric | Definition | Interpretation |
|---|---|---|
| **CSI** (Critical Success Index) | TP / (TP + FP + FN) | Balanced score; ignores true negatives (which are abundant and easy) |
| **POD** (Probability of Detection) | TP / (TP + FN) | What fraction of actual heatwaves did we catch? |
| **FAR** (False Alarm Ratio) | FP / (TP + FP) | What fraction of our heatwave alerts were false? |

These metrics are standard in meteorological forecast verification (WMO
guidelines) and are more operationally relevant than regression error: a
heat advisory system needs to know its hit rate and false alarm rate, not
its mean squared error.

---

## 5. Lead-Time Degradation Analysis

The pipeline evaluates the model at multiple forecast horizons (1, 2, 3, and
5 days ahead) using an **auto-regressive rollout**: the model's own Tmax
prediction at lead *k* is fed back as input for lead *k+1*.

This reveals how quickly skill degrades with increasing lead time — a
critical property for an operational forecast system. The results show:

| Lead (days) | RMSE (°C) | R² |
|---|---|---|
| +1 | 1.40 | 0.946 |
| +2 | 1.84 | 0.906 |
| +3 | 2.16 | 0.871 |
| +5 | 2.52 | 0.823 |

Skill remains usable through day 3 (RMSE < 2.2 °C, R² > 0.87) and degrades
gracefully to day 5. This is consistent with the inherent predictability
limit of mesoscale temperature forecasts.

---

## 6. Explainability: Occlusion-Based Feature Importance

To interrogate what the model has learned, the pipeline performs
**occlusion-based feature importance**: each of the 12 input channels is
replaced (one at a time) with its training-set mean, and the increase in
test-set RMSE is measured.

Channels whose occlusion causes the largest RMSE increase are the most
important to the model's predictions. This approach:

- Requires **no modification** to the model architecture (unlike
  gradient-based methods that may require hooks or surrogate models)
- Measures importance in the **test set's natural distribution**, not on
  synthetic perturbations
- Provides a direct, interpretable answer: "if we lost access to this
  variable, how much worse would forecasts get?"

---

## References

- Perkins, S. E., & Alexander, L. V. (2013). On the measurement of heat
  waves. *Journal of Climate*, 26(13), 4500–4517.
- Russo, S., et al. (2014). Magnitude of extreme heat waves in present
  climate and their projection in a warming world. *JGR Atmospheres*,
  119(22), 12500–12512.
- WMO (2018). *Guidelines on the Definition and Monitoring of Extreme
  Weather and Climate Events*. WMO-No. 1236.
