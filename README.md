<p align="center">
  <h1 align="center">🌡️ India Heatwave Forecasting System</h1>
  <p align="center">
    <em>Spatiotemporal deep learning (ConvLSTM) for localized heatwave prediction and real-time risk mapping across India</em>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT">
    <img src="https://img.shields.io/badge/Built%20with-PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/Deployment-Flask-000000?logo=flask&logoColor=white" alt="Flask">
  </p>
</p>

---

## Why This Project Exists

Heatwaves are **India's deadliest natural disaster category**, killing more
people annually than floods, cyclones, or earthquakes combined. Yet most
public heat-alert systems rely on a fixed 40 °C national threshold — a
number that is ordinary weather in Rajasthan but would be unprecedented in
Himachal Pradesh. This project closes that gap: it builds a **localized,
ML-driven, multi-day spatial forecasting system** that defines heatwaves
relative to each grid cell's own climatology, trains a ConvLSTM on 20 years
of multi-source reanalysis data, and deploys a live Flask application that
serves interactive 5-day heatwave forecasts to any browser.

---

## What Makes This Technically Non-Trivial

- **Locally-adaptive heatwave definition** — Per-grid-cell 95th percentile
  threshold instead of one national number, because 40 °C is a heatwave in
  Himachal Pradesh but ordinary weather in Rajasthan.

- **Leakage-safe climatology** — The P95 threshold and all normalization
  statistics are computed strictly from training years only (≤ 2020). The
  train/val/test split is anchored to a real 6-month gap in the source
  record (not an arbitrary cut): train ≤ 2020 | val 2021–2022 | test ≥ 2023.

- **Class-imbalance-aware training** — Extra weight on above-threshold
  pixel-days during training loss, while validation loss stays unweighted
  so early stopping isn't destabilized by rare extreme events.

- **Detection-style evaluation** — Goes beyond RMSE/R² to CSI, POD, and FAR,
  because the real deliverable is *"did we correctly flag the heatwave,"*
  not just *"was the temperature close."*

- **Full XAI pass** — Occlusion-based feature importance and lead-time
  degradation analysis (1/2/3/5-day skill decay) show the model's behavior
  was interrogated, not just deployed.

- **End-to-end deployment** — A Flask app pulls live Open-Meteo data, runs
  it through the trained ConvLSTM, and serves interactive forecasts on a
  Leaflet map — not just a static notebook.

---

## Data Sources

| Source | Provider | Variables | Resolution |
|---|---|---|---|
| **ERA5** | ECMWF (Copernicus) | Tmax, Tmin, dewpoint, precip, surface pressure, wind speed, soil moisture | 1° × 1° daily |
| **CERES SYN1deg** | NASA | Net shortwave, longwave down, cloud fraction | 1° × 1° daily |
| **IMD** | India Met. Dept. | Station Tmax/Tmin (validation) | Station-level |

**Domain**: 6°N–38°N, 68°E–98°E (33 × 31 grid cells over India)
**Period**: 2001–2025 (with a documented data gap 2020-07-10 to 2020-12-31)

See [`data/README.md`](data/README.md) for full details and reproduction
instructions.

---

## Methodology

> Full details in [`docs/methodology.md`](docs/methodology.md)

**Heatwave label:**
```
Heatwave(i,j,t) = 1  if  Tmax(i,j,t) > P95(i,j)  AND  anomaly ≥ 3 °C
```
where P95 is the per-grid-cell 95th percentile of Tmax, computed on training
years only (≤ 2020).

**12 input channels:**

| # | Channel | Source |
|---|---|---|
| 1 | Tmax | ERA5 |
| 2 | Tmin | ERA5 |
| 3 | Dewpoint temperature | ERA5 |
| 4 | Precipitation (log) | ERA5 |
| 5 | Surface pressure | ERA5 |
| 6 | Wind speed (10 m) | ERA5 |
| 7 | Net shortwave radiation | CERES |
| 8 | Downwelling longwave | CERES |
| 9 | Cloud fraction | CERES |
| 10 | Soil moisture (0–7 cm) | ERA5 |
| 11 | Relative humidity | Derived |
| 12 | Diurnal temperature range | Derived |

**Model:** 2-layer ConvLSTM (64 → 32 hidden channels) + 1×1 conv head,
7-day input sequence, trained with HW-weighted MSE loss.

---

## Results

### Test-Set Performance

| Metric | Value |
|---|---|
| **RMSE** | 1.20 °C |
| **MAE** | 0.88 °C |
| **R²** | 0.954 |
| **Bias** | −0.03 °C |
| **CSI** (heatwave detection) | 0.568 |
| **POD** (probability of detection) | 0.652 |
| **FAR** (false alarm ratio) | 0.185 |

### Lead-Time Degradation

| Lead (days) | RMSE (°C) | R² |
|---|---|---|
| +1 | 1.40 | 0.946 |
| +2 | 1.84 | 0.906 |
| +3 | 2.16 | 0.871 |
| +5 | 2.52 | 0.823 |

> **Honest caveat:** CSI ≈ 0.57 means detection skill is solid but not
> perfect — the model catches about 65% of heatwave events (POD) with an
> 18.5% false alarm rate. Improving heatwave detection is an active area
> of future work (see [Future Work](#future-work) below).

---

## Architecture

> Full details in [`docs/architecture.md`](docs/architecture.md)

```mermaid
graph LR
    subgraph Data Preparation
        A["📦 Raw NetCDF<br/>(ERA5 + CERES + IMD)"] --> B["🔧 Preprocessing<br/>Merge · QC · Regrid"]
        B --> C["🏷️ Leakage-Safe Labeling<br/>P95 per cell (train only)"]
        C --> D["⚙️ Feature Engineering<br/>12 channels · Z-score norm"]
    end

    subgraph Model Training
        D --> E["🧠 ConvLSTM<br/>(2-layer, 64→32)"]
        E --> F["📉 HW-Weighted MSE<br/>(training loss)"]
        E --> G["📊 Unweighted MSE<br/>(val loss · early stop)"]
    end

    subgraph Evaluation & XAI
        E --> H["📋 Test Metrics<br/>RMSE · MAE · R²<br/>CSI · POD · FAR"]
        E --> I["📈 Lead-Time Analysis<br/>+1 · +2 · +3 · +5 days"]
        E --> J["🔍 Feature Importance<br/>Occlusion-based XAI"]
    end

    subgraph Live Deployment
        K["🌐 Open-Meteo API<br/>(live weather)"] --> L["🖥️ Flask App<br/>(cached inference<br/>every 3 hours)"]
        E -.->|"trained weights"| L
        L --> M["🗺️ Leaflet Map<br/>(interactive forecast<br/>+ heatwave advisories)"]
    end
```

---

## Key Figures

### Locally-Adaptive Heatwave Definition (P95 Threshold)
<p align="center">
  <img src="figures/fig06_relative_heatwave_definition.png" alt="Relative heatwave definition — P95 threshold varies by grid cell" width="90%">
</p>

### Heatwave Frequency (Annual & Monthly)
<p align="center">
  <img src="figures/fig07_heatwave_frequency.png" alt="Heatwave frequency — annual days and monthly distribution" width="90%">
</p>

### Lead-Time Degradation
<p align="center">
  <img src="figures/fig13_leadtime.png" alt="Forecast skill decay at +1, +2, +3, +5 day lead times" width="80%">
</p>

### Spatial Error Analysis
<p align="center">
  <img src="figures/fig11_spatial_error.png" alt="Spatial RMSE and bias maps over India" width="90%">
</p>

### Feature Importance (Occlusion-Based XAI)
<p align="center">
  <img src="figures/fig16_feature_importance.png" alt="Occlusion-based feature importance ranking" width="80%">
</p>

### Operational Forecast Maps
<p align="center">
  <img src="figures/fig17_forecast_maps.png" alt="Auto-regressive forecast visualization" width="90%">
</p>

<details>
<summary><strong>Additional figures available</strong></summary>

The full figure set (18+ figures including variable distributions, correlation
matrices, training curves, seasonal breakdowns, and case studies) can be
regenerated by running the pipeline:

```bash
python src/pipeline/heatwave_pipeline.py
python src/eda/heatwave_eda.py
```

Figures included in this repo but not embedded above:
- `fig14_case_study.png` — peak heatwave case study
- `fig15_training_curves.png` — training & validation loss curves

</details>

---

## Repository Structure

```
india-heatwave-forecasting/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # pip dependencies
├── environment.yml                    # Conda environment (alternative)
├── .gitignore                         # Excludes .nc, .npy, .pt, venv, etc.
│
├── src/
│   ├── pipeline/
│   │   └── heatwave_pipeline.py       # Full ML pipeline (Stages 0–12)
│   ├── eda/
│   │   └── heatwave_eda.py            # Standalone EDA (24 figures)
│   └── app/
│       └── app.py                     # Flask web app (Leaflet + live forecast)
│
├── models/
│   └── .gitkeep                       # Trained weights (download separately)
│
├── data/
│   └── README.md                      # Data sources & reproduction guide
│
├── figures/                           # Curated result figures (8 key plots)
│   ├── fig06_relative_heatwave_definition.png
│   ├── fig07_heatwave_frequency.png
│   ├── fig11_spatial_error.png
│   ├── fig13_leadtime.png
│   ├── fig14_case_study.png
│   ├── fig15_training_curves.png
│   ├── fig16_feature_importance.png
│   └── fig17_forecast_maps.png
│
├── docs/
│   ├── architecture.md                # Model & system architecture
│   └── methodology.md                 # Heatwave definition, splits, loss
│
└── notebooks/                         # Optional exploratory notebooks
    └── .gitkeep
```

---

## How to Run

### Prerequisites

- Python 3.9+
- CUDA-capable GPU recommended (CPU works but is slower for training)

### 1. Setup

```bash
# Clone the repository
git clone https://github.com/abhinav2158/india-heatwave-forecasting.git
cd india-heatwave-forecasting

# Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

Or with Conda:
```bash
conda env create -f environment.yml
conda activate heatwave-forecast
```

### 2. Obtain the data

Download `india_merged_2001_2025.nc` and place it in `data/`.
See [`data/README.md`](data/README.md) for sources and instructions.

Download (or regenerate) the India shapefile (`india.shp` + sidecar files)
and place alongside the NetCDF.

### 3. Run the full pipeline

```bash
python src/pipeline/heatwave_pipeline.py
```

This runs all 13 stages (data loading → EDA → heatwave labeling → feature
engineering → ConvLSTM training → evaluation → XAI → forecast demo) and
produces:
- `pipeline_outputs/models/ConvLSTM_best.pt` — trained weights
- `pipeline_outputs/arrays/` — preprocessed NumPy arrays
- `pipeline_outputs/figures/` — all 18+ result figures
- `pipeline_outputs/metrics/` — CSV metrics tables

### 4. Run standalone EDA

```bash
python src/eda/heatwave_eda.py
```

Generates 24 exploratory figures in `eda_outputs/`.

### 5. Launch the Flask app

```bash
# First, ensure model weights and preprocessed arrays are in place:
#   arrays/   → lats.npy, lons.npy, india_mask_2d.npy, tmax_p95.npy
#   models/   → ConvLSTM_best.pt
#   metrics/  → normalisation_stats.csv

python src/app/app.py
```

Open `http://localhost:5000` in your browser. The app:
- Pulls live weather data from the Open-Meteo API
- Runs it through the trained ConvLSTM
- Displays an interactive Leaflet map with click-to-forecast
- Shows 5-day heatwave advisories and top-3 hotspot rankings
- Refreshes the forecast cache every 3 hours

---

## Limitations & Honest Caveats

1. **Longwave radiation approximation**: The live forecast fills the
   `lw_down` channel with the training-period mean (a constant), because
   Open-Meteo's free tier does not provide surface downwelling longwave
   radiation. This removes a real daily signal that the model saw during
   training.

2. **Soil moisture depth mismatch**: The live forecast uses Open-Meteo's
   0–1 cm soil moisture layer, which is shallower than the ERA5 0–7 cm
   layer used in training. Absolute values differ.

3. **Net shortwave approximation**: Live `sw_net` uses raw shortwave
   radiation without albedo correction (no `sw_up` from Open-Meteo),
   whereas training used CERES net shortwave.

4. **Spatial resolution**: The 1° × 1° grid (~111 km) is coarse for
   localized heat advisories. Sub-grid variability (urban heat islands,
   topographic effects) is not captured.

5. **No persistence/climatology baseline comparison**: The current
   evaluation does not benchmark against naive baselines (e.g., "tomorrow's
   temperature = today's temperature"), which would contextualize the
   model's added value.

6. **Detection skill**: CSI ≈ 0.57 is solid but means roughly 1 in 3
   heatwave events are missed or falsely flagged. This is a scientific
   result, not a production-ready warning system.

---

## Future Work

- [ ] **Persistence & climatology baselines** — benchmark ConvLSTM against
  naive forecasts to quantify added skill
- [ ] **Finer spatial resolution** — move to 0.25° grid (ERA5 native) for
  more localized predictions
- [ ] **Ensemble uncertainty** — train an ensemble of ConvLSTMs or use MC
  dropout to provide confidence intervals on forecasts
- [ ] **Real longwave feed** — integrate a paid weather API or satellite
  product that provides real-time `lw_down`
- [ ] **Transformer / attention architectures** — evaluate spatiotemporal
  Transformers as an alternative to ConvLSTM
- [ ] **Operational alerting** — integrate with email/SMS for automated
  heatwave warnings when forecast Tmax exceeds local P95

---

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE)
for details.

---

## Citation & Data Acknowledgments

If you use this code or methodology, please cite:

```
[TODO: Add citation — e.g., BibTeX for a paper, thesis, or this repo]
```

**Data sources:**
- ERA5: Hersbach, H. et al. (2020). The ERA5 global reanalysis.
  *Q. J. R. Meteorol. Soc.*, 146(730), 1999–2049.
  doi:[10.1002/qj.3803](https://doi.org/10.1002/qj.3803)
- CERES: Doelling, D. R. et al. (2013). Geostationary enhanced temporal
  interpolation for CERES flux products. *J. Atmos. Ocean. Tech.*, 30(6),
  1072–1090.
- IMD: India Meteorological Department, Ministry of Earth Sciences,
  Government of India.

---

## Contact

**Author:** Abhinav Attri
**Email:** abhinavattri2004@gmail.com
**GitHub:** [github.com/abhinav2158](https://github.com/abhinav2158)
