# Architecture — ConvLSTM Model & Deployment System

This document describes the deep learning architecture, the rationale for
choosing ConvLSTM, and the end-to-end serving architecture for live forecasts.

---

## Table of Contents

1. [Why ConvLSTM?](#1-why-convlstm)
2. [ConvLSTM Cell Mathematics](#2-convlstm-cell-mathematics)
3. [Network Architecture](#3-network-architecture)
4. [Training Configuration](#4-training-configuration)
5. [Serving Architecture: Flask + Live Inference](#5-serving-architecture-flask--live-inference)
6. [System Diagram](#6-system-diagram)

---

## 1. Why ConvLSTM?

Heatwave prediction over a spatial grid is inherently a **spatiotemporal**
forecasting problem: both the spatial pattern of temperatures across
neighboring grid cells *and* the temporal evolution over preceding days
carry predictive information.

### Alternatives considered

| Architecture | Captures spatial? | Captures temporal? | Limitation |
|---|---|---|---|
| **Plain LSTM** | ❌ (flattened grid → loses spatial topology) | ✅ | Treats each grid cell independently or flattens the 2D structure, destroying spatial correlations that matter for weather (e.g., hot air advection from Rajasthan into UP) |
| **Plain CNN** | ✅ (convolutional kernels over lat/lon) | ❌ (single snapshot) | Cannot model the multi-day buildup that characterizes heatwaves (heat accumulates over 3–7 days of persistent high pressure) |
| **CNN + LSTM (sequential)** | ✅ then ✅ | ✅ then ✅ | Can work, but treats spatial and temporal features in separate stages — the ConvLSTM fuses them in a single recurrence, which is more parameter-efficient |
| **ConvLSTM** | ✅ (convolutions *inside* the LSTM gates) | ✅ (recurrent state) | Chosen architecture — jointly captures spatial correlations and temporal dynamics |

### Key advantage

The ConvLSTM replaces the fully connected weight matrices inside an LSTM
cell with **convolutional operations**. This means:

- The **hidden state** is a 3D tensor (channels × lat × lon), preserving
  spatial structure at every time step
- Neighboring grid cells naturally influence each other through the
  convolutional kernel, capturing mesoscale advection and diffusion patterns
- Temporal gating (forget, input, output gates) operates on spatial feature
  maps, so the model can learn location-dependent memory dynamics (e.g.,
  "Rajasthan retains heat longer than coastal regions")

---

## 2. ConvLSTM Cell Mathematics

A single ConvLSTM cell at time step *t* computes:

```
i_t = σ(W_xi * X_t + W_hi * H_{t-1} + b_i)        # input gate
f_t = σ(W_xf * X_t + W_hf * H_{t-1} + b_f)        # forget gate
g_t = tanh(W_xg * X_t + W_hg * H_{t-1} + b_g)     # candidate cell
C_t = f_t ⊙ C_{t-1} + i_t ⊙ g_t                   # cell state update
o_t = σ(W_xo * X_t + W_ho * H_{t-1} + b_o)        # output gate
H_t = o_t ⊙ tanh(C_t)                              # hidden state
```

where:
- `*` denotes **2D convolution** (not matrix multiplication)
- `⊙` denotes element-wise (Hadamard) product
- `σ` is the sigmoid activation
- `X_t` ∈ ℝ^(C_in × H × W) is the input at time *t*
- `H_t`, `C_t` ∈ ℝ^(C_hidden × H × W) are the hidden and cell states
- All `W` are convolutional kernels (typically 3×3 or 5×5)

The key distinction from a standard LSTM is that `W_xi`, `W_hi`, etc. are
**convolutional filters** rather than dense weight matrices, so spatial
locality is preserved through the recurrence.

---

## 3. Network Architecture

```
Input: (batch, seq_len=7, channels=12, lat=33, lon=31)
  │
  ▼
┌─────────────────────────────────┐
│  ConvLSTM Layer 1               │
│  in_channels=12, hidden=64      │
│  kernel_size=3, padding=1       │
│  → processes 7 time steps       │
│  → output: H₇ ∈ (64, 33, 31)   │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  ConvLSTM Layer 2               │
│  in_channels=64, hidden=32      │
│  kernel_size=3, padding=1       │
│  → processes 1 step (H₇ only)  │
│  → output: H ∈ (32, 33, 31)    │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Conv2d Head                    │
│  in_channels=32, out_channels=1 │
│  kernel_size=1 (point-wise)     │
│  → output: ŷ ∈ (1, 33, 31)     │
└──────────────┬──────────────────┘
               │
               ▼
Output: predicted Tmax field (33 × 31 grid)
```

### Design choices

- **2 layers, 64 → 32**: the first layer extracts rich spatiotemporal
  features; the second compresses them before the prediction head.
  Deeper stacks (3–4 layers) were tested but did not improve validation
  loss and increased overfitting risk.
- **Kernel size 3×3**: captures immediate spatial neighbors (~100 km at 1°
  resolution), which is the relevant length scale for mesoscale heat
  transport. Larger kernels (5×5) added parameters without meaningful
  improvement.
- **Sequence length 7**: heatwave buildup typically occurs over 3–7 days of
  persistent anticyclonic conditions. A 7-day lookback captures this
  buildup while keeping memory requirements manageable.
- **1×1 conv head**: a point-wise convolution maps the 32-channel feature
  map to a single Tmax prediction at each grid cell, without imposing
  additional spatial smoothing.

### Parameter count

- ConvLSTM Layer 1: ~177K parameters
- ConvLSTM Layer 2: ~49K parameters
- Conv head: 33 parameters
- **Total**: ~226K parameters (compact — reduces overfitting on ~7K
  training days)

---

## 4. Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Batch size | 16 |
| Max epochs | 50 |
| Early stopping | Patience = 8 (on unweighted val MSE) |
| Loss (train) | HW-weighted MSE |
| Loss (val) | Unweighted MSE |
| Sequence length | 7 days |
| Input channels | 12 |

See [methodology.md](methodology.md) for the rationale behind weighted
training loss with unweighted validation loss.

---

## 5. Serving Architecture: Flask + Live Inference

The Flask web application (`src/app/app.py`) provides an interactive
Leaflet-based map for real-time heatwave forecasts.

### Data flow

```
┌──────────────────┐     HTTP GET      ┌──────────────────────┐
│  Open-Meteo API  │ ◄─────────────── │  Background thread    │
│  (weather data)  │ ──────────────► │  (fetch + preprocess) │
└──────────────────┘   JSON response   └──────────┬───────────┘
                                                   │
                                          normalize with
                                          training-period stats
                                                   │
                                                   ▼
                                       ┌──────────────────────┐
                                       │  ConvLSTM inference   │
                                       │  (torch.no_grad)      │
                                       │  7-day input window   │
                                       │  → 5-day forecast     │
                                       └──────────┬───────────┘
                                                   │
                                            cache result
                                                   │
                                                   ▼
┌──────────────────┐     JSON API      ┌──────────────────────┐
│  Browser client  │ ◄─────────────── │  Flask routes          │
│  (Leaflet map)   │ ──────────────► │  /api/forecast         │
│                  │   click / load    │  /api/hotspots         │
└──────────────────┘                   └──────────────────────┘
```

### Caching strategy

- Forecasts are **cached in memory** and refreshed every **3 hours**
  (configurable via `REFRESH_MINUTES = 180`)
- A background thread runs `fetch → preprocess → infer` on a timer, so
  individual map clicks / API calls return instantly from cache
- This avoids hammering the Open-Meteo free API with one request per grid
  cell per page load (~1,023 grid points × 12 variables)

### Live inference caveats

The live forecast uses Open-Meteo free-tier data, which has important
approximations relative to the training data:

| Channel | Training source | Live source | Approximation |
|---|---|---|---|
| `lw_down` | CERES SYN1deg | Not available | Filled with **training-period channel mean** (constant — no daily signal) |
| `sw_net` | CERES net SW | Open-Meteo raw shortwave | No albedo correction (sw_up not available) |
| `soil_moisture` | ERA5 0–7 cm layer | Open-Meteo 0–1 cm layer | Shallower layer, different absolute scale |

These are documented as limitations (see README) and mean that live
forecasts should be treated as **indicative**, not as a direct reproduction
of the offline test-set metrics.

### Endpoints

| Route | Method | Description |
|---|---|---|
| `/` | GET | Interactive Leaflet map with click-to-forecast |
| `/api/forecast?lat=...&lon=...` | GET | 5-day forecast for nearest grid cell |
| `/api/hotspots` | GET | Top-3 hottest grid cells with heatwave risk |
| `/api/grid` | GET | Full grid forecast data for map rendering |

---

## 6. System Diagram

```mermaid
graph LR
    subgraph Data Preparation
        A["Raw NetCDF<br/>(ERA5 + CERES + IMD)"] --> B["Preprocessing<br/>Merge, QC, Regrid"]
        B --> C["Leakage-Safe Labeling<br/>P95 per cell (train only)"]
        C --> D["Feature Engineering<br/>12 channels, Z-score norm"]
    end

    subgraph Training
        D --> E["ConvLSTM<br/>(2-layer, 64→32)"]
        E --> F["HW-Weighted MSE<br/>(train loss)"]
        E --> G["Unweighted MSE<br/>(val loss / early stop)"]
    end

    subgraph Evaluation
        E --> H["Test Metrics<br/>RMSE/MAE/R²/CSI/POD/FAR"]
        E --> I["Lead-Time Analysis<br/>+1/+2/+3/+5 days"]
        E --> J["XAI<br/>Occlusion Importance"]
    end

    subgraph Deployment
        K["Open-Meteo API<br/>(live weather)"] --> L["Flask App<br/>(background fetch)"]
        E --> L
        L --> M["Leaflet Map<br/>(browser)"]
    end
```
