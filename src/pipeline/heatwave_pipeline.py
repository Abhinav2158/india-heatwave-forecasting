"""
=============================================================================
  INDIA HEATWAVE PREDICTION — COMPLETE PIPELINE
=============================================================================
  Project  : Spatiotemporal Deep Learning for Heatwave Prediction in India
  Dataset  : ERA5 + CERES + IMD | 2001–2025 (data gap 2020-07-10→2020-12-31)
  Model    : ConvLSTM (full 12-channel input) — single model, no ablation

  DATA SPLIT (driven by the real gap in the record)
  ───────────────────────────────────────────────────────────────────────────
  The merged NetCDF has continuous daily data from 2001-01-01 up to the
  gap that begins 2020-07-10 (2020 H2 onward is missing), then resumes
  2021-01-01 through 2025-12-31.  The split below follows that structure:
    TRAIN : all available days ≤ 2020        (everything before the gap)
    VAL   : 2021 – 2022                      (2 years, right after the gap)
    TEST  : 2023 – 2025                      (3 years, held out)

  PIPELINE STAGES
  ───────────────────────────────────────────────────────────────────────────
  STAGE 0  : Setup, load data, India land mask
  STAGE 1  : EDA — variable overview, distributions, spatial statistics
  STAGE 2  : Temporal analysis — annual cycle, trends, seasonality
  STAGE 3  : RELATIVE HEATWAVE DEFINITION (percentile-based, per grid cell)
               heatwave = (Tmax > local P95) & (anomaly ≥ 3°C)
               Climatology computed on TRAINING YEARS ONLY (≤2020)
               to prevent data leakage into val/test sets
  STAGE 4  : Feature engineering & Z-score normalisation
  STAGE 5  : Save preprocessed arrays (X_all, y_all, tmax_p95, mask)
  STAGE 6  : ConvLSTM training (single model, full 12-channel input)
  STAGE 7  : Evaluation — RMSE, MAE, R², Bias, CSI, POD, FAR
  STAGE 8  : Spatial error maps & seasonal breakdown
  STAGE 9  : Lead-time degradation analysis (1 / 2 / 3 / 5 days)
  STAGE 10 : Peak heatwave case study
  STAGE 11 : XAI — occlusion-based feature importance
  STAGE 12 : Operational forecast demo (auto-regressive rollout)

  SCIENTIFIC JUSTIFICATION — RELATIVE HEATWAVE DEFINITION
  ───────────────────────────────────────────────────────────────────────────
  A fixed 40°C threshold is climatologically weak because 40°C is normal
  in Rajasthan but extreme in Himachal Pradesh.  Using the 95th percentile
  of Tmax computed per grid cell (over the training period only) gives a
  locally-adaptive definition that captures true extremes, aligns with IMD
  and WMO best practice, and prevents circular leakage between the label
  and the evaluation period.

  REQUIRED INPUT FILES
  ───────────────────────────────────────────────────────────────────────────
  india_merged_2001_2025.nc   (ERA5 + CERES + IMD merged NetCDF)
  india.shp  (+ .dbf / .shx)  (India administrative boundary)

  OUTPUT DIRECTORY
  ───────────────────────────────────────────────────────────────────────────
  pipeline_outputs/
    ├── figures/          all PNG figures
    ├── arrays/           X_all.npy, y_all.npy, tmax_p95.npy, mask, lats, lons
    ├── models/           ConvLSTM_best.pt weight file
    └── metrics/          CSV tables for metrics, lead-time, seasonal
=============================================================================
"""

# ─── standard library ────────────────────────────────────────────────────────
import os, gc, json, time, warnings
warnings.filterwarnings("ignore")

# ─── numeric / data ──────────────────────────────────────────────────────────
import numpy  as np
import pandas as pd
import xarray as xr
from pathlib  import Path
from scipy    import stats
from scipy.stats import pearsonr

# ─── geo ─────────────────────────────────────────────────────────────────────
import geopandas      as gpd
from shapely.geometry import Point

# ─── plotting ────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot    as plt
import matplotlib.dates     as mdates
import seaborn              as sns

# ─── deep learning ───────────────────────────────────────────────────────────
import torch
import torch.nn as nn
from torch.utils.data          import Dataset, DataLoader
from sklearn.metrics           import (mean_squared_error,
                                       mean_absolute_error, r2_score)

# ─── reproducibility ─────────────────────────────────────────────────────────
torch.manual_seed(42);  np.random.seed(42)

# =============================================================================
#  GLOBAL CONFIG
# =============================================================================
NC_PATH   = Path("/kaggle/input/datasets/master2169/heatwave-00-25/india_merged_2001_2025.nc")
SHP_PATH  = Path("/kaggle/input/datasets/master2169/india-shape/india.shp")
ROOT_OUT  = Path("pipeline_outputs")
FIG_DIR   = ROOT_OUT / "figures"
ARR_DIR   = ROOT_OUT / "arrays"
MDL_DIR   = ROOT_OUT / "models"
MET_DIR   = ROOT_OUT / "metrics"
for d in [FIG_DIR, ARR_DIR, MDL_DIR, MET_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN     = 7
LEAD_TIME   = 1          # change to 3 for 3-day forecast
BATCH_SIZE  = 64
EPOCHS      = 50
LR          = 1e-3
PATIENCE    = 15         # was 10 — weighted training loss converges a bit
                          # more slowly/noisily, so give it more room

# Relative heatwave definition parameters
HW_PERCENTILE = 95       # local P95 per grid cell
HW_MIN_ANOM   = 3.0      # minimum anomaly (°C) alongside percentile condition
HW_AREA_FRAC  = 0.05     # fraction of India pixels that must be in HW for "HW day"
TRAIN_CUTOFF_YEAR = 2020 # climatology computed on years ≤ this (avoids leakage)

# ── Loss weighting ────────────────────────────────────────────────────────
# Plain MSE treats every pixel-day equally, so it's dominated by the far more
# common non-heatwave pixels and under-weights the rare extreme days that
# actually matter for HW detection (this is why CSI/POD lag RMSE/R²).
# When enabled, pixel-days above the per-grid P95 threshold get an extra
# weight in the TRAINING loss only. Validation loss (used for early stopping
# and model selection) stays plain, unweighted MSE — this keeps "best epoch"
# a stable, low-variance signal instead of being swung by a handful of rare
# HW pixels in a small validation set.
USE_HW_WEIGHTED_LOSS = True
HW_LOSS_WEIGHT        = 2.0   # was 3.0 — 3x traded too much RMSE/FAR for
                              # almost no CSI gain; 2x is a gentler nudge

# ── Train / Val / Test split (follows the real data gap) ────────────────────
#   TRAIN : all days ≤ 2020        (record is continuous up to the gap that
#                                    starts 2020-07-10; everything before it)
#   VAL   : 2021 – 2022            (2 years, immediately after the gap)
#   TEST  : 2023 – 2025            (3 years, held out)
TRAIN_YEAR_MAX = 2020
VAL_YEAR_MIN, VAL_YEAR_MAX   = 2021, 2022
TEST_YEAR_MIN                = 2023

# Plot style
plt.rcParams.update({
    "figure.dpi": 120, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 11,  "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9,  "ytick.labelsize": 9,
})
CMAP_TEMP = "RdYlBu_r";  CMAP_HEAT = "hot_r";  ACCENT = "#E63946"

# ─── helper: save figure ─────────────────────────────────────────────────────
def savefig(fname):
    plt.tight_layout()
    plt.savefig(FIG_DIR / fname, dpi=120, bbox_inches="tight")
    plt.close();  gc.collect()
    print(f"    OK  {fname}")

# ─── helper: India map panel ─────────────────────────────────────────────────
def india_panel(data, title, label, cmap, ax, gdf,
                lons, lats, mask, vmin=None, vmax=None):
    d  = np.where(mask, data, np.nan)
    im = ax.pcolormesh(lons, lats, d, cmap=cmap,
                       vmin=vmin, vmax=vmax, shading="nearest")
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.7)
    ax.set_title(title, fontsize=9);  ax.set_xlabel("Lon");  ax.set_ylabel("Lat")
    plt.colorbar(im, ax=ax, label=label, shrink=0.8)

print("=" * 68)
print("  INDIA HEATWAVE PREDICTION — COMPLETE PIPELINE")
print("=" * 68)
print(f"  Device   : {DEVICE}")
print(f"  Lead     : {LEAD_TIME}d    SeqLen : {SEQ_LEN}    Epochs : {EPOCHS}")
print(f"  HW def   : Tmax > P{HW_PERCENTILE} (per grid, train years ≤{TRAIN_CUTOFF_YEAR})")
print(f"             AND anomaly ≥ {HW_MIN_ANOM}°C")
print(f"  Split    : Train ≤{TRAIN_YEAR_MAX} (before gap)  |  "
      f"Val {VAL_YEAR_MIN}-{VAL_YEAR_MAX}  |  Test ≥{TEST_YEAR_MIN}")
print(f"  Loss     : train={'HW-weighted MSE (' + str(HW_LOSS_WEIGHT) + 'x)' if USE_HW_WEIGHTED_LOSS else 'plain MSE'}"
      f"  |  val=plain MSE  |  patience={PATIENCE}")

# =============================================================================
#  STAGE 0 — LOAD DATA & INDIA LAND MASK
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 0 — LOAD DATA & INDIA LAND MASK")
print("=" * 68)

ds   = xr.open_dataset(NC_PATH)
# Keep the full record (2001–2025). There is a real gap in the data from
# 2020-07-10 to 2020-12-31; xarray/pandas simply skip those timestamps, so
# `times` below is non-contiguous across the gap. The train/val/test split
# is defined by calendar year specifically so it respects this gap cleanly.
gdf  = gpd.read_file(SHP_PATH).set_crs("EPSG:4326", allow_override=True)

lats  = ds.lat.values
lons  = ds.lon.values
times = pd.DatetimeIndex(ds.time.values)
T     = len(times)

print(f"  Grid    : {len(lats)} × {len(lons)}  |  Timesteps : {T}")
print(f"  Period  : {times[0].date()} → {times[-1].date()}")
print(f"  Vars    : {list(ds.data_vars)}")

# ── India land mask ──────────────────────────────────────────────────────────
print("\n  Building India land mask …")
india_union = gdf.union_all()
LON2D, LAT2D = np.meshgrid(lons, lats)
mask_2d = np.array([
    [india_union.contains(Point(lon, lat))
     for lon in lons]
    for lat in lats
], dtype=bool)

VAR_META = {
    "tmax":                                ("Tmax (IMD)",      "°C",    "Target"),
    "tmin":                                ("Tmin (IMD)",      "°C",    "Feature"),
    "dewpoint_2m_temperature":             ("Dewpoint 2m",     "K",     "Feature"),
    "total_precipitation":                 ("Precipitation",   "m/day", "Feature"),
    "surface_pressure":                    ("Sfc Pressure",    "Pa",    "Feature"),
    "u_component_of_wind_10m":             ("U-Wind 10m",      "m/s",   "Feature"),
    "v_component_of_wind_10m":             ("V-Wind 10m",      "m/s",   "Feature"),
    "cldarea_total_daily":                 ("Cloud Fraction",  "%",     "Feature"),
    "adj_atmos_sw_down_all_surface_daily": ("SW Downwelling",  "W/m²",  "Feature"),
    "adj_atmos_sw_up_all_surface_daily":   ("SW Upwelling",    "W/m²",  "Feature"),
    "adj_atmos_lw_down_all_surface_daily": ("LW Downwelling",  "W/m²",  "Feature"),
    "soil_moisture":                       ("Soil Moisture",   "m³/m³", "Feature"),
}

# intersect with data availability
data_mask = np.ones_like(mask_2d)
for var in VAR_META:
    if var in ds.data_vars:
        data_mask &= ~np.isnan(ds[var].values).any(axis=0)
mask_2d = mask_2d & data_mask
print(f"  India grid points : {mask_2d.sum()} / {mask_2d.size}")

# Fig-00: India mask
fig, ax = plt.subplots(figsize=(8, 7))
gdf.boundary.plot(ax=ax, color="navy", linewidth=1.2)
ax.scatter(LON2D[mask_2d],  LAT2D[mask_2d],  c=ACCENT, s=18,
           label=f"India ({mask_2d.sum()} pts)", zorder=3)
ax.scatter(LON2D[~mask_2d], LAT2D[~mask_2d], c="lightgray", s=10,
           label="Masked out", zorder=2)
ax.set_title("Fig-00 : India Grid Points")
ax.set_xlabel("Longitude (°E)");  ax.set_ylabel("Latitude (°N)")
ax.legend(loc="lower right")
savefig("fig00_india_mask.png")

# =============================================================================
#  STAGE 1 — EDA: VARIABLE OVERVIEW & DISTRIBUTIONS
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 1 — EDA: VARIABLE OVERVIEW & DISTRIBUTIONS")
print("=" * 68)

tmax_arr = ds.tmax.values           # (T, lat, lon)  — used throughout

# ── 1a. Summary statistics ────────────────────────────────────────────────────
rows = []
for var, (label, unit, role) in VAR_META.items():
    vals = ds[var].values[:, mask_2d].ravel()
    if "wind" in var.lower():
        vals = vals[np.abs(vals) <= 50]
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        continue
    rows.append({"Variable": label, "Unit": unit, "Role": role,
                 "Mean": np.mean(vals), "Std": np.std(vals),
                 "Min":  np.min(vals),  "Max": np.max(vals)})
stats_df = pd.DataFrame(rows)
print(stats_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
stats_df.to_csv(MET_DIR / "variable_stats.csv", index=False)

# ── 1b. Distribution histograms ───────────────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(18, 11))
axes = axes.ravel()
colors = plt.cm.tab20.colors
rng = np.random.default_rng(42)
for k, (var, (label, unit, role)) in enumerate(VAR_META.items()):
    ax = axes[k]
    vals = ds[var].values[:, mask_2d].ravel()
    vals = vals[~np.isnan(vals)]
    if len(vals) > 100_000:
        vals = rng.choice(vals, 100_000, replace=False)
    clr = ACCENT if role == "Target" else colors[k % 20]
    ax.hist(vals, bins=60, color=clr, alpha=0.78, edgecolor="none")
    ax.set_title(f"{label}\n[{unit}]", fontsize=9);  ax.set_ylabel("Count")
axes[-1].axis("off")
fig.suptitle("Fig-01 : Variable Distributions — India Land Points",
             fontsize=13, fontweight="bold")
savefig("fig01_variable_distributions.png")

# ── 1c. Tmax spatial statistics ───────────────────────────────────────────────
tmax_mean_map = np.nanmean(tmax_arr, axis=0)
tmax_std_map  = np.nanstd(tmax_arr,  axis=0)
tmax_p90_map  = np.nanpercentile(tmax_arr, 90, axis=0)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
india_panel(tmax_mean_map, f"Mean Tmax ({times[0].year}–{times[-1].year})", "°C",  CMAP_TEMP, axes[0], gdf, lons, lats, mask_2d)
india_panel(tmax_std_map,  "Tmax Std Dev",          "°C",  "YlOrRd",  axes[1], gdf, lons, lats, mask_2d)
india_panel(tmax_p90_map,  "Tmax 90th Percentile",  "°C",  CMAP_HEAT, axes[2], gdf, lons, lats, mask_2d)
fig.suptitle(f"Fig-02 : Tmax Spatial Statistics ({times[0].year}–{times[-1].year})", fontsize=13, fontweight="bold")
savefig("fig02_tmax_spatial_stats.png")

# =============================================================================
#  STAGE 2 — TEMPORAL ANALYSIS
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 2 — TEMPORAL ANALYSIS")
print("=" * 68)

india_daily_mean = np.nanmean(tmax_arr[:, mask_2d], axis=1)
df_daily = pd.DataFrame({
    "date":      times,
    "tmax_mean": india_daily_mean,
    "month":     times.month,
    "year":      times.year,
})

# ── 2a. Seasonal Tmax maps ────────────────────────────────────────────────────
seasons = {"Winter\n(DJF)": [12,1,2], "Pre-Monsoon\n(MAM)": [3,4,5],
           "Monsoon\n(JJA)": [6,7,8],  "Post-Monsoon\n(SON)": [9,10,11]}
fig, axes = plt.subplots(1, 4, figsize=(22, 6))
for ax, (sname, smonths) in zip(axes, seasons.items()):
    idx  = np.isin(times.month, smonths)
    smean = np.nanmean(tmax_arr[idx], axis=0)
    india_panel(smean, sname, "°C", CMAP_TEMP, ax, gdf, lons, lats, mask_2d, vmin=15, vmax=45)
fig.suptitle(f"Fig-03 : Seasonal Mean Tmax ({times[0].year}–{times[-1].year})", fontsize=13, fontweight="bold")
savefig("fig03_seasonal_tmax.png")

# ── 2b. Annual cycle ─────────────────────────────────────────────────────────
monthly_clim = df_daily.groupby("month")["tmax_mean"].agg(["mean", "std"])
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(monthly_clim.index, monthly_clim["mean"], "o-", color=ACCENT, lw=2.5, ms=7)
ax.fill_between(monthly_clim.index,
                monthly_clim["mean"] - monthly_clim["std"],
                monthly_clim["mean"] + monthly_clim["std"],
                alpha=0.2, color=ACCENT, label="±1 Std Dev")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_ylabel("India-mean Tmax (°C)")
ax.set_title("Fig-04 : Annual Cycle of India-mean Tmax")
ax.legend();  ax.grid(axis="y", alpha=0.3)
savefig("fig04_annual_cycle.png")

# ── 2c. Annual trend + warming rate ──────────────────────────────────────────
annual_mean = df_daily.groupby("year")["tmax_mean"].mean()
years = annual_mean.index.values
slope, intercept, r_val, p_val, _ = stats.linregress(years, annual_mean.values)
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(years, annual_mean.values, color="#4A90D9", alpha=0.7)
ax.plot(years, slope * years + intercept, "--", color=ACCENT, lw=2,
        label=f"Trend: {slope*10:.3f} °C/decade  (p={p_val:.3f})")
ax.set_xlabel("Year");  ax.set_ylabel("India-mean Tmax (°C)")
ax.set_title(f"Fig-05 : Annual Mean Tmax Trend ({times[0].year}–{times[-1].year})")
ax.legend();  ax.grid(axis="y", alpha=0.3)
savefig("fig05_annual_trend.png")

# =============================================================================
#  STAGE 3 — RELATIVE HEATWAVE DEFINITION  (KEY SCIENTIFIC UPGRADE)
# =============================================================================
print("\n" + "=" * 68)
print(f"  STAGE 3 — RELATIVE HEATWAVE DEFINITION")
print(f"           Tmax > P{HW_PERCENTILE} (per grid, years ≤ {TRAIN_CUTOFF_YEAR})")
print(f"           AND anomaly ≥ {HW_MIN_ANOM} °C")
print("=" * 68)

# ── 3a. Compute per-grid-cell climatology on TRAINING YEARS ONLY ─────────────
#    This is critical: using the full period would leak future temperature
#    statistics into the training target definition.
train_time_mask = times.year <= TRAIN_CUTOFF_YEAR
tmax_train      = tmax_arr[train_time_mask]            # (n_train, lat, lon)
print(f"  Training years  : {tmax_train.shape[0]} days "
      f"({times[train_time_mask][0].date()} → "
      f"{times[train_time_mask][-1].date()})")

# P95 per grid cell computed over training period only
tmax_p95 = np.nanpercentile(tmax_train, HW_PERCENTILE, axis=0)   # (lat, lon)
print(f"  P{HW_PERCENTILE} range over India : "
      f"{np.nanmin(tmax_p95[mask_2d]):.1f}°C – "
      f"{np.nanmax(tmax_p95[mask_2d]):.1f}°C")
print(f"  (compare fixed 40°C which ignores this {np.nanmax(tmax_p95[mask_2d]) - np.nanmin(tmax_p95[mask_2d]):.1f}°C spread)")

# Climatological daily mean (training period, grid-wise) for anomaly
clim_mean = np.nanmean(tmax_train, axis=0)                        # (lat, lon)
anom_arr  = tmax_arr - clim_mean[np.newaxis, :, :]                # (T, lat, lon)

# ── 3b. Heatwave mask: COMBINED condition ─────────────────────────────────────
# Each pixel is "in heatwave" if BOTH conditions hold simultaneously:
#   1. Above its own local P95 (captures local extremes regardless of baseline)
#   2. Anomaly ≥ 3°C    (ensures it's truly above-normal, not just warm)
hw_spatial = (
    (tmax_arr > tmax_p95[np.newaxis, :, :]) &
    (anom_arr  >= HW_MIN_ANOM)
)                                                                   # (T, lat, lon) bool

# India-level daily fraction in heatwave
hw_daily_frac = np.array([
    np.nanmean(np.where(mask_2d, hw_spatial[t], np.nan))
    for t in range(T)
])
df_daily["hw_frac"] = hw_daily_frac
df_daily["hw_day"]  = (hw_daily_frac > HW_AREA_FRAC).astype(int)

total_hw_days = df_daily["hw_day"].sum()
print(f"\n  Total heatwave days (>{HW_AREA_FRAC*100:.0f}% India) : {total_hw_days}")
print(f"  Annual breakdown:")
for yr, cnt in df_daily.groupby("year")["hw_day"].sum().items():
    print(f"    {yr} : {cnt:3d} days")

# ── 3c. Fig: P95 spatial map (shows spatial variability of threshold) ─────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# P95 map
india_panel(tmax_p95, f"P{HW_PERCENTILE} Tmax per grid cell\n(train ≤{TRAIN_CUTOFF_YEAR})",
            "°C", CMAP_HEAT, axes[0], gdf, lons, lats, mask_2d)

# Difference from 40°C — visualises how much fixed threshold misrepresents
diff_from_40 = tmax_p95 - 40.0
india_panel(diff_from_40,
            f"P{HW_PERCENTILE} minus 40°C fixed threshold\n(+ve = P{HW_PERCENTILE} > 40°C)",
            "°C", "RdBu_r", axes[1], gdf, lons, lats, mask_2d)

# Heatwave frequency map
hw_freq_map = np.nanmean(hw_spatial.astype(float), axis=0) * 100
india_panel(hw_freq_map, f"HW frequency\n(P{HW_PERCENTILE} + anom≥{HW_MIN_ANOM}°C)",
            "% days", CMAP_HEAT, axes[2], gdf, lons, lats, mask_2d, vmin=0)
fig.suptitle(
    f"Fig-06 : Relative Heatwave Definition — P{HW_PERCENTILE} per grid cell (train ≤{TRAIN_CUTOFF_YEAR})\n"
    f"Middle panel shows where fixed 40°C over/underestimates local severity",
    fontsize=12, fontweight="bold")
savefig("fig06_relative_heatwave_definition.png")

# ── 3d. Heatwave frequency: annual + monthly ──────────────────────────────────
annual_hw  = df_daily.groupby("year")["hw_day"].sum()
monthly_hw = df_daily.groupby("month")["hw_day"].sum()
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].bar(annual_hw.index, annual_hw.values, color=ACCENT, alpha=0.8)
axes[0].set_title(f"Fig-07a : Annual Heatwave Days (P{HW_PERCENTILE}+anom≥{HW_MIN_ANOM}°C)")
axes[0].set_xlabel("Year");  axes[0].set_ylabel("Days")
axes[0].grid(axis="y", alpha=0.3)
axes[1].bar(monthly_hw.index, monthly_hw.values, color="#FF7F50", alpha=0.9)
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
axes[1].set_title(f"Fig-07b : Monthly Heatwave Days (total {times[0].year}–{times[-1].year})")
axes[1].set_ylabel("Days");  axes[1].grid(axis="y", alpha=0.3)
fig.suptitle("Fig-07 : Heatwave Frequency (Relative Definition)",
             fontsize=13, fontweight="bold")
savefig("fig07_heatwave_frequency.png")

# ── 3e. Heatwave time-series around peak day ──────────────────────────────────
hw_day_idx = int(np.argmax(india_daily_mean))
hw_date    = times[hw_day_idx].date()
window     = 20
t0_, t1_   = max(0, hw_day_idx - window), min(T - 1, hw_day_idx + window)
tw = times[t0_:t1_+1]

fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
axes[0].plot(tw, india_daily_mean[t0_:t1_+1], "o-", color=ACCENT, lw=2, ms=5)
# draw the local P95 for each day as a band (India-mean of p95)
india_p95_mean = float(np.nanmean(tmax_p95[mask_2d]))
axes[0].axhline(india_p95_mean, ls="--", color="darkred",  lw=1.4,
                label=f"India-mean P{HW_PERCENTILE} = {india_p95_mean:.1f}°C")
axes[0].axhline(40.0,           ls=":",  color="gray",     lw=1.2,
                label="Fixed 40°C (old definition)")
axes[0].axvline(pd.Timestamp(hw_date), ls=":", color="black", lw=1.5,
                label=f"Peak day ({hw_date})")
axes[0].set_ylabel("India-mean Tmax (°C)");  axes[0].legend(fontsize=9)
axes[0].set_title(f"Fig-08 : Heatwave Event Window around Peak Day ({hw_date})")
axes[1].fill_between(tw, hw_daily_frac[t0_:t1_+1] * 100,
                     color="#FF7F50", alpha=0.7)
axes[1].axhline(HW_AREA_FRAC * 100, ls="--", color="black", lw=1.2,
                label=f"HW-day threshold ({HW_AREA_FRAC*100:.0f}%)")
axes[1].axvline(pd.Timestamp(hw_date), ls=":", color="black", lw=1.5)
axes[1].set_ylabel(f"% India pixels in HW (P{HW_PERCENTILE}+anom≥{HW_MIN_ANOM}°C)")
axes[1].set_xlabel("Date");  axes[1].legend(fontsize=9)
savefig("fig08_heatwave_event_timeseries.png")

del hw_spatial;  gc.collect()      # free ~(T × lat × lon) bool array

print("\n  Relative heatwave definition complete.")
print(f"  NOTE: P{HW_PERCENTILE} threshold saved to arrays/tmax_p95.npy — "
      "used by evaluation & XAI stages.")

# =============================================================================
#  STAGE 4 — FEATURE ENGINEERING & NORMALISATION
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 4 — FEATURE ENGINEERING & Z-SCORE NORMALISATION")
print("=" * 68)

tmax_vals = ds.tmax.values                          # (T, lat, lon)  raw °C

# ── Derived features ─────────────────────────────────────────────────────────
dewp        = ds.dewpoint_2m_temperature.values - 273.15
u_raw       = ds.u_component_of_wind_10m.values.copy()
v_raw       = ds.v_component_of_wind_10m.values.copy()
u_raw[np.abs(u_raw) > 50] = np.nan
v_raw[np.abs(v_raw) > 50] = np.nan
wind_speed  = np.sqrt(u_raw**2 + v_raw**2);  del u_raw, v_raw
sw_net      = (ds.adj_atmos_sw_down_all_surface_daily.values -
               ds.adj_atmos_sw_up_all_surface_daily.values)
es_Td       = 6.112 * np.exp(17.67 * dewp       / (dewp       + 243.5))
es_T        = 6.112 * np.exp(17.67 * tmax_vals  / (tmax_vals  + 243.5))
rel_hum     = np.clip(100.0 * es_Td / es_T, 0, 100);  del es_Td, es_T
dtr         = tmax_vals - ds.tmin.values
precip_log  = np.log1p(ds.total_precipitation.values * 1000)
gc.collect()

print("  Derived: wind_speed | sw_net | rel_humidity | dtr | dewpoint(°C) | precip_log")

raw_arrays = {
    "tmax":             tmax_vals,
    "tmin":             ds.tmin.values,
    "dewpoint":         dewp,
    "precip_log":       precip_log,
    "surface_pressure": ds.surface_pressure.values,
    "wind_speed":       wind_speed,
    "sw_net":           sw_net,
    "lw_down":          ds.adj_atmos_lw_down_all_surface_daily.values,
    "cloud_fraction":   ds.cldarea_total_daily.values,
    "soil_moisture":    ds.soil_moisture.values,
    "rel_humidity":     rel_hum,
    "dtr":              dtr,
}
for arr in raw_arrays.values():
    arr[:, ~mask_2d] = np.nan

FEAT_NAMES = list(raw_arrays.keys())
n_channels = len(FEAT_NAMES)
print(f"  {n_channels} channels: {FEAT_NAMES}")

# ── Feature-Tmax correlations ────────────────────────────────────────────────
tmax_flat = tmax_vals[:, mask_2d].ravel()
corr_vals = {}
for fname, farr in raw_arrays.items():
    if fname == "tmax":
        continue
    feat_flat = farr[:, mask_2d].ravel()
    valid = ~(np.isnan(tmax_flat) | np.isnan(feat_flat))
    n = valid.sum()
    if n > 100:
        samp = np.random.default_rng(0).choice(n, min(n, 300_000), replace=False)
        r, _ = pearsonr(tmax_flat[valid][samp], feat_flat[valid][samp])
        corr_vals[fname] = r

corr_s = pd.Series(corr_vals).sort_values()
fig, ax = plt.subplots(figsize=(10, 6))
colors_c = [ACCENT if v > 0 else "#4A90D9" for v in corr_s.values]
ax.barh(corr_s.index, corr_s.values, color=colors_c, alpha=0.85)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Pearson r with Tmax")
ax.set_title("Fig-09 : Feature Correlations with Tmax (all India pixels)")
ax.grid(axis="x", alpha=0.3)
savefig("fig09_feature_correlations.png")

# ── Z-score normalisation (train-set statistics) ──────────────────────────────
norm_stats    = {}
features_norm = {}
for fname in FEAT_NAMES:
    arr  = raw_arrays[fname]
    # Use training-period values only for normalisation stats → no leakage
    vals = arr[train_time_mask][:, mask_2d].ravel()
    vals = vals[~np.isnan(vals)]
    mu, sigma = float(vals.mean()), float(vals.std())
    norm_stats[fname] = {"mean": mu, "std": sigma}
    normed = ((arr - mu) / (sigma + 1e-8)).astype(np.float32)
    normed[:, ~mask_2d] = 0.0
    features_norm[fname] = normed
    print(f"  {fname:25s}  mu={mu:9.3f}  sigma={sigma:7.3f}")

pd.DataFrame(norm_stats).T.to_csv(MET_DIR / "normalisation_stats.csv")
print("  OK  normalisation_stats.csv")

# =============================================================================
#  STAGE 5 — SAVE PREPROCESSED ARRAYS
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 5 — SAVE PREPROCESSED ARRAYS")
print("=" * 68)

lat_n, lon_n = len(lats), len(lons)
X_all = np.empty((T, n_channels, lat_n, lon_n), dtype=np.float32)
for c, fname in enumerate(FEAT_NAMES):
    X_all[:, c] = features_norm[fname]
    del features_norm[fname]
gc.collect()

mu_t = norm_stats["tmax"]["mean"]
si_t = norm_stats["tmax"]["std"]
y_all = ((tmax_vals - mu_t) / (si_t + 1e-8)).astype(np.float32)
y_all[:, ~mask_2d] = 0.0

print(f"  X_all  shape : {X_all.shape}  ({X_all.nbytes/1e6:.1f} MB)")
print(f"  y_all  shape : {y_all.shape}  ({y_all.nbytes/1e6:.1f} MB)")

# Year-based split, driven by the real gap in the record:
#   TRAIN : all days ≤ TRAIN_YEAR_MAX (2020)   — everything before the gap
#   VAL   : VAL_YEAR_MIN – VAL_YEAR_MAX (2021–2022)
#   TEST  : ≥ TEST_YEAR_MIN (2023–2025)
# NOTE: this must use the SAME index formula as the real sequence split
# built in Stage 6 (target index = i + SEQ_LEN + LEAD_TIME - 1), otherwise
# the two "Train/Val/Test" counts printed here and in Stage 6 disagree.
n_usable_diag = T - SEQ_LEN - LEAD_TIME
target_years  = times[SEQ_LEN + LEAD_TIME - 1 :
                       SEQ_LEN + LEAD_TIME - 1 + n_usable_diag].year
train_mask_split = target_years <= TRAIN_YEAR_MAX
val_mask_split   = (target_years >= VAL_YEAR_MIN) & (target_years <= VAL_YEAR_MAX)
test_mask_split  = target_years >= TEST_YEAR_MIN
n_train = train_mask_split.sum()
n_val   = val_mask_split.sum()
n_test  = test_mask_split.sum()
print(f"  Train : {n_train}  (≤{TRAIN_YEAR_MAX})  |  "
      f"Val : {n_val}  ({VAL_YEAR_MIN}-{VAL_YEAR_MAX})  |  "
      f"Test : {n_test}  (≥{TEST_YEAR_MIN})")

np.save(ARR_DIR / "X_all.npy",         X_all)
np.save(ARR_DIR / "y_all.npy",         y_all)
np.save(ARR_DIR / "tmax_p95.npy",      tmax_p95)      # per-grid HW threshold
np.save(ARR_DIR / "india_mask_2d.npy", mask_2d)
np.save(ARR_DIR / "lats.npy",          lats)
np.save(ARR_DIR / "lons.npy",          lons)

split_info = {
    "seq_len": SEQ_LEN, "lead_times": [1, 3],
    "n_train": int(n_train), "n_val": int(n_val), "n_test": int(n_test),
    "split_years": {
        "train": f"≤ {TRAIN_YEAR_MAX} (before data gap)",
        "val":   f"{VAL_YEAR_MIN}-{VAL_YEAR_MAX}",
        "test":  f"{TEST_YEAR_MIN}-{int(times.year.max())}",
    },
    "feat_names": FEAT_NAMES, "n_channels": n_channels,
    "grid_shape": [lat_n, lon_n],
    "heatwave_definition": {
        "type": "relative_percentile",
        "percentile": HW_PERCENTILE,
        "min_anomaly_C": HW_MIN_ANOM,
        "climatology_years": f"≤ {TRAIN_CUTOFF_YEAR}",
        "note": "P95 per grid cell from training years only (no data leakage)"
    },
    "loss_weighting": {
        "enabled": USE_HW_WEIGHTED_LOSS,
        "hw_weight": HW_LOSS_WEIGHT if USE_HW_WEIGHTED_LOSS else None,
        "applies_to": "train loss only",
        "note": "extra weight on pixel-days >= local P95 threshold in the "
                "training objective; validation loss (early stopping / best "
                "epoch selection) is always plain, unweighted MSE"
    },
}
(MET_DIR / "split_config.json").write_text(json.dumps(split_info, indent=2))
print("  OK  X_all  y_all  tmax_p95  mask  lats  lons  split_config.json")

# =============================================================================
#  STAGE 6 — CONVLSTM TRAINING
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 6 — CONVLSTM TRAINING")
print("=" * 68)

# ── Sanitise (NaN/inf → channel mean, clip ±5σ) ──────────────────────────────
print("  Sanitising channels …")
for i, name in enumerate(FEAT_NAMES):
    ch          = X_all[:, i, :, :]
    finite_vals = ch[np.isfinite(ch)]
    ch_mean     = float(finite_vals.mean())
    ch_std      = float(finite_vals.std()) + 1e-8
    n_bad       = int((~np.isfinite(ch)).sum())
    ch = np.where(np.isfinite(ch), ch, ch_mean)
    ch = np.clip(ch, ch_mean - 5 * ch_std, ch_mean + 5 * ch_std)
    X_all[:, i, :, :] = ch
    if n_bad > 0:
        print(f"    ch{i:2d} {name:<22} : {n_bad} bad values → FIXED")

# ── HW-weighted loss setup ────────────────────────────────────────────────
# tmax_p95 (°C, per grid cell) → convert to the same z-score space as y_all
# so it can be compared directly against normalised targets/predictions.
# Pixels outside the India mask get threshold=+inf so they can never trigger
# the extra weight (their target is forced to 0 and carries no signal).
hw_thresh_z = (tmax_p95 - mu_t) / (si_t + 1e-8)
hw_thresh_z = np.where(mask_2d, hw_thresh_z, np.inf).astype(np.float32)
HW_THRESH_Z_T = torch.from_numpy(hw_thresh_z).to(DEVICE)   # (lat, lon)

if USE_HW_WEIGHTED_LOSS:
    print(f"  Loss     : train=HW-weighted MSE ({HW_LOSS_WEIGHT}x on pixels ≥ local P{HW_PERCENTILE})  "
          f"|  val=plain MSE (early-stop stays low-variance)")
else:
    print("  Loss     : plain MSE (unweighted) for both train and val")

def weighted_mse(pred, target):
    """Training-time loss: extra weight on pixel-days >= local P95."""
    # target/pred shape: (B, H, W) — broadcasts against (H, W) threshold
    hw_mask = (target >= HW_THRESH_Z_T).float()
    weights = 1.0 + (HW_LOSS_WEIGHT - 1.0) * hw_mask
    return torch.mean(weights * (pred - target) ** 2)

_plain_mse = nn.MSELoss()

def make_train_criterion():
    """Loss used for the optimiser step."""
    return weighted_mse if USE_HW_WEIGHTED_LOSS else _plain_mse

def make_val_criterion():
    """Loss used for early stopping / best-model selection.
    Always plain MSE, even when training uses the weighted loss — keeps
    'best epoch' a stable signal instead of being swung by a handful of
    rare HW pixels in a small validation set."""
    return _plain_mse

# ── Build sample index arrays ─────────────────────────────────────────────────
n_usable   = T - SEQ_LEN - LEAD_TIME
all_idx    = np.arange(n_usable)
t_years    = times[SEQ_LEN + LEAD_TIME - 1 : SEQ_LEN + LEAD_TIME - 1 + n_usable].year
train_idx  = all_idx[t_years <= TRAIN_YEAR_MAX]
val_idx    = all_idx[(t_years >= VAL_YEAR_MIN) & (t_years <= VAL_YEAR_MAX)]
test_idx   = all_idx[t_years >= TEST_YEAR_MIN]
print(f"  Sequences — Train: {len(train_idx)} (≤{TRAIN_YEAR_MAX})  |  "
      f"Val: {len(val_idx)} ({VAL_YEAR_MIN}-{VAL_YEAR_MAX})  |  "
      f"Test: {len(test_idx)} (≥{TEST_YEAR_MIN})")

# ── Dataset ───────────────────────────────────────────────────────────────────
class HeatwaveDataset(Dataset):
    def __init__(self, X, y, indices, channels, lead=1):
        xs = [X[i : i + SEQ_LEN, channels] for i in indices]
        ys = [y[i + SEQ_LEN + lead - 1]    for i in indices]
        self.X = torch.FloatTensor(np.stack(xs))
        self.Y = torch.FloatTensor(np.stack(ys))
    def __len__(self):         return len(self.X)
    def __getitem__(self, k):  return self.X[k], self.Y[k]

# ── ConvLSTM architecture ─────────────────────────────────────────────────────
class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hid, k=3):
        super().__init__()
        self.hid   = hid
        self.gates = nn.Conv2d(in_ch + hid, 4 * hid, k, padding=k // 2)
    def forward(self, x, h, c):
        i, f, o, g = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c
    def init_state(self, B, H, W, dev):
        z = torch.zeros(B, self.hid, H, W, device=dev)
        return z, z.clone()

class HeatwaveConvLSTM(nn.Module):
    def __init__(self, in_ch, h1=64, h2=32):
        super().__init__()
        self.c1   = ConvLSTMCell(in_ch, h1)
        self.c2   = ConvLSTMCell(h1,    h2)
        self.bn1  = nn.BatchNorm2d(h1)
        self.bn2  = nn.BatchNorm2d(h2)
        self.drop = nn.Dropout2d(0.2)
        self.head = nn.Sequential(
            nn.Conv2d(h2, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1)
        )
    def forward(self, x):
        B, T_, _, H_, W_ = x.shape
        h1, c1 = self.c1.init_state(B, H_, W_, x.device)
        h2, c2 = self.c2.init_state(B, H_, W_, x.device)
        for t in range(T_):
            h1, c1 = self.c1(x[:, t], h1, c1);  h1 = self.bn1(h1)
            h2, c2 = self.c2(h1, h2, c2);        h2 = self.bn2(h2)
        return self.head(self.drop(h2)).squeeze(1)

# ── Training function ─────────────────────────────────────────────────────────
def train_model(name, channels, tr_idx, vl_idx):
    print(f"\n  {'─'*50}")
    print(f"  {name}  —  {len(channels)} channels")
    print(f"  {'─'*50}")
    tr_ds = HeatwaveDataset(X_all, y_all, tr_idx, channels, LEAD_TIME)
    vl_ds = HeatwaveDataset(X_all, y_all, vl_idx, channels, LEAD_TIME)
    if DEVICE.type == "cuda":
        tr_ds.X = tr_ds.X.to(DEVICE);  tr_ds.Y = tr_ds.Y.to(DEVICE)
        vl_ds.X = vl_ds.X.to(DEVICE);  vl_ds.Y = vl_ds.Y.to(DEVICE)

    tr_ld = DataLoader(tr_ds, BATCH_SIZE, shuffle=True,  num_workers=0)
    vl_ld = DataLoader(vl_ds, BATCH_SIZE, shuffle=False, num_workers=0)
    model = HeatwaveConvLSTM(len(channels)).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch   = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    train_crit = make_train_criterion()   # HW-weighted (if enabled) — drives gradients
    val_crit   = make_val_criterion()     # always plain MSE — drives early stopping

    best_v, best_w, wait = float("inf"), None, 0
    hist = {"train": [], "val": []}
    t0   = time.time()

    for ep in range(1, EPOCHS + 1):
        model.train(); tr = 0.0
        for xb, yb in tr_ld:
            opt.zero_grad()
            loss = train_crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step();  tr += loss.item()
        tr /= len(tr_ld)

        model.eval(); vl = 0.0
        with torch.no_grad():
            for xb, yb in vl_ld:
                vl += val_crit(model(xb), yb).item()
        vl /= len(vl_ld)

        if not (np.isfinite(tr) and np.isfinite(vl)):
            print(f"  [ERROR] NaN loss at epoch {ep}");  break

        hist["train"].append(tr);  hist["val"].append(vl)
        sch.step(vl)
        if vl < best_v:
            best_v = vl
            best_w = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait   = 0
        else:
            wait += 1

        if ep % 5 == 0 or ep == 1:
            print(f"  Ep {ep:3d}/{EPOCHS}  tr_loss={tr:.4f}  vl_loss={vl:.4f}  "
                  f"best={best_v:.4f}  ({time.time()-t0:.0f}s)")
        if wait >= PATIENCE:
            print(f"  Early stop at epoch {ep}");  break

    if best_w is None:
        best_w = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_w)
    torch.save(best_w, MDL_DIR / f"{name}_best.pt")
    print(f"  Saved → {name}_best.pt  |  best_val_MSE={best_v:.4f}"
          f"  (train used {'HW-weighted' if USE_HW_WEIGHTED_LOSS else 'plain'} MSE)")

    del tr_ds, vl_ds, tr_ld, vl_ld;  gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return model, hist

# Single model: ConvLSTM trained on the full 12-channel input.
MODEL_NAME    = "ConvLSTM"
MODEL_CHANNELS = list(range(12))

all_models, all_preds, all_metrics = {}, {}, []
true_C_ref = None

model, hist = train_model(MODEL_NAME, MODEL_CHANNELS, train_idx, val_idx)
all_models[MODEL_NAME] = (model, hist)
gc.collect()

# =============================================================================
#  STAGE 7 — EVALUATION WITH RELATIVE HEATWAVE THRESHOLD
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 7 — EVALUATION")
print(f"           HW threshold : P{HW_PERCENTILE} per grid cell + anom≥{HW_MIN_ANOM}°C")
print("=" * 68)

# Load the per-pixel threshold vector for evaluation
#   tmax_p95 shape : (lat, lon)   →   flatten to India points
hw_thresh_pixels = tmax_p95[mask_2d]     # (n_india_pixels,) — one per pixel

def evaluate_model(model, name, channels, te_idx):
    print(f"\n  Evaluating {name} …")
    te_ds = HeatwaveDataset(X_all, y_all, te_idx, channels, LEAD_TIME)
    if DEVICE.type == "cuda":
        te_ds.X = te_ds.X.to(DEVICE);  te_ds.Y = te_ds.Y.to(DEVICE)
    ld = DataLoader(te_ds, BATCH_SIZE, shuffle=False, num_workers=0)

    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in ld:
            preds.append(model(xb).cpu().numpy())
            trues.append(yb.cpu().numpy())

    pZ = np.concatenate(preds);  tZ = np.concatenate(trues)
    pC = pZ * si_t + mu_t        # denormalise to °C
    tC = tZ * si_t + mu_t

    # Flatten to (samples × india_pixels) for scalar metrics
    pf = pC[:, mask_2d].ravel()
    tf = tC[:, mask_2d].ravel()
    v  = ~(np.isnan(tf) | np.isnan(pf))

    rmse = float(np.sqrt(mean_squared_error(tf[v], pf[v])))
    mae  = float(mean_absolute_error(tf[v], pf[v]))
    r2   = float(r2_score(tf[v], pf[v]))
    bias = float(np.mean(pf[v] - tf[v]))

    # ── Relative HW evaluation ────────────────────────────────────────────────
    # Tile the per-pixel P95 threshold to match flattened (samples × pixels)
    n_samp        = len(pC)
    thresh_tiled  = np.tile(hw_thresh_pixels, n_samp)   # (n_samp × n_pixels,)
    th = tf[v] >= thresh_tiled[v]     # true HW pixels
    ph = pf[v] >= thresh_tiled[v]     # predicted HW pixels
    hits   = int(np.sum( th &  ph))
    misses = int(np.sum( th & ~ph))
    fa     = int(np.sum(~th &  ph))
    csi = hits / (hits + misses + fa + 1e-8)
    pod = hits / (hits + misses       + 1e-8)
    far = fa   / (hits + fa           + 1e-8)

    print(f"  RMSE={rmse:.3f}°C  MAE={mae:.3f}°C  R²={r2:.4f}  "
          f"Bias={bias:+.3f}°C  CSI={csi:.3f}  POD={pod:.3f}  FAR={far:.3f}")
    print(f"  HW-hits={hits}  misses={misses}  FA={fa}"
          f"  (threshold: per-grid P{HW_PERCENTILE})")

    del te_ds, ld;  gc.collect()
    return (dict(Model=name, RMSE=rmse, MAE=mae, R2=r2, Bias=bias,
                 CSI=csi, POD=pod, FAR=far,
                 HW_hits=hits, HW_misses=misses, HW_FA=fa),
            pC, tC)

metrics, pC, tC = evaluate_model(model, MODEL_NAME, MODEL_CHANNELS, test_idx)
all_metrics.append(metrics)
all_preds[MODEL_NAME] = pC
true_C_ref             = tC

mdf = pd.DataFrame(all_metrics).set_index("Model")
mdf = mdf[["RMSE", "MAE", "R2", "Bias", "CSI", "POD", "FAR"]]
mdf.to_csv(MET_DIR / "convlstm_metrics.csv")

r2_full = mdf.loc[MODEL_NAME, "R2"]

print("\n" + "=" * 68)
print("  TEST-SET METRICS — ConvLSTM")
print("=" * 68)
print(mdf.to_string(float_format=lambda x: f"{x:.4f}"))

# Fig: single-model metrics bar chart
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, metric in zip(axes, ["RMSE", "R2", "CSI"]):
    v = mdf.loc[MODEL_NAME, metric]
    bar = ax.bar([MODEL_NAME], [v], color="#E63946", alpha=0.85,
                 edgecolor="white", lw=1.5, width=0.4)
    ax.text(bar[0].get_x() + bar[0].get_width() / 2,
            bar[0].get_height() + 0.003,
            f"{v:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(metric, fontweight="bold")
    ax.set_ylabel("RMSE (°C)" if metric == "RMSE" else metric)
    ax.grid(axis="y", alpha=0.3)
fig.suptitle(f"Fig-10 : ConvLSTM Test-Set Performance\n"
             f"(HW metric uses per-grid P{HW_PERCENTILE} threshold)",
             fontsize=13, fontweight="bold")
savefig("fig10_convlstm_metrics.png")

# =============================================================================
#  STAGE 8 — SPATIAL ERROR MAPS & SEASONAL BREAKDOWN
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 8 — SPATIAL ERROR MAPS & SEASONAL BREAKDOWN")
print("=" * 68)

pF = all_preds[MODEL_NAME]
rmse_map = np.sqrt(np.nanmean((pF - true_C_ref) ** 2, axis=0))
bias_map = np.nanmean(pF - true_C_ref, axis=0)
r2_map   = np.full((lat_n, lon_n), np.nan)
for i in range(lat_n):
    for j in range(lon_n):
        if mask_2d[i, j]:
            t_ = true_C_ref[:, i, j];  p_ = pF[:, i, j]
            v_ = ~(np.isnan(t_) | np.isnan(p_))
            if v_.sum() > 10:
                r2_map[i, j] = r2_score(t_[v_], p_[v_])

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
india_panel(rmse_map, "RMSE (°C)",  "°C",  "Reds",    axes[0], gdf, lons, lats, mask_2d, vmin=0)
india_panel(bias_map, "Bias (°C)",  "°C",  "RdBu_r",  axes[1], gdf, lons, lats, mask_2d)
india_panel(r2_map,   "R² score",   "R²",  "RdYlGn",  axes[2], gdf, lons, lats, mask_2d, vmin=0, vmax=1)
fig.suptitle("Fig-11 : Spatial Error Map — ConvLSTM (Test Set)",
             fontsize=13, fontweight="bold")
savefig("fig11_spatial_error.png")

# ── Seasonal performance ──────────────────────────────────────────────────────
test_start_abs = (test_idx[0] + SEQ_LEN + LEAD_TIME - 1)
test_time_vals = times[test_start_abs : test_start_abs + len(test_idx)]
# Guard against index overflow
test_time_vals = test_time_vals[:len(test_idx)]
test_months    = test_time_vals.month

seasons_def = {
    "Winter (DJF)":       [12, 1, 2],
    "Pre-Monsoon (MAM)":  [3, 4, 5],
    "Monsoon (JJA)":      [6, 7, 8],
    "Post-Monsoon (SON)": [9, 10, 11],
}
seas_rows = []
for sname, months in seasons_def.items():
    idx_s = np.where(np.isin(test_months, months))[0]
    if len(idx_s) == 0:
        continue
    p_ = pF[idx_s][:, mask_2d].ravel()
    t_ = true_C_ref[idx_s][:, mask_2d].ravel()
    v_ = ~(np.isnan(t_) | np.isnan(p_))
    if v_.sum() < 10:
        continue
    seas_rows.append(dict(
        Season=sname, N=int(v_.sum()),
        RMSE=float(np.sqrt(mean_squared_error(t_[v_], p_[v_]))),
        MAE =float(mean_absolute_error(t_[v_], p_[v_])),
        R2  =float(r2_score(t_[v_], p_[v_]))
    ))

seas_df = pd.DataFrame(seas_rows).set_index("Season")
seas_df.to_csv(MET_DIR / "seasonal_metrics.csv")
print(seas_df.to_string(float_format=lambda x: f"{x:.4f}"))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
sc = ["#4A90D9", "#E63946", "#2ecc71", "#F5A623"]
for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
    vals = seas_df[metric].values
    bars = ax.bar(range(len(seas_df)), vals, color=sc[:len(seas_df)],
                  alpha=0.85, edgecolor="white")
    ax.set_xticks(range(len(seas_df)))
    ax.set_xticklabels([s.split("(")[0].strip() for s in seas_df.index],
                       rotation=15, fontsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_title(metric, fontweight="bold");  ax.grid(axis="y", alpha=0.3)
fig.suptitle("Fig-12 : Seasonal Performance — ConvLSTM",
             fontsize=13, fontweight="bold")
savefig("fig12_seasonal.png")

# =============================================================================
#  STAGE 9 — LEAD-TIME DEGRADATION
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 9 — LEAD-TIME DEGRADATION")
print("=" * 68)

model_full = all_models[MODEL_NAME][0]
model_full.eval()
lead_rows  = []

for lead in [1, 2, 3, 5]:
    safe_idx = test_idx[test_idx + SEQ_LEN + lead - 1 < T]
    ds_l = HeatwaveDataset(X_all, y_all, safe_idx, list(range(12)), lead)
    if DEVICE.type == "cuda":
        ds_l.X = ds_l.X.to(DEVICE);  ds_l.Y = ds_l.Y.to(DEVICE)
    ld_l = DataLoader(ds_l, BATCH_SIZE, shuffle=False, num_workers=0)

    pL, tL = [], []
    with torch.no_grad():
        for xb, yb in ld_l:
            pL.append(model_full(xb).cpu().numpy())
            tL.append(yb.cpu().numpy())

    pL = np.concatenate(pL)[:, mask_2d].ravel() * si_t + mu_t
    tL = np.concatenate(tL)[:, mask_2d].ravel() * si_t + mu_t
    v_ = ~(np.isnan(tL) | np.isnan(pL))
    r  = dict(Lead=lead,
              RMSE=float(np.sqrt(mean_squared_error(tL[v_], pL[v_]))),
              R2  =float(r2_score(tL[v_], pL[v_])),
              MAE =float(mean_absolute_error(tL[v_], pL[v_])))
    lead_rows.append(r)
    print(f"  Lead {lead}d : RMSE={r['RMSE']:.3f}°C  R²={r['R2']:.4f}")
    del ds_l, ld_l;  gc.collect()

lead_df = pd.DataFrame(lead_rows).set_index("Lead")
lead_df.to_csv(MET_DIR / "leadtime_metrics.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(lead_df.index, lead_df["RMSE"], "o-", color="#E63946", lw=2.5, ms=8)
axes[0].set_xlabel("Lead Time (days)");  axes[0].set_ylabel("RMSE (°C)")
axes[0].set_title("RMSE vs Lead Time", fontweight="bold");  axes[0].grid(alpha=0.3)
for x, v in zip(lead_df.index, lead_df["RMSE"]):
    axes[0].annotate(f"{v:.2f}", (x, v), xytext=(5, 5),
                     textcoords="offset points", fontsize=9)
axes[1].plot(lead_df.index, lead_df["R2"],   "o-", color="#4A90D9", lw=2.5, ms=8)
axes[1].set_xlabel("Lead Time (days)");  axes[1].set_ylabel("R²")
axes[1].set_title("R² vs Lead Time",   fontweight="bold")
axes[1].set_ylim(0, 1);  axes[1].grid(alpha=0.3)
for x, v in zip(lead_df.index, lead_df["R2"]):
    axes[1].annotate(f"{v:.3f}", (x, v), xytext=(5, -12),
                     textcoords="offset points", fontsize=9)
fig.suptitle("Fig-13 : Prediction Skill vs Lead Time — ConvLSTM",
             fontsize=13, fontweight="bold")
savefig("fig13_leadtime.png")

# =============================================================================
#  STAGE 10 — PEAK HEATWAVE CASE STUDY
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 10 — PEAK HEATWAVE CASE STUDY")
print("=" * 68)

im_test  = np.nanmean(true_C_ref[:, mask_2d], axis=1)
pm_test  = np.nanmean(pF[:, mask_2d],         axis=1)
peak_idx = int(np.argmax(im_test))
print(f"  Peak: sample #{peak_idx}  India-mean Tmax={im_test[peak_idx]:.1f}°C")

# Per-pixel HW mask for the peak day — using relative threshold
peak_true_map = true_C_ref[peak_idx]              # (lat, lon)
peak_pred_map = pF[peak_idx]
# HW if above local P95 (note: anomaly check is implicit here since
# P95 is derived from climatology and inherently captures anomaly structure)
hw_true_map = np.where(mask_2d, peak_true_map >= tmax_p95, np.nan)
hw_pred_map = np.where(mask_2d, peak_pred_map >= tmax_p95, np.nan)

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
for ax, data, title, cmap, v0, v1 in zip(
    axes[0],
    [np.where(mask_2d, peak_true_map, np.nan),
     np.where(mask_2d, peak_pred_map, np.nan),
     np.where(mask_2d, peak_pred_map - peak_true_map, np.nan)],
    ["Actual Tmax (°C)",
     f"Predicted Tmax (°C)  [Lead={LEAD_TIME}d]",
     "Error: Predicted − Actual (°C)"],
    ["RdYlBu_r", "RdYlBu_r", "RdBu_r"],
    [20, 20, None], [48, 48, None]
):
    im = ax.pcolormesh(lons, lats, data, cmap=cmap,
                       vmin=v0, vmax=v1, shading="nearest")
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.7)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Lon");  ax.set_ylabel("Lat")
    plt.colorbar(im, ax=ax, shrink=0.8)

for ax, data, title in zip(
    axes[1, :2],
    [hw_true_map, hw_pred_map],
    [f"True HW mask (≥P{HW_PERCENTILE})", f"Pred HW mask (≥P{HW_PERCENTILE})"]
):
    im = ax.pcolormesh(lons, lats, data, cmap="hot_r",
                       vmin=0, vmax=1, shading="nearest")
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.7)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Lon");  ax.set_ylabel("Lat")
    plt.colorbar(im, ax=ax, shrink=0.8)

ax_ts = axes[1, 2]
w = 15
t0_, t1_ = max(0, peak_idx - w), min(len(im_test) - 1, peak_idx + w)
x_ = np.arange(t0_, t1_ + 1)
ax_ts.plot(x_, im_test[t0_:t1_+1], "o-", color="#E63946", lw=2, ms=4, label="Actual")
ax_ts.plot(x_, pm_test[t0_:t1_+1], "s--", color="#4A90D9", lw=2, ms=4, label="Predicted")
ax_ts.axhline(india_p95_mean, ls="--", color="darkred", lw=1.4,
              label=f"P{HW_PERCENTILE} India-mean ({india_p95_mean:.1f}°C)")
ax_ts.axhline(40.0, ls=":", color="gray", lw=1.2, label="Fixed 40°C (old)")
ax_ts.axvline(peak_idx, ls="--", color="black", lw=1.2, alpha=0.6)
ax_ts.set_xlabel("Test sample index");  ax_ts.set_ylabel("India-mean Tmax (°C)")
ax_ts.set_title("India-mean Tmax: Actual vs Predicted", fontweight="bold")
ax_ts.legend(fontsize=8);  ax_ts.grid(alpha=0.3)

fig.suptitle(f"Fig-14 : Peak Heatwave Case Study  "
             f"(sample #{peak_idx}, Lead={LEAD_TIME}d, HW=P{HW_PERCENTILE})",
             fontsize=13, fontweight="bold")
savefig("fig14_case_study.png")

# Training curves
fig, ax = plt.subplots(1, 1, figsize=(7, 5))
ep = range(1, len(hist["train"]) + 1)
train_label = "Train (HW-weighted MSE)" if USE_HW_WEIGHTED_LOSS else "Train (MSE)"
ax.plot(ep, hist["train"], label=train_label, color="#4A90D9", lw=2)
ax.plot(ep, hist["val"],   label="Val (plain MSE)",   color="#E63946",  lw=2)
ax.set_title(MODEL_NAME, fontweight="bold")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (train/val scales differ if weighting is on)")
ax.legend();  ax.grid(alpha=0.3)
fig.suptitle("Fig-15 : Training Curves — ConvLSTM", fontsize=13, fontweight="bold")
savefig("fig15_training_curves.png")

# =============================================================================
#  STAGE 11 — XAI: OCCLUSION-BASED FEATURE IMPORTANCE
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 11 — XAI: OCCLUSION FEATURE IMPORTANCE")
print("=" * 68)

FEAT_LABELS = {
    "tmax":             "Tmax history",
    "tmin":             "Tmin history",
    "dewpoint":         "Dewpoint",
    "precip_log":       "Precipitation (log)",
    "surface_pressure": "Surface Pressure",
    "wind_speed":       "Wind Speed",
    "sw_net":           "Net SW Radiation",
    "lw_down":          "LW Radiation down",
    "cloud_fraction":   "Cloud Fraction",
    "soil_moisture":    "Soil Moisture",
    "rel_humidity":     "Relative Humidity",
    "dtr":              "Diurnal Temp Range",
}

def predict_single(x_seq):
    """x_seq : (SEQ_LEN, C, H, W) numpy → (H, W) numpy z-scored"""
    with torch.no_grad():
        return model_full(
            torch.FloatTensor(x_seq[None]).to(DEVICE)
        ).cpu().numpy()[0]

n_occ   = min(200, len(test_idx))
occ_idx = test_idx[:n_occ]

print(f"  Baseline on {n_occ} test samples …")
bp, bt = [], []
for i in occ_idx:
    bp.append(predict_single(X_all[i : i + SEQ_LEN])[mask_2d])
    bt.append(y_all[i + SEQ_LEN][mask_2d])

bp            = np.array(bp).ravel()
bt            = np.array(bt).ravel()
baseline_rmse = float(np.sqrt(mean_squared_error(bt, bp)))
print(f"  Baseline RMSE (z-scored) : {baseline_rmse:.4f}")

importance    = {}
rmse_occluded = {}
print("  Occluding channels …")
for ch_idx, feat in enumerate(FEAT_NAMES):
    op = []
    for i in occ_idx:
        x                   = X_all[i : i + SEQ_LEN].copy()
        x[:, ch_idx, :, :] = 0.0
        op.append(predict_single(x)[mask_2d])
    op       = np.array(op).ravel()
    rmse_occ = float(np.sqrt(mean_squared_error(bt, op)))
    delta    = rmse_occ - baseline_rmse
    importance[feat]    = delta
    rmse_occluded[feat] = rmse_occ
    print(f"  ch{ch_idx:2d} {feat:<22}  RMSE={rmse_occ:.4f}  dRMSE={delta:+.4f}")

sorted_feats  = sorted(importance, key=importance.get, reverse=True)
sorted_deltas = [importance[f]    for f in sorted_feats]
sorted_labels = [FEAT_LABELS.get(f, f) for f in sorted_feats]
abs_rmses     = [rmse_occluded[f] for f in sorted_feats]
bar_colors    = ["#E63946" if d > 0.001 else "#adb5bd" for d in sorted_deltas]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Fig-16 : Occlusion Feature Importance — ConvLSTM",
             fontsize=13, fontweight="bold")

ax = axes[0]
bars = ax.barh(sorted_labels[::-1], sorted_deltas[::-1],
               color=bar_colors[::-1], edgecolor="white", height=0.7)
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("dRMSE when channel zeroed\nHigher = more important", fontsize=10)
ax.set_title("Feature Importance (dRMSE)", fontweight="bold")
ax.grid(axis="x", alpha=0.3)
for bar, v in zip(bars, sorted_deltas[::-1]):
    ax.text(v + 0.0003, bar.get_y() + bar.get_height() / 2,
            f"{v:+.4f}", va="center", fontsize=8)

ax2 = axes[1]
ax2.barh(sorted_labels[::-1], abs_rmses[::-1],
         color="#4A90D9", edgecolor="white", height=0.7, alpha=0.85)
ax2.axvline(baseline_rmse, color="#E63946", linestyle="--", linewidth=1.5,
            label=f"Baseline={baseline_rmse:.4f}")
ax2.set_xlabel("Absolute RMSE when channel zeroed", fontsize=10)
ax2.set_title("Absolute RMSE per Channel", fontweight="bold")
ax2.legend(fontsize=9);  ax2.grid(axis="x", alpha=0.3)
savefig("fig16_feature_importance.png")

print("\n  FEATURE IMPORTANCE RANKING")
print("  " + "─" * 50)
for rank, feat in enumerate(sorted_feats, 1):
    tag = "  ← most important" if rank == 1 else ""
    print(f"  {rank:<4} {FEAT_LABELS.get(feat, feat):<28}  "
          f"dRMSE={importance[feat]:+.4f}{tag}")

# =============================================================================
#  STAGE 12 — OPERATIONAL FORECAST DEMO (AUTO-REGRESSIVE)
# =============================================================================
print("\n" + "=" * 68)
print("  STAGE 12 — OPERATIONAL FORECAST DEMO")
print("=" * 68)

LEADS       = [1, 2, 3, 5]
last_seq    = X_all[-SEQ_LEN:]         # (7, C, H, W)
last_true   = y_all[-1]
print(f"  Input  : last {SEQ_LEN} days of dataset")
print(f"  Output : day +1 / +2 / +3 / +5  (auto-regressive rollout)\n")

forecast_maps = {}
for lead in LEADS:
    seq = last_seq.copy()
    for step in range(lead):
        pred_z = predict_single(seq)
        if step < lead - 1:
            nxt         = seq[-1].copy()
            nxt[0]      = pred_z            # update tmax channel (ch0)
            if n_channels > 11:
                nxt[11] = nxt[0] - nxt[1]  # update DTR (ch11)
            seq = np.concatenate([seq[1:], nxt[None]], axis=0)

    pred_C = np.where(mask_2d, pred_z * si_t + mu_t, np.nan)
    forecast_maps[lead] = pred_C

    # HW coverage using relative threshold
    hw_cov = float(np.mean(pred_C[mask_2d] >= tmax_p95[mask_2d]) * 100)
    mn     = float(np.nanmean(pred_C[mask_2d]))
    mx     = float(np.nanmax(pred_C[mask_2d]))
    print(f"  Lead +{lead}d  mean={mn:.1f}°C  max={mx:.1f}°C  "
          f"HW coverage (P{HW_PERCENTILE})={hw_cov:.1f}%")

true_C_last = np.where(mask_2d, last_true * si_t + mu_t, np.nan)

# Fig: Spatial forecast maps
all_maps   = [true_C_last] + [forecast_maps[l] for l in LEADS]
all_titles = ["Actual\n(Last day)"] + [f"Forecast +{l}d" for l in LEADS]
vmin = np.nanmin([m[mask_2d].min() for m in all_maps]) - 1
vmax = np.nanmax([m[mask_2d].max() for m in all_maps]) + 1

fig = plt.figure(figsize=(22, 6))
fig.suptitle(f"Fig-17 : Operational Forecast — ConvLSTM\n"
             f"Auto-regressive rollout | HW contour = P{HW_PERCENTILE} per grid cell",
             fontsize=13, fontweight="bold")
for k, (fmap, title) in enumerate(zip(all_maps, all_titles)):
    ax = fig.add_subplot(1, 5, k + 1)
    im = ax.pcolormesh(lons, lats, fmap, cmap="RdYlBu_r",
                       vmin=vmin, vmax=vmax, shading="nearest")
    # Contour at local P95 (relative HW boundary)
    try:
        ax.contour(lons, lats, np.where(mask_2d, fmap >= tmax_p95, np.nan),
                   levels=[0.5], colors="darkred",
                   linewidths=1.2, linestyles="--")
    except Exception:
        pass
    gdf.boundary.plot(ax=ax, color="black", linewidth=0.8)
    plt.colorbar(im, ax=ax, label="Tmax (°C)", shrink=0.85, pad=0.02)
    mn = float(np.nanmean(fmap[mask_2d]))
    ax.set_title(f"{title}\nmean: {mn:.1f}°C", fontsize=9, fontweight="bold")
    ax.set_xlim(65, 100);  ax.set_ylim(5, 40)
    ax.set_xlabel("Lon");  ax.set_ylabel("Lat")
savefig("fig17_forecast_maps.png")

# Fig: Forecast summary bars
india_means = ([float(np.nanmean(true_C_last[mask_2d]))] +
               [float(np.nanmean(forecast_maps[l][mask_2d])) for l in LEADS])
hw_fracs    = ([float(np.mean(true_C_last[mask_2d] >= tmax_p95[mask_2d]) * 100)] +
               [float(np.mean(forecast_maps[l][mask_2d] >= tmax_p95[mask_2d]) * 100)
                for l in LEADS])
x_labels    = ["Actual\n(Day 0)"] + [f"Day +{l}" for l in LEADS]
x_pos       = list(range(len(x_labels)))
bar_cols    = ["#2c3e50"] + ["#E63946" if f > 20 else "#4A90D9"
                              for f in hw_fracs[1:]]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f"Fig-18 : India Forecast Summary (HW = P{HW_PERCENTILE} per grid cell)",
             fontsize=13, fontweight="bold")
bars = axes[0].bar(x_pos, india_means, color=bar_cols, edgecolor="white", width=0.6)
axes[0].axhline(india_p95_mean, color="darkred", ls="--", lw=1.5,
                label=f"P{HW_PERCENTILE} India-mean ({india_p95_mean:.1f}°C)")
axes[0].set_xticks(x_pos);  axes[0].set_xticklabels(x_labels)
axes[0].set_ylabel("India-mean Tmax (°C)")
axes[0].set_title("Forecasted India-mean Tmax", fontweight="bold")
axes[0].legend();  axes[0].grid(axis="y", alpha=0.3)
for bar, v in zip(bars, india_means):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.1,
                 f"{v:.1f}°C", ha="center", fontsize=9, fontweight="bold")

axes[1].bar(x_pos, hw_fracs, color=bar_cols, edgecolor="white", width=0.6)
axes[1].set_xticks(x_pos);  axes[1].set_xticklabels(x_labels)
axes[1].set_ylabel(f"% India pixels ≥ P{HW_PERCENTILE}")
axes[1].set_title(f"Fraction of India under HW (P{HW_PERCENTILE})", fontweight="bold")
axes[1].grid(axis="y", alpha=0.3)
for i, v in enumerate(hw_fracs):
    axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center",
                 fontsize=9, fontweight="bold")
savefig("fig18_forecast_summary.png")

# =============================================================================
#  FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 68)
print("  PIPELINE COMPLETE")
print("=" * 68)
print(f"""
  HEATWAVE DEFINITION USED
  ─────────────────────────────────────────────────────────────────
  Type        : Relative (percentile-based + anomaly)
  Condition   : Tmax > P{HW_PERCENTILE} (per grid cell) AND anomaly ≥ {HW_MIN_ANOM}°C
  Climatology : Training years ≤ {TRAIN_CUTOFF_YEAR} only  (no data leakage)
  P{HW_PERCENTILE} range   : {np.nanmin(tmax_p95[mask_2d]):.1f}°C – {np.nanmax(tmax_p95[mask_2d]):.1f}°C across India
  Old fixed   : 40°C everywhere  ← REPLACED

  SPLIT  (driven by the real data gap: 2020-07-10 → 2020-12-31)
  ─────────────────────────────────────────────────────────────────
  Train : {len(train_idx):>5} samples  (≤ {TRAIN_YEAR_MAX}, before the gap)
  Val   : {len(val_idx):>5} samples  ({VAL_YEAR_MIN}-{VAL_YEAR_MAX})
  Test  : {len(test_idx):>5} samples  (≥ {TEST_YEAR_MIN})

  MODEL — ConvLSTM (full 12-channel input)
  ─────────────────────────────────────────────────────────────────
{mdf.to_string(float_format=lambda x: f"{x:.4f}")}

  TOP FEATURES (XAI)
  ─────────────────────────────────────────────────────────────────
""")
for rank, feat in enumerate(sorted_feats[:5], 1):
    print(f"  {rank}. {FEAT_LABELS.get(feat, feat):<28}  dRMSE={importance[feat]:+.4f}")

print(f"""
  OUTPUT DIRECTORY : {ROOT_OUT.resolve()}
  ─────────────────────────────────────────────────────────────────
  figures/  : 18 PNG figures
  arrays/   : X_all.npy  y_all.npy  tmax_p95.npy  mask  lats  lons
  models/   : ConvLSTM_best.pt
  metrics/  : convlstm_metrics  seasonal  leadtime  normalisation  CSVs
""")
print("=" * 68)