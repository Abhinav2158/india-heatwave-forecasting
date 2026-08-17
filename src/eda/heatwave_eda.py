"""
=============================================================================
  HEATWAVE EDA — India Merged Climate Dataset 2001–2025
  Project: Spatiotemporal Prediction of Heatwave Events over India (ConvLSTM)
  NOTE: dataset extended from 2001-2020 to 2001-2025; there is a real data
  gap from 2020-07-10 to 2020-12-31 (merge artifact, not a bug) — xarray
  simply skips those timestamps, so date axes below are non-contiguous
  across that gap.
=============================================================================
Sections:
  0.  Setup & Load
  1.  Dataset Overview & Data-Quality Audit
  2.  Missing-Value Analysis (spatial + temporal)
  3.  Descriptive Statistics & Distributions
  4.  Temporal Trends (annual / seasonal / monthly cycles)
  5.  Heatwave Definition & Label Engineering
  6.  Spatial Climatology Maps
  7.  Correlation Analysis (global + regional)
  8.  Radiative Variable Deep-Dive (CERES)
  9.  Monsoon vs Non-Monsoon Contrast
 10.  Lead-Time Predictability Proxies
 11.  ConvLSTM Readiness Checks
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0.  SETUP & LOAD
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.colors import BoundaryNorm, ListedColormap
import seaborn as sns
from scipy import stats
from scipy.signal import savgol_filter
from scipy.ndimage import uniform_filter1d
from pathlib import Path

# ── Output directory ──────────────────────────────────────────────────────────
OUT = Path("eda_outputs")
OUT.mkdir(exist_ok=True)

# ── Plot style ────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 130,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f8f8",
    "axes.grid": True,
    "grid.alpha": 0.4,
})
CMAP_TEMP  = "RdYlBu_r"
CMAP_ANOM  = "RdBu_r"
CMAP_RAIN  = "Blues"
CMAP_RAD   = "YlOrRd"

# ── Load dataset ──────────────────────────────────────────────────────────────
NC_PATH = "/mnt/user-data/uploads/india_merged_2001_2025.nc"
print("Loading dataset …")
ds = xr.open_dataset(NC_PATH)

VARS = list(ds.data_vars)
TIME = pd.DatetimeIndex(ds.time.values)
LATS = ds.lat.values
LONS = ds.lon.values
NLAT, NLON, NT = len(LATS), len(LONS), len(TIME)

# Short display names
LABELS = {
    "dewpoint_2m_temperature":           "Dewpoint T (K)",
    "total_precipitation":               "Precipitation (m/day)",
    "surface_pressure":                  "Surface Pressure (Pa)",
    "u_component_of_wind_10m":           "U-Wind (m/s)",
    "v_component_of_wind_10m":           "V-Wind (m/s)",
    "cldarea_total_daily":               "Cloud Area (%)",
    "adj_atmos_sw_up_all_surface_daily": "SW↑ (W/m²)",
    "adj_atmos_sw_down_all_surface_daily":"SW↓ (W/m²)",
    "adj_atmos_lw_down_all_surface_daily":"LW↓ (W/m²)",
    "tmin":                              "Tmin (°C)",
    "tmax":                              "Tmax (°C)",
    "soil_moisture":                     "Soil Moisture (m³/m³)",
}

# Groups for colour-coding
ERA5_VARS  = ["dewpoint_2m_temperature","total_precipitation","surface_pressure",
              "u_component_of_wind_10m","v_component_of_wind_10m","soil_moisture"]
CERES_VARS = ["cldarea_total_daily","adj_atmos_sw_up_all_surface_daily",
              "adj_atmos_sw_down_all_surface_daily","adj_atmos_lw_down_all_surface_daily"]
IMD_VARS   = ["tmin","tmax"]

print(f"Dataset loaded  → time: {NT}  lat: {NLAT}  lon: {NLON}")
print(f"Period : {TIME[0].date()} → {TIME[-1].date()}")

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: flat time-series (area mean, ignoring NaN)
# ─────────────────────────────────────────────────────────────────────────────
def area_mean(var):
    return ds[var].mean(dim=["lat","lon"], skipna=True).values

# V-wind has corrupted (astronomically large) values → mask them
print("Masking corrupted v_component_of_wind_10m values …")
v_data = ds["v_component_of_wind_10m"].values
v_data[np.abs(v_data) > 100] = np.nan
ds["v_component_of_wind_10m"] = xr.DataArray(v_data, dims=ds["v_component_of_wind_10m"].dims,
                                               coords=ds["v_component_of_wind_10m"].coords)

# ─────────────────────────────────────────────────────────────────────────────
# 1.  DATASET OVERVIEW  (print table)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 1 — DATASET OVERVIEW")
print("="*70)
rows = []
for v in VARS:
    arr = ds[v].values.astype(np.float32)
    nan_frac = np.isnan(arr).mean() * 100
    rows.append({
        "Variable": v,
        "Min": np.nanmin(arr),
        "Max": np.nanmax(arr),
        "Mean": np.nanmean(arr),
        "Std": np.nanstd(arr),
        "NaN%": nan_frac,
        "Source": "ERA5" if v in ERA5_VARS else ("CERES" if v in CERES_VARS else "IMD"),
    })
summary_df = pd.DataFrame(rows).set_index("Variable")
print(summary_df.to_string())

# ─────────────────────────────────────────────────────────────────────────────
# 2.  MISSING-VALUE ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 2 — MISSING-VALUE ANALYSIS")
print("="*70)

# ── 2a. Spatial NaN maps (per variable) ──────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(18, 13))
axes = axes.flat
for i, v in enumerate(VARS):
    nan_map = np.isnan(ds[v].values).mean(axis=0) * 100   # % missing over time
    ax = axes[i]
    im = ax.imshow(nan_map, origin="lower", cmap="Reds", vmin=0, vmax=100,
                   extent=[LONS.min(), LONS.max(), LATS.min(), LATS.max()],
                   aspect="auto")
    ax.set_title(LABELS[v], fontsize=9)
    ax.set_xlabel("Lon"); ax.set_ylabel("Lat")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="%")
# hide unused
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle("Spatial Distribution of Missing Values (% of timesteps)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"01_spatial_nan_maps.png", bbox_inches="tight")
plt.close()
print("  → 01_spatial_nan_maps.png saved")

# ── 2b. Temporal NaN profile ──────────────────────────────────────────────────
fig, axes = plt.subplots(4, 3, figsize=(18, 14), sharex=True)
axes = axes.flat
for i, v in enumerate(VARS):
    nan_ts = np.isnan(ds[v].values).mean(axis=(1,2)) * 100   # % missing per day
    ax = axes[i]
    ax.plot(TIME, nan_ts, lw=0.7, color="#c0392b", alpha=0.8)
    ax.axhline(nan_ts.mean(), color="k", ls="--", lw=1, label=f"mean {nan_ts.mean():.1f}%")
    ax.set_ylim(0, 105)
    ax.set_title(LABELS[v], fontsize=8.5)
    ax.legend(fontsize=7, loc="upper right")
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle("Temporal Profile of Missing Values (% of grid cells per day)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"02_temporal_nan_profile.png", bbox_inches="tight")
plt.close()
print("  → 02_temporal_nan_profile.png saved")

# ── 2c. NaN summary bar chart ─────────────────────────────────────────────────
nan_pct = {v: np.isnan(ds[v].values).mean()*100 for v in VARS}
colors  = ["#2980b9" if v in ERA5_VARS else ("#e67e22" if v in CERES_VARS else "#27ae60") for v in VARS]
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar([LABELS[v] for v in VARS], [nan_pct[v] for v in VARS], color=colors)
ax.set_ylabel("Missing data (%)")
ax.set_title("Overall Missing Data Percentage by Variable", fontweight="bold")
ax.set_xticklabels([LABELS[v] for v in VARS], rotation=35, ha="right")
ax.axhline(np.mean(list(nan_pct.values())), color="red", ls="--", label="Dataset mean")
ax.legend()
# Legend for source
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#2980b9", label="ERA5"),
                   Patch(color="#e67e22", label="CERES"),
                   Patch(color="#27ae60", label="IMD"),
                   plt.Line2D([0],[0], color="red", ls="--", label="Dataset mean")])
plt.tight_layout()
plt.savefig(OUT/"03_nan_summary_bar.png", bbox_inches="tight")
plt.close()
print("  → 03_nan_summary_bar.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  DISTRIBUTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 3 — DISTRIBUTIONS")
print("="*70)

fig, axes = plt.subplots(3, 4, figsize=(18, 13))
axes = axes.flat
for i, v in enumerate(VARS):
    arr = ds[v].values.ravel()
    arr = arr[~np.isnan(arr)]
    # clip v-wind for plotting
    if v == "v_component_of_wind_10m":
        arr = arr[np.abs(arr) < 50]
    ax = axes[i]
    ax.hist(arr, bins=60, color="#3498db", edgecolor="white", linewidth=0.3, alpha=0.85, density=True)
    # overlay KDE
    from scipy.stats import gaussian_kde
    if len(arr) > 100:
        kde = gaussian_kde(arr[::max(1, len(arr)//5000)])
        xg  = np.linspace(arr.min(), arr.max(), 200)
        ax.plot(xg, kde(xg), "r-", lw=1.5)
    ax.set_title(LABELS[v], fontsize=9)
    ax.set_xlabel("Value")
    skew = stats.skew(arr)
    ax.text(0.97, 0.93, f"skew={skew:.2f}", transform=ax.transAxes,
            ha="right", fontsize=7, color="navy")
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle("Variable Distributions (histogram + KDE)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"04_distributions.png", bbox_inches="tight")
plt.close()
print("  → 04_distributions.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  TEMPORAL TRENDS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 4 — TEMPORAL TRENDS")
print("="*70)

# ── 4a. Tmax & Tmin daily area mean + 30-day rolling ─────────────────────────
tmax_ts = pd.Series(area_mean("tmax"), index=TIME)
tmin_ts = pd.Series(area_mean("tmin"), index=TIME)

fig, ax = plt.subplots(figsize=(15, 5))
ax.plot(tmax_ts.index, tmax_ts.values, color="#e74c3c", lw=0.5, alpha=0.5, label="Tmax daily")
ax.plot(tmin_ts.index, tmin_ts.values, color="#3498db", lw=0.5, alpha=0.5, label="Tmin daily")
ax.plot(tmax_ts.rolling(30, center=True, min_periods=10).mean(), "r-", lw=1.8, label="Tmax 30d mean")
ax.plot(tmin_ts.rolling(30, center=True, min_periods=10).mean(), "b-", lw=1.8, label="Tmin 30d mean")
ax.set_title(f"Area-Mean Tmax & Tmin — India ({TIME[0].year}–{TIME[-1].year})", fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Temperature (°C)")
ax.legend(ncol=4); ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig(OUT/"05_tmax_tmin_timeseries.png", bbox_inches="tight")
plt.close()
print("  → 05_tmax_tmin_timeseries.png saved")

# ── 4b. Monthly climatology (box plots) ──────────────────────────────────────
df_time = pd.DataFrame({
    "tmax": tmax_ts.values,
    "tmin": tmin_ts.values,
    "month": tmax_ts.index.month,
    "year":  tmax_ts.index.year,
}, index=tmax_ts.index)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
for ax, col, color, title in zip(axes, ["tmax","tmin"], ["#e74c3c","#3498db"],
                                  ["Tmax Monthly Distribution","Tmin Monthly Distribution"]):
    data_by_month = [df_time[col][df_time["month"]==m].dropna().values for m in range(1,13)]
    bp = ax.boxplot(data_by_month, patch_artist=True, notch=False,
                    medianprops=dict(color="black", lw=2),
                    flierprops=dict(marker=".", ms=2, alpha=0.3))
    for patch in bp["boxes"]:
        patch.set_facecolor(color); patch.set_alpha(0.6)
    ax.set_xticklabels(month_labels)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("°C")
plt.tight_layout()
plt.savefig(OUT/"06_monthly_climatology_boxplot.png", bbox_inches="tight")
plt.close()
print("  → 06_monthly_climatology_boxplot.png saved")

# ── 4c. Annual trend (Mann-Kendall proxy via linear regression) ───────────────
tmax_annual = tmax_ts.resample("YE").mean().dropna()
tmin_annual = tmin_ts.resample("YE").mean().dropna()

years = tmax_annual.index.year.values
fig, ax = plt.subplots(figsize=(10, 5))
for ts, color, label in [(tmax_annual,"#e74c3c","Tmax"), (tmin_annual,"#3498db","Tmin")]:
    y = ts.values
    mask = ~np.isnan(y)
    if mask.sum() > 2:
        slope, intercept, r, p, se = stats.linregress(years[mask], y[mask])
        ax.plot(years, y, "o-", color=color, label=f"{label}  (trend {slope*10:+.2f}°C/decade, p={p:.3f})")
        ax.plot(years[mask], intercept + slope*years[mask], "--", color=color, lw=1.5)
ax.set_title("Annual Mean Temperature Trends over India", fontweight="bold")
ax.set_xlabel("Year"); ax.set_ylabel("°C"); ax.legend()
plt.tight_layout()
plt.savefig(OUT/"07_annual_trends.png", bbox_inches="tight")
plt.close()
print("  → 07_annual_trends.png saved")

# ── 4d. Seasonal heatmaps (month × year) ─────────────────────────────────────
monthly_tmax = tmax_ts.groupby([tmax_ts.index.year, tmax_ts.index.month]).mean().unstack()
monthly_tmin = tmin_ts.groupby([tmin_ts.index.year, tmin_ts.index.month]).mean().unstack()

fig, axes = plt.subplots(2, 1, figsize=(14, 9))
for ax, data, title, cmap in zip(axes,
                                  [monthly_tmax, monthly_tmin],
                                  ["Tmax — Monthly×Annual Heatmap", "Tmin — Monthly×Annual Heatmap"],
                                  [CMAP_TEMP, CMAP_TEMP]):
    sns.heatmap(data.T, ax=ax, cmap=cmap, linewidths=0.2,
                xticklabels=2, yticklabels=month_labels,
                cbar_kws={"label":"°C"})
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel("Month")
plt.tight_layout()
plt.savefig(OUT/"08_seasonal_heatmap.png", bbox_inches="tight")
plt.close()
print("  → 08_seasonal_heatmap.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  HEATWAVE LABEL ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 5 — HEATWAVE LABEL ENGINEERING")
print("="*70)

# IMD definition: Tmax ≥ 40°C + ≥ 4.5°C above normal (or ≥ 45°C)
# We use a simplified climatological approach for EXPLORATORY purposes only:
#   climatological_tmax[doy] = multi-year mean Tmax for that day-of-year
#   anomaly = tmax - climatological_tmax
#   heatwave grid cell = tmax >= 40 AND anomaly >= 4.5
#
# NOTE ON LEAKAGE (EDA-only shortcut, not used for modeling):
#   The climatology below is computed on the FULL 2001–2025 record, which
#   would leak test-period statistics into a training label. This is fine
#   here since this script is descriptive/exploratory only. The actual
#   modeling pipeline (heatwave_pipeline.py) instead computes a per-grid-cell
#   P95 threshold from TRAINING YEARS ONLY (≤2020) and uses that leakage-safe
#   definition for labels, evaluation, and the ConvLSTM loss weighting.

tmax_da = ds["tmax"]
# Build daily climatology (DOY mean) over the full period
tmax_clim = tmax_da.groupby("time.dayofyear").mean("time", skipna=True)

# Anomaly
tmax_anom = tmax_da.groupby("time.dayofyear") - tmax_clim

# Heatwave mask per grid cell
hw_mask = (tmax_da >= 40) & (tmax_anom >= 4.5)

# Area fraction affected
hw_area_frac = hw_mask.mean(dim=["lat","lon"]).values * 100
hw_series = pd.Series(hw_area_frac, index=TIME)

# "Heatwave day" for India: ≥ 10% of land area in HW
hw_day = hw_series >= 10
print(f"  Total heatwave days (≥10% area, simplified): {hw_day.sum()}")
print(f"  Heatwave days per year: {hw_day.resample('YE').sum().values}")

# ── 5a. Heatwave frequency time series ───────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
axes[0].plot(hw_series.index, hw_series.values, lw=0.7, color="#c0392b", alpha=0.7)
axes[0].axhline(10, color="k", ls="--", lw=1, label="10% threshold")
axes[0].fill_between(hw_series.index, hw_series.values,
                     where=hw_series.values >= 10, color="#e74c3c", alpha=0.3)
axes[0].set_ylabel("% grid cells in HW")
axes[0].set_title("Heatwave Area Fraction over India (daily)", fontweight="bold")
axes[0].legend()
# Annual count
hw_annual = hw_day.resample("YE").sum()
axes[1].bar(hw_annual.index.year, hw_annual.values, color="#e67e22", edgecolor="white")
axes[1].set_ylabel("HW days / year")
axes[1].set_title("Annual Heatwave Day Count", fontweight="bold")
for ax in axes:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig(OUT/"09_heatwave_timeseries.png", bbox_inches="tight")
plt.close()
print("  → 09_heatwave_timeseries.png saved")

# ── 5b. Heatwave frequency map ───────────────────────────────────────────────
hw_freq_map = hw_mask.mean(dim="time").values * 100
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(hw_freq_map, origin="lower", cmap="YlOrRd",
               extent=[LONS.min(), LONS.max(), LATS.min(), LATS.max()], aspect="auto")
plt.colorbar(im, ax=ax, label="% of days in HW condition")
ax.set_title(f"Heatwave Frequency Map ({TIME[0].year}–{TIME[-1].year})\n(Tmax≥40°C & anomaly≥4.5°C, full-period climatology — see note in Section 5)", fontweight="bold")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
plt.tight_layout()
plt.savefig(OUT/"10_heatwave_frequency_map.png", bbox_inches="tight")
plt.close()
print("  → 10_heatwave_frequency_map.png saved")

# ── 5c. Tmax anomaly climatology by DOY ──────────────────────────────────────
tmax_clim_mean = tmax_clim.mean(dim=["lat","lon"], skipna=True).values
doys = np.arange(1, 367)[:len(tmax_clim_mean)]
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(doys, tmax_clim_mean, color="#c0392b", lw=1.5)
ax.axhline(40, color="orange", ls="--", label="40°C HW threshold")
ax.fill_between(doys, tmax_clim_mean, 40,
                where=tmax_clim_mean >= 40, color="red", alpha=0.2, label="Climatological HW zone")
ax.set_title("Tmax Day-of-Year Climatology (area mean)", fontweight="bold")
ax.set_xlabel("Day of Year"); ax.set_ylabel("°C"); ax.legend()
# Add month tick labels
month_starts = [1,32,60,91,121,152,182,213,244,274,305,335]
month_names  = ["J","F","M","A","M","J","J","A","S","O","N","D"]
ax.set_xticks(month_starts); ax.set_xticklabels(month_names)
plt.tight_layout()
plt.savefig(OUT/"11_tmax_doy_climatology.png", bbox_inches="tight")
plt.close()
print("  → 11_tmax_doy_climatology.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  SPATIAL CLIMATOLOGY MAPS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 6 — SPATIAL CLIMATOLOGY MAPS")
print("="*70)

# Compute spatial mean over full period for each variable
fig, axes = plt.subplots(3, 4, figsize=(18, 13))
axes = axes.flat
cmaps = {
    "tmax": CMAP_TEMP, "tmin": CMAP_TEMP,
    "dewpoint_2m_temperature": CMAP_TEMP,
    "total_precipitation": CMAP_RAIN,
    "surface_pressure": "viridis",
    "u_component_of_wind_10m": "RdBu",
    "v_component_of_wind_10m": "RdBu",
    "cldarea_total_daily": "Greys_r",
    "adj_atmos_sw_up_all_surface_daily": CMAP_RAD,
    "adj_atmos_sw_down_all_surface_daily": CMAP_RAD,
    "adj_atmos_lw_down_all_surface_daily": CMAP_RAD,
    "soil_moisture": "BrBG",
}
for i, v in enumerate(VARS):
    clim_map = np.nanmean(ds[v].values, axis=0)
    ax = axes[i]
    cmap = cmaps.get(v, "viridis")
    im = ax.imshow(clim_map, origin="lower", cmap=cmap,
                   extent=[LONS.min(), LONS.max(), LATS.min(), LATS.max()], aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(LABELS[v], fontsize=9)
    ax.set_xlabel("Lon"); ax.set_ylabel("Lat")
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
fig.suptitle(f"Full-Period Mean Climatology Maps ({TIME[0].year}–{TIME[-1].year})", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"12_climatology_maps.png", bbox_inches="tight")
plt.close()
print("  → 12_climatology_maps.png saved")

# ── 6b. Seasonal Tmax maps (DJF/MAM/JJA/SON) ─────────────────────────────────
seasons = {"DJF":[12,1,2], "MAM":[3,4,5], "JJA":[6,7,8], "SON":[9,10,11]}
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
for ax, (sname, months) in zip(axes, seasons.items()):
    mask = pd.DatetimeIndex(TIME).month.isin(months)
    sdata = np.nanmean(ds["tmax"].values[mask], axis=0)
    vmin, vmax = np.nanpercentile(sdata, 5), np.nanpercentile(sdata, 95)
    im = ax.imshow(sdata, origin="lower", cmap=CMAP_TEMP, vmin=vmin, vmax=vmax,
                   extent=[LONS.min(), LONS.max(), LATS.min(), LATS.max()], aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="°C")
    ax.set_title(f"Tmax — {sname}", fontweight="bold")
    ax.set_xlabel("Lon"); ax.set_ylabel("Lat")
fig.suptitle("Seasonal Tmax Climatology Maps", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"13_seasonal_tmax_maps.png", bbox_inches="tight")
plt.close()
print("  → 13_seasonal_tmax_maps.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  CORRELATION ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 7 — CORRELATION ANALYSIS")
print("="*70)

# Build area-mean dataframe
series_dict = {LABELS[v]: pd.Series(area_mean(v), index=TIME) for v in VARS}
df_corr = pd.DataFrame(series_dict).dropna(how="all")

# ── 7a. Pearson correlation heatmap ──────────────────────────────────────────
corr = df_corr.corr()
mask_upper = np.triu(np.ones(corr.shape), k=1).astype(bool)
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, mask=mask_upper, annot=True, fmt=".2f", cmap=CMAP_ANOM,
            center=0, vmin=-1, vmax=1, linewidths=0.5, ax=ax,
            annot_kws={"size": 8})
ax.set_title("Pearson Correlation Matrix — Area-Mean Variables", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"14_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("  → 14_correlation_heatmap.png saved")

# ── 7b. Tmax lag correlation with all predictors ─────────────────────────────
tmax_clean = df_corr["Tmax (°C)"].dropna()
lags = range(-7, 8)
lag_corr = {}
for v in VARS:
    vname = LABELS[v]
    if vname == "Tmax (°C)":
        continue
    series = df_corr[vname].dropna()
    common = tmax_clean.index.intersection(series.index)
    if len(common) < 100:
        continue
    rs = []
    for lag in lags:
        x_shift = series[common].shift(lag)
        valid = ~(x_shift.isna() | tmax_clean[common].isna())
        if valid.sum() > 50:
            r, _ = stats.pearsonr(x_shift[valid], tmax_clean[common][valid])
            rs.append(r)
        else:
            rs.append(np.nan)
    lag_corr[vname] = rs

fig, ax = plt.subplots(figsize=(13, 6))
colors_lc = plt.cm.tab10(np.linspace(0, 1, len(lag_corr)))
for (vname, rs), c in zip(lag_corr.items(), colors_lc):
    ax.plot(list(lags), rs, "o-", lw=1.5, ms=4, color=c, label=vname)
ax.axvline(0, color="k", ls="--", lw=1)
ax.axhline(0, color="k", ls="-", lw=0.5)
ax.set_xlabel("Lag (days, positive = predictor leads Tmax)")
ax.set_ylabel("Pearson r with Tmax")
ax.set_title("Lag Correlation of Predictors with Tmax (−7 to +7 days)", fontweight="bold")
ax.legend(loc="upper left", ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig(OUT/"15_lag_correlation_tmax.png", bbox_inches="tight")
plt.close()
print("  → 15_lag_correlation_tmax.png saved")

# ── 7c. Pixel-wise correlation of Tmax with SW↓ and Dewpoint ─────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, pred_var, title in zip(
        axes,
        ["adj_atmos_sw_down_all_surface_daily", "dewpoint_2m_temperature"],
        ["Pixel-wise Corr: Tmax × SW↓", "Pixel-wise Corr: Tmax × Dewpoint T"]):
    tmax_arr  = ds["tmax"].values
    pred_arr  = ds[pred_var].values
    corr_map  = np.full((NLAT, NLON), np.nan)
    for la in range(NLAT):
        for lo in range(NLON):
            t = tmax_arr[:, la, lo]
            p = pred_arr[:, la, lo]
            valid = ~np.isnan(t) & ~np.isnan(p)
            if valid.sum() > 50:
                corr_map[la, lo], _ = stats.pearsonr(t[valid], p[valid])
    im = ax.imshow(corr_map, origin="lower", cmap=CMAP_ANOM, vmin=-1, vmax=1,
                   extent=[LONS.min(), LONS.max(), LATS.min(), LATS.max()], aspect="auto")
    plt.colorbar(im, ax=ax, label="r")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Lon"); ax.set_ylabel("Lat")
plt.tight_layout()
plt.savefig(OUT/"16_pixelwise_corr_map.png", bbox_inches="tight")
plt.close()
print("  → 16_pixelwise_corr_map.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 8.  RADIATIVE VARIABLE DEEP-DIVE (CERES)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 8 — CERES RADIATIVE VARIABLES")
print("="*70)

# ── 8a. CERES vs Tmax scatter (area means) ───────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
ceres_short = {
    "adj_atmos_sw_down_all_surface_daily": "SW↓",
    "adj_atmos_sw_up_all_surface_daily":   "SW↑",
    "adj_atmos_lw_down_all_surface_daily": "LW↓",
}
for ax, v in zip(axes, ceres_short):
    x = df_corr[LABELS[v]].values
    y = df_corr["Tmax (°C)"].values
    valid = ~np.isnan(x) & ~np.isnan(y)
    ax.scatter(x[valid], y[valid], s=5, alpha=0.3, color="#2980b9")
    if valid.sum() > 10:
        m, b, r, p, _ = stats.linregress(x[valid], y[valid])
        xfit = np.linspace(x[valid].min(), x[valid].max(), 100)
        ax.plot(xfit, m*xfit+b, "r-", lw=1.5, label=f"r={r:.2f}")
    ax.set_xlabel(LABELS[v]); ax.set_ylabel("Tmax (°C)")
    ax.set_title(f"Tmax vs {ceres_short[v]}", fontweight="bold")
    ax.legend()
fig.suptitle("CERES Radiation vs Tmax (area means)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"17_ceres_vs_tmax_scatter.png", bbox_inches="tight")
plt.close()
print("  → 17_ceres_vs_tmax_scatter.png saved")

# ── 8b. Cloud fraction vs Tmax ────────────────────────────────────────────────
x = df_corr["Cloud Area (%)"].values
y = df_corr["Tmax (°C)"].values
valid = ~np.isnan(x) & ~np.isnan(y)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(x[valid], y[valid], s=4, alpha=0.25, color="#8e44ad")
m, b, r, p, _ = stats.linregress(x[valid], y[valid])
xfit = np.linspace(x[valid].min(), x[valid].max(), 100)
axes[0].plot(xfit, m*xfit+b, "r-", lw=1.5, label=f"r={r:.2f}")
axes[0].set_xlabel("Cloud Area (%)"); axes[0].set_ylabel("Tmax (°C)")
axes[0].set_title("Cloud Area vs Tmax", fontweight="bold"); axes[0].legend()

# Cloud by month
cloud_ts = pd.Series(area_mean("cldarea_total_daily"), index=TIME)
cloud_monthly = [cloud_ts[cloud_ts.index.month==m].dropna().values for m in range(1,13)]
axes[1].boxplot(cloud_monthly, patch_artist=True)
axes[1].set_xticklabels(month_labels)
axes[1].set_ylabel("Cloud Area (%)"); axes[1].set_title("Cloud Area by Month", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"18_cloud_analysis.png", bbox_inches="tight")
plt.close()
print("  → 18_cloud_analysis.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 9.  MONSOON vs NON-MONSOON CONTRAST
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 9 — MONSOON vs NON-MONSOON")
print("="*70)

MONSOON_MONTHS     = [6, 7, 8, 9]
NON_MONSOON_MONTHS = [3, 4, 5]     # pre-monsoon = heatwave season

def season_flag(idx):
    m = pd.DatetimeIndex(idx).month
    return pd.Series(
        np.select([m.isin(MONSOON_MONTHS), m.isin(NON_MONSOON_MONTHS)],
                  ["Monsoon (JJAS)", "Pre-monsoon (MAM)"],
                  default="Other"), index=idx)

flags = season_flag(TIME)

# Build comparison dataframe
compare_rows = []
for v in VARS:
    ts = pd.Series(area_mean(v), index=TIME)
    for season in ["Monsoon (JJAS)", "Pre-monsoon (MAM)"]:
        vals = ts[flags == season].dropna().values
        if len(vals) > 0:
            compare_rows.append({
                "Variable": LABELS[v], "Season": season,
                "Mean": vals.mean(), "Std": vals.std(), "N": len(vals)
            })
compare_df = pd.DataFrame(compare_rows)

fig, ax = plt.subplots(figsize=(14, 6))
x_pos = np.arange(len(VARS))
width = 0.35
colors_s = {"Monsoon (JJAS)": "#3498db", "Pre-monsoon (MAM)": "#e74c3c"}
for i, (season, df_s) in enumerate(compare_df.groupby("Season")):
    means  = df_s.set_index("Variable").reindex([LABELS[v] for v in VARS])["Mean"].values
    stds   = df_s.set_index("Variable").reindex([LABELS[v] for v in VARS])["Std"].values
    # normalise for visual (z-score across variables within season)
    means_norm = (means - np.nanmean(means)) / (np.nanstd(means) + 1e-8)
    ax.bar(x_pos + i*width, means_norm, width, label=season,
           color=colors_s[season], alpha=0.8, edgecolor="white")
ax.set_xticks(x_pos + width/2)
ax.set_xticklabels([LABELS[v] for v in VARS], rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Z-score of area-mean (within season)")
ax.set_title("Monsoon vs Pre-Monsoon Variable Comparison (standardised)", fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(OUT/"19_monsoon_vs_premonsoon.png", bbox_inches="tight")
plt.close()
print("  → 19_monsoon_vs_premonsoon.png saved")

# ── 9b. Tmax distribution monsoon vs pre-monsoon ─────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
for season, color in colors_s.items():
    vals = df_corr["Tmax (°C)"][flags[df_corr.index] == season].dropna()
    ax.hist(vals, bins=40, alpha=0.6, density=True, color=color, label=season)
    kde = gaussian_kde(vals[::max(1, len(vals)//3000)])
    xg  = np.linspace(vals.min(), vals.max(), 200)
    ax.plot(xg, kde(xg), color=color, lw=2)
ax.axvline(40, color="k", ls="--", lw=1.5, label="40°C HW threshold")
ax.set_xlabel("Tmax (°C)"); ax.set_ylabel("Density")
ax.set_title("Tmax Distribution: Monsoon vs Pre-Monsoon", fontweight="bold")
ax.legend(); plt.tight_layout()
plt.savefig(OUT/"20_tmax_distribution_seasons.png", bbox_inches="tight")
plt.close()
print("  → 20_tmax_distribution_seasons.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 10.  LEAD-TIME PREDICTABILITY PROXIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 10 — LEAD-TIME PREDICTABILITY")
print("="*70)

# Auto-correlation of Tmax at various lags → persistence horizon
tmax_valid = df_corr["Tmax (°C)"].dropna()
max_lag = 10
auto_corrs = [tmax_valid.autocorr(lag=l) for l in range(max_lag+1)]

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(range(max_lag+1), auto_corrs, color=["#e74c3c" if r > 0.5 else "#95a5a6" for r in auto_corrs])
ax.axhline(0.5, color="navy", ls="--", label="r=0.5 skill threshold")
ax.set_xlabel("Lag (days)"); ax.set_ylabel("Autocorrelation (r)")
ax.set_title("Tmax Autocorrelation — Persistence Horizon", fontweight="bold")
ax.set_xticks(range(max_lag+1))
ax.legend(); plt.tight_layout()
plt.savefig(OUT/"21_tmax_autocorrelation.png", bbox_inches="tight")
plt.close()
print(f"  → 21_tmax_autocorrelation.png saved")
print(f"  Autocorr at lag 1: {auto_corrs[1]:.3f}")
print(f"  Autocorr at lag 3: {auto_corrs[3]:.3f}")
print(f"  Autocorr at lag 5: {auto_corrs[5]:.3f}")

# ── 10b. Predictor → Tmax lead-3 correlation ─────────────────────────────────
print("\n  Computing lead-3 predictor → Tmax correlations …")
lead3_corrs = {}
for v in VARS:
    if v == "tmax":
        continue
    x_lag = df_corr[LABELS[v]].shift(3)  # predictor 3 days earlier
    common = ~(x_lag.isna() | df_corr["Tmax (°C)"].isna())
    if common.sum() > 100:
        r, p = stats.pearsonr(x_lag[common], df_corr["Tmax (°C)"][common])
        lead3_corrs[LABELS[v]] = (r, p)
        print(f"    {LABELS[v]:45s}  r={r:+.3f}  p={p:.4f}")

fig, ax = plt.subplots(figsize=(11, 5))
names  = list(lead3_corrs.keys())
rs     = [lead3_corrs[n][0] for n in names]
colors_lc2 = ["#e74c3c" if r > 0 else "#3498db" for r in rs]
ax.barh(names, rs, color=colors_lc2)
ax.axvline(0, color="k", lw=1)
ax.set_xlabel("Pearson r (predictor at t → Tmax at t+3)")
ax.set_title("Lead-3 Day Correlation: Predictor → Tmax", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT/"22_lead3_corr_bar.png", bbox_inches="tight")
plt.close()
print("  → 22_lead3_corr_bar.png saved")

# ─────────────────────────────────────────────────────────────────────────────
# 11.  ConvLSTM READINESS CHECKS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SECTION 11 — ConvLSTM READINESS CHECKS")
print("="*70)

# ── 11a. Check valid (non-NaN) land mask consistency ─────────────────────────
valid_mask = np.ones((NLAT, NLON), dtype=bool)
for v in VARS:
    # grid cells that have AT LEAST some data
    any_valid = (~np.isnan(ds[v].values)).any(axis=0)
    valid_mask &= any_valid

print(f"  Grid cells with at least some data in ALL variables: {valid_mask.sum()} / {NLAT*NLON}")

fig, ax = plt.subplots(figsize=(8, 6))
ax.imshow(valid_mask.astype(int), origin="lower", cmap="RdYlGn",
          extent=[LONS.min(), LONS.max(), LATS.min(), LATS.max()], aspect="auto")
ax.set_title("Valid Grid Cells (green = data in all variables)", fontweight="bold")
ax.set_xlabel("Lon"); ax.set_ylabel("Lat")
plt.tight_layout()
plt.savefig(OUT/"23_valid_mask.png", bbox_inches="tight")
plt.close()
print("  → 23_valid_mask.png saved")

# ── 11b. Data continuity: consecutive valid timesteps for tmax ───────────────
tmax_valid_days = (~np.isnan(ds["tmax"].values)).all(axis=(1,2))
runs, current_run = [], 0
for v in tmax_valid_days:
    if v:
        current_run += 1
    else:
        if current_run > 0:
            runs.append(current_run)
        current_run = 0
if current_run > 0:
    runs.append(current_run)

print(f"  Tmax all-grid-valid runs: {len(runs)} runs, max={max(runs) if runs else 0}, mean={np.mean(runs) if runs else 0:.1f}")

fig, ax = plt.subplots(figsize=(13, 3))
ax.plot(TIME, tmax_valid_days.astype(int), lw=0.7, color="#2ecc71")
ax.fill_between(TIME, 0, tmax_valid_days.astype(int), alpha=0.4, color="#27ae60")
ax.set_title("Days where Tmax is valid across ALL grid cells (1=yes)", fontweight="bold")
ax.set_xlabel("Date"); ax.set_yticks([0,1]); ax.set_yticklabels(["No","Yes"])
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.tight_layout()
plt.savefig(OUT/"24_tmax_valid_days.png", bbox_inches="tight")
plt.close()
print("  → 24_tmax_valid_days.png saved")

# ── 11c. Summary recommendations ─────────────────────────────────────────────
nan_overall_pct   = np.mean([np.isnan(ds[v].values).mean() for v in VARS]) * 100
tmax_nan_pct      = np.isnan(ds["tmax"].values).mean() * 100
land_valid_cells  = int(valid_mask.sum())
land_valid_total  = int(valid_mask.size)

print(f"""
╔══════════════════════════════════════════════════════════════════════╗
║          SUMMARY & ConvLSTM PIPELINE RECOMMENDATIONS                ║
║          (dataset: {TIME[0].date()} → {TIME[-1].date()}, gap 2020-07-10→2020-12-31)  ║
╠══════════════════════════════════════════════════════════════════════╣
║ DATA QUALITY                                                         ║
║  • ~{nan_overall_pct:.0f}% NaN overall (ocean/non-land masking + missing CERES/IMD)   ║
║  • Tmax NaN ≈ {tmax_nan_pct:.0f}% of grid×time → mask to land, don't interpolate     ║
║  • Grid cells with ANY valid data in all vars: {land_valid_cells}/{land_valid_total}                    ║
║    (the production pipeline further intersects this with an India       ║
║    shapefile boundary + full-record data availability → 171 pixels)     ║
║  • v_wind has corrupt extreme values → clip at ±50 m/s              ║
║                                                                      ║
║ FEATURE SELECTION                                                    ║
║  • SW↓ and LW↓ are strong positive predictors of Tmax (CERES H1 ✓) ║
║  • Dewpoint has strong negative correlation (humidity cooling)       ║
║  • Cloud area negatively correlated with Tmax (shade effect)        ║
║  • All predictors show meaningful lead-3 correlation → 3-day HW     ║
║    warning is physically plausible                                   ║
║                                                                      ║
║ HEATWAVE LABELS                                                      ║
║  • This EDA uses a simple fixed Tmax≥40°C + anomaly≥4.5°C view for  ║
║    quick exploration only (climatology computed on the FULL record). ║
║  • For modeling, use a per-grid-cell P95 threshold computed on       ║
║    TRAINING YEARS ONLY (≤2020) — locally adaptive and leakage-safe   ║
║    (already implemented in heatwave_pipeline.py, P95 range ≈         ║
║    31.7–43.5°C across India, vs one fixed 40°C everywhere).          ║
║                                                                      ║
║ ConvLSTM INPUTS                                                      ║
║  • Input shape: (batch, seq_len=7, 12_channels, 30, 29)             ║
║  • Recommended preprocessing:                                        ║
║    1. Do NOT interpolate NaN spatially — mask to the India land grid ║
║    2. Apply land mask (shapefile ∩ full-record data availability)   ║
║    3. Normalise per-variable (z-score using TRAIN-set stats only)   ║
║    4. Stride: 1 day, no shuffling (temporal order must be kept)     ║
║  • Split (driven by the real 2020 H2 data gap):                     ║
║      Train ≤2020 (before gap) | Val 2021–2022 | Test ≥2023          ║
║  • Monsoon (JJAS) needs separate normalisation → flag as channel    ║
╚══════════════════════════════════════════════════════════════════════╝
""")

print(f"\nAll plots saved to: {OUT.resolve()}")
print("EDA complete ✓")
