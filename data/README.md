# Data Sources & Reproduction Guide

This directory is the expected location for the merged climate dataset used by
the pipeline. **The raw `.nc` file is not committed to git** (~145 MB binary).

---

## Primary Dataset

**`india_merged_2001_2025.nc`** — merged daily gridded climate data over India
on a 1° × 1° latitude–longitude grid, 2001-01-01 through 2025-12-31.

### Known data gap

There is a **real gap from 2020-07-10 to 2020-12-31** caused by a merge
artifact in the source records (not a processing bug). The pipeline's
train/val/test split is designed around this gap:

| Split | Period | Rationale |
|---|---|---|
| **Train** | ≤ 2020 (up to 2020-07-09) | Everything before the gap |
| **Val** | 2021–2022 | 2 full years immediately after the gap |
| **Test** | 2023–2025 | 3 years, fully held out |

---

## Source Datasets

The merged NetCDF combines three independent data sources:

### 1. ERA5 Reanalysis (ECMWF)

| Variable | ERA5 name | Unit |
|---|---|---|
| 2 m max temperature | `mx2t` | K → °C |
| 2 m min temperature | `mn2t` | K → °C |
| 2 m dewpoint temperature | `d2m` | K → °C |
| Total precipitation | `tp` | m → mm (log-transformed) |
| Surface pressure | `sp` | Pa → hPa |
| 10 m wind speed | `sqrt(u10² + v10²)` | m/s |
| Soil moisture (0–7 cm) | `swvl1` | m³/m³ |

- **Source**: [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
- **Product**: ERA5 hourly data on single levels, aggregated to daily
- **Spatial**: 0.25° native, regridded to 1° × 1° over India (6°N–38°N, 68°E–98°E)

### 2. CERES SYN1deg (NASA)

| Variable | CERES name | Unit |
|---|---|---|
| Net shortwave (surface) | `sfc_net_sw_all_daily` | W/m² |
| Downwelling longwave (surface) | `sfc_lw_down_all_daily` | W/m² |
| Cloud fraction | `cldarea_total_daily` | fraction (0–1) |

- **Source**: [NASA CERES](https://ceres.larc.nasa.gov/)
- **Product**: SYN1deg Ed4.1, daily means
- **Spatial**: 1° × 1° (native resolution)

### 3. IMD Station Data (India Meteorological Department)

- Used for validation of ERA5 Tmax/Tmin against ground truth station records.
- **Source**: India Meteorological Department station network

### Derived Variables (computed in pipeline)

| Variable | Formula |
|---|---|
| Relative humidity | Approximated from Tmax and dewpoint via Magnus formula |
| Diurnal temperature range | `DTR = Tmax − Tmin` |

---

## How to Obtain the Data

### Option A — Download pre-built NetCDF

> [TODO: Add link to Google Drive / Hugging Face / GitHub Release asset]

Place `india_merged_2001_2025.nc` in this directory (`data/`).

### Option B — Reproduce from raw sources

1. **Download ERA5** variables listed above from the
   [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/)
   for the period 2001–2025 over the India domain (6°N–38°N, 68°E–98°E).

2. **Download CERES SYN1deg** daily data from
   [NASA Earthdata](https://earthdata.nasa.gov/) for the same period.

3. **Run the merge script** (not included in this repo — contact the author
   for the preprocessing/merge pipeline or refer to `extract_era5_2020_2025.py`
   in the project archive).

4. Place the resulting `india_merged_2001_2025.nc` in this directory.

### India boundary shapefile

The pipeline also requires `india.shp` (+ `.dbf`, `.shx`, `.prj`, `.cpg`) for
the land mask. These are small files and can be committed to git or downloaded
from [Natural Earth](https://www.naturalearthdata.com/) or the
[Survey of India](https://surveyofindia.gov.in/) open data portal.

---

## Expected Variables in the NetCDF

After loading with `xarray.open_dataset("data/india_merged_2001_2025.nc")`,
you should see these coordinates and data variables:

```
Dimensions:   (time: ~8700, lat: 33, lon: 31)
Coordinates:
  * time      datetime64[ns]
  * lat       float64        (6.5 to 37.5, 1° spacing)
  * lon       float64        (68.5 to 97.5, 1° spacing)
Data variables:
    tmax, tmin, dewpoint, precip, surface_pressure,
    wind_speed, sw_net, lw_down, cloud_fraction, soil_moisture
```
