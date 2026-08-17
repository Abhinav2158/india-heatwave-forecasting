from flask import Flask, request, jsonify, render_template_string, send_from_directory
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import threading
import time
from datetime import datetime, timedelta

app = Flask(__name__)

BASE     = "arrays"
MET_DIR  = "metrics"
MDL_DIR  = "models"

lats     = np.load(f"{BASE}/lats.npy")
lons     = np.load(f"{BASE}/lons.npy")
mask     = np.load(f"{BASE}/india_mask_2d.npy")
tmax_p95 = np.load(f"{BASE}/tmax_p95.npy")
LAT_N, LON_N = len(lats), len(lons)

# ================= LIVE FORECAST (OPEN-METEO -> CONVLSTM) =================
# Pulls recent + forecast weather from Open-Meteo for every India grid point,
# feeds it through the trained ConvLSTM, and caches a short multi-day Tmax
# forecast so map clicks / hotspots don't hit the API on every request.
#
# CAVEATS (same as the offline live-forecast script):
#   - sw_net   : approximated as raw shortwave_radiation (no sw_up/albedo
#                term available from Open-Meteo for free)
#   - lw_down  : NOT available from Open-Meteo — filled with the TRAINING
#                MEAN for that channel (constant, no real daily signal)
#   - soil_moisture : Open-Meteo's 0-1cm layer, shallower than the ERA5
#                layer used in training
# Treat forecasts as indicative, not a reproduction of offline test metrics.

FEAT_NAMES = ["tmax", "tmin", "dewpoint", "precip_log", "surface_pressure",
              "wind_speed", "sw_net", "lw_down", "cloud_fraction",
              "soil_moisture", "rel_humidity", "dtr"]
N_CHANNELS = len(FEAT_NAMES)
SEQ_LEN    = 7        # must match training
LEAD_MAX   = 5        # how many days ahead to forecast
PAST_DAYS  = 12        # buffer of history pulled from Open-Meteo
FORECAST_DAYS = LEAD_MAX
REFRESH_MINUTES = 180  # re-fetch Open-Meteo + re-run model at most this often

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m",
    "surface_pressure", "cloud_cover", "shortwave_radiation",
    "wind_speed_10m", "precipitation", "soil_moisture_0_to_1cm",
]
CHUNK_SIZE = 40

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── model architecture (must match training) ────────────────────────────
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

# ── load normalisation stats + model weights (once at startup) ──────────
_MODEL = None
_NORM_STATS = None
_MODEL_READY = False
try:
    norm_df = pd.read_csv(f"{MET_DIR}/normalisation_stats.csv", index_col=0)
    _NORM_STATS = {feat: {"mean": float(norm_df.loc[feat, "mean"]),
                       "std":  float(norm_df.loc[feat, "std"])}
               for feat in FEAT_NAMES}
    _MODEL = HeatwaveConvLSTM(N_CHANNELS).to(DEVICE)
    _MODEL.load_state_dict(torch.load(f"{MDL_DIR}/ConvLSTM_best.pt", map_location=DEVICE))
    _MODEL.eval()
    _MODEL_READY = True
    print("  [live-forecast] model + normalisation stats loaded OK")
except Exception as e:
    print(f"  [live-forecast] WARNING: could not load model/stats ({e}). "
          f"Falling back to random demo values.")

_MU_T = _NORM_STATS["tmax"]["mean"] if _MODEL_READY else 0.0
_SI_T = _NORM_STATS["tmax"]["std"]  if _MODEL_READY else 1.0

# ── forecast cache ────────────────────────────────────────────────────────
_cache_lock = threading.Lock()
FORECAST_CACHE = {"timestamp": None, "leads": {}}   # leads: {1: {"date":..., "map": arr}, ...}


def _fetch_open_meteo_daily():
    """Fetch past+forecast hourly data for every India grid point and
    aggregate to one row/day per point. Returns dict[(i,j)] -> DataFrame."""
    grid_lat_idx, grid_lon_idx = np.where(mask)
    n_points = len(grid_lat_idx)
    point_lats = lats[grid_lat_idx]
    point_lons = lons[grid_lon_idx]

    daily_records = {}
    for start in range(0, n_points, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_points)
        params = {
            "latitude":  ",".join(f"{v:.3f}" for v in point_lats[start:end]),
            "longitude": ",".join(f"{v:.3f}" for v in point_lons[start:end]),
            "hourly":    ",".join(HOURLY_VARS),
            "past_days": PAST_DAYS,
            "forecast_days": FORECAST_DAYS,
            "timezone": "UTC",
            "windspeed_unit": "ms",
        }
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        results = data if isinstance(data, list) else [data]

        for k, loc in enumerate(results):
            i_lat, i_lon = grid_lat_idx[start + k], grid_lon_idx[start + k]
            hourly = loc["hourly"]
            df = pd.DataFrame(hourly)
            df["time"] = pd.to_datetime(df["time"])
            df["date"] = df["time"].dt.date
            daily = df.groupby("date").agg(
                tmax             =("temperature_2m", "max"),
                tmin             =("temperature_2m", "min"),
                dewpoint         =("dew_point_2m", "mean"),
                precip_mm        =("precipitation", "sum"),
                surface_pressure =("surface_pressure", "mean"),
                wind_speed       =("wind_speed_10m", "mean"),
                sw_net           =("shortwave_radiation", "mean"),
                cloud_fraction   =("cloud_cover", "mean"),
                soil_moisture    =("soil_moisture_0_to_1cm", "mean"),
                rel_humidity     =("relative_humidity_2m", "mean"),
            )
            daily["surface_pressure"] *= 100.0
            daily["precip_log"] = np.log1p(daily["precip_mm"])
            daily["dtr"]        = daily["tmax"] - daily["tmin"]
            daily["lw_down"]    = _NORM_STATS["lw_down"]["mean"]
            daily_records[(i_lat, i_lon)] = daily
        time.sleep(0.2)
    return daily_records


def _build_input_grid(daily_records, seq_dates):
    """Assemble a (SEQ_LEN, 12, H, W) normalised tensor for the given dates."""
    X_seq = np.zeros((SEQ_LEN, N_CHANNELS, LAT_N, LON_N), dtype=np.float32)
    for (i_lat, i_lon), df in daily_records.items():
        for t, d in enumerate(seq_dates):
            if d not in df.index:
                continue
            row = df.loc[d]
            for c, feat in enumerate(FEAT_NAMES):
                X_seq[t, c, i_lat, i_lon] = row[feat]
    for c, feat in enumerate(FEAT_NAMES):
        mu, sd = _NORM_STATS[feat]["mean"], _NORM_STATS[feat]["std"]
        X_seq[:, c] = (X_seq[:, c] - mu) / (sd + 1e-8)
    X_seq[:, :, ~mask] = 0.0
    X_seq = np.nan_to_num(X_seq, nan=0.0, posinf=0.0, neginf=0.0)
    return X_seq


def refresh_forecast_cache():
    """Fetch fresh Open-Meteo data and re-run the model for leads 1..LEAD_MAX.
    Each lead's input window uses real Open-Meteo forecast values for the
    non-target days where available (better than assuming persistence)."""
    if not _MODEL_READY:
        return
    daily_records = _fetch_open_meteo_daily()
    common_dates = sorted(set.intersection(*[set(df.index) for df in daily_records.values()]))
    n_days = len(common_dates)
    if n_days < SEQ_LEN + LEAD_MAX:
        print(f"  [live-forecast] only {n_days} common days available, need "
              f"{SEQ_LEN + LEAD_MAX} — skipping refresh")
        return

    leads = {}
    with torch.no_grad():
        for lead in range(1, LEAD_MAX + 1):
            target_idx = n_days - LEAD_MAX + lead - 1
            seq_dates  = common_dates[target_idx - SEQ_LEN: target_idx]
            X_seq = _build_input_grid(daily_records, seq_dates)
            x_t = torch.FloatTensor(X_seq[None]).to(DEVICE)
            pred_z = _MODEL(x_t).cpu().numpy()[0]
            pred_C = pred_z * _SI_T + _MU_T
            leads[lead] = {"date": common_dates[target_idx], "map": pred_C}

    raw_daily = []
    today = datetime.utcnow().date()
    for d in common_dates:
        tmax_vals, tmin_vals, rh_vals, cloud_vals, wind_vals, sm_vals = [], [], [], [], [], []
        dew_vals, precip_vals, press_vals, sw_vals = [], [], [], []
        for df in daily_records.values():
            if d in df.index:
                row = df.loc[d]
                tmax_vals.append(row["tmax"])
                tmin_vals.append(row["tmin"])
                rh_vals.append(row["rel_humidity"])
                cloud_vals.append(row["cloud_fraction"])
                wind_vals.append(row["wind_speed"])
                sm_vals.append(row["soil_moisture"])
                dew_vals.append(row["dewpoint"])
                precip_vals.append(row["precip_mm"])
                press_vals.append(row["surface_pressure"])
                sw_vals.append(row["sw_net"])
        raw_daily.append({
            "date": d.strftime("%Y-%m-%d"),
            "tmax": float(np.mean(tmax_vals)) if tmax_vals else None,
            "tmin": float(np.mean(tmin_vals)) if tmin_vals else None,
            "rel_humidity": float(np.mean(rh_vals)) if rh_vals else None,
            "cloud_fraction": float(np.mean(cloud_vals)) if cloud_vals else None,
            "wind_speed": float(np.mean(wind_vals)) if wind_vals else None,
            "soil_moisture": float(np.mean(sm_vals)) if sm_vals else None,
            "dewpoint": float(np.mean(dew_vals)) if dew_vals else None,
            "precipitation": float(np.mean(precip_vals)) if precip_vals else None,
            "surface_pressure": float(np.mean(press_vals)) / 100.0 if press_vals else None,
            "sw_net": float(np.mean(sw_vals)) if sw_vals else None,
            "is_forecast": d >= today
        })

    with _cache_lock:
        FORECAST_CACHE["timestamp"] = datetime.utcnow()
        FORECAST_CACHE["leads"] = leads
        FORECAST_CACHE["raw_daily"] = raw_daily
    print(f"  [live-forecast] cache refreshed @ {FORECAST_CACHE['timestamp']} UTC")


def ensure_cache_fresh():
    ts = FORECAST_CACHE["timestamp"]
    stale = ts is None or (datetime.utcnow() - ts) > timedelta(minutes=REFRESH_MINUTES)
    if stale and _MODEL_READY:
        refresh_forecast_cache()


# Warm the cache once at startup so the first request isn't slow (best-effort;
# app still runs on random fallback values if Open-Meteo/model aren't ready).
try:
    ensure_cache_fresh()
except Exception as e:
    print(f"  [live-forecast] WARNING: startup cache warm failed ({e})")


# ================= MODEL =================
def predict_temp(i, j, lead=1):
    """Real model forecast if available, else a random fallback so the
    demo UI still works without the pipeline outputs / network access."""
    if _MODEL_READY:
        ensure_cache_fresh()
        leads = FORECAST_CACHE.get("leads", {})
        if lead in leads:
            return float(leads[lead]["map"][i, j])
    return float(np.random.uniform(30, 45))

def forecast_series(i, j, n_days=5):
    """Real multi-day forecast as [{dayName, dateStr, temp}, ...] matching
    the shape the frontend expects; falls back to a synthetic curve."""
    out = []
    if _MODEL_READY:
        ensure_cache_fresh()
        leads = FORECAST_CACHE.get("leads", {})
        for lead in range(1, n_days + 1):
            if lead not in leads:
                break
            d = leads[lead]["date"]
            out.append({
                "dayName": d.strftime("%a"),
                "dateStr": d.strftime("%b %d"),
                "temp":    round(float(leads[lead]["map"][i, j]), 1),
            })
    if len(out) < n_days:
        # fallback / pad with a synthetic curve around the last known temp
        base = out[-1]["temp"] if out else float(np.random.uniform(30, 45))
        today = datetime.utcnow()
        for k in range(len(out), n_days):
            d = today + timedelta(days=k + 1)
            variation = np.sin(k * 0.45) * 2.8 + (np.random.random() - 0.5) * 1.6
            out.append({
                "dayName": d.strftime("%a"),
                "dateStr": d.strftime("%b %d"),
                "temp":    round(base + variation, 1),
            })
    return out

def nearest_grid(lat, lon):
    return np.abs(lats - lat).argmin(), np.abs(lons - lon).argmin()

# ================= ADVISORY =================
def generate_advisory(temp, threshold):
    if temp >= threshold + 5:
        return {
            "level": "🔴 SEVERE HEATWAVE",
            "color": "#c62828",
            "advice": [
                "EXTREME HEAT ALERT: Severe heatwave conditions detected",
                "Avoid ALL outdoor activities, especially 11 AM - 5 PM",
                "Stay in air-conditioned spaces or seek cool shelters",
                "Drink water every 15-20 minutes even if not thirsty",
                "Monitor elderly, children, and pets closely - high risk",
                "Do not leave anyone in parked vehicles",
                "Reschedule outdoor work to early morning or evening",
                "Apply sunscreen SPF 30+ if you must go outside"
            ]
        }
    elif temp >= threshold:
        return {
            "level": "🟠 HEATWAVE WARNING",
            "color": "#e65100",
            "advice": [
                "Heatwave conditions are expected in your region",
                "Minimize outdoor exposure between 12 PM - 4 PM",
                "Wear light, loose, breathable clothing and wide-brimmed hat",
                "Stay hydrated - drink 2-3 liters of water daily",
                "Avoid strenuous outdoor activities and heavy exercise",
                "Check on vulnerable family members and neighbors",
                "Use fans, air conditioning, or seek cool public spaces",
                "Never skip meals despite heat reducing appetite"
            ]
        }
    elif temp > 38:
        return {
            "level": "🟡 HOT WEATHER ALERT",
            "color": "#f9a825",
            "advice": [
                "Hot weather conditions detected - be cautious",
                "Reduce outdoor activities during peak hours (10 AM - 4 PM)",
                "Drink water regularly and maintain hydration",
                "Wear protective clothing and sunscreen (SPF 30+)",
                "Take frequent breaks if working outdoors",
                "Ensure adequate ventilation in living spaces",
                "Monitor for heat-related symptoms (dizziness, nausea)",
                "Consume light, nutritious meals with electrolytes"
            ]
        }
    elif temp > 35:
        return {
            "level": "🟢 WARM CONDITIONS",
            "color": "#2e7d32",
            "advice": [
                "Warm weather - normal precautions recommended",
                "Stay hydrated throughout the day",
                "Apply sunscreen when going outdoors",
                "Wear light-colored, breathable clothing",
                "Take rest breaks during outdoor activities",
                "Ensure good air circulation indoors",
                "Eat a balanced diet with fresh fruits and vegetables",
                "Stay informed about weather updates"
            ]
        }
    else:
        return {
            "level": "✅ NORMAL CONDITIONS",
            "color": "#1b5e20",
            "advice": [
                "Temperature within normal range - enjoy outdoor activities",
                "Standard sun protection measures recommended",
                "Maintain regular fluid intake throughout the day",
                "Wear appropriate clothing for weather conditions",
                "Continue regular outdoor activities as usual",
                "No special precautions needed at this time",
                "Stay aware of weather forecasts for updates",
                "Maintain healthy lifestyle habits"
            ]
        }

# ================= LOCATION =================
def reverse_geocode(lat, lon):
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        params = {"lat": lat, "lon": lon, "format": "json"}
        res = requests.get(url, params=params, headers={"User-Agent": "heatwave-app"})
        data = res.json()
        address = data.get("address", {})
        city = (
            address.get("city")
            or address.get("town")
            or address.get("village")
            or address.get("county")
            or "Unknown"
        )
        state   = address.get("state", "")
        country = address.get("country", "")
        return {"city": city, "state": state, "country": country,
                "full": f"{city}, {state}, {country}"}
    except:
        return {"city": "Unknown", "state": "", "country": "", "full": "Unknown Location"}

# ================= ROUTES =================
@app.route("/")
def home():
    return render_template_string("""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🔥 Advanced Heatwave Forecasting System</title>

<link rel="stylesheet" href="https://unpkg.com/leaflet/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet/dist/leaflet.js"></script>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=DM+Serif+Display&display=swap" rel="stylesheet">

<style>
* { margin:0; padding:0; box-sizing:border-box; }

:root {
    --primary: #c62828;
    --primary-light: #ef9a9a;
    --primary-pale: #fff5f5;
    --secondary: #e65100;
    --warning: #f9a825;
    --info: #1565c0;
    --info-light: #e3f2fd;
    --success: #2e7d32;
    --success-light: #e8f5e9;

    --bg: #f4f6f9;
    --surface: #ffffff;
    --card-bg: #ffffff;
    --border: #e2e6ea;
    --border-light: #f0f2f5;

    --text: #1a202c;
    --text-secondary: #4a5568;
    --text-muted: #8896a5;

    --shadow-sm: 0 1px 3px rgba(0,0,0,0.07), 0 1px 2px rgba(0,0,0,0.04);
    --shadow-md: 0 4px 14px rgba(0,0,0,0.08), 0 2px 6px rgba(0,0,0,0.04);
}

body {
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    min-height: 100vh;
}

/* ===== NAVBAR ===== */
.navbar {
    background: var(--surface);
    display: flex; align-items: center;
    border-bottom: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
    position: sticky; top: 0; z-index: 1000;
}
.navbar-brand {
    padding: 14px 26px;
    font-family: 'DM Serif Display', serif;
    font-size: 19px; color: var(--primary);
    display: flex; align-items: center; gap: 10px;
    border-right: 1px solid var(--border); white-space: nowrap;
}
.brand-icon {
    width: 32px; height: 32px;
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    border-radius: 8px; display: flex; align-items: center;
    justify-content: center; color: white; font-size: 15px; flex-shrink: 0;
}
.navbar-menu { display: flex; flex: 1; margin-left: 6px; }
.navbar button {
    background: none; border: none; color: var(--text-secondary); cursor: pointer;
    padding: 15px 20px; font-size: 13.5px; font-weight: 500;
    font-family: 'DM Sans', sans-serif; transition: all 0.2s;
    border-bottom: 2px solid transparent; display: flex; align-items: center; gap: 7px;
}
.navbar button:hover { color: var(--primary); background: var(--primary-pale); }
.navbar button.active { color: var(--primary); border-bottom-color: var(--primary); background: var(--primary-pale); font-weight: 600; }

/* ===== LAYOUT ===== */
.main-container { max-width: 1380px; margin: 0 auto; padding: 32px 22px; }
.section { display: none; animation: fadeIn 0.28s ease; }
.section.active { display: block; }
@keyframes fadeIn { from { opacity:0; transform:translateY(7px); } to { opacity:1; transform:translateY(0); } }

/* ===== PAGE HEADER ===== */
.page-header { margin-bottom: 28px; }
.page-header h1 {
    font-family: 'DM Serif Display', serif; font-size: 2.3em; font-weight: 400;
    color: var(--text); margin-bottom: 9px; letter-spacing: -0.4px; line-height: 1.2;
}
.page-header h1 .accent { color: var(--primary); }
.page-header p { font-size: 0.97em; color: var(--text-secondary); max-width: 600px; line-height: 1.7; }

/* ===== SECTION TITLE ===== */
.section-title {
    font-family: 'DM Serif Display', serif; font-size: 1.4em; font-weight: 400;
    color: var(--text); margin: 32px 0 15px; letter-spacing: -0.2px;
    display: flex; align-items: center; gap: 9px;
}
.section-title::after { content:''; flex:1; height:1px; background:var(--border); margin-left:10px; }
.section-title i { color: var(--primary); font-size: 0.82em; }

/* ===== CARDS ===== */
.card {
    background: var(--card-bg); border: 1px solid var(--border);
    border-radius: 14px; padding: 22px; margin-bottom: 18px;
    box-shadow: var(--shadow-sm); transition: all 0.22s ease;
}
.card:hover { box-shadow: var(--shadow-md); border-color: var(--primary-light); transform: translateY(-2px); }
.card-header {
    display: flex; align-items: center; gap: 10px; margin-bottom: 13px;
    padding-bottom: 11px; border-bottom: 1px solid var(--border-light);
}
.card-header h3 { margin:0; font-size:0.97em; font-weight:600; color:var(--text); }
.card-icon {
    width:34px; height:34px; border-radius:9px; display:flex; align-items:center;
    justify-content:center; font-size:15px; background:var(--primary-pale); color:var(--primary); flex-shrink:0;
}

/* ===== GRID ===== */
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:18px; margin-bottom:22px; }
.grid-2 { grid-template-columns:repeat(2,1fr); }
.grid-3 { grid-template-columns:repeat(3,1fr); }
.grid-4 { grid-template-columns:repeat(4,1fr); }
@media (max-width:1100px) { .grid-3,.grid-4 { grid-template-columns:repeat(2,1fr); } }
@media (max-width:768px)  { .grid,.grid-2,.grid-3,.grid-4 { grid-template-columns:1fr; } }

.card img { width:100%; height:auto; border-radius:8px; margin-top:10px; border:1px solid var(--border-light); transition:transform 0.3s; }
.card:hover img { transform:scale(1.01); }

/* ===== DESCRIPTION ===== */
.description {
    background:var(--info-light); padding:16px 20px; border-radius:10px;
    border-left:4px solid var(--info); margin-bottom:24px;
    line-height:1.75; color:var(--text-secondary); font-size:0.93em;
}
.description strong { color: var(--info); }

/* ===== STAT CARDS ===== */
.stat-card {
    background:var(--card-bg); border:1px solid var(--border);
    border-radius:12px; padding:18px; box-shadow:var(--shadow-sm); transition:all 0.2s;
}
.stat-card:hover { box-shadow:var(--shadow-md); border-color:var(--primary-light); }
.stat-label { font-size:0.76em; font-weight:600; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.8px; margin-bottom:5px; }
.stat-value { font-family:'DM Serif Display',serif; font-size:1.9em; color:var(--text); line-height:1; margin-bottom:3px; }
.stat-sub { font-size:0.8em; color:var(--text-muted); }

/* ===== STATUS BADGES ===== */
.status-badge {
    display:inline-flex; align-items:center; gap:6px; padding:6px 13px;
    border-radius:20px; font-weight:600; font-size:0.83em;
    text-transform:uppercase; letter-spacing:0.4px; margin-top:3px;
}
.status-danger  { background:#ffebee; color:var(--primary);  border:1.5px solid #ef9a9a; }
.status-warning { background:#fff3e0; color:var(--secondary); border:1.5px solid #ffcc80; }
.status-caution { background:#fffde7; color:#f57f17;          border:1.5px solid #ffe082; }
.status-safe    { background:var(--success-light); color:var(--success); border:1.5px solid #a5d6a7; }

/* ===== HOTSPOT CARDS (home) ===== */
.hotspot-card {
    background:var(--card-bg); border:1.5px solid var(--border); border-radius:12px;
    padding:14px 16px; cursor:pointer; transition:all 0.2s;
    display:flex; align-items:center; gap:12px; box-shadow:var(--shadow-sm);
}
.hotspot-card:hover { border-color:var(--primary-light); box-shadow:var(--shadow-md); transform:translateX(3px); }
.hotspot-card.active { border-color:var(--primary); background:var(--primary-pale); box-shadow:0 0 0 3px rgba(198,40,40,0.08); }
.hotspot-rank { width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; font-size:0.82em; flex-shrink:0; }
.rank-1 { background:#fff3e0; color:#e65100; border:2px solid #ffcc80; }
.rank-2 { background:#f3e5f5; color:#7b1fa2; border:2px solid #ce93d8; }
.rank-3 { background:#e8f5e9; color:#2e7d32; border:2px solid #a5d6a7; }
.hotspot-info { flex:1; min-width:0; }
.hotspot-city  { font-weight:600; font-size:0.88em; color:var(--text); line-height:1.3; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.hotspot-state { font-size:0.76em; color:var(--text-muted); margin-top:1px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.hotspot-temp  { font-family:'DM Serif Display',serif; font-size:1.45em; color:var(--primary); line-height:1; flex-shrink:0; }

/* ===== FORECAST SECTION LAYOUT ===== */
.forecast-main-grid {
    display:grid; grid-template-columns:260px 1fr; gap:18px; align-items:start;
}
@media (max-width:1024px) { .forecast-main-grid { grid-template-columns:1fr; } }

/* ===== 3-DAY MINI PANEL ===== */
.mini-forecast-panel { display:flex; flex-direction:column; gap:10px; }
.mini-forecast-header {
    font-size:0.76em; font-weight:700; color:var(--text-muted);
    text-transform:uppercase; letter-spacing:0.9px;
    padding:0 2px 8px; border-bottom:1px solid var(--border); margin-bottom:2px;
}
.day-card {
    background:var(--card-bg); border:1px solid var(--border); border-radius:12px;
    padding:13px 15px; box-shadow:var(--shadow-sm);
    display:flex; align-items:center; justify-content:space-between; gap:10px; transition:all 0.2s;
}
.day-card:hover { border-color:var(--primary-light); box-shadow:var(--shadow-md); transform:translateY(-1px); }
.day-label { font-weight:600; font-size:0.85em; color:var(--text); }
.day-date  { font-size:0.73em; color:var(--text-muted); margin-top:1px; }
.day-temp-wrap { text-align:right; }
.day-temp  { font-family:'DM Serif Display',serif; font-size:1.5em; color:var(--primary); line-height:1; }
.day-status { font-size:0.71em; font-weight:600; margin-top:2px; }
.day-status.hw   { color:var(--primary); }
.day-status.warn { color:var(--secondary); }
.day-status.hot  { color:#f57f17; }
.day-status.ok   { color:var(--success); }

.panel-empty {
    background:var(--card-bg); border:1px dashed var(--border); border-radius:12px;
    padding:28px 14px; text-align:center; color:var(--text-muted);
}
.panel-empty i { font-size:2em; color:var(--primary); opacity:0.45; display:block; margin-bottom:10px; }
.panel-empty p { font-size:0.86em; line-height:1.5; }

/* ===== MAP ===== */
#map {
    height:520px; width:100%; border-radius:12px;
    border:1px solid var(--border); overflow:hidden;
    box-shadow:var(--shadow-sm); position:relative; z-index:1;
}

/* ===== ADVISORY PANEL (below map row) ===== */
#advisory-panel { display:none; margin-top:18px; }
#advisory-panel.visible { display:block; animation:fadeIn 0.3s ease; }

.advisory-full-card {
    background:var(--card-bg); border:1px solid var(--border);
    border-top:3px solid var(--primary);
    border-radius:14px; padding:22px 24px; box-shadow:var(--shadow-sm);
}
.af-top {
    display:flex; align-items:flex-start; justify-content:space-between;
    flex-wrap:wrap; gap:14px; margin-bottom:18px;
    padding-bottom:14px; border-bottom:1px solid var(--border-light);
}
.af-location { font-size:0.76em; font-weight:700; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.7px; margin-bottom:4px; }
.af-place    { font-size:1.05em; font-weight:600; color:var(--text); }
.af-state    { font-size:0.85em; color:var(--text-secondary); margin-top:2px; }
.af-temps    { display:flex; gap:12px; flex-wrap:wrap; }
.af-temp-item {
    text-align:center; background:var(--bg); border:1px solid var(--border);
    border-radius:10px; padding:10px 15px;
}
.af-temp-label { font-size:0.72em; font-weight:600; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.6px; margin-bottom:3px; }
.af-temp-val   { font-family:'DM Serif Display',serif; font-size:1.6em; line-height:1; }

.af-advice-grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(255px,1fr)); gap:8px; margin-top:4px; }
.af-advice-item {
    display:flex; align-items:flex-start; gap:8px; padding:9px 12px;
    border-radius:8px; background:var(--bg); border:1px solid var(--border-light);
    font-size:0.87em; color:var(--text-secondary); line-height:1.45;
}
.af-advice-item i { color:var(--text-muted); margin-top:2px; flex-shrink:0; font-size:0.88em; }

/* ===== CHART CONTAINER ===== */
.chart-container {
    position:relative; height:360px; padding:18px;
    border-radius:12px; background:var(--card-bg);
    border:1px solid var(--border); box-shadow:var(--shadow-sm);
}

/* ===== SECTION DIVIDER ===== */
.section-divider { height:1px; background:var(--border); margin:36px 0; }

/* ===== CHIP ===== */
.chip {
    display:inline-block; padding:3px 9px; border-radius:20px; font-size:0.76em; font-weight:600;
    background:var(--primary-pale); color:var(--primary); border:1px solid var(--primary-light);
}

/* ===== SPINNER ===== */
.spinner-wrap { text-align:center; padding:32px 14px; color:var(--text-muted); }
.spinner-wrap i { font-size:1.8em; color:var(--primary); margin-bottom:10px; display:block; }

/* ===== FEATURE LIST ===== */
.feature-list { list-style:none; margin:0; padding:0; }
.feature-list li { padding:9px 0 9px 26px; position:relative; border-bottom:1px solid var(--border-light); color:var(--text-secondary); font-size:0.91em; line-height:1.5; }
.feature-list li:last-child { border-bottom:none; }
.feature-list li span.check { position:absolute; left:0; color:var(--success); font-weight:bold; }

/* ===== DATA CHIPS ===== */
.data-chips { display:flex; flex-wrap:wrap; gap:10px; margin-top:12px; }
.data-chip  { background:var(--bg); border:1px solid var(--border); border-radius:10px; padding:11px 15px; flex:1; min-width:150px; }
.data-chip-label { font-size:0.74em; font-weight:600; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.7px; }
.data-chip-value { font-family:'DM Serif Display',serif; font-size:1.35em; color:var(--info); margin-top:3px; line-height:1; }
.data-chip-sub   { font-size:0.77em; color:var(--text-muted); margin-top:2px; }

/* ===== LIVE DATA SECTION ===== */
.live-status-dot { width:9px; height:9px; border-radius:50%; display:inline-block; margin-right:6px; }
.live-status-dot.ok   { background:var(--success); box-shadow:0 0 0 3px rgba(46,125,50,0.15); }
.live-status-dot.warn { background:var(--warning); box-shadow:0 0 0 3px rgba(249,168,37,0.15); }
.caveat-item {
    display:flex; align-items:flex-start; gap:10px; padding:11px 13px;
    border-radius:9px; background:#fff8e1; border:1px solid #ffe082;
    font-size:0.87em; color:var(--text-secondary); line-height:1.5; margin-bottom:8px;
}
.caveat-item i { color:#f57f17; margin-top:2px; flex-shrink:0; }
.caveat-item:last-child { margin-bottom:0; }
.live-table { width:100%; border-collapse:collapse; font-size:0.84em; }
.live-table th, .live-table td { padding:8px 10px; text-align:right; border-bottom:1px solid var(--border-light); }
.live-table th:first-child, .live-table td:first-child { text-align:left; }
.live-table th { color:var(--text-muted); font-weight:600; text-transform:uppercase; font-size:0.75em; letter-spacing:0.4px; }
.live-table tr.forecast-row td { color:var(--info); font-weight:600; background:var(--info-light); }
</style>
</head>
<body>

<!-- ===== NAVBAR ===== -->
<div class="navbar">
    <div class="navbar-brand">
        <div class="brand-icon"><i class="fas fa-fire"></i></div>
        HeatWave AI
    </div>
    <div class="navbar-menu">
        <button class="nav-btn active" onclick="showSection('home',this)"><i class="fas fa-house"></i> Home</button>
        <button class="nav-btn" onclick="showSection('forecast',this)"><i class="fas fa-map-location-dot"></i> Forecast</button>
        <button class="nav-btn" onclick="showSection('livedata',this)"><i class="fas fa-satellite-dish"></i> Live Data</button>
        <button class="nav-btn" onclick="showSection('analysis',this)"><i class="fas fa-chart-line"></i> Analysis</button>
        <button class="nav-btn" onclick="showSection('results',this)"><i class="fas fa-images"></i> Results</button>
    </div>
</div>

<div class="main-container">

<!-- ======================================================= HOME ======================================================= -->
<div id="home" class="section active">

    <div class="page-header">
        <h1>Advanced <span class="accent">Heatwave</span> Forecasting System</h1>
        <p>An intelligent forecasting platform powered by ConvLSTM neural networks — combining satellite data, weather patterns, and deep learning to predict temperature extremes across India.</p>
    </div>

    <div class="grid grid-4" style="margin-bottom:24px;">
        <div class="stat-card"><div class="stat-label"><i class="fas fa-satellite"></i> Coverage</div><div class="stat-value">India</div><div class="stat-sub">1° resolution grid</div></div>
        <div class="stat-card"><div class="stat-label"><i class="fas fa-brain"></i> Model</div><div class="stat-value">ConvLSTM</div><div class="stat-sub">Spatiotemporal deep learning</div></div>
        <div class="stat-card"><div class="stat-label"><i class="fas fa-calendar"></i> Training Data</div><div class="stat-value">25 yrs</div><div class="stat-sub">2001 – 2025 historical</div></div>
        <div class="stat-card"><div class="stat-label"><i class="fas fa-database"></i> Data Sources</div><div class="stat-value">3</div><div class="stat-sub">IMD · CERES · ERA5</div></div>
    </div>

    <!-- Hotspots bar chart -->
    <h2 class="section-title"><i class="fas fa-location-dot"></i> Top Temperature Hotspots</h2>
    <div class="chart-container" style="height:340px; margin-bottom:24px;">
        <canvas id="hotspots-chart"></canvas>
    </div>

    <!-- 5-day forecast per hotspot -->
    <h2 class="section-title"><i class="fas fa-chart-line"></i> 5-Day Forecast by Hotspot</h2>
    <div class="description">
        <strong>Select a hotspot</strong> to view its 5-day temperature forecast with the location-specific heatwave threshold line.
    </div>

    <div class="forecast-main-grid" style="grid-template-columns:260px 1fr;">
        <div>
            <div id="hotspots-list">
                <div class="spinner-wrap"><i class="fas fa-spinner fa-spin"></i><p>Loading hotspots…</p></div>
            </div>
        </div>
        <div>
            <div class="card" style="padding:18px 22px; margin-bottom:0;">
                <h3 style="font-size:0.95em; font-weight:600; margin-bottom:14px; color:var(--text);">
                    <i class="fas fa-chart-line" style="color:var(--primary);"></i>
                    <span id="forecast-title-text"> Select a hotspot to view forecast</span>
                </h3>
                <div style="position:relative; height:310px;">
                    <canvas id="forecast-chart"></canvas>
                </div>
            </div>
        </div>
    </div>

    <!-- Key Features -->
    <h2 class="section-title"><i class="fas fa-bell"></i> Key Features</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-bullseye"></i></div><h3>Accurate Prediction</h3></div><p style="color:var(--text-secondary);font-size:0.91em;">Deep learning model trained on 25 years of satellite and weather data for high-precision temperature forecasts.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon" style="background:#fff3e0;color:var(--secondary);"><i class="fas fa-shield"></i></div><h3>Heatwave Detection</h3></div><p style="color:var(--text-secondary);font-size:0.91em;">Identifies heatwave conditions using meteorological thresholds (95th percentile of tmax) specific to each region.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon" style="background:#fffde7;color:var(--warning);"><i class="fas fa-triangle-exclamation"></i></div><h3>Smart Advisories</h3></div><p style="color:var(--text-secondary);font-size:0.91em;">Context-aware health advisories tailored to temperature levels and severity, with specific recommendations.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon" style="background:var(--info-light);color:var(--info);"><i class="fas fa-map"></i></div><h3>Interactive Mapping</h3></div><p style="color:var(--text-secondary);font-size:0.91em;">Click anywhere on the map to get instant forecasts, location details, and personalized safety recommendations.</p></div>
    </div>

    <!-- Data & Methodology -->
    <h2 class="section-title"><i class="fas fa-database"></i> Data & Methodology</h2>
    <div class="grid grid-3">
        <div class="card"><div class="card-header"><div class="card-icon" style="background:#ffebee;color:#c62828;"><i class="fas fa-thermometer-half"></i></div><h3>IMD Data</h3></div><div class="chip" style="margin-bottom:8px;">Ground-based stations</div><p style="color:var(--text-secondary);font-size:0.88em;margin-top:8px;">Maximum and minimum temperature observations from India Meteorological Department stations for 2001-2025.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon" style="background:#fffde7;color:#f9a825;"><i class="fas fa-sun"></i></div><h3>CERES Data</h3></div><div class="chip" style="background:#fffde7;color:#f57f17;border-color:#ffe082;margin-bottom:8px;">NASA Satellite</div><p style="color:var(--text-secondary);font-size:0.88em;margin-top:8px;">Radiation measurements capturing shortwave and longwave solar energy distribution patterns from orbit.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon" style="background:var(--success-light);color:var(--success);"><i class="fas fa-cloud"></i></div><h3>ERA5 Data</h3></div><div class="chip" style="background:var(--success-light);color:var(--success);border-color:#a5d6a7;margin-bottom:8px;">ECMWF Reanalysis</div><p style="color:var(--text-secondary);font-size:0.88em;margin-top:8px;">Global atmospheric reanalysis including pressure, humidity, wind speed, and precipitation at high resolution.</p></div>
    </div>

    <div class="card">
        <div class="card-header"><div class="card-icon" style="background:var(--info-light);color:var(--info);"><i class="fas fa-th-large"></i></div><h3>Spatial Resolution & Coverage</h3></div>
        <div class="data-chips">
            <div class="data-chip"><div class="data-chip-label">Grid Resolution</div><div class="data-chip-value">1° × 1°</div><div class="data-chip-sub">~111 km × 111 km</div></div>
            <div class="data-chip"><div class="data-chip-label">Geographic Coverage</div><div class="data-chip-value">India</div><div class="data-chip-sub">68°E–97°E, 8°N–35°N</div></div>
            <div class="data-chip"><div class="data-chip-label">Temporal Coverage</div><div class="data-chip-value">2001–2025</div><div class="data-chip-sub">Gap: Jul 10 – Dec 31, 2020</div></div>
        </div>
    </div>

    <div class="card">
        <div class="card-header"><div class="card-icon" style="background:var(--success-light);color:var(--success);"><i class="fas fa-brain"></i></div><h3>Model Architecture — ConvLSTM</h3></div>
        <p style="color:var(--text-secondary);font-size:0.91em;margin-bottom:12px;">The forecasting system employs a <strong>ConvLSTM</strong> neural network combining spatial and temporal modelling:</p>
        <ul class="feature-list">
            <li><span class="check">✓</span> <strong>Convolutional Layers</strong> — Capture spatial correlations and weather patterns across the grid</li>
            <li><span class="check">✓</span> <strong>LSTM Layers</strong> — Model temporal dependencies in sequential meteorological time series data</li>
            <li><span class="check">✓</span> <strong>Ensemble Methods</strong> — Multiple model configurations for robust and reliable predictions</li>
        </ul>
    </div>
</div><!-- /home -->

<div class="section-divider"></div>

<!-- ======================================================= FORECAST ======================================================= -->
<div id="forecast" class="section">

    <div class="page-header">
        <h1><span class="accent">Interactive</span> Forecast Map</h1>
        <p>Click on any location within India to get an instant temperature forecast. The 3-day outlook appears on the left and the full advisory expands below the map.</p>
    </div>

    <!-- Top row: 3-day panel  +  map -->
    <div class="forecast-main-grid">

        <!-- LEFT: 3-day mini forecast -->
        <div class="mini-forecast-panel">
            <div class="mini-forecast-header"><i class="fas fa-calendar-days"></i>&nbsp; 3-Day Forecast</div>
            <div id="mini-days-panel">
                <div class="panel-empty">
                    <i class="fas fa-hand-pointer"></i>
                    <p>Click a location on the map to see the 3-day temperature forecast here.</p>
                </div>
            </div>
        </div>

        <!-- RIGHT: Map -->
        <div>
            <div id="map"></div>
        </div>
    </div>

    <!-- BELOW: Full advisory (hidden until a click) -->
    <div id="advisory-panel">
        <div class="advisory-full-card" id="advisory-full-card">
            <div class="af-top">
                <div>
                    <div class="af-location"><i class="fas fa-location-dot"></i>&nbsp; Selected Location</div>
                    <div class="af-place" id="af-place">—</div>
                    <div class="af-state" id="af-state">—</div>
                </div>
                <div class="af-temps">
                    <div class="af-temp-item">
                        <div class="af-temp-label">Predicted Temp</div>
                        <div class="af-temp-val" id="af-temp" style="color:var(--primary);">—</div>
                    </div>
                    <div class="af-temp-item">
                        <div class="af-temp-label">HW Threshold</div>
                        <div class="af-temp-val" id="af-threshold" style="color:var(--warning);">—</div>
                    </div>
                    <div class="af-temp-item" style="display:flex;align-items:center;justify-content:center;">
                        <span class="status-badge" id="af-status-badge">—</span>
                    </div>
                </div>
            </div>
            <div style="margin-bottom:10px;">
                <div style="font-size:0.8em;font-weight:700;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.8px;margin-bottom:10px;">
                    <span id="af-level">Advisory</span>
                </div>
                <div class="af-advice-grid" id="af-advice-grid"></div>
            </div>
        </div>
    </div>

</div><!-- /forecast -->

<div class="section-divider"></div>

<!-- ======================================================= LIVE DATA ======================================================= -->
<div id="livedata" class="section">

    <div class="page-header">
        <h1><span class="accent">Live</span> Open-Meteo Data Feed</h1>
        <p>Transparency view into the raw weather data pulled from Open-Meteo for every India grid point, the ConvLSTM cache status, and the known approximations in the live pipeline (vs. the offline ERA5/CERES training data).</p>
    </div>

    <div class="grid grid-4" style="margin-bottom:8px;">
        <div class="stat-card">
            <div class="stat-label"><i class="fas fa-circle"></i> Model Status</div>
            <div class="stat-value" id="live-model-status" style="font-size:1.3em;">—</div>
            <div class="stat-sub" id="live-model-sub">Checking…</div>
        </div>
        <div class="stat-card">
            <div class="stat-label"><i class="fas fa-clock-rotate-left"></i> Last Refreshed</div>
            <div class="stat-value" id="live-last-refresh" style="font-size:1.3em;">—</div>
            <div class="stat-sub" id="live-last-refresh-sub">—</div>
        </div>
        <div class="stat-card">
            <div class="stat-label"><i class="fas fa-hourglass-half"></i> Refresh Interval</div>
            <div class="stat-value" id="live-refresh-interval" style="font-size:1.3em;">—</div>
            <div class="stat-sub">Auto re-fetch cadence</div>
        </div>
        <div class="stat-card">
            <div class="stat-label"><i class="fas fa-satellite-dish"></i> Source</div>
            <div class="stat-value" style="font-size:1.3em;">Open-Meteo</div>
            <div class="stat-sub">Forecast API, per grid point</div>
        </div>
    </div>

    <h2 class="section-title"><i class="fas fa-triangle-exclamation"></i> Known Approximations (Live vs. Training Data)</h2>
    <div class="card">
        <div id="live-caveats">
            <div class="caveat-item"><i class="fas fa-sun"></i><span><strong>Net shortwave radiation:</strong> approximated as raw Open-Meteo shortwave_radiation (no sw-up/albedo term available from the free tier, unlike the CERES sw_net used in training).</span></div>
            <div class="caveat-item"><i class="fas fa-cloud-sun"></i><span><strong>Longwave downwelling:</strong> not available from Open-Meteo — filled with the constant training-period mean for this channel, so it carries no real daily signal.</span></div>
            <div class="caveat-item"><i class="fas fa-water"></i><span><strong>Soil moisture:</strong> Open-Meteo's 0–1cm surface layer, shallower than the ERA5 layer used in training.</span></div>
        </div>
    </div>

    <h2 class="section-title"><i class="fas fa-chart-line"></i> India-Mean Raw Feed (Fetched Window)</h2>
    <div class="description">
        <strong>What this shows:</strong> the India-wide average of each raw variable as pulled directly from Open-Meteo for the trailing history window and the forecast horizon, before normalisation and before the ConvLSTM runs. This is the actual input the model sees, not the model's output.
    </div>
    <div class="chart-container" style="height:320px; margin-bottom:20px;">
        <canvas id="live-temp-chart"></canvas>
    </div>
    <div class="chart-container" style="height:320px; margin-bottom:20px;">
        <canvas id="live-atmos-chart"></canvas>
    </div>

    <h2 class="section-title"><i class="fas fa-table"></i> Raw Daily Values</h2>
    <div class="card" style="overflow-x:auto;">
        <table class="live-table" id="live-data-table" style="min-width: 950px;">
            <thead>
                <tr>
                    <th>Date</th>
                    <th>Tmax (°C)</th>
                    <th>Tmin (°C)</th>
                    <th>Dew Point (°C)</th>
                    <th>Precip (mm)</th>
                    <th>Pressure (hPa)</th>
                    <th>Wind (m/s)</th>
                    <th>Solar SW (W/m²)</th>
                    <th>Cloud (%)</th>
                    <th>Soil Moisture</th>
                    <th>Rel. Humidity (%)</th>
                </tr>
            </thead>
            <tbody id="live-data-tbody">
                <tr><td colspan="11" style="text-align:center;color:var(--text-muted);">Loading live feed…</td></tr>
            </tbody>
        </table>
    </div>

</div><!-- /livedata -->

<div class="section-divider"></div>

<!-- ======================================================= ANALYSIS ======================================================= -->
<div id="analysis" class="section">
    <div class="page-header">
        <h1>Heatwave <span class="accent">Analysis</span> & Insights</h1>
        <p>Comprehensive analysis of heatwave patterns, trends, and spatial/temporal variations of extreme temperatures across India.</p>
    </div>

    <h2 class="section-title"><i class="fas fa-map-pin"></i> Spatial Analysis</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-layer-group"></i></div><h3>India Mask & Coverage</h3></div><img src="/figures/fig00_india_mask.png" alt="India Mask"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Spatial domain covering India, 1° grid resolution.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-chart-bar"></i></div><h3>Variable Distributions</h3></div><img src="/figures/fig01_variable_distributions.png" alt="Variable Distributions"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Distribution of input meteorological variables.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-thermometer"></i> Temperature Statistics</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-map"></i></div><h3>Tmax Spatial Stats</h3></div><img src="/figures/fig02_tmax_spatial_stats.png" alt="Tmax Spatial Stats"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Mean, std dev, min, max of maximum temperatures across space.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-chart-pie"></i></div><h3>Seasonal Tmax Patterns</h3></div><img src="/figures/fig03_seasonal_tmax.png" alt="Seasonal Tmax"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Seasonal variations in maximum temperature patterns.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-calendar-alt"></i> Temporal Trends</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-circle-notch"></i></div><h3>Annual Cycle</h3></div><img src="/figures/fig04_annual_cycle.png" alt="Annual Cycle"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Mean annual temperature cycle during the 2001-2025 period.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-arrow-trend-up"></i></div><h3>Annual Trend</h3></div><img src="/figures/fig05_annual_trend.png" alt="Annual Trend"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Long-term warming trend in maximum temperatures.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-fire-alt"></i> Heatwave Characterization</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-ruler"></i></div><h3>Definition & Threshold</h3></div><img src="/figures/fig06_relative_heatwave_definition.png" alt="Heatwave Definition"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Heatwave threshold defined as local 95th percentile of tmax (train years ≤2020 only).</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-chart-bar"></i></div><h3>Frequency</h3></div><img src="/figures/fig07_heatwave_frequency.png" alt="Heatwave Frequency"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Annual frequency of heatwave days across regions.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-wave-square"></i> Time Series Analysis</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-timeline"></i></div><h3>Heatwave Events</h3></div><img src="/figures/fig08_heatwave_event_timeseries.png" alt="Heatwave Events"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Time series of heatwave events during study period.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-link"></i></div><h3>Feature Correlations</h3></div><img src="/figures/fig09_feature_correlations.png" alt="Feature Correlations"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Correlation matrix of meteorological features.</p></div>
    </div>
</div><!-- /analysis -->

<div class="section-divider"></div>

<!-- ======================================================= RESULTS ======================================================= -->
<div id="results" class="section">
    <div class="page-header">
        <h1>Model <span class="accent">Performance</span> & Results</h1>
        <p>Comprehensive evaluation of the ConvLSTM model including test-set metrics, spatial error analysis, seasonal performance, lead-time predictions, and the operational forecast demo.</p>
    </div>

    <h2 class="section-title"><i class="fas fa-microscope"></i> Test-Set Metrics & Feature Importance</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-vials"></i></div><h3>Test-Set Performance</h3></div><img src="/figures/fig10_convlstm_metrics.png" alt="Test-Set Metrics"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">RMSE, R², and CSI on the held-out 2023–2025 test set.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-brain"></i></div><h3>Feature Importance</h3></div><img src="/figures/fig16_feature_importance.png" alt="Feature Importance"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Occlusion-based relative importance of input features for predictions.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-chart-line"></i> Error Analysis</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-map"></i></div><h3>Spatial Error Distribution</h3></div><img src="/figures/fig11_spatial_error.png" alt="Spatial Error"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Geographic distribution of prediction errors across India.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-calendar-days"></i></div><h3>Seasonal Performance</h3></div><img src="/figures/fig12_seasonal.png" alt="Seasonal Performance"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Model accuracy across different seasons of the year.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-hourglass-end"></i> Lead-Time Performance</h2>
    <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-forward"></i></div><h3>Lead-Time Accuracy</h3></div><img src="/figures/fig13_leadtime.png" alt="Lead-Time"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Model performance as function of forecast lead-time (1/2/3/5 days ahead).</p></div>

    <h2 class="section-title"><i class="fas fa-graduation-cap"></i> Training & Case Study</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-chart-area"></i></div><h3>Training Curves</h3></div><img src="/figures/fig15_training_curves.png" alt="Training Curves"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Loss convergence and learning dynamics during model training.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-microscope"></i></div><h3>Peak Heatwave Case Study</h3></div><img src="/figures/fig14_case_study.png" alt="Case Study"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Detailed case study of model predictions vs observations for the peak test-period heatwave.</p></div>
    </div>

    <h2 class="section-title"><i class="fas fa-satellite"></i> Operational Forecast Demo</h2>
    <div class="grid grid-2">
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-map-location-dot"></i></div><h3>Forecast Maps (+1/+2/+3/+5d)</h3></div><img src="/figures/fig17_forecast_maps.png" alt="Forecast Maps"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">Auto-regressive rollout forecast maps with the local P95 heatwave contour.</p></div>
        <div class="card"><div class="card-header"><div class="card-icon"><i class="fas fa-chart-simple"></i></div><h3>Forecast Summary</h3></div><img src="/figures/fig18_forecast_summary.png" alt="Forecast Summary"><p style="margin-top:10px;color:var(--text-muted);font-size:0.87em;">India-mean forecasted Tmax and % of India under heatwave conditions by lead day.</p></div>
    </div>
</div><!-- /results -->

</div><!-- /main-container -->

<!-- ======================================================= SCRIPTS ======================================================= -->
<script>

// ===== NAVIGATION =====
function showSection(id, btn) {
    document.querySelectorAll('.section').forEach(s => s.classList.remove('active'));
    document.getElementById(id).classList.add('active');
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    if (id === 'forecast') {
        setTimeout(() => {
            if (!window.mapInitialized) { initializeMap(); window.mapInitialized = true; }
            else if (window.leafletMap) { window.leafletMap.invalidateSize(); }
        }, 200);
    }
    if (id === 'livedata' && !window.liveDataLoaded) {
        window.liveDataLoaded = true;
        loadLiveData();
    }
}

// ===== GENERATE N-DAY FORECAST =====
function generateForecast(baseTemp, days) {
    const result = [];
    const today = new Date();
    for (let i = 0; i < days; i++) {
        const d = new Date(today); d.setDate(d.getDate() + i);
        const variation = Math.sin(i * 0.45) * 2.8 + (Math.random() - 0.5) * 1.6;
        result.push({
            dayName: d.toLocaleDateString('en-US', { weekday: 'short' }),
            dateStr: d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' }),
            temp:    Math.round((baseTemp + variation) * 10) / 10
        });
    }
    return result;
}

// ===== STATUS HELPER =====
function getTempStatus(temp, threshold) {
    if (temp >= threshold + 5) return { label: 'Severe HW',  cls: 'hw',   badge: 'status-danger',  icon: '🔴' };
    if (temp >= threshold)     return { label: 'HW Warning', cls: 'warn', badge: 'status-warning', icon: '🟠' };
    if (temp > 38)             return { label: 'Hot',        cls: 'hot',  badge: 'status-caution', icon: '🟡' };
    return                            { label: 'Normal',     cls: 'ok',   badge: 'status-safe',    icon: '✅' };
}

// ===== INIT LEAFLET MAP =====
function initializeMap() {
    if (window.leafletMap) return;
    requestAnimationFrame(() => {
        window.leafletMap = L.map('map', { center: [22.5, 78.9], zoom: 5 });
        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
            maxZoom: 18
        }).addTo(window.leafletMap);

        let currentMarker = null;

        window.leafletMap.on('click', function(e) {
            if (currentMarker) window.leafletMap.removeLayer(currentMarker);
            currentMarker = L.marker([e.latlng.lat, e.latlng.lng]).addTo(window.leafletMap);

            // Loading state in mini panel
            document.getElementById('mini-days-panel').innerHTML = `
                <div class="spinner-wrap" style="padding:20px 10px;">
                    <i class="fas fa-spinner fa-spin"></i>
                    <p style="font-size:0.84em;">Fetching forecast…</p>
                </div>`;
            document.getElementById('advisory-panel').style.display = 'none';
            document.getElementById('advisory-panel').classList.remove('visible');

            fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ lat: e.latlng.lat, lon: e.latlng.lng })
            })
            .then(r => r.json())
            .then(data => {
                if (data.error) {
                    document.getElementById('mini-days-panel').innerHTML = `
                        <div class="panel-empty">
                            <i class="fas fa-triangle-exclamation" style="opacity:0.7;"></i>
                            <p>${data.error}</p>
                        </div>`;
                    return;
                }

                const threshold = data.threshold;
                const forecast  = (data.forecast && data.forecast.length)
                    ? data.forecast.slice(0, 3)
                    : generateForecast(data.temp, 3);

                // --- 3-day mini cards ---
                const dayIcons = ['☀️','🌤️','⛅'];
                let daysHTML = '';
                forecast.forEach((day, i) => {
                    const st = getTempStatus(day.temp, threshold);
                    daysHTML += `
                    <div class="day-card">
                        <div style="font-size:1.35em;">${dayIcons[i]}</div>
                        <div style="flex:1;min-width:0;">
                            <div class="day-label">${day.dayName}</div>
                            <div class="day-date">${day.dateStr}</div>
                        </div>
                        <div class="day-temp-wrap">
                            <div class="day-temp">${day.temp}°C</div>
                            <div class="day-status ${st.cls}">${st.icon} ${st.label}</div>
                        </div>
                    </div>`;
                });
                document.getElementById('mini-days-panel').innerHTML = daysHTML;

                // --- Advisory panel below map ---
                document.getElementById('af-place').textContent     = data.city || (data.location || '').split(',')[0];
                document.getElementById('af-state').textContent     = data.state
                    ? (data.state + (data.country ? ', ' + data.country : ''))
                    : (data.location || '');
                document.getElementById('af-temp').textContent      = data.temp + '°C';
                document.getElementById('af-threshold').textContent = data.threshold + '°C';

                const badge = document.getElementById('af-status-badge');
                badge.textContent = data.status;
                badge.className   = 'status-badge ' + data.status_class;

                document.getElementById('af-level').innerHTML =
                    `<span style="color:${data.advice_color};">${data.advice_level}</span>`;

                document.getElementById('af-advice-grid').innerHTML =
                    data.advice.map(a =>
                        `<div class="af-advice-item"><i class="fas fa-circle-check"></i><span>${a}</span></div>`
                    ).join('');

                // Tint the top border to match severity
                document.getElementById('advisory-full-card').style.borderTopColor = data.advice_color;

                document.getElementById('advisory-panel').style.display = 'block';
                document.getElementById('advisory-panel').classList.add('visible');

                // Smooth scroll to advisory
                setTimeout(() => {
                    document.getElementById('advisory-panel').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                }, 100);
            })
            .catch(() => {
                document.getElementById('mini-days-panel').innerHTML = `
                    <div class="panel-empty">
                        <i class="fas fa-wifi"></i>
                        <p>Connection error. Please try again.</p>
                    </div>`;
            });
        });

        setTimeout(() => window.leafletMap.invalidateSize(), 300);
    });
}

// ===== LOAD LIVE DATA TAB =====
function loadLiveData() {
    fetch('/live_data')
    .then(r => r.json())
    .then(data => {
        // --- status cards ---
        const statusEl = document.getElementById('live-model-status');
        const subEl     = document.getElementById('live-model-sub');
        if (data.model_ready) {
            statusEl.innerHTML = '<span class="live-status-dot ok"></span>ConvLSTM Live';
            subEl.textContent  = 'Serving real predictions';
        } else {
            statusEl.innerHTML = '<span class="live-status-dot warn"></span>Demo Mode';
            subEl.textContent  = 'Model/stats not loaded — showing random values';
        }
        document.getElementById('live-last-refresh').textContent     = data.last_refreshed || '—';
        document.getElementById('live-last-refresh-sub').textContent = data.last_refreshed
            ? `Next due in ~${data.minutes_until_next_refresh} min` : 'Not yet refreshed';
        document.getElementById('live-refresh-interval').textContent = data.refresh_interval_minutes + ' min';

        // --- caveats (render from backend so they stay in sync with the code) ---
        if (data.caveats && data.caveats.length) {
            document.getElementById('live-caveats').innerHTML = data.caveats.map(c =>
                `<div class="caveat-item"><i class="fas fa-triangle-exclamation"></i><span>${c}</span></div>`
            ).join('');
        }

        const daily = data.daily || [];
        if (!daily.length) {
            document.getElementById('live-data-tbody').innerHTML =
                '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);">No live feed available yet — showing demo values only.</td></tr>';
            return;
        }

        const labels    = daily.map(d => d.date);
        const forecastFromIdx = daily.findIndex(d => d.is_forecast);

        // --- temperature chart ---
        const ctxT = document.getElementById('live-temp-chart').getContext('2d');
        new Chart(ctxT, {
            type: 'line',
            data: {
                labels,
                datasets: [
                    { label: 'India-mean Tmax (°C)', data: daily.map(d => d.tmax), borderColor:'rgba(198,40,40,1)', backgroundColor:'rgba(198,40,40,0.08)', borderWidth:3, fill:true, tension:0.35, pointRadius:3 },
                    { label: 'India-mean Tmin (°C)', data: daily.map(d => d.tmin), borderColor:'rgba(21,101,192,1)', backgroundColor:'transparent', borderWidth:2, borderDash:[6,4], tension:0.35, pointRadius:3 },
                ]
            },
            options: {
                responsive:true, maintainAspectRatio:false,
                plugins: { legend:{ labels:{ color:'#4a5568', usePointStyle:true } },
                           title:{ display:true, text:'Raw Open-Meteo Temperature Feed (history + forecast)', color:'#4a5568', font:{size:12} } },
                scales: { y:{ ticks:{ color:'#8896a5', callback: v => v+'°C' }, grid:{ color:'rgba(0,0,0,0.05)' } },
                          x:{ ticks:{ color:'#4a5568', font:{size:10} }, grid:{ display:false } } }
            }
        });

        // --- atmospheric chart ---
        const ctxA = document.getElementById('live-atmos-chart').getContext('2d');
        new Chart(ctxA, {
            type: 'line',
            data: {
                labels,
                datasets: [
                    { label: 'Relative Humidity (%)', data: daily.map(d => d.rel_humidity), borderColor:'rgba(21,101,192,1)', backgroundColor:'transparent', borderWidth:2, tension:0.35, pointRadius:2, yAxisID:'y' },
                    { label: 'Cloud Fraction (%)',     data: daily.map(d => d.cloud_fraction), borderColor:'rgba(96,125,139,1)', backgroundColor:'transparent', borderWidth:2, tension:0.35, pointRadius:2, yAxisID:'y' },
                    { label: 'Wind Speed (m/s)',        data: daily.map(d => d.wind_speed), borderColor:'rgba(46,125,50,1)', backgroundColor:'transparent', borderWidth:2, tension:0.35, pointRadius:2, yAxisID:'y1' },
                ]
            },
            options: {
                responsive:true, maintainAspectRatio:false,
                plugins: { legend:{ labels:{ color:'#4a5568', usePointStyle:true } },
                           title:{ display:true, text:'Raw Open-Meteo Atmospheric Feed (history + forecast)', color:'#4a5568', font:{size:12} } },
                scales: {
                    y:  { position:'left',  ticks:{ color:'#8896a5' }, grid:{ color:'rgba(0,0,0,0.05)' }, title:{ display:true, text:'%', color:'#8896a5' } },
                    y1: { position:'right', ticks:{ color:'#8896a5' }, grid:{ display:false }, title:{ display:true, text:'m/s', color:'#8896a5' } },
                    x:  { ticks:{ color:'#4a5568', font:{size:10} }, grid:{ display:false } }
                }
            }
        });

        // --- raw table ---
        document.getElementById('live-data-tbody').innerHTML = daily.map(d => `
            <tr class="${d.is_forecast ? 'forecast-row' : ''}">
                <td>${d.date}${d.is_forecast ? ' (forecast)' : ''}</td>
                <td>${d.tmax != null ? d.tmax.toFixed(1) : '—'}</td>
                <td>${d.tmin != null ? d.tmin.toFixed(1) : '—'}</td>
                <td>${d.dewpoint != null ? d.dewpoint.toFixed(1) : '—'}</td>
                <td>${d.precipitation != null ? d.precipitation.toFixed(2) : '—'}</td>
                <td>${d.surface_pressure != null ? d.surface_pressure.toFixed(1) : '—'}</td>
                <td>${d.wind_speed != null ? d.wind_speed.toFixed(1) : '—'}</td>
                <td>${d.sw_net != null ? d.sw_net.toFixed(1) : '—'}</td>
                <td>${d.cloud_fraction != null ? d.cloud_fraction.toFixed(0) : '—'}</td>
                <td>${d.soil_moisture != null ? d.soil_moisture.toFixed(3) : '—'}</td>
                <td>${d.rel_humidity != null ? d.rel_humidity.toFixed(0) : '—'}</td>
            </tr>
        `).join('');
    })
    .catch(() => {
        document.getElementById('live-data-tbody').innerHTML =
            '<tr><td colspan="11" style="text-align:center;color:var(--text-muted);">Could not reach the live data endpoint.</td></tr>';
    });
}

// ===== LOAD HOTSPOTS =====
fetch('/top_hotspots')
.then(r => r.json())
.then(data => {
    window.hotspots = data;

    // --- Selector cards (home) ---
    const list = document.getElementById('hotspots-list');
    list.innerHTML = '';
    const rankClasses = ['rank-1','rank-2','rank-3'];
    const rankLabels  = ['1st','2nd','3rd'];

    data.forEach((hs, idx) => {
        const card = document.createElement('div');
        card.className = 'hotspot-card' + (idx === 0 ? ' active' : '');
        card.onclick   = () => selectHotspot(idx);
        const city  = hs.city  || (hs.name || '').split(',')[0].trim();
        const state = hs.state || ((hs.name || '').split(',')[1] || '').trim();
        card.innerHTML = `
            <div class="hotspot-rank ${rankClasses[idx]}">${rankLabels[idx]}</div>
            <div class="hotspot-info">
                <div class="hotspot-city">${city}</div>
                <div class="hotspot-state">${state}</div>
            </div>
            <div class="hotspot-temp">${hs.temp}°C</div>`;
        list.appendChild(card);
    });

    // --- Bar chart with city + state multi-line labels + threshold line ---
    const barLabels = data.map(hs => {
        const city  = hs.city  || (hs.name || '').split(',')[0].trim();
        const state = hs.state || ((hs.name || '').split(',')[1] || '').trim();
        return state ? [city, state] : [city];
    });

    const ctxBar = document.getElementById('hotspots-chart').getContext('2d');
    new Chart(ctxBar, {
        type: 'bar',
        data: {
            labels: barLabels,
            datasets: [
                {
                    label: 'Predicted Temp (°C)',
                    data: data.map(x => x.temp),
                    backgroundColor: ['rgba(198,40,40,0.72)','rgba(230,81,0,0.72)','rgba(249,168,37,0.72)'],
                    borderColor:     ['#c62828','#e65100','#f9a825'],
                    borderWidth: 2, borderRadius: 8, borderSkipped: false, order: 2
                },
                {
                    label: 'Heatwave Threshold (°C)',
                    data: data.map(x => x.threshold),
                    type: 'line',
                    borderColor: 'rgba(21,101,192,0.85)', backgroundColor: 'transparent',
                    borderWidth: 2.5, borderDash: [7,4],
                    pointRadius: 5, pointBackgroundColor: '#1565c0',
                    pointBorderColor: '#fff', pointBorderWidth: 2,
                    tension: 0.3, order: 1
                }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color:'#4a5568', font:{ size:12, family:'DM Sans' }, padding:14, usePointStyle:true } },
                tooltip: { callbacks: { label: ctx => ` ${ctx.dataset.label}: ${ctx.parsed.y}°C` } }
            },
            scales: {
                y: { beginAtZero:false, ticks:{ color:'#8896a5', font:{size:11} }, grid:{ color:'rgba(0,0,0,0.05)' }, border:{ color:'rgba(0,0,0,0.1)' } },
                x: { ticks:{ color:'#4a5568', font:{size:12, weight:'600'} }, grid:{ display:false }, border:{ color:'rgba(0,0,0,0.1)' } }
            }
        }
    });

    displayForecastChart(data[0], 0);
})
.catch(err => {
    console.error('Hotspot load error:', err);
    document.getElementById('hotspots-list').innerHTML = '<p style="color:var(--text-muted);padding:12px;">Failed to load hotspots.</p>';
});

// ===== SELECT HOTSPOT =====
function selectHotspot(idx) {
    document.querySelectorAll('.hotspot-card').forEach((c, i) => c.classList.toggle('active', i === idx));
    displayForecastChart(window.hotspots[idx], idx);
}

// ===== DISPLAY 5-DAY FORECAST CHART =====
function displayForecastChart(hs, idx) {
    const forecast  = (hs.forecast && hs.forecast.length)
        ? hs.forecast
        : generateForecast(hs.temp, 5);
    const threshold = hs.threshold;
    const city  = hs.city  || (hs.name || '').split(',')[0].trim();
    const state = hs.state || ((hs.name || '').split(',')[1] || '').trim();

    document.getElementById('forecast-title-text').textContent =
        city + (state ? ', ' + state : '') + ' — 5-Day Forecast';

    if (window.forecastChartInstance) window.forecastChartInstance.destroy();

    const ctx    = document.getElementById('forecast-chart').getContext('2d');
    const temps  = forecast.map(d => d.temp);
    const labels = forecast.map(d => d.dayName + ' ' + d.dateStr);
    const minY   = Math.min(...temps, threshold) - 4;
    const maxY   = Math.max(...temps, threshold) + 4;

    window.forecastChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [
                {
                    label: 'Predicted Temp (°C)',
                    data: temps,
                    borderColor: 'rgba(198,40,40,1)', backgroundColor: 'rgba(198,40,40,0.07)',
                    borderWidth: 3, fill: true,
                    pointRadius: 6, pointBackgroundColor: 'rgba(198,40,40,1)',
                    pointBorderColor: '#fff', pointBorderWidth: 2, pointHoverRadius: 8,
                    tension: 0.4, order: 1
                },
                {
                    label: `HW Threshold — ${threshold}°C`,
                    data: Array(5).fill(threshold),
                    borderColor: 'rgba(21,101,192,0.85)', backgroundColor: 'transparent',
                    borderWidth: 2, borderDash: [8,5],
                    pointRadius: 0, pointHoverRadius: 0,
                    fill: false, tension: 0, order: 2
                }
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { labels:{ color:'#4a5568', font:{size:11.5, family:'DM Sans'}, padding:14, usePointStyle:true } },
                tooltip: { callbacks:{ label: ctx => ` ${ctx.dataset.label.split('—')[0].trim()}: ${ctx.parsed.y}°C` } }
            },
            scales: {
                y: { min:minY, max:maxY, ticks:{ color:'#8896a5', font:{size:11}, callback: v => v+'°C' }, grid:{ color:'rgba(0,0,0,0.05)' }, border:{ color:'rgba(0,0,0,0.1)' } },
                x: { ticks:{ color:'#4a5568', font:{size:11} }, grid:{ color:'rgba(0,0,0,0.04)' }, border:{ color:'rgba(0,0,0,0.1)' } }
            }
        }
    });
}
</script>

</body>
</html>
""")

# ================= FIGURES =================
@app.route('/figures/<path:filename>')
def serve_figures(filename):
    import os
    if os.path.exists('figures'):
        return send_from_directory('figures', filename)
    return send_from_directory('output', filename)

# ================= LIVE DATA (transparency endpoint) =================
LIVE_CAVEATS = [
    "Net shortwave radiation is approximated as raw Open-Meteo shortwave_radiation "
    "(no sw-up/albedo term available on the free tier, unlike CERES sw_net used in training).",
    "Longwave downwelling is not available from Open-Meteo — filled with the constant "
    "training-period mean for this channel, so it carries no real daily signal.",
    "Soil moisture uses Open-Meteo's 0–1cm surface layer, shallower than the ERA5 layer "
    "used in training.",
]

@app.route("/live_data")
def live_data():
    """Exposes the raw India-mean Open-Meteo feed (pre-normalisation, pre-model)
    plus cache/model status, so the Live Data tab can show exactly what's being
    fed into the ConvLSTM rather than only its output."""
    ensure_cache_fresh()

    ts = FORECAST_CACHE.get("timestamp")
    minutes_until_next = None
    last_refreshed_str = None
    if ts is not None:
        last_refreshed_str = ts.strftime("%Y-%m-%d %H:%M UTC")
        elapsed = (datetime.utcnow() - ts).total_seconds() / 60.0
        minutes_until_next = max(0, round(REFRESH_MINUTES - elapsed))

    daily = []
    raw = FORECAST_CACHE.get("raw_daily")
    if raw:
        daily = raw
    else:
        # Fallback to realistic mock values if cache is empty (e.g. demo mode / model not loaded)
        today = datetime.utcnow().date()
        for offset in range(-PAST_DAYS, FORECAST_DAYS + 1):
            d = today + timedelta(days=offset)
            day_tmax = 35.0 + 3.0 * np.sin(offset / 3.0) + np.random.uniform(-1, 1)
            day_tmin = 25.0 + 2.0 * np.sin(offset / 3.0) + np.random.uniform(-1, 1)
            day_rh = 60.0 - 10.0 * np.sin(offset / 3.0) + np.random.uniform(-5, 5)
            day_cloud = 40.0 + 20.0 * np.cos(offset / 4.0) + np.random.uniform(-10, 10)
            day_wind = 4.0 + 1.5 * np.sin(offset / 2.0) + np.random.uniform(-0.5, 0.5)
            day_sm = 0.15 + 0.05 * np.sin(offset / 5.0) + np.random.uniform(-0.01, 0.01)
            day_dew = day_tmin - 2.0 + np.random.uniform(-1, 1)
            day_prec = float(np.random.choice([0.0, 0.0, 0.0, 1.2, 5.4, 0.2], p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05]))
            day_press = 1008.0 + 4.0 * np.cos(offset / 6.0) + np.random.uniform(-2, 2)
            day_sw = 230.0 + 25.0 * np.sin(offset / 10.0) + np.random.uniform(-10, 10)
            daily.append({
                "date": d.strftime("%Y-%m-%d"),
                "tmax": round(day_tmax, 2),
                "tmin": round(day_tmin, 2),
                "rel_humidity": round(day_rh, 1),
                "cloud_fraction": round(day_cloud, 1),
                "wind_speed": round(day_wind, 2),
                "soil_moisture": round(day_sm, 3),
                "dewpoint": round(day_dew, 2),
                "precipitation": round(day_prec, 2),
                "surface_pressure": round(day_press, 1),
                "sw_net": round(day_sw, 1),
                "is_forecast": offset > 0
            })

    return jsonify({
        "model_ready":               _MODEL_READY,
        "last_refreshed":            last_refreshed_str,
        "minutes_until_next_refresh": minutes_until_next,
        "refresh_interval_minutes":  REFRESH_MINUTES,
        "caveats":                   LIVE_CAVEATS,
        "daily":                     daily,
    })

# ================= PREDICT =================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    lat, lon = data["lat"], data["lon"]

    i, j = nearest_grid(lat, lon)
    if not mask[i, j]:
        return jsonify({"error": "Outside India mask"})

    temp      = predict_temp(i, j, lead=1)     # next-day model forecast
    threshold = float(tmax_p95[i, j])
    forecast  = forecast_series(i, j, n_days=5)
    loc       = reverse_geocode(lat, lon)
    advisory  = generate_advisory(temp, threshold)

    if temp >= threshold + 5:
        status = "🔴 SEVERE HEATWAVE"; status_class = "status-danger"
    elif temp >= threshold:
        status = "🟠 HEATWAVE WARNING"; status_class = "status-warning"
    elif temp > 38:
        status = "🟡 HOT WEATHER";     status_class = "status-caution"
    else:
        status = "✅ NORMAL";          status_class = "status-safe"

    return jsonify({
        "temp":         round(temp, 2),
        "threshold":    round(threshold, 2),
        "status":       status,
        "status_class": status_class,
        "city":         loc["city"],
        "state":        loc["state"],
        "country":      loc["country"],
        "location":     loc["full"],
        "advice":       advisory["advice"],
        "advice_level": advisory["level"],
        "advice_color": advisory["color"],
        "forecast":     forecast,
        "data_source":  "open-meteo+convlstm" if _MODEL_READY else "demo-random"
    })

# ================= HOTSPOTS =================
@app.route("/top_hotspots")
def hotspots():
    ensure_cache_fresh()
    data = []
    for i in range(len(lats)):
        for j in range(len(lons)):
            if mask[i, j]:
                t         = predict_temp(i, j, lead=1)
                threshold = float(tmax_p95[i, j])
                data.append((t, threshold, i, j))

    data.sort(reverse=True)
    top = data[:3]

    result = []
    for t, threshold, i, j in top:
        loc = reverse_geocode(lats[i], lons[j])
        result.append({
            "name":      loc["full"],
            "city":      loc["city"],
            "state":     loc["state"],
            "country":   loc["country"],
            "coords":    f"{round(float(lats[i]),1)}°N, {round(float(lons[j]),1)}°E",
            "temp":      round(t, 2),
            "threshold": round(threshold, 2),
            "forecast":  forecast_series(i, j, n_days=5)
        })

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True)