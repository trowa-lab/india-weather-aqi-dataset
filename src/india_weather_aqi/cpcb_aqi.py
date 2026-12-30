"""Indian CPCB National Air Quality Index (NAQI) calculation utilities."""

import numpy as np
import pandas as pd

# CPCB Breakpoints: (B_lo, B_hi, I_lo, I_hi)
# Units: PM2.5 (µg/m³), PM10 (µg/m³), NO2 (µg/m³), O3 (µg/m³), CO (mg/m³)
CPCB_BREAKPOINTS = {
    "pm2_5": [
        (0, 30, 0, 50),
        (30, 60, 51, 100),
        (60, 90, 101, 200),
        (90, 120, 201, 300),
        (120, 250, 301, 400),
        (250, 500, 401, 500),
    ],
    "pm10": [
        (0, 50, 0, 50),
        (50, 100, 51, 100),
        (100, 250, 101, 200),
        (250, 350, 201, 300),
        (350, 430, 301, 400),
        (430, 600, 401, 500),
    ],
    "no2": [
        (0, 40, 0, 50),
        (40, 80, 51, 100),
        (80, 180, 101, 200),
        (180, 280, 201, 300),
        (280, 400, 301, 400),
        (400, 800, 401, 500),
    ],
    "ozone": [
        (0, 50, 0, 50),
        (50, 100, 51, 100),
        (100, 168, 101, 200),
        (168, 208, 201, 300),
        (208, 748, 301, 400),
        (748, 1000, 401, 500),
    ],
    "co_mg": [
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 50.0, 401, 500),
    ],
}


def compute_sub_index(series: pd.Series, pollutant: str) -> pd.Series:
    """Compute CPCB sub-index for a pollutant series using piecewise linear interpolation."""
    bps = CPCB_BREAKPOINTS[pollutant]
    vals = series.to_numpy(dtype=float)
    out = np.full_like(vals, np.nan, dtype=float)

    valid = ~np.isnan(vals)
    v = np.maximum(vals[valid], 0.0)
    res = np.empty_like(v)

    for idx, (b_lo, b_hi, i_lo, i_hi) in enumerate(bps):
        if idx == 0:
            mask = (v >= b_lo) & (v <= b_hi)
        else:
            mask = (v > b_lo) & (v <= b_hi)
        res[mask] = i_lo + (i_hi - i_lo) * (v[mask] - b_lo) / (b_hi - b_lo)

    # Values exceeding the highest breakpoint are capped/extrapolated at 500+
    max_b_hi = bps[-1][1]
    over = v > max_b_hi
    if np.any(over):
        b_lo, b_hi, i_lo, i_hi = bps[-1]
        res[over] = i_lo + (i_hi - i_lo) * (v[over] - b_lo) / (b_hi - b_lo)

    out[valid] = np.round(res, 1)
    return pd.Series(out, index=series.index)


def categorize_aqi(aqi: float) -> str:
    """Map numeric CPCB AQI to official category."""
    if pd.isna(aqi):
        return "Unknown"
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Satisfactory"
    if aqi <= 200:
        return "Moderate"
    if aqi <= 300:
        return "Poor"
    if aqi <= 400:
        return "Very Poor"
    return "Severe"


def add_cpcb_aqi_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add CPCB sub-indices, overall AQI, dominant pollutant, and AQI category."""
    df = df.copy()
    # Open-Meteo returns CO in µg/m³; CPCB uses mg/m³
    if "co" in df.columns:
        df["co_mg_m3"] = df["co"] / 1000.0
    else:
        df["co_mg_m3"] = np.nan

    sub_cols = {}
    for col, bp_key in [
        ("pm2_5", "pm2_5"),
        ("pm10", "pm10"),
        ("no2", "no2"),
        ("ozone", "ozone"),
        ("co_mg_m3", "co_mg"),
    ]:
        if col in df.columns:
            sub_name = f"aqi_sub_{bp_key.replace('_mg', '')}"
            df[sub_name] = compute_sub_index(df[col], bp_key)
            sub_cols[sub_name] = bp_key.replace("_mg", "")

    sub_df = df[list(sub_cols.keys())]
    df["cpcb_aqi"] = sub_df.max(axis=1)
    df["aqi_category"] = df["cpcb_aqi"].apply(categorize_aqi)

    # Dominant pollutant
    has_any = sub_df.notna().any(axis=1)
    dominant = pd.Series("Unknown", index=df.index)
    if has_any.any():
        dominant.loc[has_any] = sub_df.loc[has_any].idxmax(axis=1).map(sub_cols)
    df["dominant_pollutant"] = dominant
    return df
