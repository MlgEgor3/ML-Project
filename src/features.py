"""Shared feature engineering for BOTH training and inference (zero train/serve skew).

Uses only universal physical and infrastructure features (no US region, no month).
Categorical Land_Cover is passed as the 17 original NLCD codes to CatBoost natively.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

# Exact 17 NLCD Land_Cover codes found in wildfires_2016_2020.csv with plain-Russian names
LAND_COVER_LABELS: dict[str, str] = {
    "42": "Хвойный / вечнозелёный лес",
    "41": "Лиственный лес",
    "43": "Смешанный лес",
    "52": "Кустарник / сухолесье",
    "71": "Степь / луг / сухая трава",
    "81": "Пастбище / сенокос",
    "82": "Пашня / сельхозкультуры",
    "21": "Разрежённая застройка / зелёная зона",
    "22": "Малоэтажная застройка / пригород",
    "23": "Средняя городская застройка",
    "24": "Плотная городская застройка",
    "90": "Лесистая пойма / болота",
    "95": "Травянистая пойма / болота",
    "31": "Пустошь / скалы / песок",
    "11": "Открытая вода / берег",
    "12": "Снег / ледник",
    "0": "Не определено / другое",
}

NUMERIC_FEATURES: list[str] = [
    "temp_max_c",
    "temp_min_c",
    "temp_diurnal_range",
    "humidity_min",
    "wind_speed",
    "rain_today_mm",
    "rain_5d_mm",
    "rain_5d_is_dry",
    "dryness_ratio",
    "heat_dry_index",
    "temp_5d_c",
    "humidity_5d_min",
    "wind_5d_mean",
    "temp_delta_5d",
    "hum_delta_5d",
    "wind_delta_5d",
    "rain_ratio",
    "elevation_m",
    "slope_deg",
    "population_log",
    "fire_stations_missing",
    "fire_stations_log",
]

CAT_FEATURE = "land_cover_code"
ALL_MODEL_FEATURES: list[str] = NUMERIC_FEATURES + [CAT_FEATURE]


def normalize_land_cover_code(value: Any) -> str:
    """Convert raw numeric/string Land_Cover value into a clean NLCD code string."""
    try:
        code = str(int(float(value)))
    except (TypeError, ValueError):
        return "0"
    return code if code in LAND_COVER_LABELS else "0"


def _build_derived_row(
    temp_max_c: float,
    temp_min_c: float,
    humidity_min: float,
    wind_speed: float,
    rain_today_mm: float,
    rain_5d_mm: float,
    temp_5d_c: float,
    humidity_5d_min: float,
    wind_5d_mean: float,
    elevation_m: float,
    slope_deg: float,
    population: float,
    fire_stations_10km: float | None,
    land_cover_code: str,
) -> dict[str, Any]:
    t_pos = max(temp_max_c, 0.0)
    h_clip = min(max(humidity_min, 0.0), 100.0)
    # In FPA FOD raw data, 0 stations are stored as NaN (min non-null is 1.0),
    # so map both None and 0 to the exact (missing=1.0, log=0.0) branch seen in training.
    no_station = fire_stations_10km is None or fire_stations_10km <= 0
    stations_missing = 1.0 if no_station else 0.0
    stations_val = 0.0 if no_station else float(fire_stations_10km)

    return {
        "temp_max_c": temp_max_c,
        "temp_min_c": temp_min_c,
        "temp_diurnal_range": max(temp_max_c - temp_min_c, 0.0),
        "humidity_min": humidity_min,
        "wind_speed": wind_speed,
        "rain_today_mm": rain_today_mm,
        "rain_5d_mm": rain_5d_mm,
        "rain_5d_is_dry": 1.0 if rain_5d_mm <= 0.5 else 0.0,
        "dryness_ratio": t_pos / max(humidity_min, 1.0),
        "heat_dry_index": t_pos * (100.0 - h_clip) / 100.0,
        "temp_5d_c": temp_5d_c,
        "humidity_5d_min": humidity_5d_min,
        "wind_5d_mean": wind_5d_mean,
        "temp_delta_5d": temp_max_c - temp_5d_c,
        "hum_delta_5d": humidity_min - humidity_5d_min,
        "wind_delta_5d": wind_speed - wind_5d_mean,
        "rain_ratio": rain_today_mm / (rain_5d_mm + 1.0),
        "elevation_m": elevation_m,
        "slope_deg": slope_deg,
        "population_log": math.log1p(max(population, 0.0)),
        "fire_stations_missing": stations_missing,
        "fire_stations_log": math.log1p(stations_val),
        CAT_FEATURE: normalize_land_cover_code(land_cover_code),
    }


def record_to_features(record: dict[str, Any]) -> pd.DataFrame:
    """Convert one validated API payload into a 1-row DataFrame matching training order."""
    row = _build_derived_row(
        temp_max_c=float(record["temp_max_c"]),
        temp_min_c=float(record["temp_min_c"]),
        humidity_min=float(record["humidity_min"]),
        wind_speed=float(record["wind_speed"]),
        rain_today_mm=float(record["rain_today_mm"]),
        rain_5d_mm=float(record["rain_5d_mm"]),
        temp_5d_c=float(record["temp_5d_c"]),
        humidity_5d_min=float(record["humidity_5d_min"]),
        wind_5d_mean=float(record["wind_5d_mean"]),
        elevation_m=float(record["elevation_m"]),
        slope_deg=float(record["slope_deg"]),
        population=float(record["population"]),
        fire_stations_10km=record.get("fire_stations_10km"),
        land_cover_code=str(record["land_cover_code"]),
    )
    return pd.DataFrame([row], columns=ALL_MODEL_FEATURES)


def dataframe_to_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert raw FPA FOD-Attributes DataFrame into the exact model feature matrix.

    Data cleaning:
      - int16 sentinel nodata value 32767 in Elevation / Slope -> NaN
      - GRIDMET temperatures converted from Kelvin to Celsius
      - pr_5D_mean * 5 -> 5-day cumulative rain (mm)
    """
    out = pd.DataFrame(index=df.index)

    elev = pd.to_numeric(df["Elevation"], errors="coerce").mask(lambda s: s >= 10000, np.nan)
    slope = pd.to_numeric(df["Slope"], errors="coerce").mask(lambda s: s >= 1000, np.nan)

    t_max = pd.to_numeric(df["tmmx"], errors="coerce") - 273.15
    t_min = pd.to_numeric(df["tmmn"], errors="coerce") - 273.15
    t_5d = pd.to_numeric(df["tmmx_5D_mean"], errors="coerce") - 273.15
    h_min = pd.to_numeric(df["rmin"], errors="coerce")
    h_5d = pd.to_numeric(df["rmin_5D_mean"], errors="coerce")
    w = pd.to_numeric(df["vs"], errors="coerce")
    w_5d = pd.to_numeric(df["vs_5D_mean"], errors="coerce")
    r1 = pd.to_numeric(df["pr"], errors="coerce").clip(lower=0)
    r5 = (pd.to_numeric(df["pr_5D_mean"], errors="coerce") * 5.0).clip(lower=0)
    pop = pd.to_numeric(df["Population"], errors="coerce").clip(lower=0)
    st = pd.to_numeric(df["No_FireStation_10.0km"], errors="coerce").clip(lower=0)

    out["temp_max_c"] = t_max
    out["temp_min_c"] = t_min
    out["temp_diurnal_range"] = (t_max - t_min).clip(lower=0)
    out["humidity_min"] = h_min
    out["wind_speed"] = w
    out["rain_today_mm"] = r1
    out["rain_5d_mm"] = r5
    out["rain_5d_is_dry"] = (r5 <= 0.5).astype(float)
    out["dryness_ratio"] = t_max.clip(lower=0) / h_min.clip(lower=1.0)
    out["heat_dry_index"] = t_max.clip(lower=0) * (100.0 - h_min.clip(0, 100)) / 100.0
    out["temp_5d_c"] = t_5d
    out["humidity_5d_min"] = h_5d
    out["wind_5d_mean"] = w_5d
    out["temp_delta_5d"] = t_max - t_5d
    out["hum_delta_5d"] = h_min - h_5d
    out["wind_delta_5d"] = w - w_5d
    out["rain_ratio"] = r1 / (r5 + 1.0)
    out["elevation_m"] = elev
    out["slope_deg"] = slope
    out["population_log"] = np.log1p(pop)
    out["fire_stations_missing"] = st.isna().astype(float)
    out["fire_stations_log"] = np.log1p(st.fillna(0.0))
    out[CAT_FEATURE] = df["Land_Cover"].map(normalize_land_cover_code)

    return out[ALL_MODEL_FEATURES]


def rule_baseline_predict(df_features: pd.DataFrame) -> np.ndarray:
    """Simple domain heuristic baseline (no ML)."""
    hot_and_dry = (df_features["temp_max_c"] >= 28.0) & (df_features["humidity_min"] <= 28.0)
    windy_and_dry = (df_features["wind_speed"] >= 8.0) & (df_features["rain_5d_mm"] <= 1.0)
    return (hot_and_dry | windy_and_dry).astype(int).to_numpy()
