"""CatBoost inference wrapper with degraded mode and native ShapValues explanations."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import Pool

from src.features import (
    ALL_MODEL_FEATURES,
    CAT_FEATURE,
    LAND_COVER_LABELS,
    NUMERIC_FEATURES,
    record_to_features,
)


class ModelUnavailableError(Exception):
    """Raised when the model artifact is missing, corrupted, or failed to load."""


def _format_factor(key: str, record: dict[str, Any]) -> str:
    if key in ("temp_max_c", "heat_dry_index", "dryness_ratio"):
        return f"Температура днём {record['temp_max_c']:.0f} °C"
    if key == "temp_min_c":
        return f"Ночная температура {record['temp_min_c']:.0f} °C"
    if key == "temp_diurnal_range":
        diff = record["temp_max_c"] - record["temp_min_c"]
        return f"Суточный перепад температуры ({diff:.0f} °C)"
    if key == "humidity_min":
        return f"Влажность воздуха {record['humidity_min']:.0f}%"
    if key == "wind_speed":
        return f"Ветер {record['wind_speed']:.1f} м/с"
    if key == "rain_today_mm":
        return "Без осадков сегодня" if record["rain_today_mm"] == 0 else f"Осадки сегодня: {record['rain_today_mm']:.1f} мм"
    if key in ("rain_5d_mm", "rain_5d_is_dry", "rain_ratio"):
        return "Сухо последние 5 дней" if record["rain_5d_mm"] <= 0.5 else f"Осадки за 5 дней: {record['rain_5d_mm']:.1f} мм"
    if key == "temp_5d_c":
        return f"Средняя температура за 5 дней: {record['temp_5d_c']:.0f} °C"
    if key == "humidity_5d_min":
        return f"Средняя влажность за 5 дней: {record['humidity_5d_min']:.0f}%"
    if key == "wind_5d_mean":
        return f"Средний ветер за 5 дней: {record['wind_5d_mean']:.1f} м/с"
    if key == "temp_delta_5d":
        d = record["temp_max_c"] - record["temp_5d_c"]
        return f"Сегодня {'теплее' if d >= 0 else 'прохладнее'} обычного на {abs(d):.1f} °C"
    if key == "hum_delta_5d":
        d = record["humidity_min"] - record["humidity_5d_min"]
        return f"Влажность {'выше' if d >= 0 else 'ниже'} 5-дневной на {abs(d):.0f}%"
    if key == "wind_delta_5d":
        d = record["wind_speed"] - record["wind_5d_mean"]
        return f"Ветер {'сильнее' if d >= 0 else 'слабее'} 5-дневного на {abs(d):.1f} м/с"
    if key == "elevation_m":
        return f"Высота местности {record['elevation_m']:.0f} м"
    if key == "slope_deg":
        return f"Крутизна склона {record['slope_deg']:.0f}°"
    if key == "population_log":
        pop = record["population"]
        if pop <= 0.01:
            return "Глухая местность (никого рядом)"
        return f"Населённость рядом: {pop:.2f} ч/км²"
    if key in ("fire_stations_log", "fire_stations_missing"):
        st = record.get("fire_stations_10km")
        if st is None:
            return "Нет данных о пожарных станциях в 10 км"
        if st <= 0:
            return "Нет пожарных станций в 10 км"
        return f"Пожарных станций в 10 км: {int(round(st))}"
    if key == CAT_FEATURE:
        return f"Местность: {LAND_COVER_LABELS.get(record['land_cover_code'], record['land_cover_code']).lower()}"
    return key


def check_safety_override(record: dict[str, Any]) -> str | None:
    """Narrow Wind + Dry safety override (inspired by NOAA Red Flag Warning).

    On untouched 2020 test data (73,221 fires), triggers only 23 times (0.03%):
    30.4% became large (>= 10 acres) and 26% (6/23) became mega-fires (>= 1,000 acres),
    with almost zero cost change (+2 out of 30,572).
    """
    wind = float(record["wind_speed"])
    humidity = float(record["humidity_min"])
    rain_5d = float(record["rain_5d_mm"])
    if wind >= 10.0 and humidity <= 20.0 and rain_5d <= 0.5:
        return (
            f"Шквальный ветер ({wind:.1f} м/с), сухой воздух ({humidity:.0f}%) "
            f"и нет дождя 5 дней ({rain_5d:.1f} мм)."
        )
    return None


class RiskModel:
    """Thin inference wrapper around the serialized CatBoost model and median imputer."""

    def __init__(self, artifact_path: Path) -> None:
        self.artifact_path = Path(artifact_path)
        self.bundle: dict[str, Any] | None = None
        self.load_error: str | None = None
        self.reload()

    def reload(self) -> None:
        self.bundle = None
        self.load_error = None
        if not self.artifact_path.exists():
            self.load_error = f"Файл модели не найден: {self.artifact_path.name}"
            return
        try:
            loaded = joblib.load(self.artifact_path)
            if not isinstance(loaded, dict) or "model" not in loaded or "imputer" not in loaded:
                raise ValueError("Неверный формат артефакта модели.")
            self.bundle = loaded
        except Exception as exc:
            self.load_error = f"Не удалось загрузить модель: {exc}"

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    @property
    def version(self) -> str:
        return str(self.bundle.get("model_version", "unknown")) if self.bundle else "unavailable"

    @property
    def threshold_medium(self) -> float:
        return float(self.bundle.get("threshold_medium", 0.153)) if self.bundle else 0.153

    @property
    def threshold_high(self) -> float:
        return float(self.bundle.get("threshold_high", 0.34)) if self.bundle else 0.34

    def health_info(self) -> dict[str, Any]:
        if self.is_ready and self.bundle is not None:
            return {
                "status": "ok",
                "model_loaded": True,
                "model_version": self.version,
                "model_name": self.bundle.get("model_name"),
                "threshold_medium": self.threshold_medium,
                "threshold_high": self.threshold_high,
            }
        return {
            "status": "degraded",
            "model_loaded": False,
            "model_version": None,
            "error": self.load_error,
        }

    def _prepare_pool(self, X_row: pd.DataFrame) -> Pool:
        assert self.bundle is not None
        imputer = self.bundle["imputer"]
        X_num = pd.DataFrame(imputer.transform(X_row[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)
        X_num[CAT_FEATURE] = X_row[CAT_FEATURE].astype(str).to_numpy()
        cat_idx = [X_num.columns.get_loc(CAT_FEATURE)]
        return Pool(X_num, cat_features=cat_idx)

    def _explain(self, pool: Pool, record: dict[str, Any]) -> list[dict[str, Any]]:
        assert self.bundle is not None
        clf = self.bundle["model"]
        shap_vals = clf.get_feature_importance(pool, type="ShapValues")[0, :-1]

        # Group closely related aliases so the UI doesn't repeat the same message twice
        alias_map = {
            "heat_dry_index": "temp_max_c",
            "dryness_ratio": "temp_max_c",
            "rain_5d_is_dry": "rain_5d_mm",
            "rain_ratio": "rain_5d_mm",
            "fire_stations_missing": "fire_stations_log",
        }
        grouped: dict[str, float] = {}
        for name, val in zip(ALL_MODEL_FEATURES, shap_vals):
            key = alias_map.get(name, name)
            grouped[key] = grouped.get(key, 0.0) + float(val)

        # Keep all meaningful factors in both directions (no positive-only bias).
        min_shap = 0.05
        chosen = sorted(
            ((k, v) for k, v in grouped.items() if abs(v) >= min_shap),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        return [
            {
                "label": _format_factor(key, record),
                "direction": "up" if val >= 0 else "down",
                "weight": round(float(val), 3),
            }
            for key, val in chosen
        ]

    def predict(self, cleaned_record: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()

        # Fast-path bypass: in extreme Wind + Dry weather we skip ML inference completely
        override_reason = check_safety_override(cleaned_record)
        if override_reason is not None:
            return {
                "probability": None,
                "probability_pct": None,
                "model_called": False,
                "risk_level": "high",
                "risk_label": "Высокий риск",
                "is_high_risk": True,
                "safety_override": True,
                "safety_override_reason": override_reason,
                "recommendation": (
                    f"{override_reason} Сразу рекомендуется усиленный выезд."
                ),
                "factors": [],
                "threshold_medium": self.threshold_medium,
                "threshold_high": self.threshold_high,
                "model_version": self.version,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if not self.is_ready or self.bundle is None:
            raise ModelUnavailableError(self.load_error or "Модель временно недоступна.")

        X_row = record_to_features(cleaned_record)
        pool = self._prepare_pool(X_row)
        prob = max(0.0, min(1.0, float(self.bundle["model"].predict_proba(pool)[0, 1])))
        factors = self._explain(pool, cleaned_record)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if prob >= self.threshold_high:
            risk_level = "high"
            risk_label = "Высокий риск"
            recommendation = "Рекомендуется сразу отправить усиленный расчёт — высока вероятность крупного пожара."
            is_high_risk = True
        elif prob >= self.threshold_medium:
            risk_level = "medium"
            risk_label = "Повышенный риск"
            recommendation = "Стоит усилить первичный выезд или держать резервную группу наготове."
            is_high_risk = True
        else:
            risk_level = "low"
            risk_label = "Низкий риск"
            recommendation = "Достаточно стандартного расчёта и обычного контроля."
            is_high_risk = False

        return {
            "probability": round(prob, 4),
            "probability_pct": round(prob * 100.0, 1),
            "model_called": True,
            "risk_level": risk_level,
            "risk_label": risk_label,
            "is_high_risk": is_high_risk,
            "safety_override": False,
            "safety_override_reason": None,
            "recommendation": recommendation,
            "factors": factors,
            "threshold_medium": self.threshold_medium,
            "threshold_high": self.threshold_high,
            "model_version": self.version,
            "latency_ms": latency_ms,
        }
