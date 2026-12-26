"""Input contract validation with clear Russian error messages per field."""
from __future__ import annotations

from typing import Any

from src.features import LAND_COVER_LABELS

NUMERIC_RULES: dict[str, tuple[float, float, str]] = {
    "temp_max_c": (-20.0, 50.0, "Введите температуру от −20 до +50 °C."),
    "temp_min_c": (-35.0, 35.0, "Введите ночную температуру от −35 до +35 °C."),
    "humidity_min": (1.0, 100.0, "Введите влажность от 1 до 100%."),
    "wind_speed": (0.0, 25.0, "Введите скорость ветра от 0 до 25 м/с."),
    "rain_today_mm": (0.0, 100.0, "Введите осадки от 0 до 100 мм."),
    "rain_5d_mm": (0.0, 300.0, "Введите сумму осадков от 0 до 300 мм."),
    "temp_5d_c": (-20.0, 50.0, "Введите среднюю температуру за 5 дней от −20 до +50 °C."),
    "humidity_5d_min": (1.0, 100.0, "Введите среднюю влажность за 5 дней от 1 до 100%."),
    "wind_5d_mean": (0.0, 25.0, "Введите средний ветер за 5 дней от 0 до 25 м/с."),
    "elevation_m": (-100.0, 4100.0, "Введите высоту от −100 до 4100 м."),
    "slope_deg": (0.0, 65.0, "Введите крутизну склона от 0 до 65°."),
    "population": (0.0, 1100.0, "Введите плотность населения от 0 до 1100."),
}


class ValidationError(Exception):
    def __init__(self, field_errors: dict[str, str]) -> None:
        super().__init__("Ошибка валидации входных данных")
        self.field_errors = field_errors


def _parse_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip().replace(",", ".")
        if not stripped:
            return None
        value = stripped
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def validate_prediction_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValidationError({"_body": "Ожидался JSON-объект с параметрами погоды и местности."})

    errors: dict[str, str] = {}
    cleaned: dict[str, Any] = {}

    for field, (low, high, message) in NUMERIC_RULES.items():
        if field not in payload:
            errors[field] = "Поле обязательно для заполнения."
            continue
        num = _parse_float(payload[field])
        if num is None or num < low or num > high:
            errors[field] = message
            continue
        cleaned[field] = num

    # fire_stations_10km is optional (empty/null means no station in dataset / unknown)
    raw_stations = payload.get("fire_stations_10km")
    if raw_stations is None or (isinstance(raw_stations, str) and not raw_stations.strip()):
        cleaned["fire_stations_10km"] = None
    else:
        st_num = _parse_float(raw_stations)
        if st_num is None or st_num < 0 or st_num > 300:
            errors["fire_stations_10km"] = "Введите число станций от 0 до 300 (или оставьте пустым)."
        else:
            cleaned["fire_stations_10km"] = st_num

    # Land cover code (17 NLCD codes)
    lc = payload.get("land_cover_code")
    lc_str = str(lc).strip() if lc is not None else ""
    if lc_str not in LAND_COVER_LABELS:
        errors["land_cover_code"] = "Выберите тип местности из списка."
    else:
        cleaned["land_cover_code"] = lc_str

    if errors:
        raise ValidationError(errors)

    # Cross-field consistency checks
    cross_errors: dict[str, str] = {}
    if cleaned["rain_5d_mm"] + 1e-6 < cleaned["rain_today_mm"]:
        cross_errors["rain_5d_mm"] = "Осадки за 5 дней не могут быть меньше осадков за сегодня."
    if cleaned["temp_max_c"] + 1e-6 < cleaned["temp_min_c"]:
        cross_errors["temp_min_c"] = "Ночная температура не может быть выше дневной."
    if cross_errors:
        raise ValidationError(cross_errors)

    return cleaned


def validate_feedback_payload(payload: Any) -> tuple[str, int]:
    if not isinstance(payload, dict):
        raise ValidationError({"_body": "Ожидался JSON-объект."})

    errors: dict[str, str] = {}
    request_id = payload.get("request_id")
    if not isinstance(request_id, str) or not request_id.strip():
        errors["request_id"] = "Не указан идентификатор оценки."

    actual = payload.get("actual")
    if isinstance(actual, bool):
        actual_int: int | None = int(actual)
    elif actual in (0, 1):
        actual_int = int(actual)
    else:
        actual_int = None
        errors["actual"] = "Поле actual должно быть 0 или 1."

    if errors or actual_int is None:
        raise ValidationError(errors)

    return request_id.strip(), actual_int
