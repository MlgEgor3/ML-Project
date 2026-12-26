"""All-in-one backend server for EmberWatch: validation, monitoring, service, and HTTP routes.

Kept intentionally compact in a single module so the ML part lives in:
  - src/features.py  (feature engineering)
  - src/model.py     (CatBoost inference, safety override, SHAP explanations)
while all web/server logic lives here in src/server.py.
"""
from __future__ import annotations

import json
import mimetypes
import threading
import traceback
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from src.features import LAND_COVER_LABELS
from src.model import ModelUnavailableError, RiskModel

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
ARTIFACTS_MODEL = ROOT / "artifacts" / "model.joblib"
ARTIFACTS_REPORT = ROOT / "artifacts" / "evaluation_report.json"
PRESETS_PATH = ROOT / "data" / "sample_presets.json"
EVENTS_PATH = ROOT / "state" / "events.jsonl"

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


class NotFoundError(Exception):
    """Raised when a referenced assessment ID is missing."""


# --- Validation ---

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

    raw_stations = payload.get("fire_stations_10km")
    if raw_stations is None or (isinstance(raw_stations, str) and not raw_stations.strip()):
        cleaned["fire_stations_10km"] = None
    else:
        st_num = _parse_float(raw_stations)
        if st_num is None or st_num < 0 or st_num > 300:
            errors["fire_stations_10km"] = "Введите число станций от 0 до 300 (или оставьте пустым)."
        else:
            cleaned["fire_stations_10km"] = st_num

    lc = payload.get("land_cover_code")
    lc_str = str(lc).strip() if lc is not None else ""
    if lc_str not in LAND_COVER_LABELS:
        errors["land_cover_code"] = "Выберите тип местности из списка."
    else:
        cleaned["land_cover_code"] = lc_str

    if errors:
        raise ValidationError(errors)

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


# --- Monitoring store (append-only JSONL, no personal data) ---

class MonitoringStore:
    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _append(self, event: dict[str, Any]) -> None:
        with self._lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        events: list[dict[str, Any]] = []
        with self._lock:
            with open(self.log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return events

    def log_prediction(self, cleaned_input: dict[str, Any], result: dict[str, Any]) -> str:
        request_id = f"req_{uuid.uuid4().hex[:8]}"
        self._append(
            {
                "event_type": "prediction",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "model_version": result["model_version"],
                "probability": result["probability"],
                "is_high_risk": bool(result["is_high_risk"]),
                "risk_level": result["risk_level"],
                "safety_override": bool(result.get("safety_override", False)),
                "latency_ms": float(result["latency_ms"]),
                "temp_max_c": round(float(cleaned_input["temp_max_c"]), 1),
                "humidity_min": round(float(cleaned_input["humidity_min"]), 0),
                "land_cover": LAND_COVER_LABELS.get(cleaned_input["land_cover_code"], cleaned_input["land_cover_code"]),
            }
        )
        return request_id

    def log_validation_error(self, field_names: list[str]) -> None:
        self._append(
            {
                "event_type": "validation_error",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "fields": sorted(field_names),
            }
        )

    def log_feedback(self, request_id: str, actual: int) -> bool:
        events = self._read_all()
        if not any(e.get("event_type") == "prediction" and e.get("request_id") == request_id for e in events):
            return False
        self._append(
            {
                "event_type": "feedback",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "request_id": request_id,
                "actual": int(actual),
            }
        )
        return True

    def summary(self, recent_limit: int = 12) -> dict[str, Any]:
        events = self._read_all()
        predictions: list[dict[str, Any]] = []
        feedback_by_id: dict[str, int] = {}
        validation_errors = 0

        for ev in events:
            et = ev.get("event_type")
            if et == "prediction":
                predictions.append(ev)
            elif et == "feedback":
                rid = ev.get("request_id")
                if isinstance(rid, str):
                    feedback_by_id[rid] = int(ev.get("actual", 0))
            elif et == "validation_error":
                validation_errors += 1

        total = len(predictions)
        latencies = [float(p.get("latency_ms", 0.0)) for p in predictions]
        probs = [float(p["probability"]) for p in predictions if p.get("probability") is not None]
        high_risk_count = sum(1 for p in predictions if p.get("is_high_risk"))
        override_count = sum(1 for p in predictions if p.get("safety_override"))

        tp = fp = fn = tn = 0
        labeled_probs: list[float] = []
        labeled_actuals: list[int] = []
        for p in predictions:
            rid = p.get("request_id")
            if rid in feedback_by_id:
                actual = feedback_by_id[rid]
                pred_pos = bool(p.get("is_high_risk"))
                if p.get("probability") is not None:
                    labeled_probs.append(float(p["probability"]))
                labeled_actuals.append(actual)
                if actual == 1 and pred_pos:
                    tp += 1
                elif actual == 0 and pred_pos:
                    fp += 1
                elif actual == 1 and not pred_pos:
                    fn += 1
                else:
                    tn += 1

        labeled_count = len(labeled_actuals)
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
        actual_rate = (sum(labeled_actuals) / labeled_count) if labeled_count > 0 else None
        labeled_mean_pred = (sum(labeled_probs) / len(labeled_probs)) if labeled_probs else None
        calibration_gap = (
            round((actual_rate - labeled_mean_pred) * 100.0, 1)
            if (actual_rate is not None and labeled_mean_pred is not None)
            else None
        )

        recent = []
        for p in reversed(predictions[-recent_limit:]):
            rid = p.get("request_id", "")
            ts = str(p.get("timestamp", ""))
            recent.append(
                {
                    "time": ts[11:19] if len(ts) >= 19 else ts,
                    "request_id": rid,
                    "land_cover": p.get("land_cover", ""),
                    "temp_max_c": p.get("temp_max_c"),
                    "humidity_min": p.get("humidity_min"),
                    "probability_pct": (
                        round(float(p["probability"]) * 100.0, 1)
                        if p.get("probability") is not None
                        else None
                    ),
                    "safety_override": bool(p.get("safety_override", False)),
                    "risk_level": p.get("risk_level", "low"),
                    "actual": feedback_by_id.get(rid),
                }
            )

        return {
            "total_requests": total,
            "validation_errors": validation_errors,
            "feedback_count": labeled_count,
            "feedback_share_pct": round((labeled_count / total) * 100.0, 1) if total > 0 else 0.0,
            "high_risk_share_pct": round((high_risk_count / total) * 100.0, 1) if total > 0 else 0.0,
            "override_count": override_count,
            "mean_pred_pct": round(float(np.mean(probs)) * 100.0, 1) if probs else None,
            "actual_rate_pct": round(actual_rate * 100.0, 1) if actual_rate is not None else None,
            "labeled_mean_pred_pct": round(labeled_mean_pred * 100.0, 1) if labeled_mean_pred is not None else None,
            "calibration_gap_pp": calibration_gap,
            "recall_pct": round(recall * 100.0, 1) if recall is not None else None,
            "precision_pct": round(precision * 100.0, 1) if precision is not None else None,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
            "latency_avg_ms": round(float(np.mean(latencies)), 2) if latencies else None,
            "recent": recent,
            "drift_status": "not_implemented",
            "retrain_status": "manual_script_only",
            "honest_gaps": [
                {
                    "title": "Автоматический расчёт дрейфа (PSI)",
                    "description": "Распределение новых входных данных пока не сравнивается автоматически с обучающими.",
                },
                {
                    "title": "Автопереобучение и реестр версий",
                    "description": "Модель обновляется вручную командой python scripts/train.py.",
                },
                {
                    "title": "Алерты и уведомления",
                    "description": "Метрики отображаются на панели, но уведомления не отправляются.",
                },
                {
                    "title": "Ограничение обучающих данных",
                    "description": "Модель обучена на пожарах США (2016–2019); при переносе в другую страну нужна перепроверка.",
                },
            ],
        }


# --- Service & HTTP server ---

class WildfireService:
    def __init__(
        self,
        model: RiskModel,
        monitoring: MonitoringStore,
        presets_path: Path,
        report_path: Path,
    ) -> None:
        self.model = model
        self.monitoring = monitoring
        self.presets_path = Path(presets_path)
        self.report_path = Path(report_path)

    def health(self) -> dict[str, Any]:
        return self.model.health_info()

    def predict(self, payload: Any) -> dict[str, Any]:
        try:
            cleaned = validate_prediction_payload(payload)
        except ValidationError as exc:
            self.monitoring.log_validation_error(list(exc.field_errors.keys()))
            raise

        result = self.model.predict(cleaned)
        result["request_id"] = self.monitoring.log_prediction(cleaned, result)
        return result

    def submit_feedback(self, payload: Any) -> dict[str, Any]:
        request_id, actual = validate_feedback_payload(payload)
        if not self.monitoring.log_feedback(request_id, actual):
            raise NotFoundError(f"Оценка {request_id} не найдена.")
        return {
            "status": "saved",
            "request_id": request_id,
            "actual": actual,
            "summary": self.monitoring.summary(),
        }

    def monitoring_summary(self) -> dict[str, Any]:
        return self.monitoring.summary()

    def get_presets(self) -> list[dict[str, Any]]:
        if not self.presets_path.exists():
            return []
        try:
            return json.loads(self.presets_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    def get_report(self) -> dict[str, Any]:
        if not self.report_path.exists():
            return {}
        try:
            return json.loads(self.report_path.read_text(encoding="utf-8"))
        except Exception:
            return {}


def build_service(
    model_path: Path = ARTIFACTS_MODEL,
    events_path: Path = EVENTS_PATH,
    presets_path: Path = PRESETS_PATH,
    report_path: Path = ARTIFACTS_REPORT,
) -> WildfireService:
    return WildfireService(RiskModel(model_path), MonitoringStore(events_path), presets_path, report_path)


def make_handler(service: WildfireService, web_dir: Path = WEB_DIR) -> type[BaseHTTPRequestHandler]:
    class AppHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            print(f"[HTTP] {self.address_string()} - {format % args}", flush=True)

        def _send_json(self, status: int, data: dict[str, Any] | list[Any]) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Any:
            length_str = self.headers.get("Content-Length", "0")
            try:
                length = int(length_str)
            except ValueError:
                raise ValidationError({"_body": "Некорректный заголовок Content-Length."})
            if length <= 0 or length > 64_000:
                raise ValidationError({"_body": "Пустое или слишком большое тело запроса."})
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValidationError({"_body": "Не удалось прочитать JSON."})

        def _serve_static(self, rel_path: str) -> None:
            target = (web_dir / rel_path).resolve()
            if not str(target).startswith(str(web_dir.resolve())) or not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": "Файл не найден."})
                return
            mime, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".js":
                mime = "application/javascript"
            elif target.suffix == ".css":
                mime = "text/css"
            elif target.suffix == ".html":
                mime = "text/html"
            content = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path == "/api/health":
                    info = service.health()
                    status = HTTPStatus.OK if info["status"] == "ok" else HTTPStatus.SERVICE_UNAVAILABLE
                    self._send_json(status, info)
                    return
                if path == "/api/presets":
                    self._send_json(HTTPStatus.OK, service.get_presets())
                    return
                if path == "/api/model/report":
                    report = service.get_report()
                    if not report:
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": "Отчёт оценки не найден."})
                        return
                    self._send_json(HTTPStatus.OK, report)
                    return
                if path == "/api/monitoring/summary":
                    self._send_json(HTTPStatus.OK, service.monitoring_summary())
                    return
                if path in ("/", "/index.html"):
                    self._serve_static("index.html")
                    return
                if path.startswith("/"):
                    self._serve_static(path.lstrip("/"))
                    return
            except Exception:
                traceback.print_exc()
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "internal_error", "message": "Внутренняя ошибка сервера. Попробуйте позже."},
                )

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                if path == "/api/retrain":
                    self._send_json(
                        HTTPStatus.NOT_IMPLEMENTED,
                        {
                            "error": "not_implemented",
                            "message": "Автопереобучение пока не реализовано: модель обновляется вручную командой python scripts/train.py.",
                        },
                    )
                    return
                if path == "/api/predict":
                    result = service.predict(self._read_json())
                    self._send_json(HTTPStatus.OK, result)
                    return
                if path == "/api/feedback":
                    result = service.submit_feedback(self._read_json())
                    self._send_json(HTTPStatus.OK, result)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "message": "Маршрут не найден."})
            except ValidationError as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "validation_error", "message": str(exc), "fields": exc.field_errors},
                )
            except ModelUnavailableError as exc:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {"error": "model_unavailable", "message": str(exc)},
                )
            except NotFoundError as exc:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "not_found", "message": str(exc)},
                )
            except Exception:
                traceback.print_exc()
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "internal_error", "message": "Внутренняя ошибка сервера. Попробуйте позже."},
                )

    return AppHandler


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    service = build_service()
    health = service.health()
    if health["status"] == "ok":
        print(
            f"Model loaded: {health['model_version']} "
            f"(medium>={health['threshold_medium']}, high>={health['threshold_high']})",
            flush=True,
        )
    else:
        print(f"[WARNING] Server starting in DEGRADED mode: {health.get('error')}", flush=True)
    server = ThreadingHTTPServer((host, port), make_handler(service))
    print(f"Wildfire Risk Radar listening on http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()
