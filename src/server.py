"""Minimal standard-library HTTP server for the Wildfire Risk Radar prototype.

Endpoints:
  GET  /                       -> web/index.html
  GET  /api/health             -> model readiness (ok / degraded)
  GET  /api/presets            -> real 2020 sample fire cases for quick demo
  GET  /api/model/report       -> evaluation report saved by scripts/train.py
  GET  /api/monitoring/summary -> live KPI summary and recent events
  POST /api/predict            -> validate -> predict -> log event
  POST /api/feedback           -> attach actual outcome (0/1) to request_id
  POST /api/retrain            -> 501 not_implemented (honest demo boundary)
"""
from __future__ import annotations

import json
import mimetypes
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.model import ModelUnavailableError, RiskModel
from src.monitoring import MonitoringStore
from src.schema import ValidationError
from src.service import NotFoundError, WildfireService

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
ARTIFACTS_MODEL = ROOT / "artifacts" / "model.joblib"
ARTIFACTS_REPORT = ROOT / "artifacts" / "evaluation_report.json"
PRESETS_PATH = ROOT / "data" / "sample_presets.json"
EVENTS_PATH = ROOT / "state" / "events.jsonl"


def build_service(
    model_path: Path = ARTIFACTS_MODEL,
    events_path: Path = EVENTS_PATH,
    presets_path: Path = PRESETS_PATH,
    report_path: Path = ARTIFACTS_REPORT,
) -> WildfireService:
    model = RiskModel(model_path)
    monitoring = MonitoringStore(events_path)
    return WildfireService(model, monitoring, presets_path, report_path)


def make_handler(service: WildfireService, web_dir: Path = WEB_DIR) -> type[BaseHTTPRequestHandler]:
    """Create a request handler class bound to a specific service instance (easy testing)."""

    class AppHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep console logs concise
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
                    payload = self._read_json()
                    result = service.predict(payload)
                    self._send_json(HTTPStatus.OK, result)
                    return

                if path == "/api/feedback":
                    payload = self._read_json()
                    result = service.submit_feedback(payload)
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
        print(f"Model loaded: {health['model_version']} (medium>={health['threshold_medium']}, high>={health['threshold_high']})", flush=True)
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
