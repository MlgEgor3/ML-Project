"""Application scenario layer connecting validation, ML model, and monitoring."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.model import RiskModel
from src.monitoring import MonitoringStore
from src.schema import (
    ValidationError,
    validate_feedback_payload,
    validate_prediction_payload,
)


class NotFoundError(Exception):
    """Raised when a referenced assessment ID is missing."""


class WildfireService:
    """Orchestrates the core user scenarios without knowing about HTTP."""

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
        request_id = self.monitoring.log_prediction(cleaned, result)
        result["request_id"] = request_id
        return result

    def submit_feedback(self, payload: Any) -> dict[str, Any]:
        request_id, actual = validate_feedback_payload(payload)
        saved = self.monitoring.log_feedback(request_id, actual)
        if not saved:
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
