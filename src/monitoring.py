"""Append-only JSONL monitoring store with feedback loop and live KPI summary."""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.features import LAND_COVER_LABELS


class MonitoringStore:
    """Thread-safe JSONL log storing only anonymized metrics and coarse parameters."""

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
                "latency_ms": float(result["latency_ms"]),
                "temp_max_c": round(float(cleaned_input["temp_max_c"]), 1),
                "humidity_min": round(float(cleaned_input["humidity_min"]), 0),
                "land_cover": LAND_COVER_LABELS.get(cleaned_input["land_cover_code"], cleaned_input["land_cover_code"]),
            }
        )
        return request_id

    def log_validation_error(self, field_names: list[str]) -> None:
        """Log only field names (never raw rejected values)."""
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
        probs = [float(p.get("probability", 0.0)) for p in predictions]
        high_risk_count = sum(1 for p in predictions if p.get("is_high_risk"))

        tp = fp = fn = tn = 0
        labeled_probs: list[float] = []
        labeled_actuals: list[int] = []
        for p in predictions:
            rid = p.get("request_id")
            if rid in feedback_by_id:
                actual = feedback_by_id[rid]
                pred_pos = bool(p.get("is_high_risk"))
                labeled_probs.append(float(p.get("probability", 0.0)))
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
        labeled_mean_pred = (sum(labeled_probs) / labeled_count) if labeled_count > 0 else None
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
                    "probability_pct": round(float(p.get("probability", 0.0)) * 100.0, 1),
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
