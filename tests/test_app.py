"""Automated unit and HTTP contract tests for the CatBoost Wildfire Risk Radar."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import ALL_MODEL_FEATURES, record_to_features  # noqa: E402
from src.server import ARTIFACTS_MODEL, ARTIFACTS_REPORT, PRESETS_PATH, build_service, make_handler  # noqa: E402

VALID_PAYLOAD = {
    "temp_max_c": 34.0,
    "temp_min_c": 14.0,
    "humidity_min": 15.0,
    "wind_speed": 8.5,
    "rain_today_mm": 0.0,
    "rain_5d_mm": 0.0,
    "temp_5d_c": 30.0,
    "humidity_5d_min": 20.0,
    "wind_5d_mean": 5.0,
    "elevation_m": 1200.0,
    "slope_deg": 12.0,
    "population": 0.0,
    "fire_stations_10km": None,
    "land_cover_code": "52",
}


class TestWildfireAPI(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.events_path = Path(self._tmpdir.name) / "events.jsonl"
        self.service = build_service(
            model_path=ARTIFACTS_MODEL,
            events_path=self.events_path,
            presets_path=PRESETS_PATH,
            report_path=ARTIFACTS_REPORT,
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.service))
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self._tmpdir.cleanup()

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict | list]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_feature_columns_match_contract(self) -> None:
        df = record_to_features(VALID_PAYLOAD)
        self.assertEqual(list(df.columns), ALL_MODEL_FEATURES)
        self.assertEqual(len(df), 1)
        self.assertFalse(df.isna().any().any())
        self.assertEqual(df.loc[0, "fire_stations_missing"], 1.0)

    def test_health_ok(self) -> None:
        status, data = self._request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["model_version"], "catboost-2.0.0")

    def test_predict_valid_contract(self) -> None:
        status, data = self._request("POST", "/api/predict", VALID_PAYLOAD)
        self.assertEqual(status, 200)
        self.assertIn("request_id", data)
        self.assertTrue(0.0 <= data["probability"] <= 1.0)
        self.assertIn(data["risk_level"], ("low", "medium", "high"))
        self.assertTrue(len(data["factors"]) >= 1)
        self.assertIn("safety_override", data)
        self.assertGreaterEqual(data["latency_ms"], 0.0)

    def test_safety_override_wind_and_dry(self) -> None:
        extreme = dict(VALID_PAYLOAD, wind_speed=12.0, humidity_min=10.0, rain_today_mm=0.0, rain_5d_mm=0.0, population=25.0)
        status, data = self._request("POST", "/api/predict", extreme)
        self.assertEqual(status, 200)
        self.assertTrue(data["safety_override"])
        self.assertFalse(data["model_called"])
        self.assertIsNone(data["probability"])
        self.assertEqual(data["factors"], [])
        self.assertEqual(data["risk_level"], "high")
        self.assertTrue(data["is_high_risk"])

        # Monitoring summary must handle null probability from bypassed predictions cleanly
        st_m, summary = self._request("GET", "/api/monitoring/summary")
        self.assertEqual(st_m, 200)
        self.assertEqual(summary["override_count"], 1)

    def test_predict_validation_error_400(self) -> None:
        bad = dict(VALID_PAYLOAD)
        bad["temp_max_c"] = 120
        bad["humidity_min"] = 150
        bad["land_cover_code"] = "999"
        status, data = self._request("POST", "/api/predict", bad)
        self.assertEqual(status, 400)
        self.assertEqual(data["error"], "validation_error")
        self.assertIn("temp_max_c", data["fields"])
        self.assertIn("humidity_min", data["fields"])
        self.assertIn("land_cover_code", data["fields"])

        # Cross-field checks: rain_5d < rain_today and temp_min > temp_max
        cross = dict(VALID_PAYLOAD)
        cross["rain_today_mm"] = 15
        cross["rain_5d_mm"] = 3
        cross["temp_max_c"] = 10
        cross["temp_min_c"] = 20
        status2, data2 = self._request("POST", "/api/predict", cross)
        self.assertEqual(status2, 400)
        self.assertIn("rain_5d_mm", data2["fields"])
        self.assertIn("temp_min_c", data2["fields"])

        _, summary = self._request("GET", "/api/monitoring/summary")
        self.assertEqual(summary["validation_errors"], 2)

    def test_feedback_and_monitoring_summary(self) -> None:
        _, pred = self._request("POST", "/api/predict", VALID_PAYLOAD)
        rid = pred["request_id"]

        status, fb = self._request("POST", "/api/feedback", {"request_id": rid, "actual": 1})
        self.assertEqual(status, 200)
        self.assertEqual(fb["status"], "saved")
        self.assertEqual(fb["summary"]["feedback_count"], 1)
        self.assertEqual(fb["summary"]["actual_rate_pct"], 100.0)
        self.assertEqual(fb["summary"]["drift_status"], "not_implemented")

    def test_feedback_unknown_request_404(self) -> None:
        status, data = self._request("POST", "/api/feedback", {"request_id": "req_missing", "actual": 0})
        self.assertEqual(status, 404)
        self.assertEqual(data["error"], "not_found")

    def test_retrain_stub_501(self) -> None:
        status, data = self._request("POST", "/api/retrain", {})
        self.assertEqual(status, 501)
        self.assertEqual(data["error"], "not_implemented")

    def test_presets_endpoint(self) -> None:
        status, presets = self._request("GET", "/api/presets")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(len(presets), 2)


class TestDegradedMode(unittest.TestCase):
    def test_missing_model_returns_503(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            service = build_service(
                model_path=Path(tmpdir) / "does_not_exist.joblib",
                events_path=Path(tmpdir) / "events.jsonl",
                presets_path=PRESETS_PATH,
                report_path=ARTIFACTS_REPORT,
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with self.assertRaises(urllib.error.HTTPError) as ctx_h:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5)
                self.assertEqual(ctx_h.exception.code, 503)

                req_p = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/predict",
                    data=json.dumps(VALID_PAYLOAD).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_p:
                    urllib.request.urlopen(req_p, timeout=5)
                self.assertEqual(ctx_p.exception.code, 503)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
