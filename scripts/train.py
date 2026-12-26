"""Train the final CatBoost wildfire risk model (selected via Expanding Window CV).

Recipe (selected on CV folds 2018 + 2019, without peeking at test 2020):
  - Data: data/wildfires_2016_2020.csv (380,905 real wildfires)
  - Train: 2016-2019 with recency sample weights (decay=0.85)
  - Test:  2020 (untouched final evaluation, opened ONCE here)
  - Features: 22 universal numeric + 1 native categorical (17 NLCD Land_Cover codes)
  - Model: CatBoostClassifier(depth=8, l2_leaf_reg=25, lr=0.03, iterations=900)
  - Threshold: 0.153 (chosen on CV for cost = 6*FN + 1*FP)

Usage:
  python scripts/train.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    CAT_FEATURE,
    LAND_COVER_LABELS,
    NUMERIC_FEATURES,
    dataframe_to_features,
    normalize_land_cover_code,
    rule_baseline_predict,
)

DATA_FILE = ROOT / "data" / "wildfires_2016_2020.csv"
PRESETS_FILE = ROOT / "data" / "sample_presets.json"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_FILE = ARTIFACTS_DIR / "model.joblib"
REPORT_FILE = ARTIFACTS_DIR / "evaluation_report.json"

TARGET_ACRES = 10.0
FN_COST = 6.0
FP_COST = 1.0
DECAY = 0.85
THRESHOLD_MEDIUM = 0.153  # Fixed from Expanding Window CV (2018 + 2019)
THRESHOLD_HIGH = 0.340
MODEL_VERSION = "catboost-2.0.0"


def compute_metrics(y_true: np.ndarray, preds: np.ndarray, probs: np.ndarray | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    out: dict[str, Any] = {
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "error_cost": int(round(FN_COST * fn + FP_COST * fp)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "positive_rate": round(float(y_true.mean()), 4),
    }
    if probs is not None:
        out["pr_auc"] = round(float(average_precision_score(y_true, probs)), 4)
        out["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
        out["brier"] = round(float(brier_score_loss(y_true, probs)), 4)
        out["mean_pred"] = round(float(probs.mean()), 4)
    return out


def build_presets(raw_test: pd.DataFrame, X_test: pd.DataFrame, y_test: np.ndarray, probs: np.ndarray) -> list[dict[str, Any]]:
    def to_preset(i: int, pid: str, label: str) -> dict[str, Any]:
        raw = raw_test.iloc[i]
        feat = X_test.iloc[i]
        st_raw = pd.to_numeric(raw.get("No_FireStation_10.0km"), errors="coerce")
        stations = None if pd.isna(st_raw) else int(round(max(0.0, float(st_raw))))
        r1 = round(float(feat["rain_today_mm"]), 1)
        r5 = round(max(float(feat["rain_5d_mm"]), r1), 1)
        t_max = round(float(feat["temp_max_c"]), 1)
        t_min = round(min(float(feat["temp_min_c"]), t_max), 1)
        return {
            "id": pid,
            "label": label,
            "meta": {
                "date": pd.to_datetime(raw["DISCOVERY_DATE"]).strftime("%Y-%m-%d"),
                "actual_size_acres": round(float(raw["FIRE_SIZE"]), 1),
                "actual_large": int(y_test[i]),
            },
            "payload": {
                "temp_max_c": t_max,
                "temp_min_c": t_min,
                "humidity_min": round(float(feat["humidity_min"]), 0),
                "wind_speed": round(float(feat["wind_speed"]), 1),
                "rain_today_mm": r1,
                "rain_5d_mm": r5,
                "temp_5d_c": round(float(feat["temp_5d_c"]), 1),
                "humidity_5d_min": round(float(feat["humidity_5d_min"]), 0),
                "wind_5d_mean": round(float(feat["wind_5d_mean"]), 1),
                "elevation_m": int(round(float(feat["elevation_m"]))),
                "slope_deg": round(float(feat["slope_deg"]), 1),
                "population": round(max(0.0, float(raw["Population"])), 1),
                "fire_stations_10km": stations,
                "land_cover_code": normalize_land_cover_code(raw["Land_Cover"]),
            },
        }

    complete = X_test[
        ["temp_max_c", "temp_min_c", "humidity_min", "wind_speed", "rain_today_mm", "rain_5d_mm",
         "temp_5d_c", "humidity_5d_min", "wind_5d_mean", "elevation_m", "slope_deg"]
    ].notna().all(axis=1).to_numpy()
    complete = complete & pd.to_numeric(raw_test["Population"], errors="coerce").notna().to_numpy()

    calm = np.where(complete & (y_test == 0) & (probs < 0.05))[0]
    mid = np.where(complete & (np.abs(probs - THRESHOLD_MEDIUM) < 0.03))[0]
    high = np.where(complete & (y_test == 1) & (probs > 0.50))[0]

    presets: list[dict[str, Any]] = []
    if len(calm):
        presets.append(to_preset(int(calm[0]), "calm", "Спокойный случай"))
    if len(mid):
        presets.append(to_preset(int(mid[0]), "medium", "Пограничный случай"))
    if len(high):
        presets.append(to_preset(int(high[len(high) // 2]), "danger", "Опасный случай"))
    return presets


def build_error_cases(raw_test: pd.DataFrame, X_test: pd.DataFrame, y_test: np.ndarray, probs: np.ndarray) -> list[dict[str, Any]]:
    def fmt(i: int, label: str) -> dict[str, Any]:
        raw = raw_test.iloc[i]
        feat = X_test.iloc[i]
        return {
            "case_type": label,
            "date": pd.to_datetime(raw["DISCOVERY_DATE"]).strftime("%Y-%m-%d"),
            "fire_size_acres": round(float(raw["FIRE_SIZE"]), 1),
            "actual_large": int(y_test[i]),
            "predicted_prob": round(float(probs[i]), 3),
            "temp_max_c": round(float(feat["temp_max_c"]), 1) if pd.notna(feat["temp_max_c"]) else None,
            "humidity_min": round(float(feat["humidity_min"]), 1) if pd.notna(feat["humidity_min"]) else None,
            "wind_speed": round(float(feat["wind_speed"]), 1) if pd.notna(feat["wind_speed"]) else None,
            "land_cover": LAND_COVER_LABELS.get(str(feat[CAT_FEATURE]), str(feat[CAT_FEATURE])),
        }

    out: list[dict[str, Any]] = []
    fp_idx = np.where((y_test == 0) & (probs >= THRESHOLD_MEDIUM))[0]
    fn_idx = np.where((y_test == 1) & (probs < THRESHOLD_MEDIUM))[0]
    if len(fp_idx):
        out.append(fmt(int(fp_idx[np.argmax(probs[fp_idx])]), "Уверенная ложная тревога (FP)"))
        out.append(fmt(int(fp_idx[np.argmin(np.abs(probs[fp_idx] - THRESHOLD_MEDIUM))]), "Пограничная ложная тревога (FP)"))
    if len(fn_idx):
        out.append(fmt(int(fn_idx[np.argmin(probs[fn_idx])]), "Уверенный пропуск (FN)"))
        out.append(fmt(int(fn_idx[np.argmin(np.abs(probs[fn_idx] - THRESHOLD_MEDIUM))]), "Пограничный пропуск (FN)"))
    return out


def main(rebuild_presets: bool = False) -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    t0 = time.time()
    print(f"Loading {DATA_FILE.name}...")
    df = pd.read_csv(DATA_FILE, low_memory=False)
    df["DISCOVERY_DATE"] = pd.to_datetime(df["DISCOVERY_DATE"], errors="coerce")
    df = df.dropna(subset=["DISCOVERY_DATE", "FIRE_SIZE"]).sort_values("DISCOVERY_DATE").reset_index(drop=True)

    train_raw = df[df["FIRE_YEAR"].isin([2016, 2017, 2018, 2019])].copy().reset_index(drop=True)
    test_raw = df[df["FIRE_YEAR"] == 2020].copy().reset_index(drop=True)

    X_train = dataframe_to_features(train_raw)
    X_test = dataframe_to_features(test_raw)
    y_train = (train_raw["FIRE_SIZE"] >= TARGET_ACRES).astype(int).to_numpy()
    y_test = (test_raw["FIRE_SIZE"] >= TARGET_ACRES).astype(int).to_numpy()
    weights = DECAY ** (2019 - train_raw["FIRE_YEAR"].to_numpy())

    # Fit median imputer strictly on train (2016-2019)
    imputer = SimpleImputer(strategy="median")
    X_tr_num = pd.DataFrame(imputer.fit_transform(X_train[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)
    X_te_num = pd.DataFrame(imputer.transform(X_test[NUMERIC_FEATURES]), columns=NUMERIC_FEATURES)
    X_tr_num[CAT_FEATURE] = X_train[CAT_FEATURE].to_numpy()
    X_te_num[CAT_FEATURE] = X_test[CAT_FEATURE].to_numpy()
    cat_idx = [X_tr_num.columns.get_loc(CAT_FEATURE)]

    train_pool = Pool(X_tr_num, y_train, cat_features=cat_idx, weight=weights)
    test_pool = Pool(X_te_num, y_test, cat_features=cat_idx)

    print(f"Training CatBoost ({MODEL_VERSION}) on 2016-2019 ({len(train_raw):,} rows)...")
    model = CatBoostClassifier(
        iterations=900,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=25,
        random_seed=42,
        verbose=0,
    )
    model.fit(train_pool)
    print(f"Training finished in {time.time() - t0:.1f}s")

    # Single honest final evaluation on untouched 2020 test set
    probs_test = model.predict_proba(test_pool)[:, 1]
    preds_test = (probs_test >= THRESHOLD_MEDIUM).astype(int)

    m_always0 = compute_metrics(y_test, np.zeros_like(y_test))
    m_always1 = compute_metrics(y_test, np.ones_like(y_test))
    m_rule = compute_metrics(y_test, rule_baseline_predict(X_test))
    m_cat = compute_metrics(y_test, preds_test, probs_test)

    print("\n=== FINAL UNTOUCHED TEST (2020, 73,221 fires) ===")
    print(f"  Always-0       | cost={m_always0['error_cost']}")
    print(f"  Always-1       | cost={m_always1['error_cost']}")
    print(f"  Simple rule    | R={m_rule['recall']:.3f} P={m_rule['precision']:.3f} cost={m_rule['error_cost']}")
    print(
        f"  CatBoost 2.0   | PR-AUC={m_cat['pr_auc']:.4f} ROC={m_cat['roc_auc']:.4f} Brier={m_cat['brier']:.4f} "
        f"R={m_cat['recall']:.3f} P={m_cat['precision']:.3f} cost={m_cat['error_cost']} "
        f"(mean_pred={m_cat['mean_pred']:.4f} vs actual={m_cat['positive_rate']:.4f})"
    )

    # Save artifact
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_key": "catboost",
        "model_name": "Градиентный бустинг (CatBoost)",
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_years": [2016, 2017, 2018, 2019],
        "test_year": 2020,
        "decay": DECAY,
        "threshold_medium": THRESHOLD_MEDIUM,
        "threshold_high": THRESHOLD_HIGH,
        "numeric_features": NUMERIC_FEATURES,
        "cat_feature": CAT_FEATURE,
        "imputer": imputer,
        "model": model,
        "test_metrics": m_cat,
    }
    joblib.dump(bundle, MODEL_FILE, compress=3)
    print(f"\nSaved model: {MODEL_FILE} ({MODEL_FILE.stat().st_size / 1e3:.1f} KB)")

    if rebuild_presets or not PRESETS_FILE.exists():
        presets = build_presets(test_raw, X_test, y_test, probs_test)
        PRESETS_FILE.write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {len(presets)} presets: {PRESETS_FILE}")
    else:
        print(f"Keeping existing curated presets: {PRESETS_FILE} (pass --rebuild-presets to overwrite)")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "FPA FOD-Attributes (US Forest Service + GRIDMET, Zenodo mirror, CC-BY-4.0)",
            "train_years": "2016-2019 (307,684 fires, decay=0.85)",
            "test_year": "2020 (73,221 fires, untouched)",
            "target": "FIRE_SIZE >= 10 acres (NWCG class C-G)",
        },
        "model": {
            "name": "CatBoostClassifier",
            "version": MODEL_VERSION,
            "params": {"iterations": 900, "learning_rate": 0.03, "depth": 8, "l2_leaf_reg": 25, "decay": DECAY},
            "threshold_medium": THRESHOLD_MEDIUM,
            "threshold_high": THRESHOLD_HIGH,
        },
        "test_2020_comparison": {
            "always_0": m_always0,
            "always_1": m_always1,
            "baseline_rule": m_rule,
            "catboost": m_cat,
        },
        "error_cases_test_2020": build_error_cases(test_raw, X_test, y_test, probs_test),
    }
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report: {REPORT_FILE}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-presets", action="store_true", help="Overwrite data/sample_presets.json")
    args = parser.parse_args()
    main(rebuild_presets=args.rebuild_presets)
