"""Download and prune FPA FOD-Attributes yearly CSV files (2018-2020).

Source:
  Exact Zenodo mirror on Hugging Face:
  https://huggingface.co/datasets/Emulated-Inc/wildfire-final-size (CC-BY-4.0)
  Original: FPA FOD-Attributes (US Forest Service + GRIDMET meteorology).

Usage:
  python scripts/download_data.py
"""
from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_FILE = DATA_DIR / "wildfires_2018_2020.csv"
YEARS = [2018, 2019, 2020]
BASE_URL = "https://huggingface.co/datasets/Emulated-Inc/wildfire-final-size/resolve/main"

KEEP_COLS = [
    "FOD_ID",
    "FIRE_YEAR",
    "DISCOVERY_DATE",
    "DISCOVERY_DOY",
    "STATE",
    "FIRE_SIZE",
    "FIRE_SIZE_CLASS",
    "Elevation",
    "Slope",
    "Aspect",
    "Land_Cover",
    "No_FireStation_10.0km",
    "Population",
    "pr",
    "tmmn",
    "tmmx",
    "rmin",
    "rmax",
    "sph",
    "vs",
    "srad",
    "etr",
    "fm100",
    "fm1000",
    "bi",
    "vpd",
    "erc",
    "pr_5D_mean",
    "tmmx_5D_mean",
    "rmin_5D_mean",
    "vs_5D_mean",
    "vpd_5D_mean",
    "erc_5D_mean",
    "Ecoregion_NA_L1CODE",
]


def download_file(url: str, dest: Path, retries: int = 3) -> None:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ML-Project-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=240) as resp, open(dest, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except Exception as exc:
            if attempt == retries:
                raise
            wait = 5 * attempt
            print(f"  Retry {attempt}/{retries} after error: {exc}. Waiting {wait}s...")
            time.sleep(wait)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    sample_2020 = DATA_DIR / "wildfires_2020_sample.csv"

    for year in YEARS:
        if year == 2020 and sample_2020.exists():
            print(f"[2020] Reusing existing local snapshot: {sample_2020.name}")
            df = pd.read_csv(sample_2020, usecols=lambda c: c in KEEP_COLS, low_memory=False)
            frames.append(df)
            continue

        tmp_raw = DATA_DIR / f"_tmp_{year}.csv"
        url = f"{BASE_URL}/{year}_FPA_FOD_cons.csv"
        t0 = time.time()
        print(f"[{year}] Downloading {year}_FPA_FOD_cons.csv...")
        download_file(url, tmp_raw)
        mb = tmp_raw.stat().st_size / 1e6
        print(f"[{year}] Downloaded {mb:.1f} MB in {time.time() - t0:.1f}s. Pruning columns...")

        df = pd.read_csv(tmp_raw, usecols=lambda c: c in KEEP_COLS, low_memory=False)
        frames.append(df)
        tmp_raw.unlink(missing_ok=True)

        # Gentle pause to respect anonymous HF rate limits
        if year != YEARS[-1]:
            time.sleep(2)

    combined = pd.concat(frames, ignore_index=True)
    combined["DISCOVERY_DATE"] = pd.to_datetime(combined["DISCOVERY_DATE"], errors="coerce")
    combined = combined.dropna(subset=["DISCOVERY_DATE", "FIRE_SIZE"]).sort_values("DISCOVERY_DATE")
    combined.to_csv(OUT_FILE, index=False)

    print(f"\nSaved combined dataset: {OUT_FILE}")
    print(f"Size: {OUT_FILE.stat().st_size / 1e6:.1f} MB | Rows: {len(combined):,}")
    print("Rows per year:")
    print(combined["FIRE_YEAR"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
