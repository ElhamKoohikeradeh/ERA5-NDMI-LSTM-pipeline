from __future__ import annotations

import calendar
from datetime import date
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.config import DEFAULT_END_DATE, DEFAULT_START_DATE
from src.utils import get_logger

logger = get_logger("download")


def month_iter(start: date, end: date) -> Iterator[tuple[int, int]]:
    """Yield (year, month) pairs between start and end dates inclusive."""
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield year, month
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1


def infer_date_range_from_vsm(vsm_excel_path: Path) -> tuple[date, date]:
    """
    Infer date range from all sheets that contain a 'Date' column.
    Falls back to config defaults if file does not exist or parsing fails.
    """
    if not vsm_excel_path.exists():
        logger.warning("VSM workbook not found. Falling back to default date range.")
        return date.fromisoformat(DEFAULT_START_DATE), date.fromisoformat(DEFAULT_END_DATE)

    try:
        xls = pd.ExcelFile(vsm_excel_path)
        all_dates = []

        for sheet in xls.sheet_names:
            df = pd.read_excel(vsm_excel_path, sheet_name=sheet)
            if "Date" in df.columns:
                parsed = pd.to_datetime(df["Date"], errors="coerce").dropna()
                if not parsed.empty:
                    all_dates.extend(parsed.dt.date.tolist())

        if not all_dates:
            logger.warning("No valid dates found in workbook. Falling back to defaults.")
            return date.fromisoformat(DEFAULT_START_DATE), date.fromisoformat(DEFAULT_END_DATE)

        return min(all_dates), max(all_dates)

    except Exception as exc:
        logger.warning("Failed to infer dates from workbook: %s", exc)
        return date.fromisoformat(DEFAULT_START_DATE), date.fromisoformat(DEFAULT_END_DATE)


def download_month(
    point_name: str,
    lat: float,
    lon: float,
    year: int,
    month: int,
    out_nc: Path,
    retries: int = 3,
    wait_s: int = 10,
) -> Path:
    """
    Starter stub for ERA5-Land monthly download.

    Replace this body with real cdsapi / ecmwf-datastores-client logic.
    """
    out_nc.parent.mkdir(parents=True, exist_ok=True)

    if out_nc.exists():
        logger.info("Skipping existing file: %s", out_nc)
        return out_nc

    days_in_month = calendar.monthrange(year, month)[1]
    logger.info(
        "Stub download for %s | %04d-%02d | lat=%.5f lon=%.5f | days=%d",
        point_name, year, month, lat, lon, days_in_month
    )

    # Placeholder file so pipeline can continue during setup/testing
    out_nc.write_text(
        f"Stub ERA5 file for {point_name} {year}-{month:02d} at ({lat}, {lon})\n",
        encoding="utf-8",
    )
    return out_nc


def run_era5_download(parcel_coords_csv: Path, vsm_excel_path: Path, out_dir: Path) -> list[Path]:
    """
    Read parcel coordinates and create one monthly ERA5 file per parcel-month.
    Expects CSV columns: parcel, lat, lon
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = infer_date_range_from_vsm(vsm_excel_path)
    logger.info("Date range inferred: %s -> %s", start, end)

    if not parcel_coords_csv.exists():
        logger.warning("Parcel coordinate CSV not found: %s", parcel_coords_csv)
        return []

    coords = pd.read_csv(parcel_coords_csv)
    required = {"parcel", "lat", "lon"}
    missing = required - set(coords.columns)
    if missing:
        raise ValueError(f"Missing required columns in parcel coords CSV: {sorted(missing)}")

    outputs: list[Path] = []
    for _, row in coords.iterrows():
        parcel = str(row["parcel"])
        lat = float(row["lat"])
        lon = float(row["lon"])

        for year, month in month_iter(start, end):
            out_nc = out_dir / parcel / f"{parcel}_{year}_{month:02d}.nc"
            path = download_month(parcel, lat, lon, year, month, out_nc)
            outputs.append(path)

    logger.info("Created %d ERA5 monthly files (or stubs).", len(outputs))
    return outputs