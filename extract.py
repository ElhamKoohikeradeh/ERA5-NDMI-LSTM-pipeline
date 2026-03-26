from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.config import EXTRACTED_CLIMATE_CSV, EXTRACTED_NDMI_CSV
from src.utils import get_logger

logger = get_logger("extract")


def nearest_modis_8day(date_value: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Map a date to the nearest MODIS 8-day window start/end.
    """
    date_value = pd.Timestamp(date_value)
    doy = int(date_value.dayofyear)
    start_doy = ((doy - 1) // 8) * 8 + 1
    start_date = pd.Timestamp(datetime(date_value.year, 1, 1)) + pd.Timedelta(days=start_doy - 1)
    end_date = start_date + pd.Timedelta(days=7)
    return start_date, end_date


def extract_data(geometry, start_date, end_date) -> dict:
    """
    Starter placeholder for parcel-level climate extraction.
    Replace with real Earth Engine extraction logic.
    """
    return {
        "precipitation": None,
        "evapotranspiration": None,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "geometry": geometry,
    }


def extract_et(geometry, start_date, end_date) -> dict:
    """
    Starter placeholder for MODIS ET extraction.
    """
    return {
        "evapotranspiration": None,
        "start_date": str(start_date),
        "end_date": str(end_date),
        "geometry": geometry,
    }


def extract_daily_data(dataset_name: str, stations: list[dict], date_range: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Starter placeholder for station-based daily sampling export.
    Replace with EE sampleRegions() workflow in real use.
    """
    rows = []
    for dt in date_range:
        for station in stations:
            rows.append(
                {
                    "date": dt,
                    "dataset": dataset_name,
                    "station": station["station"],
                    "lon": station["lon"],
                    "lat": station["lat"],
                    "value": None,
                }
            )
    return pd.DataFrame(rows)


def extract_precip_et_for_parcels(parcels: dict[str, dict], timestamps: pd.Series) -> pd.DataFrame:
    rows = []
    for parcel_name, geometry in parcels.items():
        for ts in pd.to_datetime(timestamps, errors="coerce").dropna():
            modis_start, modis_end = nearest_modis_8day(ts)
            rows.append(
                {
                    "parcel": parcel_name,
                    "timestamp": ts,
                    "modis_start": modis_start,
                    "modis_end": modis_end,
                    "precipitation": None,
                    "evapotranspiration": None,
                }
            )
    df = pd.DataFrame(rows)
    EXTRACTED_CLIMATE_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXTRACTED_CLIMATE_CSV, index=False)
    logger.info("Saved starter climate extraction table to %s", EXTRACTED_CLIMATE_CSV)
    return df


def extract_ndmi_for_parcels(parcels: dict[str, dict], timestamps: pd.Series) -> pd.DataFrame:
    rows = []
    for parcel_name in parcels:
        for ts in pd.to_datetime(timestamps, errors="coerce").dropna():
            rows.append(
                {
                    "parcel": parcel_name,
                    "timestamp": ts,
                    "ndmi": None,
                }
            )
    df = pd.DataFrame(rows)
    EXTRACTED_NDMI_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXTRACTED_NDMI_CSV, index=False)
    logger.info("Saved starter NDMI extraction table to %s", EXTRACTED_NDMI_CSV)
    return df


def merge_extracted_tables(climate_df: pd.DataFrame, ndmi_df: pd.DataFrame) -> pd.DataFrame:
    climate = climate_df.copy()
    ndmi = ndmi_df.copy()

    climate["timestamp"] = pd.to_datetime(climate["timestamp"])
    ndmi["timestamp"] = pd.to_datetime(ndmi["timestamp"])

    merged = pd.merge(climate, ndmi, on=["parcel", "timestamp"], how="outer")
    return merged