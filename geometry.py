from __future__ import annotations

from pathlib import Path

import geopandas as gpd

from src.utils import get_logger

logger = get_logger("geometry")


def load_parcel_shapefile(path: Path) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Shapefile not found: {path}")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"Empty shapefile: {path}")
    return gdf


def shapefile_to_gee_geometry(gdf: gpd.GeoDataFrame):
    """
    Convert a GeoDataFrame polygon to an Earth Engine geometry.

    This starter version returns coordinates in plain Python form
    so the project can be copied without Earth Engine installed.
    Replace with ee.Geometry.Polygon(...) in your real workflow.
    """
    geom = gdf.geometry.iloc[0]
    if geom.geom_type == "Polygon":
        coords = list(geom.exterior.coords)
        return {"type": "Polygon", "coordinates": [coords]}
    elif geom.geom_type == "MultiPolygon":
        first_poly = list(geom.geoms)[0]
        coords = list(first_poly.exterior.coords)
        return {"type": "Polygon", "coordinates": [coords]}
    else:
        raise ValueError(f"Unsupported geometry type: {geom.geom_type}")


def load_all_parcels(parcel_shapefiles: dict[str, Path]) -> dict[str, dict]:
    parcels: dict[str, dict] = {}
    for parcel_name, shp_path in parcel_shapefiles.items():
        gdf = load_parcel_shapefile(shp_path)
        parcels[parcel_name] = shapefile_to_gee_geometry(gdf)
        logger.info("Loaded parcel geometry: %s", parcel_name)
    return parcels


def build_station_feature_collection(stations_df):
    """
    Starter placeholder for building EE FeatureCollection.
    For now returns list-of-dicts.
    Expects columns: station, lon, lat
    """
    required = {"station", "lon", "lat"}
    missing = required - set(stations_df.columns)
    if missing:
        raise ValueError(f"Missing required station columns: {sorted(missing)}")

    features = []
    for _, row in stations_df.iterrows():
        features.append(
            {
                "station": row["station"],
                "lon": float(row["lon"]),
                "lat": float(row["lat"]),
            }
        )
    return features