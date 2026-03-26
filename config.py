from pathlib import Path

# -------------------------------------------------------------------
# Base project paths
# -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = DATA_DIR / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"

for folder in [RAW_DIR, INTERIM_DIR, PROCESSED_DIR, OUTPUTS_DIR, LOGS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# User-editable paths
# Replace these with your real local files/folders
# -------------------------------------------------------------------
VSM_EXCEL_PATH = RAW_DIR / "vsm_input.xlsx"
TENSIOMETER_CSV_PATH = RAW_DIR / "tensiometer_dates.csv"
PARCEL_COORDS_CSV = RAW_DIR / "parcel_coordinates.csv"

PARCEL_SHAPEFILES = {
    "BN": RAW_DIR / "shapes" / "BN.shp",
    "DB": RAW_DIR / "shapes" / "DB.shp",
    "GOU": RAW_DIR / "shapes" / "GOU.shp",
    "LAL": RAW_DIR / "shapes" / "LAL.shp",
    "PB": RAW_DIR / "shapes" / "PB.shp",
}

# -------------------------------------------------------------------
# Dataset names
# -------------------------------------------------------------------
ERA5_DATASET = "ECMWF/ERA5_LAND/HOURLY"
MODIS_ET_DATASET = "MODIS/006/MOD16A2"
SENTINEL2_DATASET = "COPERNICUS/S2_SR_HARMONIZED"

# -------------------------------------------------------------------
# Date / modeling settings
# -------------------------------------------------------------------
DEFAULT_START_DATE = "2022-06-01"
DEFAULT_END_DATE = "2024-09-30"

WINDOW_SIZE = 5
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42

# -------------------------------------------------------------------
# DL hyperparameters
# -------------------------------------------------------------------
LEARNING_RATE = 1e-4
BATCH_SIZE = 32
EPOCHS = 50
PATIENCE = 10

# -------------------------------------------------------------------
# Output files
# -------------------------------------------------------------------
EXTRACTED_CLIMATE_CSV = INTERIM_DIR / "climate_extraction.csv"
EXTRACTED_NDMI_CSV = INTERIM_DIR / "ndmi_extraction.csv"
MERGED_DATASET_CSV = PROCESSED_DIR / "merged_dataset.csv"
MODEL_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)