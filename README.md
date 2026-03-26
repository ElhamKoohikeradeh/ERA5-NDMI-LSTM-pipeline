# ERA5–NDMI–LSTM End-to-End Pipeline

This project is a starter `src/`-based pipeline for processing climate, remote sensing, and time-series data for deep learning workflows.

It is designed to organize a workflow that includes:

- downloading ERA5-Land data
- loading parcel geometries and station definitions
- extracting climate and spectral variables
- preprocessing tabular time-series data
- building sequence windows for deep learning
- training LSTM/GRU/CNN models
- evaluating and plotting predictions

This structure was created from notebook-style and script-style code and reorganized into a cleaner, modular project layout.

---

## Project structure

```text
era5_lstm_src_project/
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ download.py
│  ├─ geometry.py
│  ├─ indices.py
│  ├─ extract.py
│  ├─ preprocess.py
│  ├─ models.py
│  ├─ evaluate.py
│  ├─ pipeline.py
│  └─ utils.py
├─ scripts/
│  └─ run_pipeline.py
├─ data/
│  ├─ raw/
│  ├─ interim/
│  ├─ processed/
│  └─ outputs/
└─ README.md