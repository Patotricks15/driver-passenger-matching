# Data

## Source

- **Dataset:** NYC Yellow Taxi Trip Data, Kaggle reference `elemento/nyc-yellow-taxi-trip-data`
- **File used:** `yellow_tripdata_2016-01.csv` (January 2016, 10,906,858 trip records, about 1.7 GB)
- **Licence:** "U.S. Government Works", as reported by the Kaggle CLI when the dataset was downloaded. This was not checked against the dataset page, so treat it as reported, not verified.
- **Original provider:** NYC Taxi & Limousine Commission (TLC) trip records.

Only one month is used. The rest of the dataset is not downloaded.

## Download

The project expects the raw file at `data/raw/yellow_tripdata_2016-01.csv`:

```bash
env -u KAGGLE_API_TOKEN kaggle datasets download -d elemento/nyc-yellow-taxi-trip-data \
  -p data/raw -f yellow_tripdata_2016-01.csv --unzip
```

If the Kaggle CLI is installed in a separate venv, use its full path. Credentials are read from `~/.kaggle`. Never commit them.

The notebook (`notebooks/01_analysis.py`) builds the calibration from this file and caches it in `data/processed/calibration_2016_01.npz`. Both `data/raw/` and `data/processed/` are gitignored.

## What is used from the file

Pickup coordinates, trip distance in miles, and pickup timestamps. Fare and tip columns are not used. Rows outside the NYC bounding box or with trip distance outside 0.1–30 miles are dropped (97.7% of rows are kept).
