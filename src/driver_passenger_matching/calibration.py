"""Calibration of pickup locations, trip lengths and hourly demand from NYC yellow-taxi trips.

Only one month of trips is read, in chunks, and only the needed columns are kept.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import KM_PER_MILE, haversine_km

NYC_BOUNDS = {"lon_min": -74.27, "lon_max": -73.68, "lat_min": 40.49, "lat_max": 40.92}
MIN_TRIP_MILES = 0.1
MAX_TRIP_MILES = 30.0
JITTER_DEG = 0.0005  # about 50 m, so resampled pickups are not exact copies
_COLUMNS = [
    "tpep_pickup_datetime",
    "trip_distance",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
]
_DTYPES = {c: "float32" for c in _COLUMNS if c != "tpep_pickup_datetime"}


@dataclass
class Calibration:
    pickup_lat: np.ndarray
    pickup_lon: np.ndarray
    trip_miles: np.ndarray
    hourly_trips_per_day: np.ndarray  # mean trips per hour of day, shape (24,)
    summary: dict = field(default_factory=dict)

    def sample_pickups(self, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
        idx = rng.integers(0, len(self.pickup_lat), size=n)
        lat = self.pickup_lat[idx] + rng.uniform(-JITTER_DEG, JITTER_DEG, size=n)
        lon = self.pickup_lon[idx] + rng.uniform(-JITTER_DEG, JITTER_DEG, size=n)
        return lat, lon

    def sample_miles(self, rng: np.random.Generator, n: int) -> np.ndarray:
        return self.trip_miles[rng.integers(0, len(self.trip_miles), size=n)].astype(float)

    def trips_per_second(self, hour: int, scale: float = 1.0) -> float:
        return float(self.hourly_trips_per_day[hour]) / 3600.0 * scale

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            pickup_lat=self.pickup_lat,
            pickup_lon=self.pickup_lon,
            trip_miles=self.trip_miles,
            hourly_trips_per_day=self.hourly_trips_per_day,
            summary=np.array(json.dumps(self.summary)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        with np.load(path) as z:
            return cls(
                pickup_lat=z["pickup_lat"],
                pickup_lon=z["pickup_lon"],
                trip_miles=z["trip_miles"],
                hourly_trips_per_day=z["hourly_trips_per_day"],
                summary=json.loads(str(z["summary"])),
            )


def load_calibration(csv_path: str | Path, year: int = 2016, month: int = 1, chunksize: int = 1_000_000) -> Calibration:
    csv_path = Path(csv_path)
    hour_counts = np.zeros(24, dtype=np.int64)
    days: set = set()
    n_month = 0
    lat_parts, lon_parts, miles_parts, straight_parts = [], [], [], []
    reader = pd.read_csv(csv_path, usecols=_COLUMNS, dtype=_DTYPES, chunksize=chunksize)
    for chunk in reader:
        ts = pd.to_datetime(chunk["tpep_pickup_datetime"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        in_month = ts.notna() & (ts.dt.year == year) & (ts.dt.month == month)
        n_month += int(in_month.sum())
        hour_counts += np.bincount(ts[in_month].dt.hour, minlength=24)
        days.update(ts[in_month].dt.date.unique().tolist())

        b = NYC_BOUNDS
        keep = (
            in_month
            & chunk["pickup_longitude"].between(b["lon_min"], b["lon_max"])
            & chunk["pickup_latitude"].between(b["lat_min"], b["lat_max"])
            & chunk["dropoff_longitude"].between(b["lon_min"], b["lon_max"])
            & chunk["dropoff_latitude"].between(b["lat_min"], b["lat_max"])
            & chunk["trip_distance"].between(MIN_TRIP_MILES, MAX_TRIP_MILES)
        )
        sub = chunk.loc[keep]
        lat_parts.append(sub["pickup_latitude"].to_numpy(np.float32))
        lon_parts.append(sub["pickup_longitude"].to_numpy(np.float32))
        miles_parts.append(sub["trip_distance"].to_numpy(np.float32))
        straight_parts.append(
            haversine_km(
                sub["pickup_latitude"].to_numpy(float),
                sub["pickup_longitude"].to_numpy(float),
                sub["dropoff_latitude"].to_numpy(float),
                sub["dropoff_longitude"].to_numpy(float),
            ).astype(np.float32)
        )

    lat = np.concatenate(lat_parts)
    lon = np.concatenate(lon_parts)
    miles = np.concatenate(miles_parts)
    straight_km = np.concatenate(straight_parts)
    n_days = len(days)
    metered_km = miles * KM_PER_MILE
    corr = float(np.corrcoef(metered_km, straight_km)[0, 1])
    summary = {
        "file": csv_path.name,
        "month": f"{year}-{month:02d}",
        "days": n_days,
        "trips_in_month": n_month,
        "trips_kept": int(len(miles)),
        "share_kept": round(len(miles) / n_month, 4),
        "trip_miles_median": round(float(np.median(miles)), 3),
        "trip_miles_mean": round(float(np.mean(miles)), 3),
        "trip_miles_p90": round(float(np.percentile(miles, 90)), 3),
        "share_trips_under_3_miles": round(float(np.mean(miles < 3)), 4),
        "corr_metered_vs_straight_km": round(corr, 4),
        "metered_to_straight_ratio_median": round(float(np.median(metered_km / np.maximum(straight_km, 1e-3))), 3),
        "pickup_lat_range": [round(float(lat.min()), 4), round(float(lat.max()), 4)],
        "pickup_lon_range": [round(float(lon.min()), 4), round(float(lon.max()), 4)],
        "hourly_trips_per_day": [round(float(h) / n_days, 2) for h in hour_counts],
    }
    return Calibration(
        pickup_lat=lat,
        pickup_lon=lon,
        trip_miles=miles,
        hourly_trips_per_day=hour_counts / n_days,
        summary=summary,
    )
