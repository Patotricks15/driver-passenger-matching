"""FastAPI service: submit riders and drivers for one batch, get back a match."""

from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from .matching import RULES, build_pool, count_blocking_pairs, fare_usd, match

MAX_PARTICIPANTS = 500


class RiderIn(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    trip_miles: float = Field(gt=0, le=100)


class DriverIn(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class MatchRequest(BaseModel):
    riders: list[RiderIn] = Field(max_length=MAX_PARTICIPANTS)
    drivers: list[DriverIn] = Field(max_length=MAX_PARTICIPANTS)
    rule: Literal["greedy", "gale_shapley", "welfare"] = "gale_shapley"
    max_pickup_km: float = Field(default=3.0, gt=0, le=50)
    cost_per_km: float = Field(default=1.0, gt=0, le=20)

    @model_validator(mode="after")
    def _unique_ids(self):
        rider_ids = [r.id for r in self.riders]
        driver_ids = [d.id for d in self.drivers]
        if len(set(rider_ids)) != len(rider_ids):
            raise ValueError("rider ids must be unique")
        if len(set(driver_ids)) != len(driver_ids):
            raise ValueError("driver ids must be unique")
        return self


class PairOut(BaseModel):
    rider_id: str
    driver_id: str
    pickup_km: float
    fare_usd: float
    welfare_usd: float


class MatchResponse(BaseModel):
    rule: str
    matches: list[PairOut]
    unmatched_rider_ids: list[str]
    unmatched_driver_ids: list[str]
    total_pickup_km: float
    total_welfare_usd: float
    blocking_pairs: int


app = FastAPI(title="driver-passenger-matching", version="0.1.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "rules": list(RULES)}


@app.post("/match", response_model=MatchResponse)
def create_match(req: MatchRequest) -> MatchResponse:
    riders, drivers = req.riders, req.drivers
    if not riders or not drivers:
        return MatchResponse(
            rule=req.rule,
            matches=[],
            unmatched_rider_ids=[r.id for r in riders],
            unmatched_driver_ids=[d.id for d in drivers],
            total_pickup_km=0.0,
            total_welfare_usd=0.0,
            blocking_pairs=0,
        )
    fare = fare_usd(np.array([r.trip_miles for r in riders]))
    pool = build_pool(
        np.array([r.lat for r in riders]),
        np.array([r.lon for r in riders]),
        fare,
        np.array([d.lat for d in drivers]),
        np.array([d.lon for d in drivers]),
        req.max_pickup_km,
        req.cost_per_km,
    )
    m = match(req.rule, pool)
    pairs = []
    for r_idx in np.flatnonzero(m >= 0):
        d_idx = int(m[r_idx])
        km = float(pool.dist_km[r_idx, d_idx])
        pairs.append(
            PairOut(
                rider_id=riders[r_idx].id,
                driver_id=drivers[d_idx].id,
                pickup_km=round(km, 4),
                fare_usd=round(float(fare[r_idx]), 2),
                welfare_usd=round(float(fare[r_idx]) - req.cost_per_km * km, 4),
            )
        )
    matched_r = {p.rider_id for p in pairs}
    matched_d = {p.driver_id for p in pairs}
    return MatchResponse(
        rule=req.rule,
        matches=pairs,
        unmatched_rider_ids=[r.id for r in riders if r.id not in matched_r],
        unmatched_driver_ids=[d.id for d in drivers if d.id not in matched_d],
        total_pickup_km=round(sum(p.pickup_km for p in pairs), 4),
        total_welfare_usd=round(sum(p.welfare_usd for p in pairs), 4),
        blocking_pairs=count_blocking_pairs(pool, m),
    )
