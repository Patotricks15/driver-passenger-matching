"""Discrete-time, batch-matching simulation of riders and drivers.

Riders and drivers arrive as Poisson processes. Every `epoch_s` seconds the
waiting riders and available drivers are matched by one rule. Unmatched riders
wait until they are matched or their patience runs out. Drivers leave when
their shift ends or when they are matched. All rules see the same scenario
(common random numbers), so differences come from the rule alone.
"""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .calibration import Calibration
from .matching import RULES, build_pool, count_blocking_pairs, fare_usd, match


@dataclass(frozen=True)
class MarketParams:
    rider_rate_per_s: float
    supply_ratio: float = 1.0
    driver_shift_s: float = 600.0
    rider_patience_s: float = 180.0
    epoch_s: float = 30.0
    warmup_s: float = 1800.0
    horizon_s: float = 3600.0
    max_pickup_km: float = 3.0
    cost_per_km: float = 1.0

    @property
    def total_s(self) -> float:
        return self.warmup_s + self.horizon_s


@dataclass(frozen=True)
class Scenario:
    rider_time: np.ndarray  # sorted arrival times, seconds
    rider_lat: np.ndarray
    rider_lon: np.ndarray
    rider_miles: np.ndarray
    rider_patience: np.ndarray
    driver_time: np.ndarray  # sorted arrival times, seconds
    driver_lat: np.ndarray
    driver_lon: np.ndarray
    driver_shift: np.ndarray


def sample_scenario(params: MarketParams, cal: Calibration, rng: np.random.Generator) -> Scenario:
    T = params.total_s
    n_r = rng.poisson(params.rider_rate_per_s * T)
    r_time = np.sort(rng.uniform(0.0, T, n_r))
    r_lat, r_lon = cal.sample_pickups(rng, n_r)
    n_d = rng.poisson(params.supply_ratio * params.rider_rate_per_s * T)
    d_time = np.sort(rng.uniform(0.0, T, n_d))
    d_lat, d_lon = cal.sample_pickups(rng, n_d)
    return Scenario(
        rider_time=r_time,
        rider_lat=r_lat,
        rider_lon=r_lon,
        rider_miles=cal.sample_miles(rng, n_r),
        rider_patience=rng.exponential(params.rider_patience_s, n_r),
        driver_time=d_time,
        driver_lat=d_lat,
        driver_lon=d_lon,
        driver_shift=rng.exponential(params.driver_shift_s, n_d),
    )


def run_rule(rule: str, scen: Scenario, params: MarketParams) -> dict:
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    n_r = len(scen.rider_time)
    match_time = np.full(n_r, np.nan)
    pickup_km = np.full(n_r, np.nan)
    abandoned = np.zeros(n_r, dtype=bool)
    waiting = np.empty(0, dtype=int)
    available = np.empty(0, dtype=int)
    r_ptr = d_ptr = 0
    blocking_total = 0
    measured_epochs = 0
    epochs_with_blocking = 0

    for t in np.arange(params.epoch_s, params.total_s + 1e-9, params.epoch_s):
        new_r = int(np.searchsorted(scen.rider_time, t, side="right"))
        waiting = np.concatenate([waiting, np.arange(r_ptr, new_r)])
        r_ptr = new_r
        new_d = int(np.searchsorted(scen.driver_time, t, side="right"))
        available = np.concatenate([available, np.arange(d_ptr, new_d)])
        d_ptr = new_d

        available = available[scen.driver_time[available] + scen.driver_shift[available] > t]
        expired = scen.rider_time[waiting] + scen.rider_patience[waiting] <= t
        abandoned[waiting[expired]] = True
        waiting = waiting[~expired]

        measured_epochs += int(t > params.warmup_s)
        if len(waiting) == 0 or len(available) == 0:
            continue
        pool = build_pool(
            scen.rider_lat[waiting],
            scen.rider_lon[waiting],
            fare_usd(scen.rider_miles[waiting]),
            scen.driver_lat[available],
            scen.driver_lon[available],
            params.max_pickup_km,
            params.cost_per_km,
        )
        m = match(rule, pool)
        if t > params.warmup_s:
            blocking = count_blocking_pairs(pool, m)
            blocking_total += blocking
            epochs_with_blocking += int(blocking > 0)

        got = np.flatnonzero(m >= 0)
        riders_got = waiting[got]
        drivers_got = available[m[got]]
        match_time[riders_got] = t
        pickup_km[riders_got] = pool.dist_km[got, m[got]]
        available = available[~np.isin(available, drivers_got)]
        waiting = waiting[m < 0]

    return _summarise(rule, scen, params, match_time, pickup_km, abandoned, blocking_total,
                      measured_epochs, epochs_with_blocking)


def _summarise(rule, scen, params, match_time, pickup_km, abandoned, blocking_total,
               measured_epochs, epochs_with_blocking) -> dict:
    measured = scen.rider_time >= params.warmup_s
    served = measured & ~np.isnan(match_time)
    gave_up = measured & abandoned
    resolved = served.sum() + gave_up.sum()
    miles = scen.rider_miles[served]
    wait = match_time[served] - scen.rider_time[served]
    pk = pickup_km[served]
    fare = fare_usd(miles)
    welfare = float(np.sum(fare - params.cost_per_km * pk))
    return {
        "rule": rule,
        "arrivals": int(measured.sum()),
        "served": int(served.sum()),
        "abandoned": int(gave_up.sum()),
        "match_rate": float(served.sum() / resolved) if resolved else np.nan,
        "mean_wait_s": float(wait.mean()) if len(wait) else np.nan,
        "total_pickup_km": float(pk.sum()),
        "mean_pickup_km": float(pk.mean()) if len(pk) else np.nan,
        "total_trip_miles": float(miles.sum()),
        "welfare_usd": welfare,
        "blocking_pairs_total": int(blocking_total),
        "blocking_pairs_per_epoch": blocking_total / measured_epochs if measured_epochs else np.nan,
        "share_epochs_with_blocking": epochs_with_blocking / measured_epochs if measured_epochs else np.nan,
    }


_SHARED: dict = {}


def _rows_for_seed(cal: Calibration, params: MarketParams, seed: int, rules: tuple[str, ...]) -> list[dict]:
    scen = sample_scenario(params, cal, np.random.default_rng(seed))
    return [{"seed": seed, **run_rule(rule, scen, params)} for rule in rules]


def _worker(seed: int) -> list[dict]:
    return _rows_for_seed(_SHARED["cal"], _SHARED["params"], seed, _SHARED["rules"])


def run_experiment(
    cal: Calibration,
    params: MarketParams,
    seeds: range | list[int],
    rules: tuple[str, ...] = RULES,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """One row per (seed, rule). Every rule in a seed sees the same scenario."""
    if n_jobs <= 1:
        rows = [row for s in seeds for row in _rows_for_seed(cal, params, s, rules)]
    else:
        # Forked workers inherit the calibration without pickling it.
        _SHARED.update(cal=cal, params=params, rules=rules)
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
            rows = [row for chunk in ex.map(_worker, list(seeds)) for row in chunk]
    return pd.DataFrame(rows)


def summarise_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Rows are metrics. Columns are (statistic, rule), with mean across seeds and a 95% CI half-width."""
    metrics = [c for c in df.columns if c not in ("seed", "rule")]
    g = df.groupby("rule")[metrics]
    mean = g.mean().T
    ci = (1.96 * g.std(ddof=1) / np.sqrt(g.count())).T
    return pd.concat({"mean": mean, "ci95": ci}, axis=1)
