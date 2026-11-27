"""Matching rules and stability check for a batch of riders and drivers.

Preferences
- Riders rank drivers by pickup distance (nearest first).
- Drivers rank riders by utility = fare - cost_per_km * pickup_km.
- A pair is acceptable only if pickup_km <= max_pickup_km and the driver's
  utility is positive, so both sides prefer a match to staying unmatched.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geo import haversine_km

RULES = ("greedy", "gale_shapley", "welfare")
FARE_BASE_USD = 2.5
FARE_PER_MILE_USD = 2.5
_BIG = 1e9


def fare_usd(trip_miles: np.ndarray | float) -> np.ndarray | float:
    """Approximate NYC metered fare: flag drop plus a per-mile rate (simplified)."""
    return FARE_BASE_USD + FARE_PER_MILE_USD * np.asarray(trip_miles, dtype=float)


@dataclass(frozen=True)
class Pool:
    """Acceptable pairs in one matching batch. Rows are riders, columns are drivers."""

    dist_km: np.ndarray  # pickup distance; inf where the pair is not acceptable
    utility: np.ndarray  # driver utility fare - c * dist; -inf where not acceptable
    fare: np.ndarray  # rider fare, one per rider row


def build_pool(
    rider_lat,
    rider_lon,
    fare,
    driver_lat,
    driver_lon,
    max_pickup_km: float,
    cost_per_km: float,
) -> Pool:
    rider_lat = np.asarray(rider_lat, dtype=float)
    rider_lon = np.asarray(rider_lon, dtype=float)
    fare = np.asarray(fare, dtype=float)
    driver_lat = np.asarray(driver_lat, dtype=float)
    driver_lon = np.asarray(driver_lon, dtype=float)
    dist = haversine_km(rider_lat[:, None], rider_lon[:, None], driver_lat[None, :], driver_lon[None, :])
    util = fare[:, None] - cost_per_km * dist
    acceptable = (dist <= max_pickup_km) & (util > 0)
    return Pool(
        dist_km=np.where(acceptable, dist, np.inf),
        utility=np.where(acceptable, util, -np.inf),
        fare=fare,
    )


def greedy_nearest(pool: Pool) -> np.ndarray:
    """Riders are served in row order (arrival order); each takes its nearest free driver."""
    n_r, n_d = pool.dist_km.shape
    match = np.full(n_r, -1, dtype=int)
    taken = np.zeros(n_d, dtype=bool)
    for r in range(n_r):
        row = np.where(taken, np.inf, pool.dist_km[r])
        j = int(np.argmin(row)) if n_d else 0
        if n_d and np.isfinite(row[j]):
            match[r] = j
            taken[j] = True
    return match


def gale_shapley(pool: Pool) -> np.ndarray:
    """Rider-proposing deferred acceptance. Returns the rider-optimal stable matching."""
    dist, util = pool.dist_km, pool.utility
    n_r, n_d = dist.shape
    order = np.argsort(dist, axis=1, kind="stable")
    n_acc = np.isfinite(dist).sum(axis=1)
    next_prop = np.zeros(n_r, dtype=int)
    rider_match = np.full(n_r, -1, dtype=int)
    driver_match = np.full(n_d, -1, dtype=int)
    free = deque(range(n_r))
    while free:
        r = free.popleft()
        while next_prop[r] < n_acc[r]:
            d = order[r, next_prop[r]]
            next_prop[r] += 1
            cur = driver_match[d]
            if cur == -1 or util[r, d] > util[cur, d]:
                driver_match[d] = r
                rider_match[r] = d
                if cur != -1:
                    rider_match[cur] = -1
                    free.append(cur)
                break
    return rider_match


def welfare_max(pool: Pool) -> np.ndarray:
    """Maximum total utility (fare minus pickup cost) over acceptable pairs in one batch."""
    util = pool.utility
    n_r, n_d = util.shape
    match = np.full(n_r, -1, dtype=int)
    if n_r == 0 or n_d == 0:
        return match
    acc = np.isfinite(util)
    # Dummy columns let a rider stay unmatched at weight 0.
    weights = np.full((n_r, n_d + n_r), -_BIG)
    weights[:, :n_d] = np.where(acc, util, -_BIG)
    weights[np.arange(n_r), n_d + np.arange(n_r)] = 0.0
    rows, cols = linear_sum_assignment(weights, maximize=True)
    for r, c in zip(rows, cols):
        if c < n_d and acc[r, c]:
            match[r] = c
    return match


_RULE_FUNCS = {"greedy": greedy_nearest, "gale_shapley": gale_shapley, "welfare": welfare_max}


def match(rule: str, pool: Pool) -> np.ndarray:
    if rule not in _RULE_FUNCS:
        raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")
    return _RULE_FUNCS[rule](pool)


def count_blocking_pairs(pool: Pool, rider_match: np.ndarray) -> int:
    """Pairs (rider, driver) that both strictly prefer each other to their current partner."""
    dist, util = pool.dist_km, pool.utility
    n_r, n_d = dist.shape
    if n_r == 0 or n_d == 0:
        return 0
    matched = rider_match >= 0
    driver_match = np.full(n_d, -1, dtype=int)
    driver_match[rider_match[matched]] = np.flatnonzero(matched)
    rider_cur_dist = np.where(matched, dist[np.arange(n_r), np.maximum(rider_match, 0)], np.inf)
    driver_cur_util = np.where(
        driver_match >= 0, util[np.maximum(driver_match, 0), np.arange(n_d)], -np.inf
    )
    acc = np.isfinite(dist)
    rider_prefers = acc & (dist < rider_cur_dist[:, None])
    driver_prefers = acc & (util > driver_cur_util[None, :])
    return int(np.count_nonzero(rider_prefers & driver_prefers))
