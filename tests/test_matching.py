import numpy as np
import pytest

from driver_passenger_matching.matching import (
    Pool,
    build_pool,
    count_blocking_pairs,
    gale_shapley,
    greedy_nearest,
    match,
    welfare_max,
)


def _pool(dist, util):
    dist = np.asarray(dist, dtype=float)
    util = np.asarray(util, dtype=float)
    return Pool(dist_km=dist, utility=util, fare=np.zeros(dist.shape[0]))


def _random_pool(seed, n_r=25, n_d=20):
    rng = np.random.default_rng(seed)
    fare = rng.uniform(5, 40, n_r)
    return build_pool(
        rng.uniform(40.70, 40.80, n_r), rng.uniform(-74.02, -73.93, n_r), fare,
        rng.uniform(40.70, 40.80, n_d), rng.uniform(-74.02, -73.93, n_d),
        max_pickup_km=3.0, cost_per_km=1.0,
    )


@pytest.mark.parametrize("seed", range(10))
def test_gale_shapley_has_no_blocking_pairs(seed):
    pool = _random_pool(seed)
    assert count_blocking_pairs(pool, gale_shapley(pool)) == 0


def test_greedy_creates_blocking_pair_that_gale_shapley_avoids():
    # Rider 0 grabs driver 0 first (nearest), but driver 0 prefers rider 1, who is then left out.
    pool = _pool(
        dist=[[1.0, 2.0], [1.5, np.inf]],
        util=[[1.0, 1.5], [5.0, -np.inf]],
    )
    assert count_blocking_pairs(pool, greedy_nearest(pool)) == 1
    assert count_blocking_pairs(pool, gale_shapley(pool)) == 0


def test_welfare_max_beats_greedy_on_total_utility():
    # Greedy pairs rider 0 with its nearest driver (utility 1) and strands rider 1 (utility 5).
    # The welfare rule sends rider 0 to driver 1 (utility 10) and rider 1 to driver 0.
    pool = _pool(
        dist=[[1.0, 2.0], [1.5, np.inf]],
        util=[[1.0, 10.0], [5.0, -np.inf]],
    )

    def total_utility(m):
        return sum(pool.utility[r, c] for r, c in enumerate(m) if c >= 0)

    greedy_total = total_utility(greedy_nearest(pool))
    welfare_total = total_utility(welfare_max(pool))
    assert welfare_total == pytest.approx(15.0)
    assert welfare_total > greedy_total


def test_welfare_max_never_matches_unacceptable_pairs():
    pool = _pool(dist=[[np.inf, 1.0]], util=[[-np.inf, -0.5]])
    assert match("welfare", pool).tolist() == [-1]


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        match("random", _pool(dist=[[1.0]], util=[[1.0]]))
