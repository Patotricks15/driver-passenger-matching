import numpy as np

from driver_passenger_matching.calibration import Calibration
from driver_passenger_matching.simulation import MarketParams, run_experiment, summarise_runs


def _synthetic_calibration(seed=0, n=5000):
    rng = np.random.default_rng(seed)
    return Calibration(
        pickup_lat=rng.normal(40.75, 0.02, n),
        pickup_lon=rng.normal(-73.98, 0.02, n),
        trip_miles=rng.exponential(2.0, n) + 0.1,
        hourly_trips_per_day=np.full(24, 3000.0),
    )


def test_experiment_gale_shapley_has_zero_blocking_pairs_every_epoch():
    cal = _synthetic_calibration()
    params = MarketParams(
        rider_rate_per_s=0.5, supply_ratio=0.3, warmup_s=60.0, horizon_s=300.0
    )
    df = run_experiment(cal, params, seeds=range(3))
    assert len(df) == 3 * 3
    gs = df[df["rule"] == "gale_shapley"]
    assert (gs["blocking_pairs_per_epoch"] == 0).all()
    assert (df["match_rate"].between(0, 1)).all()


def test_summarise_runs_reports_mean_per_rule():
    cal = _synthetic_calibration(seed=1)
    params = MarketParams(
        rider_rate_per_s=0.2, supply_ratio=0.5, warmup_s=60.0, horizon_s=180.0
    )
    df = run_experiment(cal, params, seeds=range(2), rules=("greedy", "gale_shapley"))
    table = summarise_runs(df)
    expected = df.loc[df["rule"] == "greedy", "match_rate"].mean()
    assert np.isclose(table.loc["match_rate", ("mean", "greedy")], expected)
