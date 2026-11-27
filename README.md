# driver-passenger-matching

Compares three ride-hailing matching rules on a **simulated and calibrated** market:
greedy nearest-driver, Gale-Shapley stable matching, and a per-batch welfare-maximising assignment.
Rider locations, trip lengths and the hourly demand profile are calibrated from one month of NYC
yellow-taxi trips (January 2016). Drivers, patience, shifts, and the matching itself are modelled.
This is not an analysis of real platform data.

## Problem

Ride-hailing platforms match riders to drivers in batches. Each rule trades off stability
(no rider-driver pair would prefer each other to their current partners), pickup distance, and
rider waiting time. This project measures those trade-offs under one market model:

- **Blocking pairs:** pairs (rider, driver) that both strictly prefer each other to their current
  match (or are unmatched). A rule with zero blocking pairs is stable for that batch.
- **Total pickup distance:** kilometres driven from driver to rider, per measured hour.
- **Waiting time:** seconds from rider arrival to match, for riders who were served.

## Data

- **Source:** Kaggle `elemento/nyc-yellow-taxi-trip-data`, file `yellow_tripdata_2016-01.csv`
  (one month, 10.9 M trips, 1.7 GB). Only this file is downloaded. See [data/README.md](data/README.md).
- **Licence:** "U.S. Government Works", as reported by the Kaggle CLI. Not checked on the dataset page.
- **What is used:** pickup coordinates, trip distance in miles, and pickup hour. 97.7% of rows pass the
  filter (NYC bounding box, 0.1–30 miles). The rest is dropped.

Calibration summary (`reports/calibration_summary.json`):

| Quantity | Value |
|---|---|
| Trip distance, median / mean / p90 | 1.7 / 2.9 / 6.5 miles |
| Share of trips under 3 miles | 73.9% |
| Metered vs straight-line distance, correlation / median ratio | 0.97 / 1.31 |
| Mean trips per hour at 18:00 | 22,326 (6.2 per second) |

## Method

Simulation (`src/driver_passenger_matching/simulation.py`):

- Time is split into 30 s matching epochs. Warm-up 1,800 s, measured horizon 3,600 s.
- Riders arrive as a Poisson process at the calibrated 18:00 rate (6.2 per second).
  Pickup locations are resampled from the calibrated trips, with ±0.0005° jitter.
- Drivers arrive at `supply_ratio × rider rate`, at the same spatial distribution as pickups.
  Each driver stays online for an Exp(600 s) shift unless matched. Riders abandon after an Exp(180 s) patience.
- Fare = $2.50 + $2.50 × trip miles (approximate NYC meter, simplified).
- Acceptable pair: pickup ≤ 3 km and driver utility (fare − $1/km × pickup) > 0. Unacceptable pairs are
  excluded from every rule and from the blocking-pair count.
- Riders rank drivers by pickup distance. Drivers rank riders by utility.
- Every rule in a seed sees the same arrivals (common random numbers). The main run uses 30 seeds and reports
  95% confidence intervals across seeds.

Matching rules (`src/driver_passenger_matching/matching.py`):

- **Greedy nearest:** riders are processed in arrival order, and each takes its nearest free acceptable driver.
- **Gale-Shapley:** rider-proposing deferred acceptance, which returns the rider-optimal stable matching for each batch.
- **Welfare-max:** maximum-weight bipartite matching per batch (`scipy.optimize.linear_sum_assignment`),
  maximising total driver utility. It is myopic: optimal per batch, not across batches.

## Results

Main setting: 18:00 demand, supply ratio ρ = 0.2 (one driver for every five rider arrivals). Mean over 30 seeds
(±95% CI half-width). Values are per measured hour.

| Rule | Blocking pairs per 30 s epoch | Mean wait (s) | Served riders | Match rate | Pickup km | Mean pickup km | Welfare (USD) |
|---|---|---|---|---|---|---|---|
| Greedy nearest | 6,280 ± 28 | 291.6 ± 1.4 | 4,011 | 0.187 | 3,947 ± 27 | 0.98 | 35,196 ± 310 |
| Gale-Shapley | **0** | 32.6 ± 0.4 | 4,325 | 0.202 | 3,455 ± 18 | 0.80 | 93,084 ± 389 |
| Welfare-max | 25.9 ± 0.3 | **30.6 ± 0.4** | 4,327 | 0.202 | **3,269 ± 19** | **0.76** | **93,490 ± 392** |

Reading the table:

- Greedy is clearly the worst. It creates thousands of blocking pairs in every epoch, so riders and drivers
  have reasons to break up. It also serves fewer riders, and waits about nine times longer.
- Gale-Shapley has zero blocking pairs in every epoch of every seed, as the theory predicts.
- Welfare-max has the highest welfare and the shortest pickups. It is **not** stable: it still leaves about
  26 blocking pairs per epoch on average, because it maximises utility, not stability.
- The gap between Gale-Shapley and welfare-max is small: about 0.4% on welfare, which is roughly at the
  edge of the confidence intervals, and 2 s on wait. Do not read much into the ranking of those two.

Supply sensitivity (`reports/sensitivity_supply.csv`, 10 seeds per point, same market otherwise):

| Supply ratio ρ | Greedy blocking/epoch | Welfare blocking/epoch | Gale-Shapley blocking/epoch | Greedy wait (s) | Gale-Shapley wait (s) |
|---|---|---|---|---|---|
| 0.05 | 2,026 | 3.8 | 0 | 535 | 45 |
| 0.1 | 3,699 | 11.7 | 0 | 415 | 37 |
| 0.2 | 6,280 | 25.8 | 0 | 291 | 32 |
| 0.5 | 9,100 | 66.8 | 0 | 129 | 29 |

Greedy's problem gets worse as supply increases (more drivers to form blocking pairs with). Gale-Shapley's
stability does not depend on supply. ρ = 0.2 is the main setting; the notebook keeps the grid to make the
choice visible.

Figures:

![Rule comparison](reports/figures/rules_comparison.png)

![Supply sensitivity](reports/figures/supply_sensitivity.png)

![Hourly demand](reports/figures/hourly_demand.png)

More figures: [pickup density](reports/figures/pickup_density.png),
[trip length distribution](reports/figures/trip_miles.png).

## Limitations

- **Simulated market.** Driver locations, shift lengths, rider patience, fares, and the preference rules are
  assumptions. The results show how the rules behave in this model, not what happens on a real platform.
- **Calibration covers only location, distance, and demand.** The data gives pickup points, metered trip
  distance, and hourly counts. It does not give driver positions, drivers' willingness to accept, or
  destinations. Destinations are not used.
- **One month, one hour.** The calibration is January 2016 and the experiment uses the 18:00 hour. The
  rates are for that hour only.
- **Supply ratio is a choice.** ρ is not observed in the data. The main setting (0.2) is one of several
  values, and the conclusions about greedy and welfare depend on it. Gale-Shapley's zero stability violations
  hold at every ρ tested.
- **Fare is approximate.** $2.50 + $2.50 per mile ignores the time component, surcharges, and tolls.
- **Welfare-max is myopic.** It optimises each 30 s batch, not the whole sequence, so it is not a global optimum.
- **Greedy depends on the order of arrival.** The tie-break is arrival order, which is one reasonable choice.
- **Trip-distance drops.** The filter removes 2.3% of rows (outliers and out-of-box points), which may bias the
  tail of the distance distribution.
- **Licence.** The dataset licence was reported by the Kaggle CLI and was not verified on the dataset page.

## How to run

Requirements: Python 3.12, the Kaggle CLI with credentials in `~/.kaggle`, and about 4 GB of disk for the
raw file, the cache, and the virtualenv.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,analysis]"

# Download the single month (see data/README.md)
env -u KAGGLE_API_TOKEN kaggle datasets download -d elemento/nyc-yellow-taxi-trip-data \
  -p data/raw -f yellow_tripdata_2016-01.csv --unzip

# Run the tests (offline)
.venv/bin/pytest

# Run the notebook (builds the calibration cache, then runs the experiments)
.venv/bin/jupytext --to ipynb notebooks/01_analysis.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb

# Serve the matching API
.venv/bin/uvicorn driver_passenger_matching.api:app --port 8000
```

API:

```bash
curl -s localhost:8000/health
curl -s -X POST localhost:8000/match -H 'content-type: application/json' -d '{
  "riders":  [{"id":"r1","lat":40.75,"lon":-73.98,"trip_miles":2.0}],
  "drivers": [{"id":"d1","lat":40.751,"lon":-73.981}],
  "rule": "gale_shapley"}'
```

Malformed input (bad coordinates, unknown rule, duplicate ids, negative trip miles) returns HTTP 422.

Tests: 22 offline tests in `tests/`. They include a Gale-Shapley check (0 blocking pairs over random instances),
a constructed case where greedy creates a blocking pair that Gale-Shapley avoids, a welfare-beats-greedy case,
a simulation check that Gale-Shapley has 0 blocking pairs per epoch, and API tests.

## Layout

```
src/driver_passenger_matching/   geo, matching (rules + stability), calibration, simulation, api
notebooks/01_analysis.py         analysis (jupytext percent); .ipynb is the executed copy
reports/                         metrics CSVs, calibration summary, figures
tests/                           pytest suite
data/README.md                   data source and download
```

## Licence

No code licence is set in this repository. The data licence is as reported in `data/README.md`.
