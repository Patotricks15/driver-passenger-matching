# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Driver-passenger matching: analysis
#
# The market here is **simulated and calibrated**. Rider pickup locations, trip
# distances and the hourly demand profile come from one month of NYC yellow-taxi
# trips (January 2016). Drivers, waiting times, patience, shift length and the
# matching rules are modelled, not observed.

# %%
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from driver_passenger_matching.calibration import Calibration, load_calibration
from driver_passenger_matching.simulation import MarketParams, run_experiment, summarise_runs

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
RAW_CSV = ROOT / "data" / "raw" / "yellow_tripdata_2016-01.csv"
CAL_PATH = ROOT / "data" / "processed" / "calibration_2016_01.npz"
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)

# %% [markdown]
# ## 1. Calibration from the taxi data
#
# Parsing the 1.7 GB CSV takes a few minutes, so the result is cached in
# `data/processed/`. If the cache is missing, it is rebuilt from the raw file.

# %%
if CAL_PATH.exists():
    cal = Calibration.load(CAL_PATH)
else:
    cal = load_calibration(RAW_CSV)
    CAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    cal.save(CAL_PATH)

summary = cal.summary
(ROOT / "reports").mkdir(exist_ok=True)
with open(ROOT / "reports" / "calibration_summary.json", "w") as fh:
    json.dump(summary, fh, indent=2, default=str)
summary

# %% [markdown]
# ## 2. Demand profile and spatial/trip-length fit

# %%
hours = np.arange(24)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.bar(hours, cal.hourly_trips_per_day, color="#4c72b0")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Mean trips per hour")
ax.set_title("Hourly demand profile (NYC yellow taxi, Jan 2016)")
ax.set_xticks(hours)
fig.tight_layout()
fig.savefig(FIG_DIR / "hourly_demand.png", dpi=150)
plt.show()

# %%
rng = np.random.default_rng(0)
idx = rng.choice(len(cal.pickup_lon), size=min(60_000, len(cal.pickup_lon)), replace=False)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(cal.pickup_lon[idx], cal.pickup_lat[idx], s=0.3, alpha=0.25, color="#333")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title("Pickup locations (sample of 60k trips)")
ax.set_aspect(1 / np.cos(np.deg2rad(40.75)))
fig.tight_layout()
fig.savefig(FIG_DIR / "pickup_density.png", dpi=150)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(np.clip(cal.trip_miles, 0, 15), bins=150, color="#55a868")
ax.set_xlabel("Trip distance, miles (clipped at 15)")
ax.set_ylabel("Trips")
ax.set_title("Trip-length distribution used for fares")
fig.tight_layout()
fig.savefig(FIG_DIR / "trip_miles.png", dpi=150)
plt.show()

# %% [markdown]
# ## 3. Main experiment
#
# Setting: the 18:00 hour (the busiest hour in the calibration). Driver supply is
# 0.2 times rider demand, so drivers are scarce and the matching rule matters.
# Every rule in a seed uses the same random scenario (common random numbers).
# Thirty seeds, with 95% confidence intervals from the seed-to-seed spread.

# %%
RIDER_RATE_18H = cal.trips_per_second(18)
MAIN_RHO = 0.2
SEEDS = range(30)
main_params = MarketParams(rider_rate_per_s=RIDER_RATE_18H, supply_ratio=MAIN_RHO)

t0 = time.time()
runs = run_experiment(cal, main_params, seeds=SEEDS, n_jobs=8)
print(f"main experiment: {len(runs)} runs in {time.time() - t0:.0f} s")
runs.to_csv(ROOT / "reports" / "runs_main.csv", index=False)

table = summarise_runs(runs)
table.round(3).to_csv(ROOT / "reports" / "metrics_main.csv")
table.round(3)

# %%
METRICS = {
    "blocking_pairs_per_epoch": "Blocking pairs per 30 s epoch",
    "mean_wait_s": "Mean rider wait (s)",
    "total_pickup_km": "Total pickup distance per hour (km)",
    "welfare_usd": "Total welfare per hour (USD)",
}
RULE_ORDER = ["greedy", "gale_shapley", "welfare"]
LABELS = {"greedy": "Greedy nearest", "gale_shapley": "Gale-Shapley", "welfare": "Welfare-max"}

fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (metric, title) in zip(axes, METRICS.items()):
    means = [table.loc[metric, ("mean", r)] for r in RULE_ORDER]
    cis = [table.loc[metric, ("ci95", r)] for r in RULE_ORDER]
    ax.bar([LABELS[r] for r in RULE_ORDER], means, yerr=cis, capsize=4,
           color=["#c44e52", "#4c72b0", "#55a868"])
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelrotation=20)
fig.suptitle("Matching rules, 18:00 demand, supply ratio 0.2 (mean ± 95% CI, 30 seeds)")
fig.tight_layout()
fig.savefig(FIG_DIR / "rules_comparison.png", dpi=150)
plt.show()

# %% [markdown]
# ## 4. Sensitivity to driver supply
#
# Supply ratio is the main modelling choice. The grid runs from scarce to
# abundant drivers, using 10 seeds per point.

# %%
GRID = [0.05, 0.1, 0.2, 0.5]
sens_rows = []
t0 = time.time()
for rho in GRID:
    p = MarketParams(rider_rate_per_s=RIDER_RATE_18H, supply_ratio=rho)
    df = run_experiment(cal, p, seeds=range(10), n_jobs=8)
    for rule, g in df.groupby("rule"):
        sens_rows.append(
            {
                "supply_ratio": rho,
                "rule": rule,
                "blocking_pairs_per_epoch": g["blocking_pairs_per_epoch"].mean(),
                "mean_wait_s": g["mean_wait_s"].mean(),
                "match_rate": g["match_rate"].mean(),
            }
        )
print(f"sensitivity: {time.time() - t0:.0f} s")
sens = pd.DataFrame(sens_rows)
sens.round(3).to_csv(ROOT / "reports" / "sensitivity_supply.csv", index=False)
sens.round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for rule in RULE_ORDER:
    s = sens[sens["rule"] == rule]
    axes[0].plot(s["supply_ratio"], s["blocking_pairs_per_epoch"], marker="o", label=LABELS[rule])
    axes[1].plot(s["supply_ratio"], s["mean_wait_s"], marker="o", label=LABELS[rule])
axes[0].set_yscale("symlog", linthresh=1)
axes[0].set_xscale("log")
axes[0].set_xlabel("Supply ratio (drivers per rider arrival)")
axes[0].set_ylabel("Blocking pairs per epoch")
axes[1].set_xscale("log")
axes[1].set_yscale("log")
axes[1].set_xlabel("Supply ratio (drivers per rider arrival)")
axes[1].set_ylabel("Mean rider wait (s)")
axes[0].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "supply_sensitivity.png", dpi=150)
plt.show()

# %% [markdown]
# ## 5. Findings
#
# Read the numbers from the tables above. The README reports the values from
# `reports/metrics_main.csv` and `reports/sensitivity_supply.csv`.
