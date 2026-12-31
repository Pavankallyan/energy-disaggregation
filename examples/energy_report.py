"""Print an energy report for the committed meter data.

Answers the billing-style questions the per-minute models feed into:
how many kWh each appliance used over the 14 days, what share of the
modeled load that is, the daily totals, the peak demand, and the
unexplained residual (the ~80 W always-on base load).

Run from the repo root:  python examples/energy_report.py
"""
import os
import sys

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"
    ),
)

import pandas as pd

from energy import (appliance_energy, daily_energy, energy_kwh,
                    peak_demand, residual_w)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    df = pd.read_csv(os.path.join(ROOT, "data", "energy.csv"))
    days = df["timestamp"].str.slice(0, 10).nunique()
    print(f"{len(df)} one-minute readings over {days} days")
    print(f"aggregate energy: {energy_kwh(df['aggregate_w']):.1f} kWh\n")

    summary = appliance_energy(df)
    print(f"{'appliance':10s} {'kWh':>8s} {'share':>7s} "
          f"{'mean W':>8s} {'peak W':>8s}")
    for row in summary.itertuples():
        print(f"{row.appliance[:-2]:10s} {row.energy_kwh:8.2f} "
              f"{row.share_of_appliances:6.1%} {row.mean_w:8.1f} "
              f"{row.peak_w:8.1f}")

    residual = residual_w(df)
    print(f"\nunexplained residual: mean {residual.mean():.1f} W "
          f"(the always-on base load), "
          f"{energy_kwh(residual.clip(lower=0)):.1f} kWh over the period")

    daily = daily_energy(df)
    print(f"daily aggregate: min {daily.min():.1f} kWh, "
          f"max {daily.max():.1f} kWh, mean {daily.mean():.1f} kWh")
    when, watts = peak_demand(df)
    print(f"peak demand: {watts:.0f} W at {when}")


if __name__ == "__main__":
    main()
