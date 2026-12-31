"""Energy accounting helpers for the disaggregated meter data.

The models in disaggregate.py predict per-minute watts. Billing and
efficiency questions are about energy, so this module converts those
traces to kilowatt-hours, breaks the total down by appliance, and
surfaces the residual the four modeled appliances do not explain
(the always-on base load plus measurement noise).
"""
import numpy as np
import pandas as pd

APPLIANCES = ["fridge_w", "hvac_w", "washer_w", "tv_w"]


def _check_columns(df, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")


def energy_kwh(power_w, interval_minutes=1.0):
    """Total energy in kWh for a power trace sampled every interval.

    Each reading is treated as the average power over its interval, so
    energy is sum(watts) * interval_hours / 1000.
    """
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    values = np.asarray(power_w, dtype=float)
    if np.any(values < 0):
        raise ValueError("power readings must be non-negative")
    return float(values.sum() * (interval_minutes / 60.0) / 1000.0)


def appliance_energy(df, appliances=None, interval_minutes=1.0):
    """Per-appliance energy summary, largest consumer first.

    Returns a DataFrame with one row per appliance: energy_kwh,
    share_of_appliances (fraction of the modeled appliances' total,
    not of the aggregate, which also carries the base load), mean_w
    and peak_w.
    """
    appliances = list(appliances) if appliances is not None else list(APPLIANCES)
    _check_columns(df, appliances)
    rows = []
    for app in appliances:
        rows.append({
            "appliance": app,
            "energy_kwh": energy_kwh(df[app], interval_minutes),
            "mean_w": float(df[app].mean()),
            "peak_w": float(df[app].max()),
        })
    summary = pd.DataFrame(rows)
    total = summary["energy_kwh"].sum()
    summary["share_of_appliances"] = (
        summary["energy_kwh"] / total if total > 0 else 0.0)
    return summary.sort_values("energy_kwh", ascending=False,
                               ignore_index=True)


def residual_w(df, appliances=None):
    """Aggregate power not explained by the modeled appliances.

    On the synthetic data this recovers the ~80 W always-on base load
    (plus a few watts of meter noise); on real meter data a residual
    that grows over time is a sign an unmodeled load has appeared.
    """
    appliances = list(appliances) if appliances is not None else list(APPLIANCES)
    _check_columns(df, ["aggregate_w"] + appliances)
    return (df["aggregate_w"] - df[appliances].sum(axis=1)).rename("residual_w")


def daily_energy(df, column="aggregate_w", interval_minutes=1.0):
    """Energy per calendar day in kWh, indexed by date."""
    _check_columns(df, ["timestamp", column])
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    dates = pd.to_datetime(df["timestamp"]).dt.date
    kwh_per_reading = df[column] * (interval_minutes / 60.0) / 1000.0
    return kwh_per_reading.groupby(dates).sum().rename(f"{column}_kwh")


def peak_demand(df, column="aggregate_w"):
    """(timestamp, watts) of the highest reading in a column."""
    _check_columns(df, ["timestamp", column])
    if df.empty:
        raise ValueError("cannot find a peak in an empty frame")
    idx = df[column].idxmax()
    return pd.to_datetime(df.loc[idx, "timestamp"]), float(df.loc[idx, column])
