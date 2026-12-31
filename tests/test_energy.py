"""Unit tests for src/energy.py — kWh conversion, per-appliance energy
shares, the unexplained residual, daily totals and peak demand, plus
pins on the committed demo data (HVAC dominates, residual recovers the
~80 W base load)."""
import os

import pandas as pd
import pytest

import energy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def small_frame():
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-03-01", periods=4, freq="min"),
        "aggregate_w": [280.0, 280.0, 180.0, 180.0],
        "fridge_w": [150.0, 150.0, 0.0, 0.0],
        "hvac_w": [0.0, 0.0, 0.0, 0.0],
        "washer_w": [0.0, 0.0, 0.0, 0.0],
        "tv_w": [50.0, 50.0, 100.0, 100.0],
    })


def test_energy_kwh_one_hour_at_1000w():
    assert energy.energy_kwh([1000.0] * 60) == pytest.approx(1.0)


def test_energy_kwh_interval_scaling():
    # 15-minute readings: four 1000 W readings are also 1 kWh
    assert energy.energy_kwh([1000.0] * 4, interval_minutes=15) == pytest.approx(1.0)
    assert energy.energy_kwh([], interval_minutes=1) == 0.0


def test_energy_kwh_rejects_bad_inputs():
    with pytest.raises(ValueError):
        energy.energy_kwh([100.0], interval_minutes=0)
    with pytest.raises(ValueError):
        energy.energy_kwh([100.0, -5.0])


def test_appliance_energy_sorted_with_shares():
    summary = energy.appliance_energy(small_frame())
    assert list(summary["appliance"])[:2] == ["fridge_w", "tv_w"]
    # fridge 300 W-min vs tv 300 W-min: equal energy, half each
    assert summary["share_of_appliances"].sum() == pytest.approx(1.0)
    fridge = summary.set_index("appliance").loc["fridge_w"]
    assert fridge["energy_kwh"] == pytest.approx(300 / 60 / 1000)
    assert fridge["mean_w"] == pytest.approx(75.0)
    assert fridge["peak_w"] == pytest.approx(150.0)


def test_appliance_energy_custom_subset_and_missing_column():
    summary = energy.appliance_energy(small_frame(), appliances=["tv_w"])
    assert list(summary["appliance"]) == ["tv_w"]
    assert summary.iloc[0]["share_of_appliances"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="missing columns"):
        energy.appliance_energy(small_frame(), appliances=["oven_w"])


def test_residual_recovers_base_load():
    residual = energy.residual_w(small_frame())
    assert list(residual) == [80.0, 80.0, 80.0, 80.0]
    assert residual.name == "residual_w"


def test_daily_energy_splits_by_date():
    df = pd.DataFrame({
        "timestamp": ["2026-03-01 23:59", "2026-03-02 00:00",
                      "2026-03-02 00:01"],
        "aggregate_w": [600.0, 600.0, 600.0],
    })
    daily = energy.daily_energy(df)
    assert len(daily) == 2
    assert daily.iloc[0] == pytest.approx(0.01)
    assert daily.iloc[1] == pytest.approx(0.02)


def test_peak_demand_finds_maximum():
    when, watts = energy.peak_demand(small_frame())
    assert watts == 280.0
    assert when == pd.Timestamp("2026-03-01 00:00")
    with pytest.raises(ValueError):
        energy.peak_demand(small_frame().iloc[0:0])


def test_committed_data_hvac_dominates():
    df = pd.read_csv(os.path.join(ROOT, "data", "energy.csv"))
    summary = energy.appliance_energy(df)
    top = summary.iloc[0]
    assert top["appliance"] == "hvac_w"
    assert top["energy_kwh"] == pytest.approx(280.79, abs=0.05)
    assert top["share_of_appliances"] == pytest.approx(0.880, abs=0.005)
    assert energy.energy_kwh(df["aggregate_w"]) == pytest.approx(345.78, abs=0.05)


def test_committed_data_residual_is_base_load():
    df = pd.read_csv(os.path.join(ROOT, "data", "energy.csv"))
    residual = energy.residual_w(df)
    assert residual.mean() == pytest.approx(80.0, abs=1.0)
    assert residual.min() > 0


def test_committed_data_daily_totals_and_peak():
    df = pd.read_csv(os.path.join(ROOT, "data", "energy.csv"))
    daily = energy.daily_energy(df)
    assert len(daily) == 14
    assert daily.sum() == pytest.approx(
        energy.energy_kwh(df["aggregate_w"]), abs=1e-6)
    when, watts = energy.peak_demand(df)
    assert watts == pytest.approx(3419.4)
    assert when == pd.Timestamp("2026-03-13 15:00")


def test_appliance_list_matches_disaggregate():
    from disaggregate import APPLIANCES
    assert energy.APPLIANCES == APPLIANCES
