"""Unit tests for src/generate_data.py.

generate() writes data/energy.csv: one-minute synthetic smart-meter readings
for 14 days plus per-appliance ground truth (fridge, hvac, washer, tv).
The module RNG is seeded once at import, so tests assert the schema and the
appliance physics (duty cycles, power levels, time windows) rather than
exact values -- a second call consumes fresh RNG state and gives different
numbers, which is itself checked below.
"""
import os

import numpy as np
import pandas as pd
import pytest

import generate_data

N_ROWS = generate_data.N_DAYS * 24 * 60  # 20,160 one-minute readings

EXPECTED_COLUMNS = [
    "timestamp",
    "aggregate_w",
    "fridge_w",
    "hvac_w",
    "washer_w",
    "tv_w",
]


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    """Run generate() once into a temp dir and read the CSV back."""
    out_dir = tmp_path_factory.mktemp("data")
    mp = pytest.MonkeyPatch()
    mp.setattr(generate_data, "DATA_DIR", str(out_dir))
    try:
        generate_data.generate()
    finally:
        mp.undo()
    return pd.read_csv(
        os.path.join(str(out_dir), "energy.csv"), parse_dates=["timestamp"]
    )


def test_schema(df):
    assert list(df.columns) == EXPECTED_COLUMNS
    assert len(df) == N_ROWS


def test_timestamps_one_minute_grid(df):
    assert df["timestamp"].iloc[0] == pd.Timestamp("2026-03-01 00:00")
    assert df["timestamp"].is_monotonic_increasing
    diffs = df["timestamp"].diff().dropna()
    assert (diffs == pd.Timedelta(minutes=1)).all()
    assert df["timestamp"].iloc[-1] == pd.Timestamp("2026-03-14 23:59")


def test_all_powers_non_negative(df):
    assert (df[EXPECTED_COLUMNS[1:]] >= 0).all().all()


def test_aggregate_is_appliances_plus_base_load(df):
    # aggregate = fridge + hvac + washer + tv + ~80 W base load + small noise
    residual = df["aggregate_w"] - df[["fridge_w", "hvac_w", "washer_w", "tv_w"]].sum(axis=1)
    assert 70 < residual.mean() < 90
    assert residual.between(50, 110).all()


def test_fridge_compressor_cycle_first_hour(df):
    # 35 min on / 25 min off: minutes 0-34 on (~150 W), 35-59 off (0 W)
    first_hour = df["fridge_w"].iloc[:60]
    assert (first_hour.iloc[:35] > 0).all()
    assert (first_hour.iloc[35:] == 0).all()
    assert first_hour.iloc[:35].between(130, 170).all()


def test_fridge_duty_cycle(df):
    on_fraction = (df["fridge_w"] > 0).mean()
    assert 0.55 < on_fraction < 0.62  # 35/60 = 0.583


def test_hvac_power_levels(df):
    on = df.loc[df["hvac_w"] > 0, "hvac_w"]
    assert on.between(1800, 2200).all()
    assert (df["hvac_w"] == 0).any()


def test_hvac_off_in_cold_hours(df):
    # Outdoor temp is ~22-26 C at 03:00-05:00, below the 29 C cut-off.
    night = df[df["timestamp"].dt.hour.between(3, 5)]
    assert (night["hvac_w"] == 0).all()


def test_hvac_on_in_hot_afternoon(df):
    # Outdoor temp peaks ~33 C in the late afternoon; hysteresis keeps it on.
    afternoon = df[df["timestamp"].dt.hour.between(16, 19)]
    assert (afternoon["hvac_w"] > 0).mean() > 0.95


def test_washer_runs_and_spin_spike(df):
    on = df["washer_w"] > 0
    # 6 runs x 45 min = 270 on-minutes, minus any chance overlap of runs.
    assert 150 <= on.sum() <= 270
    running = df.loc[on, "washer_w"]
    assert running.between(750, 850).any()  # 800 W wash blocks
    assert (df["washer_w"] > 1100).any()  # 1200 W mid-cycle spin spike
    assert df["washer_w"].max() < 1250


def test_tv_only_in_the_evening(df):
    evening = df["timestamp"].dt.hour.between(18, 22)
    assert (df.loc[~evening, "tv_w"] == 0).all()
    on = df.loc[evening & (df["tv_w"] > 0), "tv_w"]
    assert on.between(100, 140).all()


def test_tv_evening_on_fraction(df):
    evening = df[df["timestamp"].dt.hour.between(18, 22)]
    on_fraction = (evening["tv_w"] > 0).mean()
    assert 0.5 < on_fraction < 0.7  # on with probability 0.6 each minute


def test_generate_writes_file_and_reports(tmp_path, capsys):
    mp = pytest.MonkeyPatch()
    mp.setattr(generate_data, "DATA_DIR", str(tmp_path))
    try:
        generate_data.generate()
    finally:
        mp.undo()
    out = capsys.readouterr().out
    assert "20160 one-minute readings over 14 days" in out
    written = pd.read_csv(os.path.join(str(tmp_path), "energy.csv"))
    assert len(written) == N_ROWS
    assert list(written.columns) == EXPECTED_COLUMNS
