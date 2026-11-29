"""Tests for the synthetic smart meter generator and the datasets download."""

import io
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from demand_response.config import MeterConfig
from demand_response.data import (
    ChecksumError,
    build_daily_profile,
    compute_sha256,
    fetch_smart_meter_data,
    format_meter_csv,
    generate_smart_meter_data,
    parse_meter_csv,
)


def generate_article_data_verbatim(seed: int) -> pd.DataFrame:
    """Run the article's generator with a global seed, as kylejones200/datasets does."""
    np.random.seed(seed)
    customers, days = 200, 14
    rng = pd.date_range("2022-01-01", periods=24 * days, freq="h")
    profiles = []
    for _ in range(customers):
        base = np.random.uniform(0.3, 1.0)
        morning_peak = base + 0.5 * np.exp(-0.5 * (np.arange(24) - 7) ** 2)
        evening_peak = base + 0.8 * np.exp(-0.5 * (np.arange(24) - 19) ** 2)
        daily_profile = (morning_peak + evening_peak) / 2
        load = np.tile(daily_profile, days) + np.random.normal(0, 0.05, 24 * days)
        profiles.append(load)
    return pd.DataFrame(profiles, columns=rng)


def test_generator_equals_article_code_with_seed():
    expected = generate_article_data_verbatim(42)
    pd.testing.assert_frame_equal(
        generate_smart_meter_data(MeterConfig()), expected, check_exact=True
    )


def test_csv_round_trip_preserves_values():
    meter = generate_smart_meter_data(MeterConfig(customers=5, days=2))
    parsed = parse_meter_csv(format_meter_csv(meter))
    np.testing.assert_array_equal(parsed.to_numpy(), meter.to_numpy())
    assert list(parsed.columns) == list(meter.columns)


def test_daily_profile_peaks_in_the_evening():
    profile = build_daily_profile(0.5, MeterConfig())
    assert profile.argmax() == 19
    assert profile[7] > profile[3]


def fake_urlopen(payload: bytes):
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(payload)
    return mock.patch("urllib.request.urlopen", return_value=response)


def test_fetch_verifies_checksum_and_parses():
    meter = generate_smart_meter_data(MeterConfig(customers=3, days=1))
    payload = format_meter_csv(meter).encode("utf-8")
    with fake_urlopen(payload):
        fetched = fetch_smart_meter_data("https://example.invalid/x.csv", compute_sha256(payload))
    np.testing.assert_array_equal(fetched.to_numpy(), meter.to_numpy())


def test_fetch_rejects_wrong_checksum():
    with fake_urlopen(b"timestamp,0\n"), pytest.raises(ChecksumError):
        fetch_smart_meter_data("https://example.invalid/x.csv", "0" * 64)
