"""Synthetic hourly smart meter data: generate it, or load the copy in kylejones200/datasets."""

import hashlib
import io
import logging
import urllib.request

import numpy as np
import pandas as pd

from demand_response.config import (
    DATASET_SHA256,
    DATASET_URL,
    HOURS_PER_DAY,
    TIMESTAMP_COLUMN,
    MeterConfig,
)

HOURLY_FREQUENCY = "h"  # pandas offset alias for one hour
DOWNLOAD_TIMEOUT_SECONDS = 60

logger = logging.getLogger(__name__)


class ChecksumError(ValueError):
    """Raised when downloaded data does not match its recorded SHA-256."""


def build_daily_profile(base_kwh: float, config: MeterConfig) -> np.ndarray:
    """Build one household's noise-free 24-hour load shape.

    The shape averages two curves that share the base load: one with a morning
    peak and one with an evening peak, each a Gaussian bump in hour of day.

    Args:
        base_kwh: Household base load, kWh per hour.
        config: Peak positions, heights and width.

    Returns:
        Load for hours 0..23, kWh per hour.
    """
    hours = np.arange(HOURS_PER_DAY)
    morning = base_kwh + config.morning_peak_kwh * np.exp(
        -0.5 * ((hours - config.morning_peak_hour) / config.peak_width_hours) ** 2
    )
    evening = base_kwh + config.evening_peak_kwh * np.exp(
        -0.5 * ((hours - config.evening_peak_hour) / config.peak_width_hours) ** 2
    )
    return (morning + evening) / 2


def generate_smart_meter_data(config: MeterConfig | None = None) -> pd.DataFrame:
    """Generate hourly kWh readings for many households, as in the article.

    Draws come from the legacy ``RandomState`` in the article's order (base load,
    then that household's noise), so seed 42 gives the file in kylejones200/datasets.

    Args:
        config: Generator settings; article defaults when None.

    Returns:
        One row per customer, one column per hourly timestamp, values in kWh.
    """
    config = config or MeterConfig()
    hours_total = HOURS_PER_DAY * config.days
    timestamps = pd.date_range(config.start, periods=hours_total, freq=HOURLY_FREQUENCY)
    rng = np.random.RandomState(config.seed)
    profiles = []
    for _ in range(config.customers):
        base_kwh = rng.uniform(config.base_low_kwh, config.base_high_kwh)
        daily = build_daily_profile(base_kwh, config)
        noise = rng.normal(0, config.noise_sd_kwh, hours_total)
        profiles.append(np.tile(daily, config.days) + noise)
    return pd.DataFrame(profiles, columns=timestamps)


def format_meter_csv(meter: pd.DataFrame) -> str:
    """Render meter data in the datasets repo layout: one column per customer.

    Args:
        meter: Output of :func:`generate_smart_meter_data`.

    Returns:
        CSV text with a ``timestamp`` index column.
    """
    return meter.T.to_csv(index_label=TIMESTAMP_COLUMN)


def parse_meter_csv(text: str) -> pd.DataFrame:
    """Parse the datasets repo CSV back to one row per customer.

    Args:
        text: CSV text with a ``timestamp`` column and one column per customer.

    Returns:
        One row per customer, one column per hourly timestamp, values in kWh.
    """
    wide = pd.read_csv(io.StringIO(text), index_col=TIMESTAMP_COLUMN, parse_dates=True)
    meter = wide.T
    meter.index = meter.index.astype(int)
    return meter


def compute_sha256(data: bytes) -> str:
    """Return the hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def fetch_smart_meter_data(
    url: str = DATASET_URL, expected_sha256: str = DATASET_SHA256
) -> pd.DataFrame:
    """Download the smart meter CSV from kylejones200/datasets and verify it.

    Args:
        url: CSV location.
        expected_sha256: Checksum recorded in the datasets catalog.

    Returns:
        One row per customer, one column per hourly timestamp, values in kWh.

    Raises:
        ChecksumError: The downloaded bytes do not match ``expected_sha256``.
    """
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        payload = response.read()
    digest = compute_sha256(payload)
    if digest != expected_sha256:
        raise ChecksumError(f"SHA-256 {digest} does not match {expected_sha256} for {url}")
    logger.debug("Downloaded %s (%d bytes, SHA-256 verified)", url, len(payload))
    return parse_meter_csv(payload.decode("utf-8"))
