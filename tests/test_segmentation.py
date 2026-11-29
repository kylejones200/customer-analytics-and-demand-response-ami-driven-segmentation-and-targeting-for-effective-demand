"""Tests for daily profiles, clustering and target selection."""

import numpy as np
import pandas as pd
import pytest

from demand_response.config import ClusterConfig, MeterConfig
from demand_response.data import generate_smart_meter_data
from demand_response.segmentation import (
    MEAN_LOAD_COLUMN,
    SIZE_COLUMN,
    cluster_daily_profiles,
    compute_daily_profiles,
    find_highest_load_cluster,
    select_cluster_customers,
    summarize_clusters,
)


def test_daily_profiles_average_over_days():
    hours = np.arange(48, dtype=float)
    meter = pd.DataFrame([hours])
    profiles = compute_daily_profiles(meter)
    # Hour h of day 1 is h, of day 2 is h + 24, so the mean is h + 12.
    np.testing.assert_allclose(profiles[0], np.arange(24) + 12.0)


def test_daily_profiles_reject_partial_days():
    with pytest.raises(ValueError, match="whole number of days"):
        compute_daily_profiles(pd.DataFrame(np.zeros((2, 30))))


def test_clusters_split_customers_by_load_level():
    profiles = compute_daily_profiles(generate_smart_meter_data(MeterConfig(customers=60)))
    labels = cluster_daily_profiles(profiles, ClusterConfig())
    summary = summarize_clusters(profiles, labels)
    assert summary[SIZE_COLUMN].sum() == 60
    assert len(summary) == 3
    # Profiles differ only by base load, so clusters must not overlap in mean daily load.
    ranges = sorted(
        (profiles[labels == c].mean(axis=1).min(), profiles[labels == c].mean(axis=1).max())
        for c in summary.index
    )
    for (_, upper), (lower, _) in zip(ranges, ranges[1:], strict=False):
        assert upper < lower


def test_highest_load_cluster_and_selection():
    profiles = np.vstack([np.full(24, 0.4)] * 2 + [np.full(24, 1.0)] * 3)
    labels = np.array([1, 1, 0, 0, 0])
    summary = summarize_clusters(profiles, labels)
    assert find_highest_load_cluster(summary) == 0
    assert summary.loc[0, MEAN_LOAD_COLUMN] == pytest.approx(1.0)
    np.testing.assert_array_equal(select_cluster_customers(labels, 0), [2, 3, 4])
