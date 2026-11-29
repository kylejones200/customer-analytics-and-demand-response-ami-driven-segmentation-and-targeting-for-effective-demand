"""Segment customers by average daily load shape and pick demand response targets."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from demand_response.config import HOURS_PER_DAY, ClusterConfig

SIZE_COLUMN = "customers"
MEAN_LOAD_COLUMN = "mean_load_kwh"  # average hourly load over the day, kWh per hour
PEAK_LOAD_COLUMN = "peak_load_kwh"  # highest hour of the cluster's mean profile, kWh per hour
PEAK_HOUR_COLUMN = "peak_hour"  # hour of day of that highest hour


def compute_daily_profiles(meter: pd.DataFrame) -> np.ndarray:
    """Average each customer's hourly readings into one 24-hour profile.

    Args:
        meter: One row per customer, one column per hourly timestamp, starting at
            midnight and covering whole days.

    Returns:
        Array of shape (customers, 24), kWh per hour.

    Raises:
        ValueError: The number of columns is not a whole number of days.
    """
    n_customers, n_hours = meter.shape
    if n_hours % HOURS_PER_DAY:
        raise ValueError(f"{n_hours} hourly columns is not a whole number of days")
    return meter.to_numpy().reshape(n_customers, -1, HOURS_PER_DAY).mean(axis=1)


def cluster_daily_profiles(profiles: np.ndarray, config: ClusterConfig | None = None) -> np.ndarray:
    """Standardise each hour across customers and cluster the profiles with K-means.

    Args:
        profiles: Output of :func:`compute_daily_profiles`.
        config: Number of clusters and seed; article defaults when None.

    Returns:
        Zero-based cluster label per customer.
    """
    config = config or ClusterConfig()
    scaled = StandardScaler().fit_transform(profiles)
    kmeans = KMeans(n_clusters=config.n_clusters, random_state=config.random_state)
    return kmeans.fit_predict(scaled)


def summarize_clusters(profiles: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Describe each cluster's size and mean daily load shape.

    Args:
        profiles: Output of :func:`compute_daily_profiles`.
        labels: Output of :func:`cluster_daily_profiles`.

    Returns:
        One row per cluster label with size, mean load, peak load and peak hour.
    """
    rows = {}
    for label in np.unique(labels):
        mean_profile = profiles[labels == label].mean(axis=0)
        rows[int(label)] = {
            SIZE_COLUMN: int((labels == label).sum()),
            MEAN_LOAD_COLUMN: float(mean_profile.mean()),
            PEAK_LOAD_COLUMN: float(mean_profile.max()),
            PEAK_HOUR_COLUMN: int(mean_profile.argmax()),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("cluster")


def find_highest_load_cluster(summary: pd.DataFrame) -> int:
    """Return the label of the cluster with the highest mean load.

    Args:
        summary: Output of :func:`summarize_clusters`.

    Returns:
        Cluster label.
    """
    return int(summary[MEAN_LOAD_COLUMN].idxmax())


def select_cluster_customers(labels: np.ndarray, cluster: int) -> np.ndarray:
    """Return the row positions of customers in ``cluster`` (demand response targets).

    Args:
        labels: Output of :func:`cluster_daily_profiles`.
        cluster: Cluster label to target.

    Returns:
        Customer positions, ascending.
    """
    return np.flatnonzero(labels == cluster)
