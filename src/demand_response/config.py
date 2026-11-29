"""Settings for the smart meter generator, the clustering, and the run outputs.

Every default is the value in the article's code, so the CLI reproduces the article.
"""

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/demand_response/config.py -> repo root
OUTPUT_LOG = REPO_ROOT / "output.log"
FIGURE_PATH = REPO_ROOT / "figures" / "dr_clusters.png"

HOURS_PER_DAY = 24  # hourly AMI reads, one value per hour of the day
TIMESTAMP_COLUMN = "timestamp"  # index label of the CSV in kylejones200/datasets

# Synthetic smart meter file in kylejones200/datasets: the article's generator with seed 42.
DATASET_URL = (
    "https://raw.githubusercontent.com/kylejones200/datasets/main/synthetic/"
    "customer-analytics-demand-response/smart_meter_hourly.csv"
)
DATASET_SHA256 = "bd0e65e185a9be12e719c126009925d739f3682c8308569ed9852cf4a45da284"


@dataclass(frozen=True)
class MeterConfig:
    """Synthetic hourly smart meter data, one row per customer.

    Attributes:
        customers: Number of households.
        days: Days of hourly readings per household.
        seed: Seed of the legacy NumPy generator (the datasets repo file uses 42).
        start: First timestamp of the series (ISO date).
        base_low_kwh: Lower bound of a household's base load, kWh per hour.
        base_high_kwh: Upper bound of a household's base load, kWh per hour.
        morning_peak_hour: Hour of day at the centre of the morning peak.
        morning_peak_kwh: Height of the morning peak above the base, kWh per hour.
        evening_peak_hour: Hour of day at the centre of the evening peak.
        evening_peak_kwh: Height of the evening peak above the base, kWh per hour.
        peak_width_hours: Standard deviation of each Gaussian peak, hours.
        noise_sd_kwh: Standard deviation of the hourly measurement noise, kWh.
    """

    customers: int = 200
    days: int = 14
    seed: int = 42
    start: str = "2022-01-01"
    base_low_kwh: float = 0.3
    base_high_kwh: float = 1.0
    morning_peak_hour: float = 7.0
    morning_peak_kwh: float = 0.5
    evening_peak_hour: float = 19.0
    evening_peak_kwh: float = 0.8
    peak_width_hours: float = 1.0
    noise_sd_kwh: float = 0.05


@dataclass(frozen=True)
class ClusterConfig:
    """K-means segmentation of average daily load profiles.

    Attributes:
        n_clusters: Number of customer segments.
        random_state: Seed of scikit-learn's KMeans initialisation.
        article_target_cluster: Zero-based cluster index the article's
            ``identify_dr_targets`` selects (its default ``target_cluster=2``).
    """

    n_clusters: int = 3
    random_state: int = 42
    article_target_cluster: int = 2


@dataclass(frozen=True)
class AnalysisConfig:
    """All settings for one run.

    Attributes:
        meter: Smart meter data generator settings.
        cluster: Segmentation settings.
    """

    meter: MeterConfig = field(default_factory=MeterConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
