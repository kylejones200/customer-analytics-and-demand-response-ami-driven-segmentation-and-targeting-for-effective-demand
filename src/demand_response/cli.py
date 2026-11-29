"""Command line entry point: segment the simulated customers and log the demand response targets."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from demand_response.config import (
    DATASET_URL,
    FIGURE_PATH,
    OUTPUT_LOG,
    REPO_ROOT,
    AnalysisConfig,
)
from demand_response.data import fetch_smart_meter_data, generate_smart_meter_data
from demand_response.plotting import plot_cluster_profiles
from demand_response.segmentation import (
    MEAN_LOAD_COLUMN,
    PEAK_HOUR_COLUMN,
    PEAK_LOAD_COLUMN,
    SIZE_COLUMN,
    cluster_daily_profiles,
    compute_daily_profiles,
    find_highest_load_cluster,
    select_cluster_customers,
    summarize_clusters,
)

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
LOAD_DECIMALS = 3  # kWh shown to the nearest watt-hour
SOURCE_GENERATE = "generate"
SOURCE_DATASETS = "datasets"
SIMULATED_NOTICE = (
    "SIMULATED: synthetic smart meter data from the article's generator (seed {seed}); "
    "no real AMI readings."
)

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the article's value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = AnalysisConfig()
    parser = argparse.ArgumentParser(prog="demand_response", description=__doc__)
    parser.add_argument(
        "--source",
        choices=(SOURCE_GENERATE, SOURCE_DATASETS),
        default=SOURCE_GENERATE,
        help="generate the data locally (default) or download the identical CSV from "
        "kylejones200/datasets and check its SHA-256.",
    )
    parser.add_argument("--customers", type=int, default=defaults.meter.customers)
    parser.add_argument("--days", type=int, default=defaults.meter.days)
    parser.add_argument("--seed", type=int, default=defaults.meter.seed)
    parser.add_argument("--clusters", type=int, default=defaults.cluster.n_clusters)
    parser.add_argument("--kmeans-seed", type=int, default=defaults.cluster.random_state)
    parser.add_argument(
        "--target-cluster",
        type=int,
        default=defaults.cluster.article_target_cluster,
        help="zero-based cluster index the article targets (default: %(default)s).",
    )
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed options into an ``AnalysisConfig``.

    Args:
        args: Output of ``parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = AnalysisConfig()
    return AnalysisConfig(
        meter=replace(defaults.meter, customers=args.customers, days=args.days, seed=args.seed),
        cluster=replace(
            defaults.cluster,
            n_clusters=args.clusters,
            random_state=args.kmeans_seed,
            article_target_cluster=args.target_cluster,
        ),
    )


def load_meter_data(source: str, config: AnalysisConfig) -> pd.DataFrame:
    """Generate the meter data or download it from kylejones200/datasets.

    Args:
        source: ``generate`` or ``datasets``.
        config: Generator settings (``datasets`` holds the article defaults only).

    Returns:
        One row per customer, one column per hourly timestamp, values in kWh.
    """
    if source == SOURCE_DATASETS:
        return fetch_smart_meter_data()
    return generate_smart_meter_data(config.meter)


def display_path(path: Path) -> Path:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Path to report.

    Returns:
        ``path`` relative to ``REPO_ROOT``, or unchanged when outside it.
    """
    resolved = path.resolve()
    return resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else path


def run_analysis(
    config: AnalysisConfig, source: str = SOURCE_GENERATE, figure: Path = FIGURE_PATH
) -> dict[str, int]:
    """Cluster the customers, log each segment, and write the figure.

    Args:
        config: Generator and clustering settings.
        source: ``generate`` or ``datasets``.
        figure: Output PNG path.

    Returns:
        Target counts: ``article_targets`` (customers in the article's cluster index)
        and ``highest_load_targets`` (customers in the highest mean-load cluster).
    """
    logger.info(SIMULATED_NOTICE.format(seed=config.meter.seed))
    meter = load_meter_data(source, config)
    origin = DATASET_URL if source == SOURCE_DATASETS else "generated locally"
    logger.info("Smart meter data: %d customers x %d hourly readings (%s)", *meter.shape, origin)

    profiles = compute_daily_profiles(meter)
    labels = cluster_daily_profiles(profiles, config.cluster)
    summary = summarize_clusters(profiles, labels)
    d = LOAD_DECIMALS
    logger.info("Segments (K-means on standardised average daily profiles):")
    for label, row in summary.iterrows():
        logger.info(
            "  Cluster %d (index %d): %d customers, mean load %.*f kWh, peak %.*f kWh at hour %d",
            label + 1,
            label,
            row[SIZE_COLUMN],
            d,
            row[MEAN_LOAD_COLUMN],
            d,
            row[PEAK_LOAD_COLUMN],
            row[PEAK_HOUR_COLUMN],
        )

    target = config.cluster.article_target_cluster
    article_targets = select_cluster_customers(labels, target)
    logger.info("Identified %d customers for DR targeting.", len(article_targets))
    logger.info("  (article rule: cluster index %d, legend 'Cluster %d')", target, target + 1)
    highest = find_highest_load_cluster(summary)
    highest_targets = select_cluster_customers(labels, highest)
    logger.info(
        "Highest mean-load cluster: index %d ('Cluster %d'), %d customers",
        highest,
        highest + 1,
        len(highest_targets),
    )

    written = plot_cluster_profiles(profiles, labels, figure)
    logger.info("Figure: %s", display_path(written))
    return {"article_targets": len(article_targets), "highest_load_targets": len(highest_targets)}


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)  # basicConfig leaves the level alone once root has handlers
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> None:
    """Run the article's segmentation from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    args = parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_analysis(build_config(args), source=args.source, figure=args.figure)
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
