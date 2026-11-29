"""Figure of every customer's daily profile with each cluster's mean (shared article style)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

STYLE_PATH = Path(__file__).with_name("article.mplstyle")
FIGURE_SIZE_INCHES = (10.0, 6.0)  # the article's figsize
CUSTOMER_LINE_COLOR = "0.8"  # faint gray for individual customers
CUSTOMER_LINE_ALPHA = 0.2  # the article's alpha for individual customers
MEAN_LINE_WIDTH_POINTS = 2.0  # the article's linewidth for cluster means
PNG_METADATA = {"Software": None}  # drop the matplotlib version so reruns are byte-identical


def plot_cluster_profiles(profiles: np.ndarray, labels: np.ndarray, path: Path) -> Path:
    """Plot each customer's average daily profile in gray and each cluster's mean on top.

    Clusters are numbered from 1 in the legend, as in the article.

    Args:
        profiles: Average daily profiles, shape (customers, 24), kWh per hour.
        labels: Zero-based cluster label per customer.
        path: Output PNG path; parent folders are created.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=FIGURE_SIZE_INCHES)
    for label in np.unique(labels):
        members = profiles[labels == label]
        # Explicit color and linestyle keep these lines from advancing the style's cycle.
        ax.plot(members.T, color=CUSTOMER_LINE_COLOR, linestyle="-", alpha=CUSTOMER_LINE_ALPHA)
    for label in np.unique(labels):
        ax.plot(
            profiles[labels == label].mean(axis=0),
            label=f"Cluster {label + 1}",
            linewidth=MEAN_LINE_WIDTH_POINTS,
        )
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Load (kWh)")
    ax.set_title("Customer Segmentation for Demand Response")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata=PNG_METADATA)
    plt.close(fig)
    return path
