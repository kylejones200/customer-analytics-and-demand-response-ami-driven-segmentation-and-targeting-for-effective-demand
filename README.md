# Customer Analytics and Demand Response: AMI-driven segmentation and targeting

Companion code for the Medium article
[Customer Analytics and Demand Response: AMI-driven segmentation and targeting for effective demand response for Electric Utilities](https://medium.com/@kyle-t-jones/customer-analytics-and-demand-response-ami-driven-segmentation-and-targeting-for-effective-demand-540059580b23)
(published 2025-10-05). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

Utilities can segment households by the shape of their smart meter (AMI) load profiles and aim
demand response programs at the segments most likely to respond. The demo:

- generates synthetic hourly readings for 200 households over 14 days (base load plus a morning
  and an evening peak, with noise);
- averages each household's readings into one 24-hour profile, standardises each hour, and
  clusters the profiles into three segments with K-means;
- plots every profile with each segment's mean, and lists the customers in one segment as
  demand response targets.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m demand_response                     # generate the data, cluster, log, plot
uv run python -m demand_response --source datasets   # same data, downloaded and SHA-256 checked
uv run pytest -q
```

Options (defaults are the article's values): `--customers`, `--days`, `--seed`, `--clusters`,
`--kmeans-seed`, `--target-cluster`, `--figure`, `--output-log`. Generator and clustering
settings live in `src/demand_response/config.py`.

To run the article's code block as published, also install the packages it imports
(`tslearn` is imported but not used): `uv sync --group article`.

## Results

`uv run python -m demand_response` prints, and saves to [`output.log`](output.log):

```
SIMULATED: synthetic smart meter data from the article's generator (seed 42); no real AMI readings.
Smart meter data: 200 customers x 336 hourly readings (generated locally)
Segments (K-means on standardised average daily profiles):
  Cluster 1 (index 0): 71 customers, mean load 0.700 kWh, peak 1.033 kWh at hour 19
  Cluster 2 (index 1): 68 customers, mean load 0.944 kWh, peak 1.274 kWh at hour 19
  Cluster 3 (index 2): 61 customers, mean load 0.486 kWh, peak 0.816 kWh at hour 19
Identified 61 customers for DR targeting.
  (article rule: cluster index 2, legend 'Cluster 3')
Highest mean-load cluster: index 1 ('Cluster 2'), 68 customers
Figure: figures/dr_clusters.png
```

| Quantity | Article | This code (seed 42) |
|---|---|---|
| Customers identified for DR targeting (cluster index 2) | 64 | 61 |
| Customers in the highest mean-load cluster | not reported | 68 |

The article's code sets no random seed, so its count changes from run to run; this code fixes
seed 42. The article's `identify_dr_targets` selects cluster index 2 (legend "Cluster 3"), and
its docstring describes that cluster as the highest-load one. K-means numbers clusters
arbitrarily: with seed 42, index 2 is the lowest-load segment, so the CLI also reports the
highest mean-load cluster.

![Customer segmentation for demand response](figures/dr_clusters.png)

[`figures/dr-clusters-published.png`](figures/dr-clusters-published.png) is the archive copy of
the figure in the post. It comes from an unseeded run with matplotlib's default style; the
figure above uses seed 42 and the shared article style.

## Article section to code

| Article section | Code |
|---|---|
| Transition to the Demo: `generate_smart_meter_data` | `data.generate_smart_meter_data`, `data.build_daily_profile` |
| `cluster_load_profiles`: average daily profile | `segmentation.compute_daily_profiles` |
| `cluster_load_profiles`: StandardScaler + KMeans | `segmentation.cluster_daily_profiles`, `segmentation.summarize_clusters` |
| `cluster_load_profiles`: figure | `plotting.plot_cluster_profiles` |
| `identify_dr_targets` | `segmentation.select_cluster_customers`, `segmentation.find_highest_load_cluster` |
| Whole script | `cli.run_analysis` (`python -m demand_response`) |

## Data

SIMULATED. There are no real AMI readings: the article says it works with synthetic smart meter
data. `data.generate_smart_meter_data` is the article's generator with a fixed seed (42),
drawing in the article's order. The same data is published in
[kylejones200/datasets](https://github.com/kylejones200/datasets/tree/main/synthetic/customer-analytics-demand-response)
as `smart_meter_hourly.csv` (SHA-256
`bd0e65e185a9be12e719c126009925d739f3682c8308569ed9852cf4a45da284`); `--source datasets`
downloads it and checks the checksum. Its values agree with the local generator to within
6e-16 kWh (floating-point rounding) and give the same clusters and counts.

## Layout

```
article.md               the post as published
src/demand_response/     config.py, data.py, segmentation.py, plotting.py, cli.py
tests/                   generator parity with the article's code, clustering, CLI
figures/                 dr_clusters.png (generated), dr-clusters-published.png (archive copy)
output.log               results of the last CLI run
```

## License

MIT
