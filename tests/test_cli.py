"""Tests for the command line entry point."""

import logging

from demand_response.cli import build_config, main, parse_args


def run_cli(tmp_path, *extra):
    output_log = tmp_path / "logs" / "output.log"
    main(["--output-log", str(output_log), "--figure", str(tmp_path / "fig.png"), *extra])
    return output_log


def test_cli_writes_report_and_figure(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    output_log = run_cli(tmp_path)
    text = output_log.read_text(encoding="utf-8")
    assert text.startswith("SIMULATED:")
    assert "200 customers x 336 hourly readings" in text
    assert "customers for DR targeting." in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
    assert (tmp_path / "fig.png").stat().st_size > 0


def test_cli_output_is_reproducible(tmp_path):
    first = run_cli(tmp_path / "a").read_text(encoding="utf-8")
    second = run_cli(tmp_path / "b").read_text(encoding="utf-8")
    assert first.replace("a/fig.png", "") == second.replace("b/fig.png", "")
    assert (tmp_path / "a" / "fig.png").read_bytes() == (tmp_path / "b" / "fig.png").read_bytes()


def test_cli_overrides_reach_config():
    cfg = build_config(
        parse_args(["--customers", "50", "--days", "7", "--clusters", "4", "--target-cluster", "0"])
    )
    assert cfg.meter.customers == 50
    assert cfg.meter.days == 7
    assert cfg.cluster.n_clusters == 4
    assert cfg.cluster.article_target_cluster == 0
