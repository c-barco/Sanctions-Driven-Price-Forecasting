#!/usr/bin/env python
"""Run the pre-registered reaction tests of decision log DL-023.

    python scripts/run_reactions.py

Reads the silver prices and events, the gold news table and the walk-forward
volatility forecasts (``scripts/run_followups.py``), so the pipeline and the
follow-ups must have run first.  Nothing on or after the hold-out start is
used.  Writes ``results/reactions/reaction_tests.csv``, the descriptive
volatility placebo (``volatility_placebo.csv``) and per-event detail
under ``data/gold/event_study/``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import evaluate as ev
from sanctions_forecasting import experiments as X
from sanctions_forecasting import reactions as rx
from sanctions_forecasting.prices import read_prices


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS / "reactions")
    return parser.parse_args(argv)


def _require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"Input not found: {path}. Run scripts/run_pipeline.py and scripts/run_followups.py first.")
    return path


def holdout_start() -> pd.Timestamp:
    """First date of the 63-date final hold-out of the walk-forward evaluation."""
    dates = sorted(X.prepare(ev.load_panel(_require(config.GOLD_PANEL)))["date"].unique())
    return pd.Timestamp(dates[-63])


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_reactions")
    cutoff = holdout_start()
    log.info("Hold-out starts %s: nothing on or after it is used.", cutoff.date())

    prices = read_prices(_require(config.SILVER_PRICES))
    events = pd.read_csv(_require(config.SILVER_EVENTS_RELEVANT), keep_default_na=False,
                         na_values={"severity": [""]})
    aligned = pd.read_csv(_require(config.SILVER_EVENTS_ALIGNED), parse_dates=["event_day"])
    news = pd.read_csv(_require(config.GOLD_NEWS))
    predictions = pd.read_csv(_require(config.GOLD_VOLATILITY_PREDICTIONS))

    vol_rows = rx.volatility_rows(aligned, prices, events, cutoff=cutoff)
    vol = rx.volatility_tests(vol_rows, events)
    news_t, news_detail = rx.news_tests(news, events, cutoff=cutoff)
    tails = rx.tail_tests(rx.exceedance_panel(predictions, prices), aligned, events, prices, cutoff=cutoff)

    earlier = config.RESULTS / "iterations" / "cumulative_tests.csv"
    earlier_p = pd.read_csv(earlier)["p_value"] if earlier.exists() else None
    tests = rx.finalize(pd.concat([vol, news_t, tails], ignore_index=True), earlier_p)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(args.output_dir / "reaction_tests.csv", index=False)
    assets = [a for members in config.ASSETS.values() for a in members]
    rx.placebo_alv(prices, assets, cutoff).to_csv(args.output_dir / "volatility_placebo.csv", index=False)
    config.GOLD_EVENT_STUDY.mkdir(parents=True, exist_ok=True)
    vol_rows.to_csv(config.GOLD_EVENT_STUDY / "reactions_volatility_rows.csv", index=False)
    news_detail.to_csv(config.GOLD_EVENT_STUDY / "reactions_news_detail.csv", index=False)
    log.info("DL-023: %d primary tests, %d work (Holm < 0.05, expected direction).",
             len(tests), int(tests["works"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
