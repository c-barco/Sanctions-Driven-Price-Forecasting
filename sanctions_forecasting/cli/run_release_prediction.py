#!/usr/bin/env python
"""Can news predict sanctions releases? Pre-registered in decision log DL-025.

    python scripts/run_release_prediction.py

Reads the silver sanctions events and the gold daily news.  Nothing on or
after the hold-out start is used.  Writes ``results/release_prediction/``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import predict_releases as pr
from sanctions_forecasting.cli.run_reactions import holdout_start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS / "release_prediction")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_release_prediction")

    cutoff = holdout_start()
    events = pd.read_csv(config.SILVER_EVENTS, keep_default_na=False, na_values={"severity": [""]})
    news = pd.read_csv(config.GOLD_NEWS)
    rows = pr.build_rows(events, news, cutoff)
    log.info("%d weekday rows from %s to %s (hold-out starts %s).", len(rows), rows.index.min().date(),
             rows.index.max().date(), cutoff.date())

    predictions = {target: pr.walk_forward(rows, target) for target in pr.TARGETS}
    metrics = pd.concat([pr.scores(p) for p in predictions.values()], ignore_index=True)
    tests = pr.primary_tests(predictions)
    descriptive = pr.descriptive_tests(predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    tests.to_csv(args.output_dir / "primary_tests.csv", index=False)
    descriptive.to_csv(args.output_dir / "descriptive_tests.csv", index=False)
    pr.lead_curve(events, news, cutoff).to_csv(args.output_dir / "lead_curve.csv", index=False)
    pr.release_profile(events, news, cutoff).to_csv(args.output_dir / "news_profile.csv", index=False)
    config.GOLD_MODELS.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions.values(), ignore_index=True).to_csv(
        config.GOLD_MODELS / "release_prediction_predictions.csv", index=False)
    log.info("DL-025: %d primary tests, %d work.", len(tests), int(tests["works"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
