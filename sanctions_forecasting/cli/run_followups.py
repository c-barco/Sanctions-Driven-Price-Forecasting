#!/usr/bin/env python
"""Run the pre-registered follow-up tests of decision log DL-017.

    python scripts/run_followups.py                 # both analyses
    python scripts/run_followups.py --skip-volatility

H1 (volatility forecasts) reads the gold feature panel; H2 (targeted event
study) reads the gold event-study CARs and the silver relevant events, so
``scripts/run_pipeline.py`` must have run first.  Detailed outputs go to
``data/gold``; the report-facing tables are copied to ``results/``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import evaluate
from sanctions_forecasting import targeted_event_study as tes
from sanctions_forecasting import volatility


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", type=Path, default=config.GOLD_PANEL)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS)
    parser.add_argument("--skip-volatility", action="store_true", help="Run only the targeted event study (fast).")
    parser.add_argument("--skip-event-study", action="store_true", help="Run only the volatility forecasts.")
    return parser.parse_args(argv)


def _require(path: Path) -> Path:
    if not path.exists():
        raise SystemExit(f"Input not found: {path}. Run scripts/run_pipeline.py first.")
    return path


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_followups")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_event_study:
        cars = pd.read_csv(_require(config.GOLD_EVENT_STUDY_CARS))
        events = pd.read_csv(_require(config.SILVER_EVENTS_RELEVANT))
        pooled, by_asset = tes.run_targeted_event_study(cars, events)
        config.GOLD_EVENT_STUDY.mkdir(parents=True, exist_ok=True)
        pooled.to_csv(config.GOLD_EVENT_STUDY_TARGETED, index=False)
        by_asset.to_csv(config.GOLD_EVENT_STUDY_TARGETED_BY_ASSET, index=False)
        pooled.to_csv(args.output_dir / "targeted_event_study.csv", index=False)
        by_asset.to_csv(args.output_dir / "targeted_event_study_by_asset.csv", index=False)
        primary = pooled.loc[pooled["role"] == "primary"]
        log.info("H2: %d primary tests, %d significant after Holm.",
                 len(primary), int(primary["significant_after_holm"].sum()))

    if not args.skip_volatility:
        result = volatility.run_volatility(evaluate.load_panel(_require(args.panel)))
        config.GOLD_MODELS.mkdir(parents=True, exist_ok=True)
        result.predictions.to_csv(config.GOLD_VOLATILITY_PREDICTIONS, index=False)
        result.metrics.to_csv(args.output_dir / "volatility_metrics.csv", index=False)
        result.significance.to_csv(args.output_dir / "volatility_significance.csv", index=False)
        primary = result.significance.loc[result.significance["role"] == "primary"]
        log.info("H1: %d primary tests, %d significant after Holm.",
                 len(primary), int(primary["significant_after_holm"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
