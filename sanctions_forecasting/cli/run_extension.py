#!/usr/bin/env python
"""Run the pre-registered reaction tests on Russia-exposed instruments (DL-024).

    python scripts/run_extension.py

Needs ``data/bronze/prices/extension/yahoo_adjusted_close_extension.csv`` and a
pipeline run (silver prices and events).  Nothing on or after the hold-out
start is used.  Writes ``results/extension/``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import extension as ext
from sanctions_forecasting.cli.run_reactions import holdout_start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS / "extension")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_extension")
    if not ext.EXTENSION_PRICES.exists():
        raise SystemExit(f"Missing {ext.EXTENSION_PRICES}: download the extension prices first.")

    cutoff = holdout_start()
    ext.register_benchmarks()
    prices = ext.load_prices()
    events = pd.read_csv(config.SILVER_EVENTS_RELEVANT, keep_default_na=False, na_values={"severity": [""]})
    aligned = ext.aligned_events(events, prices, cutoff)
    rows = ext.outcome_rows(aligned, prices, events, cutoff)
    tests, by_asset = ext.run_tests(rows, events)
    earlier = config.RESULTS / "reactions" / "reaction_tests.csv"
    iterations = config.RESULTS / "iterations" / "cumulative_tests.csv"
    earlier_p = (pd.concat([pd.read_csv(iterations)["p_value"], pd.read_csv(earlier)["p_value"]], ignore_index=True)
                 if earlier.exists() and iterations.exists() else None)
    tests = ext.finalize(tests, earlier_p)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(args.output_dir / "extension_tests.csv", index=False)
    by_asset.to_csv(args.output_dir / "extension_by_asset.csv", index=False)
    ext.placebo_alv(prices, cutoff).to_csv(args.output_dir / "extension_volatility_placebo.csv", index=False)
    rows.to_csv(config.GOLD_EVENT_STUDY / "extension_rows.csv", index=False)
    log.info("DL-024: %d tests, %d work (Holm < 0.05).", len(tests), int(tests["works"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
