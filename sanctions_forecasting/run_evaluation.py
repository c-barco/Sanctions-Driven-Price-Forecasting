#!/usr/bin/env python
"""Run leakage-safe walk-forward evaluation from saved local pipeline data.

Examples
--------

    python sanctions_forecasting/run_evaluation.py
    python sanctions_forecasting/run_evaluation.py --initial-train 504 --test-step 21
    python sanctions_forecasting/run_evaluation.py --final

The default run leaves the final hold-out untouched. ``--final`` evaluates it
after the cross-validation run, writing separate ``split=final`` rows.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

import config
import evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", type=Path, default=config.GOLD_FEATURES / "market_news_sanctions_panel.csv")
    parser.add_argument("--prices", type=Path, default=config.SILVER_PRICES)
    parser.add_argument("--events", type=Path, default=config.SILVER_SANCTIONS / "sanctions_events.csv")
    parser.add_argument("--aligned-events", type=Path, default=config.SILVER_SANCTIONS / "events_aligned.csv")
    parser.add_argument("--output-dir", type=Path, default=config.ROOT / "results")
    parser.add_argument("--initial-train", type=int, default=504, help="initial expanding training window in dates")
    parser.add_argument("--test-step", type=int, default=21, help="OOS dates evaluated per walk-forward fold")
    parser.add_argument("--embargo", type=int, default=5, help="purged dates between each train/test boundary")
    parser.add_argument("--final-holdout", type=int, default=63, help="reserved final OOS dates")
    parser.add_argument("--final", action="store_true", help="evaluate the otherwise untouched final hold-out")
    parser.add_argument("--bootstrap-reps", type=int, default=500, help="moving-block bootstrap repetitions")
    parser.add_argument("--bootstrap-block-size", type=int, default=5, help="moving-block bootstrap length")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true", help="write CSVs without PNG plots")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("evaluation")
    if not args.panel.exists():
        raise SystemExit(f"Saved feature panel not found: {args.panel}. Run run_pipeline.py first.")
    panel = evaluate.load_panel(args.panel)
    result = evaluate.run_walk_forward(
        panel,
        initial_train=args.initial_train,
        test_step=args.test_step,
        embargo=args.embargo,
        final_holdout=args.final_holdout,
        include_final=args.final,
        bootstrap_reps=args.bootstrap_reps,
        bootstrap_block_size=args.bootstrap_block_size,
        random_state=args.seed,
    )
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    result.metrics.to_csv(output / "metrics.csv", index=False)
    result.leakage.to_csv(output / "leakage_checks.csv", index=False)
    result.regime_metrics.to_csv(output / "regime_metrics.csv", index=False)
    significance = evaluate.significance_tests(
        result.predictions,
        bootstrap_reps=args.bootstrap_reps,
        block_size=args.bootstrap_block_size,
        random_state=args.seed,
    )
    significance.to_csv(output / "significance.csv", index=False)
    evaluate.separation_summary(significance).to_csv(output / "separation.csv", index=False)

    if args.prices.exists() and args.events.exists() and args.aligned_events.exists():
        prices = pd.read_csv(args.prices)
        events = pd.read_csv(args.events)
        aligned = pd.read_csv(args.aligned_events)
        cars = evaluate.market_model_event_study(prices, events, aligned)
        event_summary = evaluate.summarize_event_study(cars)
    else:
        log.warning("Skipping event study because one or more saved inputs are missing.")
        event_summary = pd.DataFrame()
    event_summary.to_csv(output / "event_study.csv", index=False)

    plots = []
    if not args.no_plots:
        plots = evaluate.write_plots(result.metrics, result.predictions, output / "plots")
    unavailable = result.metrics.loc[result.metrics.get("status", "") == "unavailable"]
    if not unavailable.empty:
        log.warning("Unavailable models: %s", "; ".join(sorted(set(unavailable["model"]))))
    log.info("Wrote %s", output / "metrics.csv")
    log.info("Wrote %s", output / "significance.csv")
    log.info("Wrote %s (sanctions gain without vs with war news)", output / "separation.csv")
    log.info("Wrote %s", output / "event_study.csv")
    log.info("Wrote %s", output / "leakage_checks.csv")
    log.info("Wrote %s", output / "regime_metrics.csv")
    for plot in plots:
        log.info("Wrote %s", plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
