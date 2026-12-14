#!/usr/bin/env python
"""Run leakage-safe walk-forward evaluation from saved local pipeline data.

Examples
--------

    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --initial-train 504 --test-step 21
    python scripts/run_evaluation.py --final

The default run leaves the final hold-out untouched. ``--final`` evaluates it
after the cross-validation run, writing separate ``split=final`` rows.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import evaluate


def export_event_study(args: argparse.Namespace, output: Path, log: logging.Logger) -> None:
    """Publish the gold event-study summaries unchanged.

    The event study has one implementation (event_study.py, run by
    run_pipeline.py into gold); results/ only publishes its summaries.
    """
    for source, name in ((args.event_study, "event_study.csv"),
                         (args.event_study_robust, "event_study_excl_major.csv")):
        if source.exists():
            pd.read_csv(source).to_csv(output / name, index=False)
        else:
            log.warning("Event-study summary not found at %s; run scripts/run_pipeline.py first.", source)
            if name == "event_study.csv":
                pd.DataFrame().to_csv(output / name, index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", type=Path, default=config.GOLD_PANEL)
    parser.add_argument("--event-study", type=Path, default=config.GOLD_EVENT_STUDY_SUMMARY,
                        help="gold event-study summary written by run_pipeline.py, exported unchanged")
    parser.add_argument("--event-study-robust", type=Path, default=config.GOLD_EVENT_STUDY_SUMMARY_EXCL_MAJOR,
                        help="robustness summary (major releases excluded from estimation), exported unchanged")
    parser.add_argument("--event-study-only", action="store_true",
                        help="only re-export the event-study summaries to the output directory")
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS)
    parser.add_argument("--initial-train", type=int, default=504, help="initial expanding training window in dates")
    parser.add_argument("--test-step", type=int, default=21, help="OOS dates evaluated per walk-forward fold")
    parser.add_argument("--embargo", type=int, default=5, help="purged dates between each train/test boundary")
    parser.add_argument("--final-holdout", type=int, default=63, help="reserved final OOS dates")
    parser.add_argument("--final", action="store_true", help="evaluate the otherwise untouched final hold-out")
    parser.add_argument("--bootstrap-reps", type=int, default=500, help="moving-block bootstrap repetitions")
    parser.add_argument("--bootstrap-block-size", type=int, default=5, help="moving-block bootstrap length")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", choices=evaluate.MODEL_ORDER, default=None,
                        help="evaluate only these models (default: all); rows and folds match the full run")
    parser.add_argument("--no-plots", action="store_true", help="write CSVs without PNG plots")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("evaluation")
    if args.event_study_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        export_event_study(args, args.output_dir, log)
        return 0
    if not args.panel.exists():
        raise SystemExit(f"Saved feature panel not found: {args.panel}. Run scripts/run_pipeline.py first.")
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
        models=args.models,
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

    export_event_study(args, output, log)

    plots = []
    if not args.no_plots:
        plots = evaluate.write_plots(result.metrics, result.predictions, output / "plots")
    unavailable = result.metrics.loc[result.metrics.get("status", "") == "unavailable"]
    if not unavailable.empty:
        log.warning("Unavailable models: %s", "; ".join(sorted(set(unavailable["model"]))))
    log.info("Wrote %s", output / "metrics.csv")
    log.info("Wrote %s", output / "significance.csv")
    log.info("Wrote %s", output / "event_study.csv")
    log.info("Wrote %s", output / "leakage_checks.csv")
    log.info("Wrote %s", output / "regime_metrics.csv")
    for plot in plots:
        log.info("Wrote %s", plot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
