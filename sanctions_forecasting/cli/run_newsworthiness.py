#!/usr/bin/env python
"""What makes a sanction newsworthy? Pre-registered in decision log DL-026.

    python scripts/run_newsworthiness.py

Reads the silver sanctions events and the gold daily news; nothing on or
after the hold-out start is used.  Writes ``results/newsworthiness/``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import newsworthiness as nw
from sanctions_forecasting.cli.run_reactions import holdout_start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS / "newsworthiness")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("run_newsworthiness")

    cutoff = holdout_start()
    events = pd.read_csv(config.SILVER_EVENTS, keep_default_na=False, na_values={"severity": [""], "n_designated": [""]})
    data = nw.build_dataset(events, pd.read_csv(config.GOLD_NEWS), cutoff)
    log.info("%d release dates, %s to %s.", len(data), data.index.min().date(), data.index.max().date())

    pred = nw.out_of_sample(data)
    fit = nw.ols_inference(data)
    tests = nw.primary_tests(data, pred, fit)
    shap_frame, shap_summary = nw.shap_values(data)

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "dataset.csv")
    pred.to_csv(out / "oos_predictions.csv", index=False)
    nw.oos_metrics(pred).to_csv(out / "oos_metrics.csv", index=False)
    tests.to_csv(out / "primary_tests.csv", index=False)
    pd.DataFrame({"coef": fit.params, "se": fit.bse, "p_value": fit.pvalues,
                  "ci_low": fit.conf_int()[0], "ci_high": fit.conf_int()[1]}).to_csv(out / "ols_coefficients.csv")
    shap_summary.to_csv(out / "shap_summary.csv")
    shap_frame.to_csv(out / "shap_values.csv")
    log.info("DL-026: %d primary tests, %d work.", len(tests), int(tests["works"].sum()))

    # DL-027: the same design for energy share, defence share and sanctions tone.
    news = pd.read_csv(config.GOLD_NEWS)
    topics = out / "topics"
    topics.mkdir(exist_ok=True)
    fits, predictions, metrics, shap_rows, coefs = {}, {}, [], [], []
    for outcome in nw.TOPIC_HYPOTHESES:
        topic_data = nw.build_dataset(events, news, cutoff, outcome=outcome)
        predictions[outcome] = nw.out_of_sample(topic_data)
        fits[outcome] = nw.ols_inference(topic_data)
        metrics.append(nw.oos_metrics(predictions[outcome]).assign(outcome=outcome, n_dates=len(topic_data),
                                                                    outcome_sd=topic_data[nw.TARGET].std()))
        shap_rows.append(nw.shap_values(topic_data)[1].assign(outcome=outcome))
        f = fits[outcome]
        coefs.append(pd.DataFrame({"outcome": outcome, "coef": f.params, "se": f.bse, "p_value": f.pvalues}))
        topic_data.to_csv(topics / f"dataset_{outcome}.csv")
    topic_tests = nw.topic_tests(fits, predictions)
    topic_tests.to_csv(topics / "primary_tests.csv", index=False)
    pd.concat(metrics).to_csv(topics / "oos_metrics.csv", index=False)
    pd.concat(shap_rows).to_csv(topics / "shap_summary.csv")
    pd.concat(coefs).to_csv(topics / "ols_coefficients.csv")
    log.info("DL-027: %d primary tests, %d work.", len(topic_tests), int(topic_tests["works"].sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
