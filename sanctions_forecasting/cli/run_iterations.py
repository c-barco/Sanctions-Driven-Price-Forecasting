#!/usr/bin/env python
"""Run one pre-registered evaluation iteration (decision log DL-018 onwards).

    python scripts/run_iterations.py --iteration 3

Writes per-row losses to ``data/gold/models/iterations/``, the iteration's
tests to ``results/iterations/itNN_tests.csv`` and rebuilds
``results/iterations/cumulative_tests.csv``: every test of iterations 1..N
(DL-017's H1 and H2 included) with Holm's correction over all of them.  Cells
that are "good" before the leakage check are re-run with the added features
permuted; the outcome is in ``itNN_leakage.csv``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import evaluate as ev
from sanctions_forecasting import experiments as xp
from sanctions_forecasting import iteration_features as itf

log = logging.getLogger("run_iterations")
OUT = config.RESULTS / "iterations"


def iteration_3(data: pd.DataFrame) -> tuple[pd.DataFrame, list[xp.Experiment]]:
    events = pd.read_csv(config.SILVER_EVENTS_RELEVANT)
    data = itf.add_severe_sanction_features(data, events)
    return data, [xp.Experiment(3, "B1/V1 + severe matched sanctions", lambda asset: itf.SEVERE_FEATURES)]


def iteration_4(data: pd.DataFrame) -> tuple[pd.DataFrame, list[xp.Experiment]]:
    data = itf.add_topic_surprise_features(data)
    return data, [xp.Experiment(4, "B1/V1 + topic tone surprise", itf.topic_surprise_features)]


def iteration_5(data: pd.DataFrame) -> tuple[pd.DataFrame, list[xp.Experiment]]:
    from sanctions_forecasting import gpr
    data = itf.add_gpr_features(data, gpr.load_gpr())
    news_and_sanctions = tuple(ev.GDELT_MODEL_FEATURES) + tuple(ev.SANCTION_MODEL_FEATURES)
    return data, [
        xp.Experiment(5, "(a) B1/V1 + GPR", lambda asset: itf.GPR_FEATURES),
        xp.Experiment(5, "(b) B1/V1 + GPR + news and sanctions vs B1/V1 + GPR",
                      lambda asset: news_and_sanctions, controls=lambda asset: itf.GPR_FEATURES),
    ]


def iteration_6(data: pd.DataFrame) -> tuple[pd.DataFrame, list[xp.Experiment]]:
    prices = pd.read_csv(config.SILVER_PRICES, index_col=0, parse_dates=True)
    data = itf.add_trend_features(data, prices)
    news_and_sanctions = tuple(ev.GDELT_MODEL_FEATURES) + tuple(ev.SANCTION_MODEL_FEATURES)
    return data, [
        xp.Experiment(6, "(a) B1/V1 + trend", lambda asset: itf.TREND_FEATURES),
        xp.Experiment(6, "(b) B1/V1 + trend + news and sanctions vs B1/V1 + trend",
                      lambda asset: news_and_sanctions, controls=lambda asset: itf.TREND_FEATURES),
    ]


ITERATIONS = {3: iteration_3, 4: iteration_4, 5: iteration_5, 6: iteration_6}


def earlier_tests() -> pd.DataFrame:
    """Every test of DL-017 (iterations 1 and 2) in the cumulative format."""
    parts = []
    vol_path = config.RESULTS / "volatility_significance.csv"
    if vol_path.exists():
        v = pd.read_csv(vol_path)
        parts.append(pd.DataFrame({
            "iteration": 1, "experiment": "H1 volatility: " + v["spec"] + "/" + v["loss"] + "/" + v["pooling"],
            "asset": v["unit"], "sector": v["sector"], "target": "volatility", "horizon": v["horizon"],
            "model": v["model"], "loss": v["loss"], "n": v["n_dates"], "mean_gain": v["mean_loss_gain"],
            "dm_stat": v["dm_stat"], "p_value": v["p_value"], "candidate_better": v["candidate_better"],
        }))
    for name, path in (("H2 targeted event study (sector pooled)", config.RESULTS / "targeted_event_study.csv"),
                       ("H2 targeted event study (per asset)", config.RESULTS / "targeted_event_study_by_asset.csv")):
        if path.exists():
            t = pd.read_csv(path)
            parts.append(pd.DataFrame({
                "iteration": 2, "experiment": name + ": " + t["subset"] + " " + t["direction"],
                "asset": t["asset"] if "asset" in t else t["sector"], "sector": t["sector"],
                "target": "CAR " + t["window"], "horizon": np.nan, "model": "", "loss": "",
                "n": t["n_clusters"], "mean_gain": t["cluster_mean"], "dm_stat": t["t_stat"],
                "p_value": t["p_value"], "candidate_better": np.nan,
            }))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def cumulative(upto: int) -> pd.DataFrame:
    frames = [earlier_tests()]
    for number in range(3, upto + 1):
        path = OUT / f"it{number:02d}_tests.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    tests = pd.concat([f for f in frames if not f.empty], ignore_index=True, sort=False)
    tests["candidate_better"] = tests["candidate_better"].astype("boolean")
    out = xp.cumulative_holm(tests.assign(candidate_better=tests["candidate_better"].fillna(False).astype(bool)))
    out.loc[out["iteration"] <= 2, "good"] = False  # DL-017 decided on its own families; both null
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iteration", type=int, required=True, choices=sorted(ITERATIONS))
    parser.add_argument("--panel", type=Path, default=config.GOLD_PANEL)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    data = xp.prepare(ev.load_panel(args.panel))
    data, experiments = ITERATIONS[args.iteration](data)
    losses = pd.concat([xp.run_experiment(data, e) for e in experiments], ignore_index=True)
    losses.to_csv(xp.gold_iterations_dir() / f"it{args.iteration:02d}_losses.csv", index=False)
    tests = xp.test_table(losses)
    tests.to_csv(OUT / f"it{args.iteration:02d}_tests.csv", index=False)

    table = cumulative(args.iteration)
    current = table["iteration"] == args.iteration
    candidates = table.loc[current & table["good"]]
    leakage = pd.DataFrame()
    if not candidates.empty:
        by_experiment = {e.name: e for e in experiments}
        leakage = pd.concat([
            xp.leakage_check(data, by_experiment[name], part).assign(experiment=name)
            for name, part in candidates.groupby("experiment")
        ], ignore_index=True)
        failed = leakage.loc[~leakage["passes"], ["experiment", "asset", "target", "horizon"]]
        if not failed.empty:
            key = ["experiment", "asset", "target", "horizon"]
            bad = table[key].merge(failed.assign(_bad=True), on=key, how="left")["_bad"].fillna(False).to_numpy()
            table.loc[bad & current.to_numpy(), "good"] = False
    leakage.to_csv(OUT / f"it{args.iteration:02d}_leakage.csv", index=False)
    table.to_csv(OUT / "cumulative_tests.csv", index=False)

    mine = table.loc[current]
    log.info("Iteration %d: %d tests, %d raw p<0.05 (%d with the candidate better), %d good after cumulative "
             "Holm over %d tests and the leakage check.", args.iteration, len(mine),
             int((mine["p_value"] < 0.05).sum()), int(((mine["p_value"] < 0.05) & mine["candidate_better"]).sum()),
             int(mine["good"].sum()), int(table["p_value"].notna().sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
