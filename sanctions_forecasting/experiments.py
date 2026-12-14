"""Iterative evaluation experiments (decision log DL-018 onwards).

Each experiment compares a *candidate* model with its own price-only
*baseline* on the walk-forward folds of :mod:`sanctions_forecasting.evaluate`
(504 initial dates, 21-date test blocks, 5-date embargo, final 63 dates never
used), for two targets:

``return``      next-``h``-session return ``fwd{h}``; Ridge on the price lags
                (the B1 model) versus Ridge on price lags + candidate features;
                loss = squared error.
``volatility``  realised variance over the next ``h`` sessions; log-HAR Ridge
                (V1, the specification chosen in DL-017's robustness run)
                versus log-HAR + candidate features; loss = QLIKE.

Both models of a pair are fitted on exactly the same rows.  Every test is a
two-sided Diebold--Mariano test (HAC, Harvey correction) per asset and
horizon on ``loss(baseline) - loss(candidate)``; a positive mean gain means
the candidate is better.  Holm's correction is applied by
:func:`cumulative_holm` over *every* test of every iteration.

Leakage check: the candidate is refitted with its added features permuted
(separately in training and test rows).  A cell passes if the permuted model
shows no significant gain (two-sided DM p >= 0.05 or a non-positive gain).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import evaluate as ev
from sanctions_forecasting import volatility as vol

log = logging.getLogger(__name__)

TARGETS = ("return", "volatility")
LOSS_NAME = {"return": "squared_error", "volatility": "qlike"}


@dataclass(frozen=True)
class Experiment:
    """One candidate-versus-baseline comparison.

    ``added`` and ``controls`` map an asset to its feature columns, so each
    asset can be paired with its own news topics or sanctions.  ``controls``
    enter both models (e.g. the GPR index as a control).
    """

    iteration: int
    name: str
    added: Callable[[str], tuple[str, ...]]
    controls: Callable[[str], tuple[str, ...]] = field(default=lambda asset: ())
    targets: tuple[str, ...] = TARGETS
    horizons: tuple[int, ...] = (1, 5)


def price_features(data: pd.DataFrame) -> tuple[str, ...]:
    return tuple(sorted((c for c in data.columns if ev.PRICE_LAG.fullmatch(str(c))),
                        key=lambda c: int(str(c).removeprefix("ret_lag"))))


def prepare(panel: pd.DataFrame, horizons: Iterable[int] = (1, 5)) -> pd.DataFrame:
    """Evaluation panel with origin-known price lags, HAR regressors and both targets."""
    return vol.add_har_columns(ev.prepare_evaluation_panel(panel), tuple(horizons))


def folds_for(data: pd.DataFrame) -> list[ev.Fold]:
    return ev.walk_forward_splits(data["date"].unique(), 504, 21, 5, 63)


def _target_column(target: str, horizon: int) -> str:
    return f"fwd{horizon}" if target == "return" else f"rv_fwd{horizon}"


def _loss(target: str, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    if target == "return":
        return (actual - forecast) ** 2
    return vol.qlike(actual, forecast)


def _fit(target: str, train: pd.DataFrame, test: pd.DataFrame, features: tuple[str, ...],
         column: str, horizon: int) -> np.ndarray:
    if target == "return":
        return vol._fit_ridge(train, test, features, column, horizon, spec="level")
    floor = vol.FORECAST_FLOOR_SHARE * float(train[column].mean())
    raw = vol._fit_ridge(train, test, features, column, horizon, spec="log", offset=floor)
    return np.maximum(raw, floor)


def _permute(frame: pd.DataFrame, columns: tuple[str, ...], rng: np.random.Generator) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        out[column] = rng.permutation(out[column].to_numpy())
    return out


def run_experiment(data: pd.DataFrame, experiment: Experiment, folds: list[ev.Fold] | None = None,
                   shuffle_added: bool = False, seed: int = 42) -> pd.DataFrame:
    """Out-of-sample losses of baseline and candidate, row by row."""
    folds = folds or folds_for(data)
    rng = np.random.default_rng(seed)
    rows = []
    for asset, asset_data in data.groupby("asset", sort=True):
        asset_data = asset_data.sort_values("date")
        added, controls = tuple(experiment.added(asset)), tuple(experiment.controls(asset))
        if not added:
            continue
        ev.assert_known_features(added + controls)
        for target in experiment.targets:
            base_core = price_features(data) if target == "return" else vol.HAR_FEATURES
            baseline = base_core + controls
            candidate = baseline + added
            for horizon in experiment.horizons:
                column = _target_column(target, horizon)
                target_end = asset_data["date"].shift(-int(horizon))
                for fold in folds:
                    fold_data = ev._add_fold_news_surprises(
                        asset_data.loc[asset_data["date"] <= fold.test_dates.max()]
                    )
                    masked = fold_data["known_news_coverage_masked"].astype(bool)
                    clean = fold_data.loc[~masked].dropna(subset=[column, *candidate])
                    test = clean.loc[clean["date"].isin(fold.test_dates)]
                    train = ev.purge_overlapping_training_rows(
                        clean.loc[clean["date"].isin(fold.train_dates)], target_end, fold.test_dates.min()
                    )
                    if len(train) < 40 or len(test) < 2:
                        continue
                    if shuffle_added:
                        train, test = _permute(train, added, rng), _permute(test, added, rng)
                    actual = test[column].to_numpy(dtype=float)
                    base = _fit(target, train, test, baseline, column, horizon)
                    cand = _fit(target, train, test, candidate, column, horizon)
                    rows.append(pd.DataFrame({
                        "iteration": experiment.iteration, "experiment": experiment.name,
                        "asset": asset, "sector": vol.sector_of(asset), "target": target,
                        "horizon": horizon, "fold": fold.number, "date": test["date"].to_numpy(),
                        "actual": actual, "baseline_forecast": base, "candidate_forecast": cand,
                        "baseline_loss": _loss(target, actual, base),
                        "candidate_loss": _loss(target, actual, cand),
                        "n_added": len(added),
                    }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def test_table(losses: pd.DataFrame) -> pd.DataFrame:
    """One DM test per (experiment, asset, target, horizon)."""
    out = []
    keys = ["iteration", "experiment", "asset", "sector", "target", "horizon"]
    for key, part in losses.groupby(keys, sort=True):
        part = part.sort_values("date")
        gain = (part["baseline_loss"] - part["candidate_loss"]).to_numpy()
        stat, p = ev.diebold_mariano(gain, int(key[-1]))
        base_mean = float(part["baseline_loss"].mean())
        out.append(dict(zip(keys, key)) | {
            "loss": LOSS_NAME[key[4]], "n": len(part), "baseline_loss": base_mean,
            "candidate_loss": float(part["candidate_loss"].mean()), "mean_gain": float(gain.mean()),
            # Relative change in loss; QLIKE is negative, so use the gain itself there.
            "loss_change_pct": (100 * float(gain.mean()) / -base_mean
                                if key[4] == "return" and base_mean else np.nan),
            "dm_stat": stat, "p_value": p,
        })
    table = pd.DataFrame(out)
    table["candidate_better"] = table["mean_gain"] > 0
    return table


def cumulative_holm(tests: pd.DataFrame) -> pd.DataFrame:
    """Holm over every test in ``tests`` (all iterations together)."""
    out = tests.copy()
    out["p_holm_cumulative"] = ev.holm_adjust(out["p_value"])
    out["good"] = out["candidate_better"] & (out["p_holm_cumulative"] < 0.05)
    return out


def leakage_check(data: pd.DataFrame, experiment: Experiment, cells: pd.DataFrame,
                  seed: int = 20_001) -> pd.DataFrame:
    """Permutation check for the given (asset, target, horizon) cells."""
    shuffled = test_table(run_experiment(data, experiment, shuffle_added=True, seed=seed))
    keys = ["asset", "target", "horizon"]
    merged = cells[keys].merge(shuffled[keys + ["mean_gain", "p_value"]], on=keys, how="left")
    merged["passes"] = (merged["p_value"] >= 0.05) | (merged["mean_gain"] <= 0)
    return merged.rename(columns={"mean_gain": "shuffled_gain", "p_value": "shuffled_p"})


def gold_iterations_dir():
    path = config.GOLD_MODELS / "iterations"
    path.mkdir(parents=True, exist_ok=True)
    return path
