"""Pre-registered volatility forecasts (decision log DL-017, H1).

Do sanctions and news help forecast how *risky* an asset is over the next
``h`` sessions?  Every model is fitted on the walk-forward folds, embargo and
purging of :mod:`sanctions_forecasting.evaluate`, with the same forecast-origin
convention: a row dated ``t`` is a forecast made at close ``t``.

Target
    Realised variance over the next ``h`` sessions,
    ``mean(ret[t+1]^2, ..., ret[t+h]^2)``; its square root is the realised
    volatility of DL-017.
Models
    ``V0``  last 22-session variance, no fitting (reference only).
    ``V1``  HAR: variance over the last 1, 5 and 22 sessions (``ret[t]`` is the
            most recent return), Ridge with chronological inner CV.
    ``V2``  V1 + the M1 GDELT features.
    ``V3``  V1 + the M2 sanctions features.
    ``V4``  V1 + both.
Loss
    QLIKE on variance, ``log f + y / f`` (primary), and MSE on variance.

The HAR regressors enter as mean squared returns, i.e. the squares of the
root-mean-square returns named in DL-017: the regression is the standard
HAR-RV form and returns a variance forecast, which QLIKE needs.  Forecasts are
floored at 1 % of the training-window mean variance so QLIKE stays finite.

``spec="log"`` is a robustness check added *after* the pre-registered run
(not part of DL-017): the same models fitted on log variance, with HAR
regressors in logs and Duan's smearing factor from the training residuals.
It cannot forecast a non-positive variance, which the linear form did on a
few dates; it is reported separately and is not used for the decision rule.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sanctions_forecasting import config
from sanctions_forecasting import evaluate as ev

log = logging.getLogger(__name__)

HAR_WINDOWS = {"known_har_d": 1, "known_har_w": 5, "known_har_m": 22}
HAR_FEATURES = tuple(HAR_WINDOWS)
VOL_MODELS = ("V0", "V1", "V2", "V3", "V4")
VOL_LABELS = {
    "V0": "last_22_session_variance",
    "V1": "har",
    "V2": "har_plus_gdelt",
    "V3": "har_plus_sanctions",
    "V4": "har_plus_gdelt_and_sanctions",
}
VOL_BASELINE = "V1"
VOL_CANDIDATES = ("V2", "V3", "V4")
FORECAST_FLOOR_SHARE = 0.01
VOL_SPECS = ("level", "log")
LOSSES = {"qlike": "QLIKE", "sq_error": "MSE on variance"}


def sector_of(asset: str) -> str:
    for sector, assets in config.ASSETS.items():
        if asset in assets:
            return sector
    return "other"


def add_har_columns(data: pd.DataFrame, horizons: Iterable[int] = (1, 5)) -> pd.DataFrame:
    """Add origin-known HAR regressors and forward realised-variance targets.

    ``known_har_*`` on row ``t`` use ``ret[t-k+1..t]`` only; ``rv_fwd{h}`` uses
    ``ret[t+1..t+h]`` only and is NaN unless all ``h`` returns exist.
    """
    out = data.sort_values(["asset", "date"]).copy()
    squared = out["ret"].astype(float) ** 2
    grouped = squared.groupby(out["asset"], sort=False)
    for name, window in HAR_WINDOWS.items():
        out[name] = grouped.transform(lambda s, w=window: s.rolling(w, min_periods=w).mean())
    for horizon in horizons:
        future = pd.concat(
            [grouped.shift(-step) for step in range(1, int(horizon) + 1)], axis=1
        )
        out[f"rv_fwd{horizon}"] = future.mean(axis=1, skipna=False)
    return out


def qlike(actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """QLIKE loss on variance (Patton 2011): ``log f + y / f``."""
    return np.log(forecast) + actual / forecast


def volatility_specs(data: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    gdelt = ev.GDELT_MODEL_FEATURES if all(c in data for c in ev.GDELT_RAW_FEATURES) else ()
    sanctions = tuple(c for c in ev.SANCTION_MODEL_FEATURES if c in data)
    if not gdelt or not sanctions:
        raise ValueError("The panel lacks the GDELT or sanctions features the volatility models need.")
    specs = {
        "V0": (),
        "V1": HAR_FEATURES,
        "V2": HAR_FEATURES + gdelt,
        "V3": HAR_FEATURES + sanctions,
        "V4": HAR_FEATURES + gdelt + sanctions,
    }
    for features in specs.values():
        ev.assert_known_features(features)
    return specs


def _fit_ridge(train: pd.DataFrame, test: pd.DataFrame, features: tuple[str, ...],
               target: str, horizon: int, spec: str = "level", offset: float = 0.0) -> np.ndarray:
    x_train = train[list(features)].to_numpy(dtype=float, copy=True)
    x_test = test[list(features)].to_numpy(dtype=float, copy=True)
    y_train = train[target].to_numpy(dtype=float, copy=True)
    if spec == "log":
        har = [features.index(name) for name in HAR_FEATURES if name in features]
        x_train[:, har] = np.log(x_train[:, har] + offset)
        x_test[:, har] = np.log(x_test[:, har] + offset)
        y_train = np.log(y_train + offset)
    inner_splits = min(4, max(2, len(train) // 80))
    if len(train) >= 40:
        model = make_pipeline(StandardScaler(), RidgeCV(
            alphas=ev.RIDGE_ALPHAS, cv=TimeSeriesSplit(n_splits=inner_splits, gap=max(horizon - 1, 0)),
        ))
    else:
        model = make_pipeline(StandardScaler(), Ridge(alpha=float(ev.RIDGE_ALPHAS[-1])))
    model.fit(x_train, y_train)
    if spec == "log":
        smearing = float(np.mean(np.exp(y_train - model.predict(x_train))))
        return np.exp(model.predict(x_test)) * smearing - offset
    return model.predict(x_test)


@dataclass(frozen=True)
class VolatilityResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    significance: pd.DataFrame


def volatility_predictions(data: pd.DataFrame, folds: list[ev.Fold],
                           horizons: Iterable[int] = (1, 5), spec: str = "level") -> pd.DataFrame:
    """Out-of-sample variance forecasts for V0-V4 on one common sample per fold."""
    specs = volatility_specs(data)
    all_features = sorted({f for features in specs.values() for f in features})
    static = sorted(ev._static_input_features(all_features))
    rows = []
    for asset, asset_data in data.groupby("asset", sort=True):
        asset_data = asset_data.sort_values("date")
        for horizon in horizons:
            target = f"rv_fwd{horizon}"
            target_end = asset_data["date"].shift(-int(horizon))
            for fold in folds:
                fold_data = ev._add_fold_news_surprises(
                    asset_data.loc[asset_data["date"] <= fold.test_dates.max()]
                )
                masked = fold_data["known_news_coverage_masked"].astype(bool)
                clean = fold_data.loc[~masked].dropna(subset=[target, *static, *all_features])
                test = clean.loc[clean["date"].isin(fold.test_dates)]
                train = ev.purge_overlapping_training_rows(
                    clean.loc[clean["date"].isin(fold.train_dates)], target_end, fold.test_dates.min()
                )
                if len(train) < 40 or len(test) < 2:
                    continue
                floor = FORECAST_FLOOR_SHARE * float(train[target].mean())
                offset = floor  # log spec only: keeps log() finite on zero-return days
                actual = test[target].to_numpy(dtype=float)
                for model, features in specs.items():
                    if model == "V0":
                        raw = test["known_har_m"].to_numpy(dtype=float)
                    else:
                        raw = _fit_ridge(train, test, features, target, horizon, spec, offset)
                    forecast = np.maximum(raw, floor)
                    rows.append(pd.DataFrame({
                        "spec": spec, "asset": asset, "sector": sector_of(asset), "horizon": horizon,
                        "fold": fold.number, "date": test["date"].to_numpy(), "model": model,
                        "actual_var": actual, "forecast_var": forecast,
                        "floored": raw < floor,
                    }))
    out = pd.concat(rows, ignore_index=True)
    out["qlike"] = qlike(out["actual_var"].to_numpy(), out["forecast_var"].to_numpy())
    out["sq_error"] = (out["actual_var"] - out["forecast_var"]) ** 2
    return out


def summarize_volatility(predictions: pd.DataFrame) -> pd.DataFrame:
    """Mean losses by asset, horizon and model, plus the change against V1."""
    g = predictions.groupby(["spec", "asset", "sector", "horizon", "model"])
    out = g.agg(
        n=("qlike", "size"), qlike=("qlike", "mean"), mse_var=("sq_error", "mean"),
        mean_actual_var=("actual_var", "mean"), mean_forecast_var=("forecast_var", "mean"),
        share_floored=("floored", "mean"),
    ).reset_index()
    base = out.loc[out["model"] == VOL_BASELINE].set_index(["spec", "asset", "horizon"])
    key = pd.MultiIndex.from_frame(out[["spec", "asset", "horizon"]])
    out["qlike_minus_v1"] = out["qlike"].to_numpy() - base["qlike"].reindex(key).to_numpy()
    out["mse_var_change_vs_v1_pct"] = 100 * (out["mse_var"].to_numpy() / base["mse_var"].reindex(key).to_numpy() - 1)
    out["label"] = out["model"].map(VOL_LABELS)
    return out


def _loss_difference(predictions: pd.DataFrame, candidate: str, loss: str = "qlike") -> pd.DataFrame:
    """Per asset and date: loss(V1) - loss(candidate); positive = candidate better."""
    wide = predictions.pivot_table(
        index=["asset", "sector", "horizon", "date"], columns="model", values=loss
    )
    diff = (wide[VOL_BASELINE] - wide[candidate]).dropna().rename("d").reset_index()
    return diff


def volatility_significance(predictions: pd.DataFrame) -> pd.DataFrame:
    """DL-017 tests: sector-pooled (12, Holm) and per asset (42, Holm), per spec and loss.

    The pre-registered primary family is ``spec="level"``, ``loss="qlike"``,
    sector-pooled; every other family is secondary or post-hoc.
    """
    parts = [
        _significance_one(predictions.loc[predictions["spec"] == spec], loss).assign(spec=spec, loss=loss)
        for spec in predictions["spec"].unique() for loss in LOSSES
    ]
    out = pd.concat(parts, ignore_index=True)
    out["role"] = np.select(
        [(out["spec"] == "level") & (out["loss"] == "qlike") & (out["pooling"] == "sector"),
         out["spec"] == "level"],
        ["primary", "secondary"], default="post_hoc_robustness",
    )
    return out


def _significance_one(predictions: pd.DataFrame, loss: str) -> pd.DataFrame:
    rows = []
    for candidate in VOL_CANDIDATES:
        diff = _loss_difference(predictions, candidate, loss)
        for (sector, horizon), part in diff.groupby(["sector", "horizon"]):
            pooled = part.groupby("date")["d"].mean().sort_index()
            stat, p = ev.diebold_mariano(pooled.to_numpy(), int(horizon))
            rows.append({
                "pooling": "sector", "unit": sector, "sector": sector, "horizon": horizon,
                "model": candidate, "baseline": VOL_BASELINE, "n_dates": len(pooled),
                "mean_loss_gain": float(pooled.mean()), "dm_stat": stat, "p_value": p,
            })
        for (asset, sector, horizon), part in diff.groupby(["asset", "sector", "horizon"]):
            series = part.sort_values("date")["d"]
            stat, p = ev.diebold_mariano(series.to_numpy(), int(horizon))
            rows.append({
                "pooling": "asset", "unit": asset, "sector": sector, "horizon": horizon,
                "model": candidate, "baseline": VOL_BASELINE, "n_dates": len(series),
                "mean_loss_gain": float(series.mean()), "dm_stat": stat, "p_value": p,
            })
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for _, index in out.groupby("pooling").groups.items():
        out.loc[index, "p_holm"] = ev.holm_adjust(out.loc[index, "p_value"])
    out["candidate_better"] = out["mean_loss_gain"] > 0
    out["significant_after_holm"] = out["p_holm"] < 0.05
    return out


def run_volatility(panel: pd.DataFrame, horizons: Iterable[int] = (1, 5), initial_train: int = 504,
                   test_step: int = 21, embargo: int = 5, final_holdout: int = 63) -> VolatilityResult:
    horizons = tuple(int(h) for h in horizons)
    data = add_har_columns(ev.prepare_evaluation_panel(panel), horizons)
    folds = ev.walk_forward_splits(data["date"].unique(), initial_train, test_step, embargo, final_holdout)
    predictions = pd.concat(
        [volatility_predictions(data, folds, horizons, spec) for spec in VOL_SPECS], ignore_index=True
    )
    return VolatilityResult(predictions, summarize_volatility(predictions), volatility_significance(predictions))
