"""Leakage-safe walk-forward evaluation for the forecasting panel.

This module reserves a final hold-out period, builds expanding-window folds
with an embargo, and applies exactly the same date folds to every ablation.
Every predictor is "known at the forecast origin", the close of row ``t``,
and every target starts at that close (``fwd1`` is the t -> t+1 return):

* price features ``ret_lag0..ret_lag{L-1}`` are the returns ending at closes
  t, t-1, ...; ``ret_lag0`` is the return realised at the origin close;
* GDELT news columns are used as they appear on row ``t``: the gold panel
  only assigns an article to session ``t`` when it was published before that
  session's close (US 16:00 New York; RHM 17:30 Berlin);
* sanctions columns are shifted one asset session, because OFAC/EU releases
  carry a date but no time of day and may have been published after the
  close of their dated session (``config.AFTER_CLOSE`` is not observable).

Columns that enter a model are prefixed ``known_`` (or are ``ret_lagN``), and
:func:`assert_known_features` rejects anything else.

Three model families answer the research question side by side, each with a
price-only member and a news + sanctions member: Ridge/logistic (B1 vs M1, M2,
M3), histogram gradient boosting (G1 vs G3) and ARIMA vs ARIMAX (A1 vs A3).
B0 is the shared naive benchmark.  All of them use the same folds, embargo,
eligible rows and metrics.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Callable, Iterable
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from sanctions_forecasting import config


log = logging.getLogger(__name__)

MODEL_ORDER = ("B0", "B1", "M1", "M2", "M3", "M4", "G1", "G3", "A1", "A3")
MODEL_LABELS = {
    "B0": "naive",
    "B1": "price_only",
    "M1": "price_plus_gdelt",
    "M2": "price_plus_sanctions",
    "M3": "price_plus_gdelt_and_sanctions",
    "M4": "price_plus_sanctions_and_intensity",
    "G1": "gbm_price_only",
    "G3": "gbm_price_plus_gdelt_and_sanctions",
    "A1": "arima",
    "A3": "arimax_gdelt_and_sanctions",
}
# Each family has a price-only member and a news + sanctions member, so the
# research question is always answered within one model family.
MODEL_FAMILY = {
    "B0": "naive", "B1": "ridge", "M1": "ridge", "M2": "ridge", "M3": "ridge",
    "M4": "ridge", "G1": "gbm", "G3": "gbm", "A1": "arima", "A3": "arima",
}
# Paired significance tests compare each candidate with the price-only model
# of its own family.  Clark--West needs nested linear models, so it is not
# run for the gradient-boosting pair.
SIGNIFICANCE_BASELINE = {"B0": "B1", "M1": "B1", "M2": "B1", "M3": "B1", "M4": "B1", "G3": "G1", "A3": "A1"}
CLARK_WEST_MODELS = {"M1", "M2", "M3", "M4", "A3"}
PRICE_LAG = re.compile(r"ret_lag\d+$")
NEWS_COVERAGE_COLUMNS = {"news_coverage_observed", "news_coverage_masked", "news_coverage_run_days"}
GDELT_RAW_FEATURES = ("known_news_sector_tone", "known_news_sector_count", "known_news_sector_share")
GDELT_DYNAMIC_FEATURES = (
    "known_news_sector_tone_surprise_5", "known_news_sector_tone_surprise_10",
    "known_news_sector_intensity_5", "known_news_sector_intensity_10",
)
GDELT_MODEL_FEATURES = (*GDELT_RAW_FEATURES, *GDELT_DYNAMIC_FEATURES)
SANCTION_MODEL_FEATURES = (
    "known_ev_targeted_n", "known_ev_tightening", "known_ev_easing",
    "known_ev_targeted_3d", "known_ev_targeted_5d",
    "known_ev_tightening_3d", "known_ev_tightening_5d", "known_ev_tightening_3d_decay", "known_ev_tightening_5d_decay",
    "known_ev_easing_3d", "known_ev_easing_5d", "known_ev_easing_3d_decay", "known_ev_easing_5d_decay",
    "known_ev_days_since_tightening",
)
# Severity-weighted and measure-specific history (features_models.INTENSITY_COLS).
INTENSITY_MODEL_FEATURES = (
    "known_ev_severity_5d", "known_ev_severity_20d", "known_ev_major_20d", "known_ev_days_since_major",
    "known_ev_log_designated_5d", "known_ev_trade_measure_5d",
)
RIDGE_ALPHAS = np.logspace(-2, 5, 12)
# Fixed, deliberately conservative settings: shallow trees, large leaves and
# no early stopping (sklearn's early stopping uses a random, not
# chronological, validation split).  Trees need no feature scaling.
GBM_PARAMS = dict(
    learning_rate=0.05, max_iter=150, max_depth=3, min_samples_leaf=40,
    l2_regularization=1.0, early_stopping=False, random_state=0,
)
# ARIMAX is estimated by unpenalised maximum likelihood, so it receives a
# compact, low-collinearity subset of the M3 predictors: news level, news
# shock and news attention, plus the decayed tightening and easing history.
ARIMAX_EXOG_FEATURES = (
    "known_news_sector_tone", "known_news_sector_tone_surprise_5", "known_news_sector_share",
    "known_ev_tightening_5d_decay", "known_ev_easing_5d_decay",
)
# (p, 0, q) on returns: d = 0 because daily returns are already stationary.
ARIMA_ORDERS = tuple((p, 0, q) for p in range(3) for q in range(3))
ARIMA_SCALE = 100.0  # fit on percent returns; the likelihood is better conditioned


@dataclass(frozen=True)
class Fold:
    """A date-level expanding-window split shared by every model."""

    number: int
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    is_final: bool = False


@dataclass(frozen=True)
class ModelSpec:
    """Feature contract and availability for one requested ablation."""

    name: str
    features: tuple[str, ...]
    available: bool
    note: str = ""
    family: str = "ridge"


@dataclass
class EvaluationResult:
    """Tables returned by :func:`run_walk_forward`."""

    metrics: pd.DataFrame
    predictions: pd.DataFrame
    leakage: pd.DataFrame
    regime_metrics: pd.DataFrame
    splits: list[Fold]


def _normalise_date_column(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a normalised ``date`` column from common CSV layouts."""
    out = data.copy()
    candidates = ("date", "Date", "datetime", "Datetime", "Unnamed: 0")
    date_column = next((column for column in candidates if column in out.columns), None)
    if date_column is None:
        if isinstance(out.index, pd.DatetimeIndex):
            out = out.reset_index()
            out = out.rename(columns={out.columns[0]: "date"})
        else:
            raise ValueError("Evaluation panel needs a date column or DatetimeIndex.")
    elif date_column != "date":
        out = out.rename(columns={date_column: "date"})
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    return out.loc[out["date"].notna()].copy()


def load_panel(path: str | Path) -> pd.DataFrame:
    """Load a saved gold panel, accepting its ``Date`` CSV index column."""
    return _normalise_date_column(pd.read_csv(Path(path)))


def _as_bool(values: pd.Series) -> pd.Series:
    """Normalise a saved CSV's boolean coverage flag without turning NaN into true."""
    numeric = pd.to_numeric(values, errors="coerce")
    text = values.astype("string").str.strip().str.lower()
    return numeric.eq(1) | text.isin({"true", "yes", "y"})


def prepare_evaluation_panel(panel: pd.DataFrame, max_lags: int | None = None) -> pd.DataFrame:
    """Normalise a panel and conservatively lag every non-price predictor."""
    data = _normalise_date_column(panel)
    missing = sorted({"asset", "ret"} - set(data.columns))
    if missing:
        raise ValueError(f"Evaluation panel is missing required columns: {', '.join(missing)}")
    data = data.sort_values(["asset", "date"]).reset_index(drop=True)
    data["ret"] = pd.to_numeric(data["ret"], errors="coerce")
    configured_lags = [
        int(match.group(0).removeprefix("ret_lag"))
        for column in data.columns if (match := PRICE_LAG.fullmatch(str(column)))
    ]
    lag_count = max_lags or max(configured_lags, default=config.LAGS)
    # The gold panel's own ret_lag1..L start one session before the origin;
    # rebuild them so ret_lag0 (the origin-day return) is included.
    data = data.drop(columns=[column for column in data.columns if PRICE_LAG.fullmatch(str(column))])
    for lag in range(lag_count):
        data[f"ret_lag{lag}"] = data.groupby("asset", sort=False)["ret"].shift(lag)

    news_raw = [
        column for column in data.columns
        if (column in {"sent", "sent_roll3"} or str(column).startswith("news_"))
        and str(column) not in NEWS_COVERAGE_COLUMNS
    ]
    sanction_raw = [column for column in data.columns if str(column).startswith("ev_")]
    if "news_coverage_masked" in data:
        data["news_coverage_masked"] = _as_bool(data["news_coverage_masked"])
        data["known_news_coverage_masked"] = data["news_coverage_masked"].astype(bool)
    else:
        data["known_news_coverage_masked"] = False
    known_columns: dict[str, pd.Series] = {}
    for column in dict.fromkeys(news_raw):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        # News on row t was published before close t (see module docstring).
        # A source-coverage gap stays NaN and is removed before fitting rather
        # than imputed as zero.
        known_columns[f"known_{column}"] = data[column]
    for column in dict.fromkeys(sanction_raw):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        # Release time is unknown, so an event dated t is only usable at t+1.
        known_columns[f"known_{column}"] = data.groupby("asset", sort=False)[column].shift(1).fillna(0.0)
    if known_columns:
        # Add the derived block in one operation: the daily panel contains
        # many GDELT diagnostics, and repeated insertion leaves pandas with a
        # fragmented frame (a performance warning, not a modelling change).
        data = pd.concat([data, pd.DataFrame(known_columns, index=data.index)], axis=1)
    for target in ("fwd1", "fwd5"):
        if target in data:
            data[target] = pd.to_numeric(data[target], errors="coerce")
    return data.sort_values(["asset", "date"]).reset_index(drop=True)


def assert_known_features(features: Iterable[str]) -> None:
    """Reject target/future or unprepared fields before fitting any model."""
    invalid = [
        str(column) for column in features
        if not PRICE_LAG.fullmatch(str(column)) and not str(column).startswith("known_")
    ]
    if invalid:
        future = [column for column in invalid if column.startswith("fwd") or column in {"ret", "target"}]
        detail = "target/future" if future else "unprepared (not lagged to the forecast origin)"
        raise ValueError(
            f"All evaluation features must be known at the forecast origin (lagged); {detail} feature(s) found: "
            + ", ".join(invalid)
        )


def _statsmodels_available() -> bool:
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: F401
    except ImportError:
        return False
    return True


def model_specs(panel: pd.DataFrame) -> dict[str, ModelSpec]:
    """Build the Ridge (B/M), gradient-boosting (G) and ARIMA (A) ablation suite.

    In every family the ``1`` model is price only and the ``3`` model adds
    GDELT V2Tone and sanctions; B0 is the shared naive benchmark.  M4 adds
    sanctions-intensity features to M2.
    """
    price = tuple(sorted(
        (column for column in panel.columns if PRICE_LAG.fullmatch(str(column))),
        key=lambda column: int(str(column).removeprefix("ret_lag")),
    ))
    gdelt_available = all(column in panel.columns for column in GDELT_RAW_FEATURES)
    gdelt = GDELT_MODEL_FEATURES if gdelt_available else ()
    sanctions = tuple(column for column in SANCTION_MODEL_FEATURES if column in panel.columns)
    arimax_news = tuple(column for column in ARIMAX_EXOG_FEATURES if column in gdelt)
    arimax_sanctions = tuple(column for column in ARIMAX_EXOG_FEATURES if column in sanctions)
    statsmodels_ok = _statsmodels_available()
    intensity = tuple(column for column in INTENSITY_MODEL_FEATURES if column in panel.columns)

    def spec(name: str, features: tuple[str, ...], required: tuple[tuple[str, tuple[str, ...]], ...]) -> ModelSpec:
        missing = [label for label, columns in required if not columns]
        note = "" if not missing else "Missing " + ", ".join(missing) + " features."
        available = not missing
        if MODEL_FAMILY[name] == "arima" and not statsmodels_ok:
            available, note = False, (note + " " if note else "") + "statsmodels is not installed."
        return ModelSpec(name, features, available, note, MODEL_FAMILY[name])

    full = (("price lag", price), ("GDELT", gdelt), ("sanctions", sanctions))
    specs = {
        "B0": ModelSpec("B0", (), True, family="naive"),
        "B1": spec("B1", price, (("price lag", price),)),
        "M1": spec("M1", price + gdelt, (("price lag", price), ("GDELT", gdelt))),
        "M2": spec("M2", price + sanctions, (("price lag", price), ("sanctions", sanctions))),
        "M3": spec("M3", price + gdelt + sanctions, full),
        "G1": spec("G1", price, (("price lag", price),)),
        "G3": spec("G3", price + gdelt + sanctions, full),
        # ARIMA models the return series itself, so it takes no lag columns.
        "A1": spec("A1", (), ()),
        "A3": spec("A3", arimax_news + arimax_sanctions, (
            ("GDELT", arimax_news), ("sanctions", arimax_sanctions),
        )),
        "M4": spec("M4", price + sanctions + intensity, (
            ("price lag", price), ("sanctions", sanctions), ("sanctions intensity", intensity),
        )),
    }
    for item in specs.values():
        assert_known_features(item.features)
    return specs


def walk_forward_splits(dates: Iterable, initial_train: int, test_step: int,
                        embargo: int = 5, final_holdout: int = 63,
                        include_final: bool = False) -> list[Fold]:
    """Create expanding date folds and reserve the final hold-out by default."""
    raw = pd.to_datetime(pd.Index(dates), errors="coerce")
    index = pd.DatetimeIndex(raw[~pd.isna(raw)]).unique().sort_values()
    if initial_train < 2 or test_step < 1 or embargo < 0 or final_holdout < 0:
        raise ValueError("initial_train >= 2, test_step >= 1, embargo/final_holdout >= 0 are required.")
    if len(index) <= initial_train + embargo:
        raise ValueError("Not enough dates for the requested initial training window and embargo.")
    cv_end = len(index) - final_holdout if final_holdout else len(index)
    if cv_end <= initial_train + embargo:
        raise ValueError("Final hold-out leaves no dates for walk-forward evaluation.")

    folds: list[Fold] = []
    train_end, number = initial_train, 0
    while train_end + embargo < cv_end:
        test_start = train_end + embargo
        test_end = min(test_start + test_step, cv_end)
        if test_start >= test_end:
            break
        folds.append(Fold(number, index[:train_end], index[test_start:test_end]))
        number += 1
        train_end = test_end
    if not folds:
        raise ValueError("No walk-forward folds could be produced with these settings.")
    if include_final and final_holdout:
        final_train_end = cv_end - embargo
        if final_train_end < 2:
            raise ValueError("Not enough pre-hold-out dates after the embargo.")
        folds.append(Fold(number, index[:final_train_end], index[cv_end:], is_final=True))
    return folds


def _fit_predictions(train: pd.DataFrame, test: pd.DataFrame, target: str, spec: ModelSpec,
                     rng: np.random.Generator, shuffle_labels: bool = False,
                     shuffle_features: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit regression/classification models for one fold and return OOS predictions."""
    y_train = train[target].to_numpy(dtype=float)
    train_direction = (y_train > 0).astype(int)
    baseline_probability = float(train_direction.mean())
    majority = int(baseline_probability >= 0.5)
    if spec.name == "B0":
        return (
            np.zeros(len(test), dtype=float),
            np.full(len(test), baseline_probability, dtype=float),
            np.full(len(test), majority, dtype=int),
        )

    features = list(spec.features)
    x_train = train[features].to_numpy(dtype=float, copy=True)
    x_test = test[features].to_numpy(dtype=float, copy=True)
    y_regression, y_classification = y_train.copy(), train_direction.copy()
    if shuffle_labels:
        y_regression = rng.permutation(y_regression)
        y_classification = rng.permutation(y_classification)
    if shuffle_features:
        for column in range(x_train.shape[1]):
            x_train[:, column] = rng.permutation(x_train[:, column])
            x_test[:, column] = rng.permutation(x_test[:, column])

    if spec.family == "gbm":
        regressor = HistGradientBoostingRegressor(**GBM_PARAMS)
        classifier = HistGradientBoostingClassifier(**GBM_PARAMS)
    else:
        # Alpha is selected only inside the outer expanding training window,
        # using chronological inner folds. This gives weak/high-dimensional
        # news inputs a strong shrinkage path without exposing outer-test returns.
        inner_splits = min(4, max(2, len(train) // 80))
        # An h-session target overlaps the next h-1 rows, so the inner
        # validation blocks skip that many rows after each inner training window.
        horizon = int(target.removeprefix("fwd")) if target.removeprefix("fwd").isdigit() else 1
        if len(train) >= 40 and inner_splits >= 2:
            regressor = make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=RIDGE_ALPHAS, cv=TimeSeriesSplit(n_splits=inner_splits, gap=max(horizon - 1, 0))),
            )
        else:
            regressor = make_pipeline(StandardScaler(), Ridge(alpha=float(RIDGE_ALPHAS[-1])))
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000, random_state=0))
    # On a few hundred rows OpenMP thread start-up dominates gradient boosting:
    # one thread was 20-70x faster than all cores on a 22-core machine.
    # (threadpoolctl is a scikit-learn dependency.)
    threads = threadpool_limits(limits=1, user_api="openmp") if spec.family == "gbm" else nullcontext()
    with threads:
        regressor.fit(x_train, y_regression)
        return_prediction = regressor.predict(x_test)
        if np.unique(y_classification).size < 2:
            probability = np.full(len(test), float(y_classification[0]), dtype=float)
            direction = np.full(len(test), int(y_classification[0]), dtype=int)
        else:
            classifier.fit(x_train, y_classification)
            probability = classifier.predict_proba(x_test)[:, 1]
            direction = (probability >= 0.5).astype(int)
    return return_prediction, probability, direction


def _add_fold_news_surprises(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal sector-tone surprises from data available at each forecast origin.

    The caller invokes this separately for each outer fold and only passes rows
    through that fold's last test date.  ``known_news_sector_tone`` is the news
    available by the origin close; the baseline is shifted one session, so a
    surprise compares today's tone with strictly earlier observations.
    """
    out = frame.sort_values("date").copy()
    tone_name, count_name = "known_news_sector_tone", "known_news_sector_count"
    if tone_name not in out or count_name not in out:
        return out
    tone = pd.to_numeric(out[tone_name], errors="coerce")
    count = pd.to_numeric(out[count_name], errors="coerce")
    for window in (5, 10):
        baseline = tone.shift(1).rolling(window, min_periods=window).mean()
        surprise = tone - baseline
        out[f"known_news_sector_tone_surprise_{window}"] = surprise
        out[f"known_news_sector_intensity_{window}"] = surprise * np.log1p(count)
    return out


def purge_overlapping_training_rows(train: pd.DataFrame, target_end: pd.Series,
                                    test_start: pd.Timestamp) -> pd.DataFrame:
    """Drop training rows whose target is still being realised at ``test_start``.

    The date-level embargo counts union-calendar dates; an asset's h-session
    target can span more of them around its own holidays. Purging on each
    row's own target end date keeps every training label strictly earlier
    than the first test date.
    """
    ends = pd.to_datetime(target_end.reindex(train.index))
    return train.loc[ends.notna() & (ends < pd.Timestamp(test_start))]


def _static_input_features(features: Iterable[str]) -> set[str]:
    """Return saved-panel columns required before fold-local news engineering."""
    dynamic = set(GDELT_DYNAMIC_FEATURES)
    return {feature for feature in features if feature not in dynamic}


# --------------------------------------------------------------------------
# ARIMA / ARIMAX
# --------------------------------------------------------------------------
# The series is indexed by forecast origin: y[t] = fwd1[t], the t -> t+1
# return, and the ARIMAX regressors on row t are the features known at
# close t.  The one-step prediction of y[t] therefore conditions only on
# y[<t] (returns up to close t) and row-t features: the same information
# set as every other model.  Parameters are estimated on the fold's training
# rows only and then held fixed while the Kalman filter runs through the
# embargo and test rows, using returns as they become known.

def _fit_sarimax(endog: np.ndarray, exog: np.ndarray | None, order: tuple[int, int, int]):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        # Near-white-noise returns routinely trigger convergence and
        # starting-value warnings; the fitted AIC/likelihood is still valid.
        warnings.simplefilter("ignore")
        return SARIMAX(endog, exog=exog, order=order, trend="c").fit(disp=False, maxiter=200)


def select_arma_order(endog: np.ndarray) -> tuple[int, int, int]:
    """Lowest-AIC (p, 0, q) over ``ARIMA_ORDERS`` for one training series."""
    best, best_aic = (0, 0, 0), np.inf
    for order in ARIMA_ORDERS:
        try:
            aic = float(_fit_sarimax(endog, None, order).aic)
        except Exception:  # an order that cannot be estimated is simply skipped
            continue
        if np.isfinite(aic) and aic < best_aic:
            best, best_aic = order, aic
    return best


def _arima_training_endog(fold_data: pd.DataFrame, train_mask: np.ndarray, rng: np.random.Generator,
                          shuffle_labels: bool) -> np.ndarray:
    """Scaled training series, NaN outside the fold's eligible training rows."""
    returns = fold_data["fwd1"].to_numpy(dtype=float) * ARIMA_SCALE
    positions = np.flatnonzero(train_mask)
    endog = np.full(positions[-1] + 1, np.nan)
    endog[positions] = rng.permutation(returns[positions]) if shuffle_labels else returns[positions]
    return endog


def arima_path_means(fold_data: pd.DataFrame, train_mask: np.ndarray, exog_columns: Iterable[str],
                     order: tuple[int, int, int], max_horizon: int, rng: np.random.Generator,
                     shuffle_labels: bool = False, shuffle_features: bool = False) -> pd.DataFrame:
    """Per-origin expected daily returns for steps 1..``max_horizon`` and the one-step s.d.

    ``fold_data`` is one asset's contiguous rows up to the fold's last test
    date; ``train_mask`` marks the rows used for estimation.  Missing values
    in the series (excluded rows) are skipped by the Kalman filter.  For steps
    beyond the first, the regressors are held at their origin values: later
    news and sanctions are not known at the origin.
    """
    returns = fold_data["fwd1"].to_numpy(dtype=float) * ARIMA_SCALE
    train_positions = np.flatnonzero(train_mask)
    endog_fit = _arima_training_endog(fold_data, train_mask, rng, shuffle_labels)
    n = len(fold_data)

    exog = None
    columns = list(exog_columns)
    if columns:
        raw = fold_data[columns].to_numpy(dtype=float)
        mean = np.nanmean(raw[train_positions], axis=0)
        std = np.nanstd(raw[train_positions], axis=0)
        keep = np.isfinite(std) & (std > 1e-12)  # e.g. no targeted sanction in the window yet
        if keep.any():
            # Rows with missing regressors are never estimation or test rows;
            # in the filter pass they take the training mean.
            exog = np.nan_to_num((raw[:, keep] - mean[keep]) / std[keep], nan=0.0)
            if shuffle_features:
                test_positions = np.setdiff1d(np.arange(n), train_positions)
                for column in range(exog.shape[1]):
                    exog[train_positions, column] = rng.permutation(exog[train_positions, column])
                    exog[test_positions, column] = rng.permutation(exog[test_positions, column])
    # Under the shuffled-feature check the conditioning history is noise too.
    history = rng.permutation(returns) if shuffle_features else returns

    try:
        fitted = _fit_sarimax(endog_fit, None if exog is None else exog[:len(endog_fit)], order)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            filtered = fitted.apply(history, exog=exog).filter_results
        state = filtered.predicted_state[:, :n]  # E[state_t | y_<t]
        design = filtered.design[..., 0]
        transition = filtered.transition[..., 0]
        state_intercept = filtered.state_intercept
        obs_intercept = filtered.obs_intercept[0]  # trend/regression term on row t
        means = np.empty((max_horizon, n))
        for step in range(max_horizon):
            if step:
                state = transition @ state + (state_intercept if state_intercept.shape[-1] > 1 else state_intercept[:, [0]])
            means[step] = (design @ state)[0] + obs_intercept
        sigma = np.sqrt(np.maximum(filtered.forecasts_error_cov[0, 0, :n], 0.0))
        if not (np.isfinite(means).all() and np.isfinite(sigma).all()):
            raise ValueError("non-finite ARIMA forecast")
    except Exception as error:
        log.warning("ARIMA%s fit failed (%s); using the training mean for this fold.", order, error)
        means = np.full((max_horizon, n), np.nanmean(endog_fit))
        sigma = np.full(n, np.nanstd(endog_fit))
    out = pd.DataFrame(
        {f"step{step + 1}": means[step] / ARIMA_SCALE for step in range(max_horizon)}, index=fold_data.index
    )
    out["sigma"] = sigma / ARIMA_SCALE
    return out


def _arima_horizon_predictions(paths: pd.DataFrame, index: pd.Index,
                               horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compound daily step means into the h-session simple return and its direction."""
    rows = paths.loc[index]
    steps = rows[[f"step{step}" for step in range(1, int(horizon) + 1)]].to_numpy(dtype=float)
    prediction = np.prod(1.0 + steps, axis=1) - 1.0
    # Gaussian forecast: P(return > 0).  sqrt(h) scaling ignores the small
    # serial correlation of the step errors; the rank-based AUC is unaffected.
    scale = rows["sigma"].to_numpy(dtype=float) * np.sqrt(int(horizon))
    with np.errstate(divide="ignore", invalid="ignore"):
        probability = np.where(scale > 0, stats.norm.cdf(prediction / scale), 0.5 + 0.5 * np.sign(prediction))
    return prediction, probability, (probability >= 0.5).astype(int)


def _prediction_rows(data: pd.DataFrame, folds: list[Fold], specs: dict[str, ModelSpec],
                     horizons: Iterable[int], random_state: int, shuffle_labels: bool = False,
                     shuffle_features: bool = False, models: Iterable[str] | None = None) -> pd.DataFrame:
    """Generate aligned OOS predictions for every available model."""
    rng = np.random.default_rng(random_state)
    requested = tuple(models or MODEL_ORDER)
    available = [item for name, item in specs.items() if name in requested and item.available]
    # The common sample is defined by every available model, requested or
    # not, so a subset run scores exactly the rows of the full run.
    all_features = sorted({feature for item in specs.values() if item.available for feature in item.features})
    static_features = sorted(_static_input_features(all_features))
    horizons = tuple(int(horizon) for horizon in horizons)
    max_horizon = max(horizons, default=1)
    rows: list[dict] = []
    for asset, asset_data in data.groupby("asset", sort=True):
        asset_data = asset_data.sort_values("date").copy()
        # ARIMA is fitted to the daily return series, so one fit per fold
        # serves every horizon; its order is chosen once per asset on the
        # first fold's training rows (which precede every test date).
        arima_paths: dict[tuple[int, str], pd.DataFrame] = {}
        arima_order: tuple[int, int, int] | None = None
        next_day = asset_data["date"].shift(-1)
        for horizon in horizons:
            # Date on which each row's h-session target is fully realised.
            target_end = asset_data["date"].shift(-int(horizon))
            target = f"fwd{horizon}"
            if target not in asset_data:
                continue
            for fold in folds:
                # Fold-local surprise computation deliberately stops at the
                # final test date, preventing later outer-test observations
                # from contributing to a trailing baseline.
                fold_data = _add_fold_news_surprises(
                    asset_data.loc[asset_data["date"] <= fold.test_dates.max()]
                )
                coverage_gap = fold_data["known_news_coverage_masked"].astype(bool) \
                    if "known_news_coverage_masked" in fold_data else pd.Series(False, index=fold_data.index)
                # Keep a common sample for all active models for paired tests,
                # while never treating a masked source outage as zero news.
                clean = fold_data.loc[~coverage_gap].dropna(subset=[target, *static_features, *all_features]).copy()
                test = clean.loc[clean["date"].isin(fold.test_dates)]
                train = purge_overlapping_training_rows(
                    clean.loc[clean["date"].isin(fold.train_dates)], target_end, fold.test_dates.min()
                )
                if len(train) < 20 or len(test) < 2:
                    continue
                historical_mean = float(train[target].mean())
                actual = test[target].to_numpy(dtype=float)
                actual_direction = (actual > 0).astype(int)
                # Regime reporting reflects every included sanctions release.
                # M2 remains asset-targeted because this field is not part of
                # ``SANCTION_MODEL_FEATURES``.
                event_source = test["known_ev_sanctions_event_5d"] if "known_ev_sanctions_event_5d" in test else pd.Series(0.0, index=test.index)
                event_week = pd.to_numeric(event_source, errors="coerce").fillna(0).gt(0)
                for item in available:
                    if item.family == "arima":
                        key = (fold.number, item.name)
                        if key not in arima_paths:
                            # Same eligible rows as the other models, purged
                            # for the one-session target ARIMA is fitted to.
                            eligible = (
                                ~coverage_gap
                                & fold_data[[*static_features, *all_features, "fwd1"]].notna().all(axis=1)
                                & fold_data["date"].isin(fold.train_dates)
                                & (next_day.reindex(fold_data.index) < fold.test_dates.min())
                            ).to_numpy()
                            if arima_order is None:
                                arima_order = select_arma_order(
                                    _arima_training_endog(fold_data, eligible, rng, shuffle_labels)
                                )
                                log.info("%s: ARIMA order %s selected by AIC on the first training window.",
                                         asset, arima_order)
                            arima_paths[key] = arima_path_means(
                                fold_data, eligible, item.features, arima_order, max_horizon, rng,
                                shuffle_labels, shuffle_features,
                            )
                        prediction, probability, direction = _arima_horizon_predictions(
                            arima_paths[key], test.index, horizon
                        )
                    else:
                        prediction, probability, direction = _fit_predictions(
                            train, test, target, item, rng, shuffle_labels, shuffle_features
                        )
                    for position, date in enumerate(test["date"]):
                        rows.append({
                            "asset": asset,
                            "horizon": int(horizon),
                            "model": item.name,
                            "model_label": MODEL_LABELS[item.name],
                            "date": date,
                            "fold": fold.number,
                            "split": "final" if fold.is_final else "cv",
                            "actual_return": actual[position],
                            "actual_direction": actual_direction[position],
                            "pred_return": prediction[position],
                            "pred_probability": probability[position],
                            "pred_direction": direction[position],
                            "historical_mean": historical_mean,
                            "regime": "sanctions_event_week" if event_week.iloc[position] else "non_event_week",
                        })
    return pd.DataFrame(rows)


def block_bootstrap_ci(values: np.ndarray | pd.DataFrame | pd.Series,
                       statistic: Callable[[np.ndarray], float], block_size: int = 5,
                       repetitions: int = 500, random_state: int = 0,
                       confidence: float = 0.95) -> tuple[float, float]:
    """Circular moving-block bootstrap confidence interval along axis zero."""
    data = np.asarray(values)
    if len(data) < 2 or repetitions < 1:
        return np.nan, np.nan
    rng = np.random.default_rng(random_state)
    block_size = max(1, min(int(block_size), len(data)))
    samples = []
    for _ in range(int(repetitions)):
        indices: list[int] = []
        while len(indices) < len(data):
            start = int(rng.integers(0, len(data)))
            indices.extend((start + offset) % len(data) for offset in range(block_size))
        samples.append(float(statistic(data[np.asarray(indices[:len(data)])])))
    alpha = (1 - confidence) / 2
    return float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha))


def _safe_auc(actual: np.ndarray, probability: np.ndarray) -> float:
    return float(roc_auc_score(actual, probability)) if np.unique(actual).size == 2 else np.nan


def _safe_balanced_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(balanced_accuracy_score(actual, predicted)) if np.unique(actual).size == 2 else np.nan


def _safe_mcc(actual: np.ndarray, predicted: np.ndarray) -> float:
    if np.unique(actual).size < 2 or np.unique(predicted).size < 2:
        return 0.0
    return float(matthews_corrcoef(actual, predicted))


def summarize_metrics(predictions: pd.DataFrame, bootstrap_reps: int = 500,
                      block_size: int = 5, random_state: int = 0) -> pd.DataFrame:
    """Aggregate aligned OOS predictions into requested model metrics."""
    if predictions.empty:
        return pd.DataFrame()
    rows = []
    grouped = predictions.groupby(["asset", "horizon", "model", "model_label", "split"], sort=True)
    for sequence, (keys, frame) in enumerate(grouped):
        frame = frame.sort_values("date")
        actual = frame["actual_return"].to_numpy(dtype=float)
        predicted = frame["pred_return"].to_numpy(dtype=float)
        actual_direction = frame["actual_direction"].to_numpy(dtype=int)
        predicted_direction = frame["pred_direction"].to_numpy(dtype=int)
        probability = frame["pred_probability"].to_numpy(dtype=float)
        historical_mean = frame["historical_mean"].to_numpy(dtype=float)
        correct = (actual_direction == predicted_direction).astype(float)
        squared_error = (actual - predicted) ** 2
        baseline_squared_error = (actual - historical_mean) ** 2
        absolute_error = np.abs(actual - predicted)
        denominator = float(baseline_squared_error.sum())
        seed = random_state + sequence * 17
        direction_ci = block_bootstrap_ci(correct, np.mean, block_size, bootstrap_reps, seed)
        rmse_ci = block_bootstrap_ci(
            squared_error, lambda sample: np.sqrt(np.mean(sample)), block_size, bootstrap_reps, seed + 1
        )
        mae_ci = block_bootstrap_ci(absolute_error, np.mean, block_size, bootstrap_reps, seed + 2)
        r2_ci = block_bootstrap_ci(
            np.column_stack([squared_error, baseline_squared_error]),
            lambda sample: 1 - np.sum(sample[:, 0]) / np.sum(sample[:, 1]) if np.sum(sample[:, 1]) else np.nan,
            block_size, bootstrap_reps, seed + 3,
        )
        asset, horizon, model, model_label, split = keys
        oos_r2 = float(1 - squared_error.sum() / denominator) if denominator else np.nan
        rows.append({
            "asset": asset,
            "horizon": horizon,
            "model": model,
            "model_label": model_label,
            "split": split,
            "status": "ok",
            "note": "",
            "n_oos": int(len(frame)),
            "n_folds": int(frame["fold"].nunique()),
            "directional_accuracy": float(correct.mean()),
            "balanced_accuracy": _safe_balanced_accuracy(actual_direction, predicted_direction),
            "mcc": _safe_mcc(actual_direction, predicted_direction),
            "roc_auc": _safe_auc(actual_direction, probability),
            "majority_class_rate": float(max(actual_direction.mean(), 1 - actual_direction.mean())),
            "rmse": float(np.sqrt(np.mean(squared_error))),
            "mae": float(absolute_error.mean()),
            "oos_r2": oos_r2,
            "oos_r2_historical_mean": oos_r2,
            "directional_accuracy_ci_low": direction_ci[0],
            "directional_accuracy_ci_high": direction_ci[1],
            "rmse_ci_low": rmse_ci[0],
            "rmse_ci_high": rmse_ci[1],
            "mae_ci_low": mae_ci[0],
            "mae_ci_high": mae_ci[1],
            "oos_r2_ci_low": r2_ci[0],
            "oos_r2_ci_high": r2_ci[1],
        })
    return pd.DataFrame(rows)


def _unavailable_metric_rows(data: pd.DataFrame, specs: dict[str, ModelSpec], horizons: Iterable[int]) -> pd.DataFrame:
    rows = []
    for asset in sorted(data["asset"].dropna().unique()):
        for horizon in horizons:
            for name in MODEL_ORDER:
                item = specs.get(name)
                if item is not None and not item.available:
                    rows.append({
                        "asset": asset,
                        "horizon": int(horizon),
                        "model": name,
                        "model_label": MODEL_LABELS[name],
                        "split": "cv",
                        "status": "unavailable",
                        "note": item.note,
                    })
    return pd.DataFrame(rows)


def shuffle_check_tolerance(majority_rate: pd.Series | float, n_oos: pd.Series | int,
                            horizon: pd.Series | int, z: float = 3.0) -> pd.Series | float:
    """Sampling-calibrated tolerance for a shuffled-data directional accuracy.

    Under a shuffle, accuracy should not beat the majority rate beyond chance.
    Overlapping ``h``-session targets carry about ``n / h`` independent
    outcomes, so the binomial standard error uses that effective sample size.
    """
    effective_n = np.maximum(np.asarray(n_oos, dtype=float) / np.maximum(np.asarray(horizon, dtype=float), 1.0), 1.0)
    p = np.asarray(majority_rate, dtype=float)
    tolerance = z * np.sqrt(p * (1 - p) / effective_n)
    if isinstance(majority_rate, pd.Series):
        return pd.Series(tolerance, index=majority_rate.index)
    return float(tolerance)


def _leakage_summary(predictions: pd.DataFrame, check: str, tolerance: float | None,
                     z: float = 3.0) -> pd.DataFrame:
    """Shuffle sanity checks: shuffled labels/features must not beat chance.

    These detect gross pipeline errors (e.g. a target column leaking into the
    features); they cannot prove the absence of subtle look-ahead.
    """
    metrics = summarize_metrics(predictions, bootstrap_reps=0)
    if metrics.empty:
        return metrics
    metrics = metrics.assign(
        check=check,
        excess_over_majority=metrics["directional_accuracy"] - metrics["majority_class_rate"],
    )
    if tolerance is None:
        metrics["tolerance"] = shuffle_check_tolerance(
            metrics["majority_class_rate"], metrics["n_oos"], metrics["horizon"], z
        )
    else:
        metrics["tolerance"] = float(tolerance)
    metrics["passes"] = metrics["excess_over_majority"].le(metrics["tolerance"])
    return metrics[[
        "check", "asset", "horizon", "model", "split", "n_oos", "directional_accuracy",
        "majority_class_rate", "excess_over_majority", "tolerance", "passes",
    ]]


def summarize_regime_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Report matched OOS performance in targeted sanctions-event versus other weeks."""
    if predictions.empty or "regime" not in predictions:
        return pd.DataFrame()
    parts = []
    for regime, frame in predictions.groupby("regime", sort=True):
        summary = summarize_metrics(frame, bootstrap_reps=0)
        if not summary.empty:
            summary.insert(5, "regime", regime)
            parts.append(summary)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run_walk_forward(panel: pd.DataFrame, horizons: Iterable[int] = (1, 5),
                     initial_train: int = 504, test_step: int = 21, embargo: int = 5,
                     final_holdout: int = 63, include_final: bool = False,
                     bootstrap_reps: int = 500, bootstrap_block_size: int = 5,
                     random_state: int = 42, leakage_tolerance: float | None = None,
                     leakage_z: float = 3.0, models: Iterable[str] | None = None,
                     ) -> EvaluationResult:
    """Evaluate the active GDELT V2Tone and sanctions suite on common folds.

    The final hold-out is not evaluated until ``include_final`` is true.  The
    combined M3 ablation uses both GDELT V2Tone and sanctions predictors.
    Shuffle sanity checks use a sampling-calibrated tolerance (``leakage_z``
    standard errors) unless a fixed ``leakage_tolerance`` is supplied.
    ``models`` restricts the run to a subset of ``MODEL_ORDER`` (default: all);
    the folds, embargo and eligible rows are those of the full suite.
    """
    requested = tuple(models or MODEL_ORDER)
    unknown = sorted(set(requested) - set(MODEL_ORDER))
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}. Choose from {', '.join(MODEL_ORDER)}.")
    data = prepare_evaluation_panel(panel)
    horizons = tuple(int(value) for value in horizons if f"fwd{int(value)}" in data.columns)
    if not horizons:
        raise ValueError("Panel has none of the requested fwd{horizon} target columns.")
    splits = walk_forward_splits(
        data["date"].unique(), initial_train, test_step, embargo, final_holdout, include_final
    )
    specs = model_specs(data)
    predictions = _prediction_rows(data, splits, specs, horizons, random_state, models=requested)
    metrics = summarize_metrics(predictions, bootstrap_reps, bootstrap_block_size, random_state)
    regime_metrics = summarize_regime_metrics(predictions)
    unavailable = _unavailable_metric_rows(
        data, {name: item for name, item in specs.items() if name in requested}, horizons
    )
    if not unavailable.empty:
        metrics = pd.concat([metrics, unavailable], ignore_index=True, sort=False) if not metrics.empty else unavailable

    leakage_models = tuple(name for name in requested if name != "B0" and specs[name].available)
    shuffled_labels = _prediction_rows(
        data, splits, specs, horizons, random_state + 10_001, shuffle_labels=True, models=leakage_models
    )
    shuffled_features = _prediction_rows(
        data, splits, specs, horizons, random_state + 20_001, shuffle_features=True, models=leakage_models
    )
    parts = [
        _leakage_summary(shuffled_labels, "shuffled_label", leakage_tolerance, leakage_z),
        _leakage_summary(shuffled_features, "shuffled_feature", leakage_tolerance, leakage_z),
    ]
    nonempty = [part for part in parts if not part.empty]
    leakage = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()
    if not leakage.empty and not leakage["passes"].all():
        log.warning("A shuffled leakage check exceeded its majority-rate tolerance; inspect the results.")
    return EvaluationResult(
        metrics=metrics, predictions=predictions, leakage=leakage,
        regime_metrics=regime_metrics, splits=splits,
    )


def _newey_west_mean_variance(values: np.ndarray, lags: int) -> float:
    """Newey--West estimate of the variance of a sample mean."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 3:
        return np.nan
    centered = values - values.mean()
    long_run = float(np.mean(centered * centered))
    for lag in range(1, min(int(lags), n - 1) + 1):
        covariance = float(np.mean(centered[lag:] * centered[:-lag]))
        long_run += 2 * (1 - lag / (lags + 1)) * covariance
    return max(long_run, 0.0) / n


def diebold_mariano(loss_difference: Iterable[float], horizon: int) -> tuple[float, float]:
    """Two-sided HAC Diebold--Mariano test with Harvey correction."""
    values = np.asarray(list(loss_difference), dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    variance = _newey_west_mean_variance(values, max(0, int(horizon) - 1))
    if n < 3 or not np.isfinite(variance) or variance <= 0:
        return np.nan, np.nan
    statistic = float(values.mean() / np.sqrt(variance))
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic *= correction
    return statistic, float(2 * stats.t.sf(abs(statistic), df=n - 1))


def clark_west(restricted_error: Iterable[float], unrestricted_error: Iterable[float],
               restricted_prediction: Iterable[float], unrestricted_prediction: Iterable[float],
               horizon: int) -> tuple[float, float]:
    """One-sided Clark--West test for a nested candidate versus B1."""
    restricted_error = np.asarray(list(restricted_error), dtype=float)
    unrestricted_error = np.asarray(list(unrestricted_error), dtype=float)
    restricted_prediction = np.asarray(list(restricted_prediction), dtype=float)
    unrestricted_prediction = np.asarray(list(unrestricted_prediction), dtype=float)
    adjusted = restricted_error ** 2 - (unrestricted_error ** 2 - (restricted_prediction - unrestricted_prediction) ** 2)
    variance = _newey_west_mean_variance(adjusted, max(0, int(horizon) - 1))
    n = len(adjusted)
    if n < 3 or not np.isfinite(variance) or variance <= 0:
        return np.nan, np.nan
    statistic = float(adjusted.mean() / np.sqrt(variance))
    return statistic, float(stats.t.sf(statistic, df=n - 1))


def mcnemar_test(baseline_correct: Iterable[bool], candidate_correct: Iterable[bool]) -> tuple[float, float]:
    """Exact two-sided McNemar test on paired directional correctness."""
    baseline = np.asarray(list(baseline_correct), dtype=bool)
    candidate = np.asarray(list(candidate_correct), dtype=bool)
    b = int(np.sum(baseline & ~candidate))
    c = int(np.sum(~baseline & candidate))
    discordant = b + c
    if discordant == 0:
        return 0.0, 1.0
    statistic = (b - c) ** 2 / discordant
    return float(statistic), float(stats.binomtest(min(b, c), n=discordant, p=0.5).pvalue)


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm-adjust finite p-values while preserving original row indexes."""
    result = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().sort_values()
    m = len(valid)
    running = 0.0
    for rank, (index, value) in enumerate(valid.items()):
        running = max(running, min(1.0, (m - rank) * float(value)))
        result.loc[index] = running
    return result


def significance_tests(predictions: pd.DataFrame, bootstrap_reps: int = 500,
                       block_size: int = 5, random_state: int = 42) -> pd.DataFrame:
    """Run DM, Clark--West, McNemar (h=1 only), bootstrap, and Holm tests.

    Each candidate is paired with the price-only model of its own family
    (``SIGNIFICANCE_BASELINE``: B0/M1/M2/M3/M4 vs B1, G3 vs G1, A3 vs A1), so
    every test isolates the value of news and sanctions within one model
    class.  Holm's correction is applied across the full grid of tests in
    each split.
    """
    if predictions.empty:
        return pd.DataFrame()
    key_columns = ["asset", "horizon", "date", "fold", "split"]
    rows = []
    sequence = 0
    for (asset, horizon, split), group in predictions.groupby(["asset", "horizon", "split"], sort=True):
        for model in MODEL_ORDER:
            baseline_name = SIGNIFICANCE_BASELINE.get(model)
            if baseline_name is None:
                continue
            baseline = group.loc[group["model"] == baseline_name, [
                *key_columns, "actual_return", "actual_direction", "pred_return", "pred_direction",
            ]].rename(columns={"pred_return": "baseline_prediction", "pred_direction": "baseline_direction"})
            candidate = group.loc[group["model"] == model, [*key_columns, "pred_return", "pred_direction"]].rename(
                columns={"pred_return": "candidate_prediction", "pred_direction": "candidate_direction"}
            )
            paired = baseline.merge(candidate, on=key_columns, how="inner")
            if len(paired) < 3:
                continue
            baseline_error = paired["actual_return"] - paired["baseline_prediction"]
            candidate_error = paired["actual_return"] - paired["candidate_prediction"]
            loss_difference = baseline_error.to_numpy() ** 2 - candidate_error.to_numpy() ** 2
            loss_ci = block_bootstrap_ci(loss_difference, np.mean, block_size, bootstrap_reps, random_state + sequence)
            sequence += 1
            dm_stat, dm_p = diebold_mariano(loss_difference, int(horizon))
            baseline_correct = paired["actual_direction"].to_numpy() == paired["baseline_direction"].to_numpy()
            candidate_correct = paired["actual_direction"].to_numpy() == paired["candidate_direction"].to_numpy()
            tests = [("diebold_mariano_hac_harvey", dm_stat, dm_p, "two-sided")]
            # McNemar assumes independent pairs; overlapping h>1 targets are
            # serially dependent, so the exact test would overstate evidence.
            if int(horizon) == 1:
                mc_stat, mc_p = mcnemar_test(baseline_correct, candidate_correct)
                tests.append(("mcnemar_exact", mc_stat, mc_p, "two-sided"))
            if model in CLARK_WEST_MODELS:
                cw_stat, cw_p = clark_west(
                    baseline_error, candidate_error, paired["baseline_prediction"], paired["candidate_prediction"],
                    int(horizon),
                )
                tests.append(("clark_west", cw_stat, cw_p, "one-sided: candidate improves"))
            for test, statistic, p_value, alternative in tests:
                rows.append({
                    "asset": asset,
                    "horizon": int(horizon),
                    "split": split,
                    "model": model,
                    "baseline": baseline_name,
                    "comparison": f"vs_{baseline_name}",
                    "test": test,
                    "n_oos": int(len(paired)),
                    "mean_squared_error_difference_baseline_minus_model": float(loss_difference.mean()),
                    "loss_difference_ci_low": loss_ci[0],
                    "loss_difference_ci_high": loss_ci[1],
                    "statistic": statistic,
                    "p_value": p_value,
                    "alternative": alternative,
                })
    output = pd.DataFrame(rows)
    if output.empty:
        return output
    # One family per split: every asset x horizon x model x test comparison.
    # (Correcting only across the seven assets of one model/horizon/test let
    # chance rejections through when 150+ tests are reported together.)
    output["p_holm"] = np.nan
    output["holm_reject_0_05"] = False
    output["holm_family_size"] = 0
    for _, indices in output.groupby("split").groups.items():
        adjusted = holm_adjust(output.loc[indices, "p_value"])
        output.loc[indices, "p_holm"] = adjusted
        output.loc[indices, "holm_reject_0_05"] = adjusted.lt(0.05)
        output.loc[indices, "holm_family_size"] = int(output.loc[indices, "p_value"].notna().sum())
    return output.sort_values(["split", "horizon", "model", "test", "asset"]).reset_index(drop=True)


def write_plots(metrics: pd.DataFrame, predictions: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Write metric bars with CIs and cumulative OOS error-difference plots."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:  # pragma: no cover - dependency failure is exercised by the CLI
        raise RuntimeError("Plot generation requires matplotlib. Install requirements.txt and retry.") from error

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    usable = metrics.loc[(metrics.get("status", "") == "ok") & (metrics["split"] == "cv")].copy()
    for horizon, frame in usable.groupby("horizon", sort=True):
        models = [model for model in MODEL_ORDER if model in set(frame["model"])]
        assets = sorted(frame["asset"].unique())
        if not models or not assets:
            continue
        x = np.arange(len(assets), dtype=float)
        width = 0.82 / len(models)
        fig, axis = plt.subplots(figsize=(max(9, len(assets) * 0.35 * len(models)), 5.5))
        for position, model in enumerate(models):
            subset = frame.loc[frame["model"] == model].set_index("asset").reindex(assets)
            values = subset["directional_accuracy"].to_numpy(dtype=float)
            low = subset["directional_accuracy_ci_low"].to_numpy(dtype=float)
            high = subset["directional_accuracy_ci_high"].to_numpy(dtype=float)
            errors = np.vstack([np.maximum(0, values - low), np.maximum(0, high - values)])
            axis.bar(x - 0.41 + width * (position + 0.5), values, width, yerr=errors, capsize=2,
                     label=f"{model}: {MODEL_LABELS[model]}")
        axis.axhline(0.5, color="black", linewidth=0.8, linestyle="--", label="50%")
        axis.set_xticks(x, assets)
        axis.set_ylim(0, 1)
        axis.set_ylabel("Directional accuracy")
        axis.set_title(f"Walk-forward directional accuracy, {horizon}-day horizon")
        axis.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        path = output / f"directional_accuracy_h{horizon}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)

    if predictions.empty:
        return paths
    key = ["asset", "horizon", "date", "fold", "split"]
    cv_predictions = predictions.loc[predictions["split"] == "cv"]
    for horizon, frame in cv_predictions.groupby("horizon", sort=True):
        fig, axis = plt.subplots(figsize=(10, 5.5))
        plotted = False
        shaded_gaps: set[tuple[pd.Timestamp, pd.Timestamp]] = set()
        for model, baseline_name in SIGNIFICANCE_BASELINE.items():
            if model == "B0":
                continue
            baseline = frame.loc[frame["model"] == baseline_name, [*key, "actual_return", "pred_return"]].rename(
                columns={"pred_return": "baseline_prediction"}
            )
            candidate = frame.loc[frame["model"] == model, [*key, "pred_return"]].rename(
                columns={"pred_return": "candidate_prediction"}
            )
            paired = baseline.merge(candidate, on=key, how="inner")
            if paired.empty:
                continue
            difference = (paired["actual_return"] - paired["baseline_prediction"]) ** 2 - (
                paired["actual_return"] - paired["candidate_prediction"]
            ) ** 2
            cumulative = pd.DataFrame({"date": paired["date"], "difference": difference}) \
                .groupby("date")["difference"].mean().sort_index().cumsum()
            # Walk-forward embargoes can naturally create about a week between
            # OOS folds.  Only a longer interval is a coverage-gap break in
            # this plot; the configured 2025 outage spans more than two weeks.
            date_gaps = cumulative.index.to_series().diff().gt(pd.Timedelta(days=14))
            values = cumulative.copy()
            # Do not visually bridge a period removed because GDELT coverage
            # was masked.  The cumulative value resumes on the next eligible
            # OOS date, but no error comparison is claimed inside the gap.
            values.loc[date_gaps] = np.nan
            for current in cumulative.index[date_gaps]:
                previous = cumulative.index[cumulative.index.get_loc(current) - 1]
                gap = (pd.Timestamp(previous), pd.Timestamp(current))
                if gap not in shaded_gaps:
                    axis.axvspan(previous, current, color="0.7", alpha=0.18,
                                label="masked coverage gap" if not shaded_gaps else None)
                    shaded_gaps.add(gap)
            axis.plot(values.index, values.values, label=f"{model} vs {baseline_name}")
            plotted = True
        if plotted:
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_title(f"Cumulative OOS squared-error improvement over the price-only baseline, {horizon}-day horizon")
            axis.set_ylabel("baseline squared error − candidate squared error")
            axis.legend()
            fig.autofmt_xdate()
            fig.tight_layout()
            path = output / f"cumulative_oos_error_difference_h{horizon}.png"
            fig.savefig(path, dpi=160)
            paths.append(path)
        plt.close(fig)
    return paths
