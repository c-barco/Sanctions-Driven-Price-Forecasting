"""Leakage-safe walk-forward evaluation for the forecasting panel.

This module reserves a final hold-out period, builds expanding-window folds
with an embargo, and applies exactly the same date folds to every ablation.
Non-price predictors are shifted one asset trading day here, so every feature
used in a forecast is known before the forecast origin.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config


log = logging.getLogger(__name__)

MODEL_ORDER = ("B0", "B1", "M1", "M2", "M3", "M4", "W1", "M5", "M6", "M7", "M8", "M9")
MODEL_LABELS = {
    "B0": "naive",
    "B1": "price_only",
    "M1": "price_plus_gdelt",
    "M2": "price_plus_sanctions",
    "M3": "price_plus_gdelt_and_sanctions",
    "M4": "price_plus_sanctions_and_intensity",
    # Confound separation (DL-016): does sanctions information still help once
    # the model already knows what the war news said?
    "W1": "price_plus_war_news",
    "M5": "price_plus_war_news_and_sanctions",
    "M6": "price_plus_sanctions_residualized_on_war_news",
    "M7": "price_plus_war_news_and_scheduled_vs_surprise_sanctions",
    "M8": "price_plus_war_news_sanctions_and_intensity",
    "M9": "price_plus_war_news_and_news_primed_vs_unprimed_sanctions",
}
# Each candidate is tested against the model it extends.  Every pair is
# nested, so the one-sided Clark--West test is valid for all of them.
MODEL_BASELINES = {
    "B0": "B1", "M1": "B1", "M2": "B1", "M3": "B1", "M4": "B1", "W1": "B1",
    "M5": "W1", "M6": "B1", "M7": "W1", "M8": "W1", "M9": "W1",
}
# (without separation, with separation) pairs reported in separation.csv.
SEPARATION_PAIRS = (("basic", "M2", "M5"), ("intensity", "M4", "M8"))
PRICE_LAG = re.compile(r"ret_lag\d+$")
NEWS_COVERAGE_COLUMNS = {"news_coverage_observed", "news_coverage_masked", "news_coverage_run_days"}
GDELT_RAW_FEATURES = ("lag_news_sector_tone", "lag_news_sector_count", "lag_news_sector_share")
GDELT_DYNAMIC_FEATURES = (
    "lag_news_sector_tone_surprise_5", "lag_news_sector_tone_surprise_10",
    "lag_news_sector_intensity_5", "lag_news_sector_intensity_10",
)
GDELT_MODEL_FEATURES = (*GDELT_RAW_FEATURES, *GDELT_DYNAMIC_FEATURES)
SANCTION_MODEL_FEATURES = (
    "lag_ev_targeted_n", "lag_ev_tightening", "lag_ev_easing",
    "lag_ev_targeted_3d", "lag_ev_targeted_5d",
    "lag_ev_tightening_3d", "lag_ev_tightening_5d", "lag_ev_tightening_3d_decay", "lag_ev_tightening_5d_decay",
    "lag_ev_easing_3d", "lag_ev_easing_5d", "lag_ev_easing_3d_decay", "lag_ev_easing_5d_decay",
    "lag_ev_days_since_tightening",
)
# Severity-weighted and measure-specific history (features_models.INTENSITY_COLS).
INTENSITY_MODEL_FEATURES = (
    "lag_ev_severity_5d", "lag_ev_severity_20d", "lag_ev_major_20d", "lag_ev_days_since_major",
    "lag_ev_log_designated_5d", "lag_ev_trade_measure_5d",
)
# Clean war news: conflict/military articles that are *not* flagged SANCTIONS
# (news.TOPIC_EXCLUDE_FLAGS).  The log count and the shock are built fold-locally
# from the lagged raw columns in ``_add_fold_news_surprises``.
WAR_RAW_FEATURES = ("lag_news_war_tone", "lag_news_war_count")
WAR_DYNAMIC_FEATURES = ("lag_news_war_log_count", "lag_news_war_shock_20")
WAR_MODEL_FEATURES = ("lag_news_war_tone", *WAR_DYNAMIC_FEATURES)
WAR_SHOCK_WINDOW = 20
# Top third of the training window's war shock defines a high-war-news day.
WAR_REGIME_QUANTILE = 2 / 3
# Tightening split by anticipation (features_models.SCHEDULE_COLS/PRIMED_COLS).
SCHEDULE_MODEL_FEATURES = (
    "lag_ev_tightening_sched_5d", "lag_ev_tightening_sched_5d_decay",
    "lag_ev_tightening_surprise_5d", "lag_ev_tightening_surprise_5d_decay",
)
PRIMED_MODEL_FEATURES = (
    "lag_ev_tightening_primed_5d", "lag_ev_tightening_primed_5d_decay",
    "lag_ev_tightening_unprimed_5d", "lag_ev_tightening_unprimed_5d_decay",
)
# The split columns replace these two, so M7/M9 do not double count.
SPLIT_REPLACES = ("lag_ev_tightening_5d", "lag_ev_tightening_5d_decay")
RIDGE_ALPHAS = np.logspace(-2, 5, 12)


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
    # Columns of ``features`` replaced, fold by fold, by their residuals from an
    # OLS on ``residualize_on`` fitted on the training window only.
    residualize: tuple[str, ...] = ()
    residualize_on: tuple[str, ...] = ()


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
    for lag in range(1, lag_count + 1):
        data[f"ret_lag{lag}"] = data.groupby("asset", sort=False)["ret"].shift(lag)

    news_raw = [
        column for column in data.columns
        if (column in {"sent", "sent_roll3"} or str(column).startswith("news_"))
        and str(column) not in NEWS_COVERAGE_COLUMNS
    ]
    sanction_raw = [column for column in data.columns if str(column).startswith("ev_")]
    if "news_coverage_masked" in data:
        data["news_coverage_masked"] = _as_bool(data["news_coverage_masked"])
        data["lag_news_coverage_masked"] = (
            data.groupby("asset", sort=False)["news_coverage_masked"].shift(1).fillna(False).astype(bool)
        )
    else:
        data["lag_news_coverage_masked"] = False
    lagged_columns: dict[str, pd.Series] = {}
    for column in dict.fromkeys(news_raw):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        # A source-coverage gap is intentionally retained as NaN after
        # lagging.  It is removed before fitting rather than imputed as zero.
        lagged_columns[f"lag_{column}"] = data.groupby("asset", sort=False)[column].shift(1)
    for column in dict.fromkeys(sanction_raw):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        lagged_columns[f"lag_{column}"] = data.groupby("asset", sort=False)[column].shift(1).fillna(0.0)
    if lagged_columns:
        # Add the derived block in one operation: the daily panel contains
        # many GDELT diagnostics, and repeated insertion leaves pandas with a
        # fragmented frame (a performance warning, not a modelling change).
        data = pd.concat([data, pd.DataFrame(lagged_columns, index=data.index)], axis=1)
    for target in ("fwd1", "fwd5"):
        if target in data:
            data[target] = pd.to_numeric(data[target], errors="coerce")
    return data.sort_values(["asset", "date"]).reset_index(drop=True)


def assert_lagged_features(features: Iterable[str]) -> None:
    """Reject target/current-period fields before fitting any model."""
    invalid = [
        str(column) for column in features
        if not PRICE_LAG.fullmatch(str(column)) and not str(column).startswith("lag_")
    ]
    if invalid:
        future = [column for column in invalid if column.startswith("fwd") or column in {"ret", "target"}]
        detail = "target/future" if future else "unlagged"
        raise ValueError(
            f"All evaluation features must be lagged; {detail} feature(s) found: "
            + ", ".join(invalid)
        )


def model_specs(panel: pd.DataFrame) -> dict[str, ModelSpec]:
    """Build the B/M ablation suite, including the war-news separation models."""
    price = tuple(sorted(
        (column for column in panel.columns if PRICE_LAG.fullmatch(str(column))),
        key=lambda column: int(str(column).removeprefix("ret_lag")),
    ))
    gdelt_available = all(column in panel.columns for column in GDELT_RAW_FEATURES)
    gdelt = GDELT_MODEL_FEATURES if gdelt_available else ()
    sanctions = tuple(column for column in SANCTION_MODEL_FEATURES if column in panel.columns)
    intensity = tuple(column for column in INTENSITY_MODEL_FEATURES if column in panel.columns)
    war = WAR_MODEL_FEATURES if all(column in panel.columns for column in WAR_RAW_FEATURES) else ()
    schedule = SCHEDULE_MODEL_FEATURES if all(c in panel.columns for c in SCHEDULE_MODEL_FEATURES) else ()
    primed = PRIMED_MODEL_FEATURES if all(c in panel.columns for c in PRIMED_MODEL_FEATURES) else ()
    unsplit = tuple(column for column in sanctions if column not in SPLIT_REPLACES)

    def spec(name: str, features: tuple[str, ...], required: tuple[tuple[str, tuple[str, ...]], ...]) -> ModelSpec:
        missing = [label for label, columns in required if not columns]
        return ModelSpec(name, features, not missing, "" if not missing else "Missing " + ", ".join(missing) + " features.")

    specs = {
        "B0": ModelSpec("B0", (), True),
        "B1": spec("B1", price, (("price lag", price),)),
        "M1": spec("M1", price + gdelt, (("price lag", price), ("GDELT", gdelt))),
        "M2": spec("M2", price + sanctions, (("price lag", price), ("sanctions", sanctions))),
        "M3": spec("M3", price + gdelt + sanctions, (
            ("price lag", price), ("GDELT", gdelt), ("sanctions", sanctions),
        )),
        "M4": spec("M4", price + sanctions + intensity, (
            ("price lag", price), ("sanctions", sanctions), ("sanctions intensity", intensity),
        )),
        "W1": spec("W1", price + war, (("price lag", price), ("war news", war))),
        "M5": spec("M5", price + war + sanctions, (
            ("price lag", price), ("war news", war), ("sanctions", sanctions),
        )),
        "M7": spec("M7", price + war + unsplit + schedule, (
            ("price lag", price), ("war news", war), ("sanctions", sanctions),
            ("scheduled/surprise sanctions", schedule),
        )),
        "M8": spec("M8", price + war + sanctions + intensity, (
            ("price lag", price), ("war news", war), ("sanctions", sanctions), ("sanctions intensity", intensity),
        )),
        "M9": spec("M9", price + war + unsplit + primed, (
            ("price lag", price), ("war news", war), ("sanctions", sanctions),
            ("news-primed sanctions", primed),
        )),
    }
    # M6 keeps M2's features, but each sanctions column is replaced by the part
    # that the (lagged) war news cannot explain in the training window.
    m6 = spec("M6", price + sanctions, (("price lag", price), ("sanctions", sanctions), ("war news", war)))
    specs["M6"] = ModelSpec(m6.name, m6.features, m6.available, m6.note,
                            residualize=sanctions if m6.available else (),
                            residualize_on=war if m6.available else ())
    specs = {name: specs[name] for name in MODEL_ORDER}
    for item in specs.values():
        assert_lagged_features(item.features)
        assert_lagged_features(item.residualize_on)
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


def residualize_features(x_train: np.ndarray, x_test: np.ndarray, z_train: np.ndarray,
                         z_test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove the part of ``x`` that ``z`` explains, using training rows only.

    Fits ``x = a + z b`` by OLS on the training window and returns training
    and test residuals computed with those *training* coefficients, plus the
    coefficients (intercept first).  Test rows never influence the fit.
    """
    z1_train = np.column_stack([np.ones(len(z_train)), z_train])
    z1_test = np.column_stack([np.ones(len(z_test)), z_test])
    coefficients, *_ = np.linalg.lstsq(z1_train, x_train, rcond=None)
    return x_train - z1_train @ coefficients, x_test - z1_test @ coefficients, coefficients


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
    if spec.residualize:
        positions = [features.index(column) for column in spec.residualize]
        x_train[:, positions], x_test[:, positions], _ = residualize_features(
            x_train[:, positions], x_test[:, positions],
            train[list(spec.residualize_on)].to_numpy(dtype=float),
            test[list(spec.residualize_on)].to_numpy(dtype=float),
        )
    y_regression, y_classification = y_train.copy(), train_direction.copy()
    if shuffle_labels:
        y_regression = rng.permutation(y_regression)
        y_classification = rng.permutation(y_classification)
    if shuffle_features:
        for column in range(x_train.shape[1]):
            x_train[:, column] = rng.permutation(x_train[:, column])
            x_test[:, column] = rng.permutation(x_test[:, column])

    # Alpha is selected only inside the outer expanding training window, using
    # chronological inner folds. This gives weak/high-dimensional news inputs
    # a strong shrinkage path without exposing any outer-test returns.
    inner_splits = min(4, max(2, len(train) // 80))
    if len(train) >= 40 and inner_splits >= 2:
        regressor = make_pipeline(
            StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS, cv=TimeSeriesSplit(n_splits=inner_splits))
        )
    else:
        regressor = make_pipeline(StandardScaler(), Ridge(alpha=float(RIDGE_ALPHAS[-1])))
    regressor.fit(x_train, y_regression)
    return_prediction = regressor.predict(x_test)
    if np.unique(y_classification).size < 2:
        probability = np.full(len(test), float(y_classification[0]), dtype=float)
        direction = np.full(len(test), int(y_classification[0]), dtype=int)
    else:
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2_000, random_state=0))
        classifier.fit(x_train, y_classification)
        probability = classifier.predict_proba(x_test)[:, 1]
        direction = (probability >= 0.5).astype(int)
    return return_prediction, probability, direction


def _add_fold_news_surprises(frame: pd.DataFrame) -> pd.DataFrame:
    """Build causal sector-tone surprises from data available at each forecast origin.

    The caller invokes this separately for each outer fold and only passes rows
    through that fold's last test date.  ``lag_news_sector_tone`` already
    represents the prior trading day's available news; the additional shift in
    the baseline therefore uses only earlier source observations.
    """
    out = frame.sort_values("date").copy()
    if "lag_news_war_count" in out:
        # log1p keeps the heavy-tailed article count on a usable scale; the
        # shock compares it with the preceding 20 sessions only.
        war_volume = np.log1p(pd.to_numeric(out["lag_news_war_count"], errors="coerce"))
        out["lag_news_war_log_count"] = war_volume
        out["lag_news_war_shock_20"] = war_volume - war_volume.shift(1).rolling(
            WAR_SHOCK_WINDOW, min_periods=WAR_SHOCK_WINDOW).mean()
    tone_name, count_name = "lag_news_sector_tone", "lag_news_sector_count"
    if tone_name not in out or count_name not in out:
        return out
    tone = pd.to_numeric(out[tone_name], errors="coerce")
    count = pd.to_numeric(out[count_name], errors="coerce")
    for window in (5, 10):
        baseline = tone.shift(1).rolling(window, min_periods=window).mean()
        surprise = tone - baseline
        out[f"lag_news_sector_tone_surprise_{window}"] = surprise
        out[f"lag_news_sector_intensity_{window}"] = surprise * np.log1p(count)
    return out


def _static_input_features(features: Iterable[str]) -> set[str]:
    """Return saved-panel columns required before fold-local news engineering."""
    dynamic = {*GDELT_DYNAMIC_FEATURES, *WAR_DYNAMIC_FEATURES}
    return {feature for feature in features if feature not in dynamic}


def _prediction_rows(data: pd.DataFrame, folds: list[Fold], specs: dict[str, ModelSpec],
                     horizons: Iterable[int], random_state: int, shuffle_labels: bool = False,
                     shuffle_features: bool = False, models: Iterable[str] | None = None) -> pd.DataFrame:
    """Generate aligned OOS predictions for every available model."""
    rng = np.random.default_rng(random_state)
    requested = tuple(models or MODEL_ORDER)
    available = [item for name, item in specs.items() if name in requested and item.available]
    all_features = sorted({
        feature for item in available for feature in (*item.features, *item.residualize_on)
    })
    static_features = sorted(_static_input_features(all_features))
    rows: list[dict] = []
    for asset, asset_data in data.groupby("asset", sort=True):
        asset_data = asset_data.sort_values("date").copy()
        for horizon in horizons:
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
                coverage_gap = fold_data["lag_news_coverage_masked"].astype(bool) \
                    if "lag_news_coverage_masked" in fold_data else pd.Series(False, index=fold_data.index)
                # Keep a common sample for all active models for paired tests,
                # while never treating a masked source outage as zero news.
                clean = fold_data.loc[~coverage_gap].dropna(subset=[target, *static_features, *all_features]).copy()
                train = clean.loc[clean["date"].isin(fold.train_dates)]
                test = clean.loc[clean["date"].isin(fold.test_dates)]
                if len(train) < 20 or len(test) < 2:
                    continue
                historical_mean = float(train[target].mean())
                actual = test[target].to_numpy(dtype=float)
                actual_direction = (actual > 0).astype(int)
                # Regime reporting reflects every included sanctions release.
                # M2 remains asset-targeted because this field is not part of
                # ``SANCTION_MODEL_FEATURES``.
                event_source = test["lag_ev_sanctions_event_5d"] if "lag_ev_sanctions_event_5d" in test else pd.Series(0.0, index=test.index)
                event_week = pd.to_numeric(event_source, errors="coerce").fillna(0).gt(0)
                # War-news regime: the threshold comes from the training window.
                if "lag_news_war_shock_20" in test and train["lag_news_war_shock_20"].notna().any():
                    threshold = float(train["lag_news_war_shock_20"].quantile(WAR_REGIME_QUANTILE))
                    war_shock = pd.to_numeric(test["lag_news_war_shock_20"], errors="coerce")
                    war_regime = np.where(war_shock.isna(), "unknown",
                                          np.where(war_shock > threshold, "high_war_news", "calm_war_news"))
                else:
                    war_regime = np.full(len(test), "unknown", dtype=object)
                for item in available:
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
                            "war_regime": war_regime[position],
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
                item = specs[name]
                if not item.available:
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


def _leakage_summary(predictions: pd.DataFrame, check: str, tolerance: float) -> pd.DataFrame:
    metrics = summarize_metrics(predictions, bootstrap_reps=0)
    if metrics.empty:
        return metrics
    metrics = metrics.assign(
        check=check,
        excess_over_majority=metrics["directional_accuracy"] - metrics["majority_class_rate"],
    )
    metrics["passes"] = metrics["excess_over_majority"].le(tolerance)
    return metrics[[
        "check", "asset", "horizon", "model", "split", "n_oos", "directional_accuracy",
        "majority_class_rate", "excess_over_majority", "passes",
    ]]


def summarize_regime_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Report matched OOS performance by sanctions-event week and by war-news intensity.

    ``regime_split`` names the split: ``sanctions_event`` (any included
    release in the last five sessions or not) or ``war_news`` (lagged war
    shock in the top third of the training window or not).  If sanctions
    models only gain in high-war-news days, confounding remains plausible.
    """
    if predictions.empty or "regime" not in predictions:
        return pd.DataFrame()
    parts = []
    for split_name, column in (("sanctions_event", "regime"), ("war_news", "war_regime")):
        if column not in predictions:
            continue
        for regime, frame in predictions.groupby(column, sort=True):
            if regime == "unknown":
                continue
            summary = summarize_metrics(frame, bootstrap_reps=0)
            if not summary.empty:
                summary.insert(5, "regime", regime)
                summary.insert(5, "regime_split", split_name)
                parts.append(summary)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run_walk_forward(panel: pd.DataFrame, horizons: Iterable[int] = (1, 5),
                     initial_train: int = 504, test_step: int = 21, embargo: int = 5,
                     final_holdout: int = 63, include_final: bool = False,
                     bootstrap_reps: int = 500, bootstrap_block_size: int = 5,
                     random_state: int = 42, leakage_tolerance: float = 0.10,
                     ) -> EvaluationResult:
    """Evaluate the active GDELT V2Tone and sanctions suite on common folds.

    The final hold-out is not evaluated until ``include_final`` is true.  The
    combined M3 ablation uses both GDELT V2Tone and sanctions predictors.
    """
    data = prepare_evaluation_panel(panel)
    horizons = tuple(int(value) for value in horizons if f"fwd{int(value)}" in data.columns)
    if not horizons:
        raise ValueError("Panel has none of the requested fwd{horizon} target columns.")
    splits = walk_forward_splits(
        data["date"].unique(), initial_train, test_step, embargo, final_holdout, include_final
    )
    specs = model_specs(data)
    predictions = _prediction_rows(data, splits, specs, horizons, random_state)
    metrics = summarize_metrics(predictions, bootstrap_reps, bootstrap_block_size, random_state)
    regime_metrics = summarize_regime_metrics(predictions)
    unavailable = _unavailable_metric_rows(data, specs, horizons)
    if not unavailable.empty:
        metrics = pd.concat([metrics, unavailable], ignore_index=True, sort=False) if not metrics.empty else unavailable

    leakage_models = tuple(name for name in MODEL_ORDER if name != "B0" and specs[name].available)
    shuffled_labels = _prediction_rows(
        data, splits, specs, horizons, random_state + 10_001, shuffle_labels=True, models=leakage_models
    )
    shuffled_features = _prediction_rows(
        data, splits, specs, horizons, random_state + 20_001, shuffle_features=True, models=leakage_models
    )
    parts = [
        _leakage_summary(shuffled_labels, "shuffled_label", leakage_tolerance),
        _leakage_summary(shuffled_features, "shuffled_feature", leakage_tolerance),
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
    """Run DM, Clark--West, McNemar, bootstrap, and Holm tests against each model's baseline.

    Baselines come from ``MODEL_BASELINES``: B1 for the original suite and
    M6, W1 for the separation models M5/M7/M8/M9.
    """
    if predictions.empty or "B1" not in set(predictions["model"]):
        return pd.DataFrame()
    key_columns = ["asset", "horizon", "date", "fold", "split"]
    rows = []
    sequence = 0
    for (asset, horizon, split), group in predictions.groupby(["asset", "horizon", "split"], sort=True):
        for model in MODEL_ORDER:
            base_model = MODEL_BASELINES.get(model)
            if base_model is None:
                continue
            baseline = group.loc[group["model"] == base_model, [
                *key_columns, "actual_return", "actual_direction", "pred_return", "pred_direction",
            ]].rename(columns={"pred_return": "base_prediction", "pred_direction": "base_direction"})
            candidate = group.loc[group["model"] == model, [*key_columns, "pred_return", "pred_direction"]].rename(
                columns={"pred_return": "candidate_prediction", "pred_direction": "candidate_direction"}
            )
            paired = baseline.merge(candidate, on=key_columns, how="inner")
            if len(paired) < 3:
                continue
            base_error = paired["actual_return"] - paired["base_prediction"]
            candidate_error = paired["actual_return"] - paired["candidate_prediction"]
            loss_difference = base_error.to_numpy() ** 2 - candidate_error.to_numpy() ** 2
            loss_ci = block_bootstrap_ci(loss_difference, np.mean, block_size, bootstrap_reps, random_state + sequence)
            sequence += 1
            dm_stat, dm_p = diebold_mariano(loss_difference, int(horizon))
            base_correct = paired["actual_direction"].to_numpy() == paired["base_direction"].to_numpy()
            candidate_correct = paired["actual_direction"].to_numpy() == paired["candidate_direction"].to_numpy()
            mc_stat, mc_p = mcnemar_test(base_correct, candidate_correct)
            tests = [
                ("diebold_mariano_hac_harvey", dm_stat, dm_p, "two-sided"),
                ("mcnemar_exact", mc_stat, mc_p, "two-sided"),
            ]
            if model != "B0":
                cw_stat, cw_p = clark_west(
                    base_error, candidate_error, paired["base_prediction"], paired["candidate_prediction"], int(horizon)
                )
                tests.append(("clark_west", cw_stat, cw_p, "one-sided: candidate improves"))
            for test, statistic, p_value, alternative in tests:
                rows.append({
                    "asset": asset,
                    "horizon": int(horizon),
                    "split": split,
                    "model": model,
                    "comparison": f"vs_{base_model}",
                    "baseline": base_model,
                    "test": test,
                    "n_oos": int(len(paired)),
                    "mse_difference_baseline_minus_model": float(loss_difference.mean()),
                    "loss_difference_ci_low": loss_ci[0],
                    "loss_difference_ci_high": loss_ci[1],
                    "statistic": statistic,
                    "p_value": p_value,
                    "alternative": alternative,
                })
    output = pd.DataFrame(rows)
    if output.empty:
        return output
    output["p_holm"] = np.nan
    output["holm_reject_0_05"] = False
    for _, indices in output.groupby(["model", "horizon", "split", "test"]).groups.items():
        adjusted = holm_adjust(output.loc[indices, "p_value"])
        output.loc[indices, "p_holm"] = adjusted
        output.loc[indices, "holm_reject_0_05"] = adjusted.lt(0.05)
    return output.sort_values(["split", "horizon", "model", "test", "asset"]).reset_index(drop=True)


def separation_summary(significance: pd.DataFrame) -> pd.DataFrame:
    """Sanctions gain without vs with war news held fixed, per asset and horizon.

    ``gain_without`` is MSE(B1) - MSE(M2) (or M4 for the intensity set) and
    ``gain_with`` is MSE(W1) - MSE(M5) (or M8).  ``share_surviving`` is their
    ratio, reported only where the gain without separation is positive.  The
    residualized M6 gain over B1 is a cross-check for the basic set.
    """
    if significance.empty:
        return pd.DataFrame()
    keys = ["asset", "horizon", "split"]
    dm = significance.loc[significance["test"] == "diebold_mariano_hac_harvey"]
    cw = significance.loc[significance["test"] == "clark_west"]

    def column(model: str, frame: pd.DataFrame, source: str, name: str) -> pd.DataFrame:
        return frame.loc[frame["model"] == model, [*keys, source]].rename(columns={source: name})

    rows = []
    for sanctions_set, without, with_control in SEPARATION_PAIRS:
        parts = [
            column(without, dm, "mse_difference_baseline_minus_model", "gain_without"),
            column(with_control, dm, "mse_difference_baseline_minus_model", "gain_with"),
            column(without, cw, "p_holm", "clark_west_p_holm_without"),
            column(with_control, cw, "p_holm", "clark_west_p_holm_with"),
            column(without, dm, "p_holm", "dm_p_holm_without"),
            column(with_control, dm, "p_holm", "dm_p_holm_with"),
        ]
        if sanctions_set == "basic":
            parts += [
                column("M6", dm, "mse_difference_baseline_minus_model", "gain_residualized"),
                column("M6", cw, "p_holm", "clark_west_p_holm_residualized"),
            ]
        merged = parts[0]
        for part in parts[1:]:
            merged = merged.merge(part, on=keys, how="outer")
        if merged.empty:
            continue
        merged.insert(3, "sanctions_set", sanctions_set)
        merged.insert(4, "model_without", f"{without} vs {MODEL_BASELINES[without]}")
        merged.insert(5, "model_with", f"{with_control} vs {MODEL_BASELINES[with_control]}")
        positive = merged["gain_without"] > 0
        merged["share_surviving"] = np.where(positive, merged["gain_with"] / merged["gain_without"].where(positive), np.nan)
        rows.append(merged)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values(
        ["split", "sanctions_set", "horizon", "asset"]).reset_index(drop=True)


def _truthy(values: pd.Series) -> pd.Series:
    """Normalise booleans/0/1 strings read from saved event CSVs."""
    numeric = pd.to_numeric(values, errors="coerce")
    text = values.astype("string").str.strip().str.lower()
    return numeric.eq(1) | text.isin({"true", "yes", "y"})


def market_model_event_study(prices: pd.DataFrame, events: pd.DataFrame,
                             aligned: pd.DataFrame, windows: Iterable[tuple[int, int]] = ((0, 1), (0, 5), (-5, -1)),
                             estimation_window: tuple[int, int] = (-120, -20),
                             min_observations: int = 60) -> pd.DataFrame:
    """Return ``include == 1`` CARs with market-model tightening/easing splits."""
    price_data = _normalise_date_column(prices).set_index("date").sort_index()
    event_data = events.copy()
    event_data["include"] = pd.to_numeric(event_data.get("include", 0), errors="coerce")
    event_data = event_data.loc[event_data["include"].eq(1)].copy()
    if event_data.empty or aligned.empty:
        return pd.DataFrame()
    event_data["event_id"] = event_data["event_id"].astype(str)
    directions = []
    for row in event_data.itertuples(index=False):
        tightening = _truthy(pd.Series([getattr(row, "tightening", False)])).iloc[0]
        easing = _truthy(pd.Series([getattr(row, "easing", False)])).iloc[0]
        if tightening:
            directions.append({"event_id": row.event_id, "event_direction": "tightening"})
        if easing:
            directions.append({"event_id": row.event_id, "event_direction": "easing"})
    if not directions:
        return pd.DataFrame()
    event_data = event_data.merge(pd.DataFrame(directions), on="event_id", how="inner")
    aligned_data = aligned.copy()
    aligned_data["event_day"] = pd.to_datetime(aligned_data["event_day"], errors="coerce").dt.normalize()
    merged = aligned_data.merge(event_data, on="event_id", how="inner")
    returns = price_data.pct_change(fill_method=None)
    rows = []
    for item in merged.itertuples(index=False):
        asset = item.asset
        if asset not in returns:
            continue
        benchmark = config.BENCHMARK_FOR.get(asset) or config.BENCHMARK_FOR["default"]
        if benchmark not in returns or pd.isna(item.event_day):
            continue
        asset_returns = returns[asset].dropna()
        benchmark_returns = returns[benchmark].reindex(asset_returns.index)
        if item.event_day not in asset_returns.index:
            continue
        event_position = asset_returns.index.get_loc(item.event_day)
        lo = max(event_position + estimation_window[0], 0)
        hi = event_position + estimation_window[1]
        estimation_asset = asset_returns.iloc[lo:hi]
        estimation_benchmark = benchmark_returns.iloc[lo:hi]
        valid = estimation_asset.notna() & estimation_benchmark.notna()
        if int(valid.sum()) < min_observations:
            continue
        beta, alpha = np.polyfit(estimation_benchmark[valid], estimation_asset[valid], 1)
        for left, right in windows:
            start, end = event_position + left, event_position + right
            if start < 0 or end >= len(asset_returns):
                car = np.nan
            else:
                observed = asset_returns.iloc[start:end + 1]
                expected = alpha + beta * benchmark_returns.iloc[start:end + 1]
                abnormal = observed - expected
                car = float(abnormal.sum()) if abnormal.notna().all() else np.nan
            rows.append({
                "event_id": item.event_id,
                "asset": asset,
                "benchmark": benchmark,
                "event_day": item.event_day,
                "direction": item.event_direction,
                "window": f"[{left},{right}]",
                "car": car,
                "alpha": alpha,
                "beta": beta,
            })
    return pd.DataFrame(rows)


def summarize_event_study(cars: pd.DataFrame) -> pd.DataFrame:
    """Summarise event-level CARs by asset, direction, and requested window."""
    if cars.empty:
        return pd.DataFrame(columns=["asset", "benchmark", "direction", "window", "n", "mean_car"])
    clean = cars.dropna(subset=["car"]).drop_duplicates(["event_id", "asset", "direction", "window"])
    rows = []
    for keys, group in clean.groupby(["asset", "benchmark", "direction", "window"], sort=True):
        values = group["car"].to_numpy(dtype=float)
        n = len(values)
        standard_error = values.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        t_stat = values.mean() / standard_error if standard_error and np.isfinite(standard_error) else np.nan
        p_value = float(2 * stats.t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else np.nan
        asset, benchmark, direction, window = keys
        rows.append({
            "asset": asset,
            "benchmark": benchmark,
            "direction": direction,
            "window": window,
            "n": n,
            "mean_car": float(values.mean()),
            "median_car": float(np.median(values)),
            "std_car": float(values.std(ddof=1)) if n > 1 else np.nan,
            "t_stat": t_stat,
            "p_value": p_value,
        })
    return pd.DataFrame(rows)


def _cumulative_difference_plot(plt, frame: pd.DataFrame, key: list[str], base_model: str,
                                candidates: tuple[str, ...], horizon, path: Path) -> Path | None:
    """Cumulative OOS squared-error improvement of each candidate over one baseline."""
    baseline = frame.loc[frame["model"] == base_model, [*key, "actual_return", "pred_return"]].rename(
        columns={"pred_return": "base_prediction"}
    )
    if baseline.empty:
        return None
    fig, axis = plt.subplots(figsize=(10, 5.5))
    plotted = False
    shaded_gaps: set[tuple[pd.Timestamp, pd.Timestamp]] = set()
    for model in candidates:
        candidate = frame.loc[frame["model"] == model, [*key, "pred_return"]].rename(
            columns={"pred_return": "candidate_prediction"}
        )
        paired = baseline.merge(candidate, on=key, how="inner")
        if paired.empty:
            continue
        difference = (paired["actual_return"] - paired["base_prediction"]) ** 2 - (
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
        axis.plot(values.index, values.values, label=f"{model}: {MODEL_LABELS[model]}")
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_title(f"Cumulative OOS squared-error improvement versus {base_model}, {horizon}-day horizon")
    axis.set_ylabel(f"{base_model} squared error − candidate squared error")
    axis.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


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
        fig, axis = plt.subplots(figsize=(max(9, len(assets) * 1.4), 5.5))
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
    plot_groups = (
        ("B1", ("M1", "M2", "M3", "M4", "W1", "M6"), "cumulative_oos_error_difference_h{horizon}.png"),
        ("W1", ("M5", "M7", "M8", "M9"), "cumulative_oos_error_difference_vs_W1_h{horizon}.png"),
    )
    for horizon, frame in cv_predictions.groupby("horizon", sort=True):
        for base_model, candidates, filename in plot_groups:
            path = _cumulative_difference_plot(plt, frame, key, base_model, candidates, horizon,
                                               output / filename.format(horizon=horizon))
            if path is not None:
                paths.append(path)
    return paths
