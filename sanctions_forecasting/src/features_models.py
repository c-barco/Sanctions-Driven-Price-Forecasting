"""Leakage-safe market, sanctions, and GDELT-news features.

The GDELT input is the daily gold table created from the BigQuery export used
in ``DM&ML_Prueba1_un_mes.ipynb``.  Its dates represent *availability* at the
New York close: after-close and non-trading-day news are mapped to the next
trading day for each asset here.  Thus a row at day ``t`` never uses news that
became available after the close used to calculate its price feature.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config


log = logging.getLogger(__name__)

# ``sent`` remains a compatibility alias for GDELT V2Tone.  All active news
# features originate in the GDELT daily table; no external lexicon is used.
SENTIMENT_COLS = ["sent", "sent_roll3"]
GDELT_BASE_COLS = [
    "news_count", "news_source_count", "news_tone", "news_positive", "news_negative",
    "news_polarity", "news_activity_density", "news_self_group_density", "news_word_count",
    "news_english_share", "news_sanctions_share", "news_military_share",
    "news_armedconflict_share", "news_env_oil_share", "news_env_naturalgas_share",
]
TOPIC_NEWS_COLS = [
    column
    for topic in ("defence", "conflict", "energy", "sanctions", "war")
    for column in (f"news_{topic}_count", f"news_{topic}_tone")
]
SECTOR_NEWS_COLS = ["news_sector_tone", "news_sector_count", "news_sector_share"]
ALIGN_NEWS_COLS = [*GDELT_BASE_COLS, *TOPIC_NEWS_COLS]
NEWS_COLS = [*SENTIMENT_COLS, *GDELT_BASE_COLS, *TOPIC_NEWS_COLS, *SECTOR_NEWS_COLS,
             "news_count_roll3", "news_tone_roll3"]
NEWS_COVERAGE_COLS = ["news_coverage_observed", "news_coverage_masked", "news_coverage_run_days"]
SANCTION_COLS = [
    "ev_targeted_n", "ev_tightening", "ev_easing",
    "ev_targeted_3d", "ev_targeted_5d",
    "ev_tightening_3d", "ev_tightening_5d", "ev_tightening_3d_decay", "ev_tightening_5d_decay",
    "ev_easing_3d", "ev_easing_5d", "ev_easing_3d_decay", "ev_easing_5d_decay",
    "ev_days_since_tightening",
]
# Intensity features use the derived event attributes (severity 1-3, entity
# counts, measure types). They form a separate ablation so the established
# ``price+sanctions`` set stays comparable with earlier runs.
INTENSITY_COLS = [
    "ev_severity_5d", "ev_severity_20d", "ev_major_20d", "ev_days_since_major",
    "ev_log_designated_5d", "ev_trade_measure_5d",
]
# Confound separation (DL-016): targeted tightening split by whether markets
# could see it coming.  ``sched``/``surprise`` use the rule-based
# ``anticipated`` event attribute; ``primed``/``unprimed`` use a data-driven
# label: sanctions-topic news volume in the five sessions before the event was
# more than PRIMED_Z_THRESHOLD standard deviations above its prior 60-session
# norm.  Both labels use only information dated before the event day.
SCHEDULE_COLS = [
    f"ev_tightening_{label}_{suffix}"
    for label in ("sched", "surprise")
    for suffix in ("5d", "5d_decay")
]
PRIMED_COLS = [
    f"ev_tightening_{label}_{suffix}"
    for label in ("primed", "unprimed")
    for suffix in ("5d", "5d_decay")
]
PRIMED_PRE_WINDOW = 5
PRIMED_BASELINE_WINDOW = 60
PRIMED_Z_THRESHOLD = 1.0
# These fields are deliberately excluded from ``SANCTION_COLS`` and from the
# M2 model.  They mark all included sanctions-release weeks for conditional
# reporting; an untagged release must not become an asset-specific predictor.
REGIME_EVENT_COLS = ["ev_sanctions_event_n", "ev_sanctions_event_5d"]


def load_news_features(path: str | Path | None = None) -> pd.DataFrame | None:
    """Load gold daily GDELT features or a legacy ``date, sentiment`` table.

    The standard path is ``data/gold/news/news_daily.csv``.  A ``ticker``
    column remains supported for an externally curated asset-specific series.
    """
    path = Path(path or config.GOLD_NEWS)
    try:
        news = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        log.warning("No daily GDELT/news file at %s: news models will be skipped.", path)
        return None
    if "date" not in news.columns:
        raise ValueError(f"News feature file must contain a date column: {path}")
    if not ({"sentiment", "news_tone", "sent"} & set(news.columns)):
        raise ValueError(f"News feature file needs sentiment, sent, or news_tone: {path}")
    news["date"] = pd.to_datetime(news["date"], errors="coerce").dt.normalize()
    news = news.loc[news["date"].notna()].copy()
    return news


def load_sentiment(path: str | Path | None = None) -> pd.DataFrame | None:
    """Compatibility alias for callers that still use the old function name."""
    return load_news_features(path)


def _targeted_events(events: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Retain only reviewed event tags that match an asset's economic sector."""
    sectors = set(config.SANCTIONS_ASSET_SECTORS.get(asset, ()))
    if events.empty or not sectors or "sector_tags" not in events:
        return events.iloc[0:0].copy()
    mask = events["sector_tags"].fillna("").astype(str).map(
        lambda value: bool({part.strip().lower() for part in value.split(";") if part.strip()} & sectors)
    )
    return events.loc[mask].copy()


def _decayed_event_sum(values: pd.Series, window: int, half_life: float = 2.0) -> pd.Series:
    """Causal exponentially decayed event history, with today's weight equal to one."""
    return sum(
        (0.5 ** (lag / half_life)) * values.shift(lag).fillna(0.0)
        for lag in range(int(window))
    )


def _split_tightening_features(index: pd.DatetimeIndex, tight: pd.DataFrame, flag: pd.Series,
                               labels: tuple[str, str]) -> pd.DataFrame:
    """5-day count and decayed history of tightening events split by a 0/1 flag."""
    out = pd.DataFrame(index=index)
    for label, wanted in zip(labels, (True, False)):
        subset = tight.loc[flag.eq(wanted)] if not tight.empty else tight
        daily = (subset.groupby("event_day")["event_id"].count().reindex(index).fillna(0.0)
                 if not subset.empty else pd.Series(0.0, index=index))
        out[f"ev_tightening_{label}_5d"] = daily.rolling(5, min_periods=1).sum()
        out[f"ev_tightening_{label}_5d_decay"] = _decayed_event_sum(daily, 5)
    return out


def news_primed_flags(event_days: pd.Series, sanctions_news: pd.Series | None) -> pd.Series:
    """True when sanctions news was unusually heavy in the sessions *before* an event.

    For an event on session ``t`` the pre-event mean covers ``t-5..t-1`` and
    the baseline covers the preceding 60 sessions.  Nothing from ``t`` or later
    is used.  A missing (masked) news window gives ``False``: the event is then
    treated as unprimed rather than guessed.
    """
    if sanctions_news is None or sanctions_news.empty or event_days.empty:
        return pd.Series(False, index=event_days.index)
    volume = np.log1p(pd.to_numeric(sanctions_news, errors="coerce"))
    pre = volume.shift(1).rolling(PRIMED_PRE_WINDOW, min_periods=PRIMED_PRE_WINDOW).mean()
    base = volume.shift(1 + PRIMED_PRE_WINDOW).rolling(PRIMED_BASELINE_WINDOW, min_periods=20)
    z = (pre - base.mean()) / base.std().replace(0, np.nan)
    values = z.reindex(pd.to_datetime(event_days)).to_numpy()
    return pd.Series(np.nan_to_num(values, nan=-np.inf) > PRIMED_Z_THRESHOLD, index=event_days.index)


def _event_features(index: pd.DatetimeIndex, events: pd.DataFrame, asset: str,
                    sanctions_news: pd.Series | None = None) -> pd.DataFrame:
    """Targeted, direction-separated sanctions features per asset trading day.

    ``sanctions_news`` is the asset's aligned daily sanctions-topic article
    count; it is only used for the news-primed/unprimed split.
    """
    included = events.copy()
    if "include" in included:
        include = included["include"]
        included = included.loc[
            pd.to_numeric(include, errors="coerce").eq(1)
            | include.astype("string").str.strip().str.lower().isin({"true", "yes", "y"})
        ]
    if included.empty:
        regime = pd.DataFrame(0.0, index=index, columns=REGIME_EVENT_COLS)
    else:
        regime = included.groupby("event_day").agg(
            ev_sanctions_event_n=("event_id", "count")
        ).reindex(index).fillna(0.0)
        regime["ev_sanctions_event_5d"] = regime["ev_sanctions_event_n"].rolling(5, min_periods=1).sum()

    selected = _targeted_events(included, asset)
    if selected.empty:
        daily = pd.DataFrame(0.0, index=index, columns=["ev_targeted_n", "ev_tightening", "ev_easing"])
    else:
        selected = selected.assign(
            tightening=pd.to_numeric(selected["tightening"], errors="coerce").fillna(0).astype(int),
            easing=pd.to_numeric(selected["easing"], errors="coerce").fillna(0).astype(int),
        )
        daily = selected.groupby("event_day").agg(
            ev_targeted_n=("event_id", "count"),
            ev_tightening=("tightening", "sum"),
            ev_easing=("easing", "sum"),
        ).reindex(index).fillna(0.0)
    for direction in ("targeted", "tightening", "easing"):
        source = daily[f"ev_{direction}_n"] if direction == "targeted" else daily[f"ev_{direction}"]
        for window in (3, 5):
            daily[f"ev_{direction}_{window}d"] = source.rolling(window, min_periods=1).sum()
            if direction != "targeted":
                daily[f"ev_{direction}_{window}d_decay"] = _decayed_event_sum(source, window)
    positions = np.arange(len(daily), dtype=float)
    last_tightening = pd.Series(
        np.where(daily["ev_tightening"].values > 0, positions, np.nan), index=index
    ).ffill()
    daily["ev_days_since_tightening"] = (positions - last_tightening.values)
    daily["ev_days_since_tightening"] = daily["ev_days_since_tightening"].fillna(30).clip(upper=30)
    daily = daily.join(_intensity_features(index, selected))
    if selected.empty:
        tight = selected
    else:
        tight = selected.loc[pd.to_numeric(selected["tightening"], errors="coerce").fillna(0).astype(int).eq(1)]
    anticipated = pd.to_numeric(tight.get("anticipated", pd.Series(np.nan, index=tight.index)),
                                errors="coerce").fillna(0).eq(1)
    daily = daily.join(_split_tightening_features(index, tight, anticipated, ("sched", "surprise")))
    primed = news_primed_flags(tight["event_day"], sanctions_news) if not tight.empty \
        else pd.Series(False, index=tight.index)
    daily = daily.join(_split_tightening_features(index, tight, primed, ("primed", "unprimed")))
    return daily.join(regime).reindex(
        columns=[*SANCTION_COLS, *INTENSITY_COLS, *SCHEDULE_COLS, *PRIMED_COLS, *REGIME_EVENT_COLS],
        fill_value=0.0,
    )


def _intensity_features(index: pd.DatetimeIndex, selected: pd.DataFrame) -> pd.DataFrame:
    """Severity-weighted and measure-specific history of targeted tightening events.

    Missing attributes count as zero intensity only for the event itself; a
    day without events is a genuine zero.  ``ev_days_since_major`` is capped
    at 60 trading days, like ``ev_days_since_tightening`` is capped at 30.
    """
    out = pd.DataFrame(index=index)
    tight = selected
    if not tight.empty:
        tight = tight.loc[pd.to_numeric(tight["tightening"], errors="coerce").fillna(0).astype(int).eq(1)]
    if tight.empty:
        for col in INTENSITY_COLS:
            out[col] = 0.0
        out["ev_days_since_major"] = 60.0
        return out
    severity = pd.to_numeric(tight.get("severity", pd.Series(1, index=tight.index)), errors="coerce").fillna(1)
    designated = pd.to_numeric(tight.get("n_designated", pd.Series(np.nan, index=tight.index)), errors="coerce")
    measures = tight.get("measure_types", pd.Series("", index=tight.index)).fillna("").astype(str)
    trade = measures.map(lambda v: bool({"import_ban", "export_ban", "price_cap"} & set(v.split(";"))))
    tight = tight.assign(_sev=severity, _major=(severity >= 3).astype(float),
                         _logdes=np.log1p(designated.fillna(0)), _trade=trade.astype(float))
    daily = tight.groupby("event_day")[["_sev", "_major", "_logdes", "_trade"]].sum().reindex(index).fillna(0.0)
    out["ev_severity_5d"] = daily["_sev"].rolling(5, min_periods=1).sum()
    out["ev_severity_20d"] = daily["_sev"].rolling(20, min_periods=1).sum()
    out["ev_major_20d"] = daily["_major"].rolling(20, min_periods=1).sum()
    out["ev_log_designated_5d"] = daily["_logdes"].rolling(5, min_periods=1).sum()
    out["ev_trade_measure_5d"] = daily["_trade"].rolling(5, min_periods=1).sum()
    positions = np.arange(len(index), dtype=float)
    last = pd.Series(np.where(daily["_major"].values > 0, positions, np.nan), index=index).ffill()
    out["ev_days_since_major"] = pd.Series(positions - last.values, index=index).fillna(60).clip(upper=60)
    return out


def _aggregate_news_by_date(news: pd.DataFrame) -> pd.DataFrame:
    """Collapse duplicate source rows while respecting count vs. score fields."""
    data = news.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data = data.loc[data["date"].notna()].copy()
    if data.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    numeric = [
        column for column in data.columns
        if column not in {"date", "ticker"} and pd.api.types.is_numeric_dtype(data[column])
    ]
    # CSV columns may have been read as text in a user-provided legacy file.
    for column in data.columns:
        if column in {"date", "ticker"} or column in numeric:
            continue
        coerced = pd.to_numeric(data[column], errors="coerce")
        if coerced.notna().any():
            data[column] = coerced
            numeric.append(column)
    if not numeric:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="date"))
    aggregations = {
        column: (
            "max" if column in {"news_coverage_masked", "news_coverage_run_days"}
            else "sum" if column.endswith("_count")
            else "mean"
        )
        for column in numeric
    }
    return data.groupby("date", sort=True).agg(aggregations)


def _asset_news_calendar(news: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Choose the US or XETRA daily series before mapping it to trading dates."""
    selected = news.copy()
    if "ticker" in selected.columns:
        selected = selected[selected["ticker"].astype(str).str.upper() == asset.upper()]
    if asset != "RHM" or "eu_news_tone" not in selected:
        return selected
    european = [column for column in selected if column.startswith("eu_")]
    calendar = selected.loc[:, ["date", *european]].rename(
        columns={column: column.removeprefix("eu_") for column in european}
    )
    return calendar


def _add_sector_news_features(aligned: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Form one asset-targeted V2Tone stream from its configured topic groups."""
    out = aligned.copy()
    topics = config.NEWS_ASSET_TOPICS.get(asset, ())
    count_columns = [f"news_{topic}_count" for topic in topics if f"news_{topic}_count" in out]
    tone_columns = [f"news_{topic}_tone" for topic in topics if f"news_{topic}_tone" in out]
    masked = out["news_coverage_masked"].astype(bool) if "news_coverage_masked" in out else pd.Series(False, index=out.index)
    if not count_columns or not tone_columns:
        out["news_sector_tone"] = np.nan if masked.any() else 0.0
        out["news_sector_count"] = np.nan if masked.any() else 0.0
        out["news_sector_share"] = np.nan if masked.any() else 0.0
        return out
    counts = out[count_columns].apply(pd.to_numeric, errors="coerce")
    tone = out[tone_columns].apply(pd.to_numeric, errors="coerce")
    # Topic groups can overlap (for example military/conflict).  Use the
    # largest topic count for volume and a count-weighted tone for direction.
    volume = counts.max(axis=1)
    numerator = sum(
        out[f"news_{topic}_count"] * out[f"news_{topic}_tone"]
        for topic in topics
        if f"news_{topic}_count" in out and f"news_{topic}_tone" in out
    )
    weight = counts.sum(axis=1)
    out["news_sector_tone"] = (numerator / weight.replace(0, np.nan)).fillna(0.0)
    out["news_sector_count"] = volume.fillna(0.0)
    out["news_sector_share"] = (volume / out["news_count"].replace(0, np.nan)).fillna(0.0)
    out.loc[masked, SECTOR_NEWS_COLS] = np.nan
    return out


def _align_news_to_trading_days(index: pd.DatetimeIndex, news: pd.DataFrame | None,
                                 asset: str) -> pd.DataFrame:
    """Map the asset's exchange-specific available news to trading sessions."""
    empty = pd.DataFrame(0.0, index=index, columns=ALIGN_NEWS_COLS)
    for column in NEWS_COVERAGE_COLS:
        empty[column] = False if column != "news_coverage_run_days" else 0
    if news is None or news.empty or index.empty:
        empty["sent"] = 0.0
        empty["sent_roll3"] = 0.0
        empty["news_count_roll3"] = 0.0
        empty["news_tone_roll3"] = 0.0
        return _add_sector_news_features(empty, asset)

    selected = _asset_news_calendar(news, asset)
    daily = _aggregate_news_by_date(selected)
    if daily.empty:
        empty["sent"] = 0.0
        empty["sent_roll3"] = 0.0
        empty["news_count_roll3"] = 0.0
        empty["news_tone_roll3"] = 0.0
        return _add_sector_news_features(empty, asset)

    valid = daily.index.searchsorted(index.min(), side="left")
    daily = daily.iloc[valid:]
    positions = index.searchsorted(daily.index, side="left")
    usable = positions < len(index)
    daily = daily.iloc[usable].copy()
    daily.index = index[positions[usable]]
    # Weekend/holiday news and any same-session source rows now share one
    # trading date. Counts add up; all other GDELT metrics remain means.
    aggregations = {
        column: (
            "max" if column in {"news_coverage_masked", "news_coverage_run_days"}
            else "sum" if column.endswith("_count")
            else "mean"
        )
        for column in daily.columns
    }
    daily = daily.groupby(level=0, sort=True).agg(aggregations)

    aligned = empty.copy()
    if "news_coverage_masked" in daily:
        masked = daily["news_coverage_masked"].reindex(index).fillna(0).astype(float).gt(0)
    else:
        masked = pd.Series(False, index=index)
    aligned["news_coverage_masked"] = masked
    if "news_coverage_observed" in daily:
        aligned["news_coverage_observed"] = daily["news_coverage_observed"].reindex(index).fillna(0).astype(float).gt(0)
    if "news_coverage_run_days" in daily:
        aligned["news_coverage_run_days"] = daily["news_coverage_run_days"].reindex(index).fillna(0)
    for column in ALIGN_NEWS_COLS:
        if column in daily:
            values = daily[column].reindex(index)
            aligned[column] = values.where(masked, values.fillna(0.0))
    # Daily GDELT output calls the tone ``sentiment`` for compatibility.  A
    # user-created legacy daily file may instead call it ``sent``.
    sentiment_col = next((column for column in ("sent", "sentiment", "news_tone") if column in daily), None)
    if sentiment_col:
        sentiment = daily[sentiment_col].reindex(index)
        aligned["sent"] = sentiment.where(masked, sentiment.fillna(0.0))
    else:
        aligned["sent"] = np.nan if masked.any() else 0.0
    # Require a fully observed lookback: a rolling aggregate that spans a
    # source outage must remain missing rather than compressing the outage to
    # a zero-news observation.
    aligned["sent_roll3"] = aligned["sent"].rolling(3, min_periods=3).mean()
    aligned["news_count_roll3"] = aligned["news_count"].rolling(3, min_periods=3).sum()
    aligned["news_tone_roll3"] = aligned["news_tone"].rolling(3, min_periods=3).mean()
    return _add_sector_news_features(aligned, asset)


def build_panel(prices: pd.DataFrame, aligned_events: pd.DataFrame, news: pd.DataFrame | None,
                start, end, lags: int | None = None) -> pd.DataFrame:
    """Stack retained assets into a date-indexed, model-ready gold panel.

    When news features are supplied, the whole panel is restricted to the
    observed news-data window.  This prevents dates before the corpus begins
    (or after it ends) from being mistaken for legitimate zero-news days and
    keeps every ablation on the same evaluation sample.
    """
    lags = lags or config.LAGS
    frames = []
    panel_start, panel_end = pd.Timestamp(start), pd.Timestamp(end)
    if news is not None and not news.empty and "date" in news.columns:
        news_dates = pd.to_datetime(news["date"], errors="coerce").dropna().dt.normalize()
        if not news_dates.empty:
            panel_start = max(panel_start, news_dates.min())
            panel_end = min(panel_end, news_dates.max())
    if panel_end < panel_start:
        return pd.DataFrame()
    # A legacy `date, sentiment` file remains supported, but should not be
    # labelled as a full GDELT ablation simply because zero-filled columns were
    # added for alignment.
    has_gdelt_features = news is not None and any(column in news.columns for column in GDELT_BASE_COLS)
    for asset_type, assets in config.ASSETS.items():
        for asset in assets:
            if asset not in prices.columns:
                continue
            series = prices[asset].dropna()
            returns = series.pct_change(fill_method=None)
            frame = pd.DataFrame({"ret": returns})
            for lag in range(1, lags + 1):
                frame[f"ret_lag{lag}"] = returns.shift(lag)
            frame["fwd1"] = returns.shift(-1)
            frame["fwd5"] = series.shift(-5) / series - 1

            events = aligned_events[aligned_events["asset"] == asset].dropna(subset=["event_day"])
            aligned_news = _align_news_to_trading_days(frame.index, news, asset) if news is not None else None
            sanctions_news = (aligned_news["news_sanctions_count"]
                              if aligned_news is not None and "news_sanctions_count" in aligned_news else None)
            frame = frame.join(_event_features(frame.index, events, asset, sanctions_news))
            if news is not None:
                columns = [*NEWS_COLS, *NEWS_COVERAGE_COLS] if has_gdelt_features else SENTIMENT_COLS
                frame = frame.join(aligned_news[columns])
            frame["asset"], frame["asset_type"] = asset, asset_type
            frames.append(frame.loc[panel_start:panel_end])
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames)
    return panel.dropna(subset=["ret", f"ret_lag{lags}", "fwd1"])


def feature_sets(panel: pd.DataFrame, lags: int | None = None) -> dict[str, list[str]]:
    """Feature-set ablations, retaining old sentiment labels for comparability."""
    lags = lags or config.LAGS
    price = [f"ret_lag{lag}" for lag in range(1, lags + 1)]
    sanctions = [column for column in SANCTION_COLS if column in panel.columns]
    intensity = [column for column in INTENSITY_COLS if column in panel.columns]
    sets = {"price_only": price, "price+sanctions": price + sanctions}
    if intensity:
        sets["price+sanctions+intensity"] = price + sanctions + intensity
    war = [column for column in ("news_war_count", "news_war_tone") if column in panel.columns]
    if len(war) == 2:
        # Quick single-split view of the war-news separation; the walk-forward
        # W1/M5 comparison in evaluate.py is the one to report.
        sets["price+war_news"] = price + war
        sets["price+war_news+sanctions"] = price + war + sanctions
    if set(SENTIMENT_COLS).issubset(panel.columns):
        sets["price+sentiment"] = price + SENTIMENT_COLS
        sets["price+sentiment+sanctions"] = price + SENTIMENT_COLS + sanctions
    rich_news = [column for column in NEWS_COLS if column in panel.columns]
    # At least one GDELT-specific feature beyond the legacy sentiment pair.
    if any(column.startswith("news_") for column in rich_news):
        sets["price+gdelt_news"] = price + rich_news
        sets["price+gdelt_news+sanctions"] = price + rich_news + sanctions
    return sets


def evaluate(panel: pd.DataFrame, horizons=None, train_frac: float | None = None) -> pd.DataFrame:
    """Compare feature sets chronologically, with an embargo for overlapping targets."""
    horizons = horizons or config.HORIZONS
    train_frac = train_frac or config.TRAIN_FRAC
    rows = []
    for group, group_frame in panel.groupby("asset_type"):
        dates = np.sort(group_frame.index.unique())
        n_train_dates = int(len(dates) * train_frac)
        if n_train_dates < 3 or n_train_dates >= len(dates):
            log.warning("Group %s has too few dates for a split (%d).", group, len(dates))
            continue
        for horizon in horizons:
            target = f"fwd{horizon}"
            data = group_frame.dropna(subset=[target])
            train = data[data.index < dates[max(n_train_dates - horizon, 0)]]
            test = data[data.index >= dates[n_train_dates]]
            if len(train) < 10 or len(test) < 3:
                continue
            y_train_class, y_test_class = (train[target] > 0).astype(int), (test[target] > 0).astype(int)
            majority = int(y_train_class.mean() >= 0.5)
            for name, columns in feature_sets(panel).items():
                row = {
                    "group": group, "horizon": horizon, "feature_set": name,
                    "n_train": len(train), "n_test": len(test),
                    "majority_acc": round(float((y_test_class == majority).mean()), 3),
                }
                if y_train_class.nunique() == 2:
                    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                    classifier.fit(train[columns], y_train_class)
                    row["acc"] = round(float((classifier.predict(test[columns]) == y_test_class).mean()), 3)
                    if y_test_class.nunique() == 2:
                        row["auc"] = round(float(roc_auc_score(y_test_class, classifier.predict_proba(test[columns])[:, 1])), 3)
                regressor = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
                regressor.fit(train[columns], train[target])
                prediction = regressor.predict(test[columns])
                row["rmse"] = round(float(np.sqrt(np.mean((test[target] - prediction) ** 2))), 5)
                row["rmse_predict_zero"] = round(float(np.sqrt(np.mean(test[target] ** 2))), 5)
                row["dir_acc"] = round(float((np.sign(prediction) == np.sign(test[target])).mean()), 3)
                row["note"] = "tiny test sample: indicative only" if len(test) < 30 else ""
                rows.append(row)
    return pd.DataFrame(rows)
