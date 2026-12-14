"""Candidate features for the iterative evaluation (DL-018 onwards).

Every builder returns columns named ``known_*`` whose value on row ``t`` uses
only information available at close ``t``, so they pass
``evaluate.assert_known_features``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting.events import align_to_trading_day
from sanctions_forecasting.features_models import _decayed_event_sum

# --------------------------------------------------------------------------
# Iteration 3: severe sanctions matched to the affected asset (DL-018)
# --------------------------------------------------------------------------
SEVERE_FEATURES = ("known_sev3_matched_n", "known_sev3_matched_decay5", "known_sev3_matched_days_since")
DAYS_SINCE_CAP = 60


def _parts(value) -> set[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return set()
    return {part.strip().lower() for part in str(value).split(";") if part.strip()}


def severe_match(event: pd.Series, asset: str) -> bool:
    """DL-018 matching of a severity-3 release to an asset."""
    tags, measures, programmes = _parts(event.get("sector_tags")), _parts(event.get("measure_types")), _parts(event.get("programs"))
    if asset == "BRENT":
        return "energy" in tags or bool(measures & {"shipping", "price_cap"})
    if asset == "WHEAT":
        return "russia" in programmes or "grain" in tags
    if asset in config.ASSETS.get("defence", []):
        return "defence" in tags
    return False


def severe_events(events: pd.DataFrame) -> pd.DataFrame:
    severity = pd.to_numeric(events["severity"], errors="coerce")
    return events.loc[(severity >= 3) & events["direction"].isin(["tightening", "mixed"])]


def add_severe_sanction_features(data: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add the three iteration-3 features, lagged one session like every sanctions feature."""
    severe = severe_events(events)
    out = []
    for asset, frame in data.groupby("asset", sort=False):
        frame = frame.sort_values("date").copy()
        index = pd.DatetimeIndex(frame["date"])
        matched = severe.loc[[severe_match(row, asset) for _, row in severe.iterrows()]]
        days = pd.Series(
            [align_to_trading_day(d, index, config.AFTER_CLOSE.get(a, False))
             for d, a in zip(pd.to_datetime(matched["date"]), matched["authority"])], dtype="datetime64[ns]"
        ).dropna()
        count = days.value_counts().reindex(index, fill_value=0).astype(float)
        decay = _decayed_event_sum(count, 5)
        position = pd.Series(np.arange(len(index), dtype=float), index=index)
        last = position.where(count > 0).ffill()
        since = (position - last).fillna(DAYS_SINCE_CAP).clip(upper=DAYS_SINCE_CAP)
        # Release time is unknown: an event on day t is usable from t+1.
        frame["known_sev3_matched_n"] = count.shift(1).fillna(0.0).to_numpy()
        frame["known_sev3_matched_decay5"] = decay.shift(1).fillna(0.0).to_numpy()
        frame["known_sev3_matched_days_since"] = since.shift(1).fillna(DAYS_SINCE_CAP).to_numpy()
        out.append(frame)
    return pd.concat(out).sort_values(["asset", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Iteration 4: topic-filtered GDELT tone surprise (DL-019)
# --------------------------------------------------------------------------
SURPRISE_WINDOWS = (5, 20)


def topic_surprise_name(topic: str, window: int) -> str:
    return f"known_topic_{topic}_tone_surprise_{window}"


def topic_surprise_features(asset: str) -> tuple[str, ...]:
    """The asset's configured news topics, two surprise windows each."""
    return tuple(topic_surprise_name(topic, window)
                 for topic in config.NEWS_ASSET_TOPICS.get(asset, ()) for window in SURPRISE_WINDOWS)


def add_topic_surprise_features(data: pd.DataFrame) -> pd.DataFrame:
    """Tone on day t minus its mean over the previous 5 / 20 sessions, per asset and topic.

    ``known_news_{topic}_tone`` on row t is news published before close t, so
    the surprise is known at the origin; the baseline excludes day t itself.
    """
    out = data.sort_values(["asset", "date"]).copy()
    topics = sorted({topic for topics in config.NEWS_ASSET_TOPICS.values() for topic in topics})
    for topic in topics:
        column = f"known_news_{topic}_tone"
        if column not in out:
            raise ValueError(f"Panel has no {column}; rebuild the gold news features.")
        tone = pd.to_numeric(out[column], errors="coerce")
        grouped = tone.groupby(out["asset"], sort=False)
        for window in SURPRISE_WINDOWS:
            baseline = grouped.transform(lambda s, w=window: s.shift(1).rolling(w, min_periods=w).mean())
            out[topic_surprise_name(topic, window)] = tone - baseline
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Iteration 5: Geopolitical Risk index (DL-020)
# --------------------------------------------------------------------------
GPR_FEATURES = ("known_gpr_log7", "known_gpr_surprise30", "known_gpr_threat_log7")


def gpr_daily_features(gpr: pd.DataFrame) -> pd.DataFrame:
    """Calendar-daily GPR features dated by the *last* day of index data they use."""
    daily = gpr[["GPRD", "GPRD_THREAT"]].astype(float).asfreq("D")
    log_level = np.log1p(daily["GPRD"])
    out = pd.DataFrame(index=daily.index)
    out["known_gpr_log7"] = np.log1p(daily["GPRD"].rolling(7, min_periods=7).mean())
    out["known_gpr_surprise30"] = log_level - log_level.shift(1).rolling(30, min_periods=30).mean()
    out["known_gpr_threat_log7"] = np.log1p(daily["GPRD_THREAT"].rolling(7, min_periods=7).mean())
    return out


def add_gpr_features(data: pd.DataFrame, gpr: pd.DataFrame) -> pd.DataFrame:
    """Attach, to each row dated t, the GPR features computed through calendar day t - 1."""
    features = gpr_daily_features(gpr)
    features.index = features.index + pd.Timedelta(days=1)  # data through d is usable on d + 1
    out = data.sort_values("date").copy()
    joined = pd.merge_asof(out[["date"]].reset_index(), features.reset_index(names="usable_from"),
                           left_on="date", right_on="usable_from", direction="backward")
    for column in GPR_FEATURES:
        out[column] = joined.set_index("index")[column].reindex(out.index)
    return out.sort_values(["asset", "date"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Iteration 6: medium-term price trend (DL-021)
# --------------------------------------------------------------------------
TREND_FEATURES = ("known_trend_mom20", "known_trend_mom60", "known_trend_mom120", "known_trend_ma50_gap")


def trend_features(prices: pd.Series) -> pd.DataFrame:
    """Trend features of one adjusted-close series, each using closes up to and including t."""
    log_price = np.log(prices.dropna().astype(float))
    out = pd.DataFrame(index=log_price.index)
    for window in (20, 60, 120):
        out[f"known_trend_mom{window}"] = log_price - log_price.shift(window)
    level = np.exp(log_price)
    out["known_trend_ma50_gap"] = log_price - np.log(level.rolling(50, min_periods=50).mean())
    return out


def add_trend_features(data: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Join each asset's trend features on its own trading dates."""
    out = []
    for asset, frame in data.groupby("asset", sort=False):
        if asset not in prices:
            raise ValueError(f"No silver prices for {asset}.")
        features = trend_features(prices[asset])
        out.append(frame.merge(features, left_on="date", right_index=True, how="left", validate="one_to_one"))
    return pd.concat(out).sort_values(["asset", "date"]).reset_index(drop=True)
