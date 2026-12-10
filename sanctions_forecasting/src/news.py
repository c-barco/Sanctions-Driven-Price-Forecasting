"""Reusable GDELT news cleaning and daily-feature construction.

The rules mirror ``DM&ML_Prueba1_un_mes.ipynb``: BigQuery GKG exports are
deduplicated by URL, records below 100 words are removed, the seven V2Tone
values are converted to numbers, and GDELT UTC timestamps are converted to
New York time.  News at or after the market close is made available on the
following calendar day, so model features cannot see after-close articles.
"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd


log = logging.getLogger(__name__)


TONE_COLUMNS = (
    "tone", "positive", "negative", "polarity", "activity_density",
    "self_group_density", "word_count",
)

# Query filters documented in the DM&ML notebook (duplicates removed and the
# notebook's ``aljazeera.coom`` typo corrected).
DEFAULT_SOURCES = (
    "apnews.com", "dw.com", "euronews.com", "marketwatch.com",
    "theguardian.com", "bbc.co.uk", "bbc.com", "reuters.com",
    "france24.com", "handelsblatt.com", "aljazeera.com", "politico.eu",
    "ft.com", "bloomberg.com",
)
DEFAULT_THEMES = (
    "SANCTIONS", "MILITARY", "ARMEDCONFLICT", "ENV_OIL", "ENV_NATURALGAS",
    "ECON_OILPRICE", "WB_539_OIL_AND_GAS_POLICY_STRATEGY_AND_INSTITUTIONS",
    "TAX_WEAPONS_GUN", "TAX_WEAPONS_BOMB", "WB_549_OIL_AND_GAS_SYSTEMS",
    "POLITICAL_TURMOIL",
)

# Topic aggregates are built from the boolean theme flags retained in the
# project Parquet.  The source has no agriculture/food flag, so no synthetic
# agriculture topic is created for WHEAT.
TOPIC_THEME_GROUPS = {
    "defence": ("is_military", "is_tax_weapons_gun", "is_tax_weapons_bomb"),
    "conflict": ("is_armedconflict", "is_military"),
    "energy": (
        "is_env_oil", "is_env_naturalgas", "is_econ_oilprice",
        "is_wb_539_oil_and_gas_policy_strategy_and_institutions",
        "is_wb_549_oil_and_gas_systems",
    ),
    "sanctions": ("is_sanctions",),
}

RAW_GDELT_COLUMNS = {"DATE", "V2Tone", "V2Themes", "SourceCommonName", "DocumentIdentifier"}
PREPARED_GDELT_COLUMNS = {
    "GKGRECORDID", "SourceCommonName", "DocumentIdentifier", "ts_utc", "ts_ny",
    *TONE_COLUMNS, "original_english",
}
SUPPORTED_NEWS_SUFFIXES = {".csv", ".parquet"}


def _unique(values: Sequence[str] | None) -> list[str]:
    return list(dict.fromkeys(str(value).strip() for value in (values or ()) if str(value).strip()))


def theme_flag_name(theme: str) -> str:
    """Map a GDELT theme to a stable boolean feature name."""
    return "is_" + re.sub(r"[^a-z0-9]+", "_", str(theme).lower()).strip("_")


def _normalise_source(value: object) -> str:
    if pd.isna(value):
        return ""
    value = str(value).strip().lower()
    if "://" in value:
        value = urlparse(value).netloc or value
    return value.removeprefix("www.").split("/")[0]


def _theme_present(themes: pd.Series, theme: str) -> pd.Series:
    """Match a theme token, rather than a substring in another GDELT theme."""
    pattern = rf"(?:^|;)\s*{re.escape(theme)}(?:,|;|$)"
    return themes.fillna("").astype("string").str.contains(pattern, case=False, regex=True, na=False)


def _parse_gkg_dates(values: pd.Series) -> pd.Series:
    text = values.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    return pd.to_datetime(
        text.str.extract(r"(\d{14})", expand=False),
        format="%Y%m%d%H%M%S", utc=True, errors="coerce",
    )


def _deduplicate_articles(articles: pd.DataFrame) -> pd.DataFrame:
    """De-duplicate canonical article rows by URL, with a stable ID fallback."""
    if articles.empty:
        return articles.copy()
    fallback = articles["article_id"].fillna("").astype("string").replace("", pd.NA)
    fallback = fallback.fillna(pd.Series([f"row-{i}" for i in articles.index], index=articles.index))
    key = articles["url"].mask(
        articles["url"].isna() | articles["url"].astype("string").str.strip().eq(""),
        "gkg:" + fallback.astype("string"),
    )
    return articles.assign(_dedupe_key=key).drop_duplicates("_dedupe_key", keep="first").drop(columns="_dedupe_key")


def _available_date_for_exchange(timestamps: pd.Series, timezone: str, close_hour: int,
                                 close_minute: int = 0) -> pd.Series:
    """Return the next available calendar date at one exchange's local close."""
    if not 0 <= int(close_hour) <= 23 or not 0 <= int(close_minute) <= 59:
        raise ValueError("market close hour/minute are out of range")
    local = pd.to_datetime(timestamps, utc=True, errors="coerce").dt.tz_convert(timezone)
    local_naive = local.dt.tz_localize(None)
    available = local_naive.dt.normalize()
    minutes = local_naive.dt.hour * 60 + local_naive.dt.minute
    close_minutes = int(close_hour) * 60 + int(close_minute)
    return available.where(minutes.lt(close_minutes), available + pd.Timedelta(days=1))


def _assign_available_date(articles: pd.DataFrame, close_hour: int,
                           europe_tz: str = "Europe/Berlin", europe_close_hour: int = 17,
                           europe_close_minute: int = 30, *, market_tz: str = "America/New_York",
                           close_minute: int = 0) -> pd.DataFrame:
    """Add US and XETRA no-look-ahead availability dates to canonical rows."""
    articles = articles.copy()
    articles["available_date"] = _available_date_for_exchange(
        articles["ts_utc"], market_tz, close_hour, close_minute
    )
    articles["available_date_europe"] = _available_date_for_exchange(
        articles["ts_utc"], europe_tz, europe_close_hour, europe_close_minute
    )
    return articles


def _empty_articles(themes: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "article_id", "source", "url", "themes", "ts_utc", "ts_ny", "available_date", "available_date_europe",
        *TONE_COLUMNS, "original_english", *(theme_flag_name(t) for t in themes),
    ])


def _empty_daily(themes: Sequence[str]) -> pd.DataFrame:
    columns = [
        "date", "news_count", "news_source_count", "news_tone", "sentiment",
        "news_positive", "news_negative", "news_polarity", "news_activity_density",
        "news_self_group_density", "news_word_count", "news_english_share",
        "news_coverage_observed", "news_coverage_masked", "news_coverage_run_days",
    ]
    for theme in themes:
        label = theme_flag_name(theme).removeprefix("is_")
        columns += [f"news_{label}_count", f"news_{label}_share"]
    for topic in TOPIC_THEME_GROUPS:
        columns += [f"news_{topic}_count", f"news_{topic}_tone"]
    return pd.DataFrame(columns=columns)


def clean_gdelt_articles(
    raw: pd.DataFrame,
    sources: Sequence[str] | None = None,
    themes: Sequence[str] | None = None,
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    min_words: int = 100,
    require_any_theme: bool = True,
    europe_tz: str = "Europe/Berlin",
    europe_close_hour: int = 17,
    europe_close_minute: int = 30,
    close_minute: int = 0,
) -> pd.DataFrame:
    """Create a clean article-level table from a GDELT BigQuery CSV export.

    ``sources=None`` and ``themes=None`` use the choices in the team's DM&ML
    notebook. ``available_date`` is a timezone-naive New York date; the caller
    should roll weekends/holidays to each asset's next actual trading date.
    """
    if not 0 <= int(close_hour) <= 23:
        raise ValueError("close_hour must be between 0 and 23")
    if min_words < 0:
        raise ValueError("min_words must not be negative")
    selected_sources = _unique(DEFAULT_SOURCES if sources is None else sources)
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    if raw.empty:
        return _empty_articles(selected_themes)

    required = {"DATE", "V2Tone", "V2Themes", "SourceCommonName", "DocumentIdentifier"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"GDELT export is missing required columns: {', '.join(missing)}")

    tone = raw["V2Tone"].fillna("").astype("string").str.split(",", n=6, expand=True)
    tone = tone.reindex(columns=range(len(TONE_COLUMNS)))
    tone.columns = list(TONE_COLUMNS)
    tone = tone.apply(pd.to_numeric, errors="coerce")

    article_id = raw.get("GKGRECORDID", pd.Series(pd.NA, index=raw.index)).astype("string")
    themes_raw = raw["V2Themes"].astype("string")
    ts_utc = _parse_gkg_dates(raw["DATE"])
    articles = pd.DataFrame({
        "article_id": article_id,
        "source": raw["SourceCommonName"].map(_normalise_source).astype("string"),
        "url": raw["DocumentIdentifier"].astype("string").str.strip(),
        "themes": themes_raw,
        "ts_utc": ts_utc,
        "ts_ny": ts_utc.dt.tz_convert(market_tz),
    }, index=raw.index)
    articles = pd.concat([articles, tone], axis=1)
    translation = raw.get("TranslationInfo", pd.Series(pd.NA, index=raw.index))
    articles["original_english"] = translation.isna() | translation.astype("string").str.strip().eq("")

    flags: dict[str, pd.Series] = {}
    for theme in selected_themes:
        flags[theme_flag_name(theme)] = _theme_present(themes_raw, theme)
    articles = pd.concat([articles, pd.DataFrame(flags, index=raw.index)], axis=1)

    valid = articles["ts_utc"].notna() & articles["word_count"].ge(min_words)
    if selected_sources:
        valid &= articles["source"].isin(selected_sources)
    if require_any_theme and flags:
        valid &= pd.DataFrame(flags, index=raw.index).any(axis=1)
    articles = articles.loc[valid].copy()

    articles = _deduplicate_articles(articles)
    articles = _assign_available_date(
        articles, close_hour, europe_tz, europe_close_hour, europe_close_minute,
        market_tz=market_tz, close_minute=close_minute,
    )
    return articles.sort_values(["available_date", "ts_ny", "url"], kind="stable").reset_index(drop=True)


def clean_prepared_gdelt_articles(
    prepared: pd.DataFrame,
    sources: Sequence[str] | None = None,
    themes: Sequence[str] | None = None,
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    min_words: int = 100,
    require_any_theme: bool = True,
    europe_tz: str = "Europe/Berlin",
    europe_close_hour: int = 17,
    europe_close_minute: int = 30,
    close_minute: int = 0,
) -> pd.DataFrame:
    """Adapt the project's pre-cleaned GDELT Parquet table to canonical articles.

    ``data/manual/Data_news.parquet`` was created by the team's 2022--2026
    notebook.  It already has parsed tone values and New York timestamps, but
    it no longer contains raw ``DATE``, ``V2Tone``, or ``V2Themes`` fields.
    This adapter therefore validates its own schema, reapplies the configured
    source/word-count filters, and derives availability with the same close
    rule used for raw GDELT CSV exports.
    """
    if not 0 <= int(close_hour) <= 23:
        raise ValueError("close_hour must be between 0 and 23")
    if min_words < 0:
        raise ValueError("min_words must not be negative")
    selected_sources = _unique(DEFAULT_SOURCES if sources is None else sources)
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    if prepared.empty:
        return _empty_articles(selected_themes)

    missing = sorted(PREPARED_GDELT_COLUMNS - set(prepared.columns))
    if missing:
        raise ValueError(
            "Prepared GDELT input is missing required columns: " + ", ".join(missing)
        )

    data = prepared.copy()
    ts_utc = pd.to_datetime(data["ts_utc"], utc=True, errors="coerce")
    # Reading timezone-aware Parquet values through UTC works for both native
    # timestamp columns and the mixed-offset strings present in older exports.
    ts_ny = pd.to_datetime(data["ts_ny"], utc=True, errors="coerce").dt.tz_convert(market_tz)
    article_id = data["GKGRECORDID"].astype("string")
    articles = pd.DataFrame({
        "article_id": article_id,
        "source": data["SourceCommonName"].map(_normalise_source).astype("string"),
        "url": data["DocumentIdentifier"].astype("string").str.strip(),
        "themes": pd.Series(pd.NA, index=data.index, dtype="string"),
        "ts_utc": ts_utc,
        "ts_ny": ts_ny,
    }, index=data.index)
    articles = pd.concat(
        [articles, data.loc[:, list(TONE_COLUMNS)].apply(pd.to_numeric, errors="coerce")], axis=1
    )
    articles["original_english"] = data["original_english"].fillna(False).astype(bool)

    available_flags = []
    missing_flags = []
    for theme in selected_themes:
        flag = theme_flag_name(theme)
        if flag not in data.columns:
            missing_flags.append(theme)
            continue
        articles[flag] = data[flag].fillna(False).astype(bool)
        available_flags.append(flag)
    if missing_flags:
        log.warning(
            "Prepared GDELT input has no stored flags for: %s; those theme features will be omitted.",
            ", ".join(missing_flags),
        )
    if require_any_theme and not available_flags:
        raise ValueError("Prepared GDELT input has no configured theme-flag columns.")

    valid = articles["ts_utc"].notna() & articles["ts_ny"].notna() & articles["word_count"].ge(min_words)
    if selected_sources:
        valid &= articles["source"].isin(selected_sources)
    if require_any_theme:
        valid &= articles[available_flags].any(axis=1)
    articles = articles.loc[valid].copy()
    articles = _deduplicate_articles(articles)
    articles = _assign_available_date(
        articles, close_hour, europe_tz, europe_close_hour, europe_close_minute,
        market_tz=market_tz, close_minute=close_minute,
    )
    return articles.sort_values(["available_date", "ts_ny", "url"], kind="stable").reset_index(drop=True)


def _mark_coverage_gaps(daily: pd.DataFrame, *, gap_min_days: int,
                        near_zero_max_articles: int) -> pd.DataFrame:
    """Insert calendar days and mask sustained near-empty export periods.

    A short empty day can be genuine low coverage.  A run of several dates at
    or below the configured count is instead treated as a source outage.  Its
    GDELT features remain ``NaN`` so downstream models cannot learn that an
    export failure means neutral news.
    """
    if daily.empty:
        return daily
    if gap_min_days < 1 or near_zero_max_articles < 0:
        raise ValueError("coverage gap days must be >= 1 and near-zero articles must be >= 0")
    observed_dates = daily.index
    calendar = pd.date_range(observed_dates.min(), observed_dates.max(), freq="D", name="date")
    out = daily.reindex(calendar)
    out["news_coverage_observed"] = out.index.isin(observed_dates)
    low_coverage = out["news_count"].fillna(0).le(near_zero_max_articles)
    run_group = low_coverage.ne(low_coverage.shift(fill_value=False)).cumsum()
    run_days = low_coverage.groupby(run_group).transform("size").where(low_coverage, 0).astype(int)
    masked = low_coverage & run_days.ge(gap_min_days)
    out["news_coverage_masked"] = masked.astype(bool)
    out["news_coverage_run_days"] = run_days.where(masked, 0).astype(int)

    numeric_columns = out.select_dtypes(include=[np.number]).columns
    # Isolated unavailable dates are retained as a legitimate zero-news day;
    # only a configured sustained run becomes missing source coverage.
    out.loc[~masked, numeric_columns] = out.loc[~masked, numeric_columns].fillna(0.0)
    feature_columns = [
        column for column in numeric_columns
        if column not in {"news_coverage_run_days"}
    ]
    out.loc[masked, feature_columns] = np.nan
    return out


def _aggregate_daily_for_date(articles: pd.DataFrame, date_column: str, themes: Sequence[str],
                              *, coverage_gap_min_days: int,
                              coverage_near_zero_max_articles: int) -> pd.DataFrame:
    """Aggregate one exchange-specific availability-date series."""
    data = articles.copy()
    data["available_date"] = pd.to_datetime(data[date_column], errors="coerce").dt.normalize()
    data = data.loc[data["available_date"].notna()].copy()
    if data.empty:
        return _empty_daily(themes)
    grouped = data.groupby("available_date", sort=True)
    daily = grouped.agg(
        news_count=("source", "size"), news_source_count=("source", "nunique"),
        news_tone=("tone", "mean"), news_positive=("positive", "mean"),
        news_negative=("negative", "mean"), news_polarity=("polarity", "mean"),
        news_activity_density=("activity_density", "mean"),
        news_self_group_density=("self_group_density", "mean"),
        news_word_count=("word_count", "mean"), news_english_share=("original_english", "mean"),
    )
    daily["sentiment"] = daily["news_tone"]
    for theme in themes:
        flag = theme_flag_name(theme)
        if flag in data:
            label = flag.removeprefix("is_")
            count = grouped[flag].sum().astype(int)
            daily[f"news_{label}_count"] = count
            daily[f"news_{label}_share"] = count / daily["news_count"]
    for topic, flags in TOPIC_THEME_GROUPS.items():
        available_flags = [flag for flag in flags if flag in data]
        if not available_flags:
            daily[f"news_{topic}_count"] = 0
            daily[f"news_{topic}_tone"] = 0.0
            continue
        topic_mask = data[available_flags].any(axis=1)
        topic_count = topic_mask.groupby(data["available_date"]).sum().reindex(daily.index, fill_value=0)
        topic_tone = data.loc[topic_mask].groupby("available_date")["tone"].mean().reindex(daily.index)
        daily[f"news_{topic}_count"] = topic_count.astype(int)
        # Absence of a topic is a genuine zero-volume topic day.  It remains
        # distinct from a source outage, which is masked below as NaN.
        daily[f"news_{topic}_tone"] = topic_tone.fillna(0.0)
    daily = _mark_coverage_gaps(
        daily,
        gap_min_days=coverage_gap_min_days,
        near_zero_max_articles=coverage_near_zero_max_articles,
    )
    daily.index.name = "date"
    daily = daily.reset_index()
    base = _empty_daily([]).columns.tolist()
    return daily.reindex(columns=[*base, *(column for column in daily.columns if column not in base)])


def aggregate_daily_news(articles: pd.DataFrame, themes: Sequence[str] | None = None,
                         *, coverage_gap_min_days: int = 3,
                         coverage_near_zero_max_articles: int = 4) -> pd.DataFrame:
    """Aggregate GDELT for US and XETRA availability calendars.

    Unprefixed columns use the US close.  ``eu_`` columns use the Berlin
    17:30 close and are selected only for RHM during asset-panel construction.
    """
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    if articles.empty:
        return _empty_daily(selected_themes)
    required = {"available_date", "source", "tone", "positive", "negative", "polarity",
                "activity_density", "self_group_density", "word_count", "original_english"}
    missing = sorted(required - set(articles.columns))
    if missing:
        raise ValueError(f"Clean news table is missing required columns: {', '.join(missing)}")
    us = _aggregate_daily_for_date(
        articles, "available_date", selected_themes,
        coverage_gap_min_days=coverage_gap_min_days,
        coverage_near_zero_max_articles=coverage_near_zero_max_articles,
    )
    if "available_date_europe" not in articles:
        return us
    europe = _aggregate_daily_for_date(
        articles, "available_date_europe", selected_themes,
        coverage_gap_min_days=coverage_gap_min_days,
        coverage_near_zero_max_articles=coverage_near_zero_max_articles,
    )
    europe = europe.rename(columns={column: f"eu_{column}" for column in europe.columns if column != "date"})
    return us.merge(europe, on="date", how="outer").sort_values("date").reset_index(drop=True)


def discover_news_files(inputs: str | Path | Iterable[str | Path]) -> list[Path]:
    """Find supported raw or prepared news inputs from files or folders."""
    values = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    found: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            found.extend(candidate for candidate in path.rglob("*")
                         if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_NEWS_SUFFIXES)
        elif path.is_file() and path.suffix.lower() in SUPPORTED_NEWS_SUFFIXES:
            found.append(path)
        elif path.suffix.lower() in SUPPORTED_NEWS_SUFFIXES:
            raise FileNotFoundError(f"News input does not exist: {path}")
        else:
            raise ValueError(f"News input must be a CSV or Parquet file, or a directory: {path}")
    return sorted(set(found), key=lambda item: str(item).lower())


def discover_gdelt_csvs(inputs: str | Path | Iterable[str | Path]) -> list[Path]:
    """Compatibility helper returning only raw GDELT CSV exports."""
    return [path for path in discover_news_files(inputs) if path.suffix.lower() == ".csv"]


def _read_news_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    try:
        return pd.read_parquet(path)
    except (ImportError, ValueError) as error:
        message = str(error).lower()
        if "pyarrow" in message or "fastparquet" in message or isinstance(error, ImportError):
            raise RuntimeError(
                f"Reading Parquet news input requires pyarrow. Install dependencies with "
                f"`pip install -r requirements.txt` and retry: {path}"
            ) from error
        raise


def load_gdelt_csvs(inputs: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Read raw GDELT CSV exports; retained for external callers."""
    files = discover_gdelt_csvs(inputs)
    return pd.concat([pd.read_csv(path, low_memory=False) for path in files], ignore_index=True) if files else pd.DataFrame()


def prepare_gdelt_news(
    inputs: str | Path | Iterable[str | Path], *, sources: Sequence[str] | None = None,
    themes: Sequence[str] | None = None, market_tz: str = "America/New_York",
    close_hour: int = 16, min_words: int = 100, require_any_theme: bool = True,
    coverage_gap_min_days: int = 3, coverage_near_zero_max_articles: int = 4,
    europe_tz: str = "Europe/Berlin", europe_close_hour: int = 17,
    europe_close_minute: int = 30, close_minute: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn raw CSV or prepared Parquet GDELT files into canonical news tables."""
    selected_themes = _unique(DEFAULT_THEMES if themes is None else themes)
    files = discover_news_files(inputs)
    if not files:
        return _empty_articles(selected_themes), _empty_daily(selected_themes)

    parts: list[pd.DataFrame] = []
    for path in files:
        raw = _read_news_file(path)
        if raw.empty:
            log.warning("News input is empty and will be ignored: %s", path)
            continue
        if RAW_GDELT_COLUMNS.issubset(raw.columns):
            parts.append(clean_gdelt_articles(
                raw, sources, selected_themes, market_tz, close_hour, min_words, require_any_theme,
                europe_tz, europe_close_hour, europe_close_minute, close_minute,
            ))
        elif PREPARED_GDELT_COLUMNS.issubset(raw.columns):
            parts.append(clean_prepared_gdelt_articles(
                raw, sources, selected_themes, market_tz, close_hour, min_words, require_any_theme,
                europe_tz, europe_close_hour, europe_close_minute, close_minute,
            ))
        else:
            raise ValueError(
                f"Unsupported news schema in {path}. Expected raw GDELT fields "
                f"({', '.join(sorted(RAW_GDELT_COLUMNS))}) or prepared GDELT fields "
                f"({', '.join(sorted(PREPARED_GDELT_COLUMNS))})."
            )
    if not parts:
        return _empty_articles(selected_themes), _empty_daily(selected_themes)
    articles = _deduplicate_articles(pd.concat(parts, ignore_index=True))
    articles = articles.sort_values(["available_date", "ts_ny", "url"], kind="stable").reset_index(drop=True)
    return articles, aggregate_daily_news(
        articles,
        selected_themes,
        coverage_gap_min_days=coverage_gap_min_days,
        coverage_near_zero_max_articles=coverage_near_zero_max_articles,
    )


def audit_daily_news(daily: pd.DataFrame, start, end) -> pd.DataFrame:
    """Summarise usable daily-news coverage for an analysis window."""
    data = daily.copy()
    if "date" not in data.columns:
        raise ValueError("Daily news table must contain a date column.")
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    data = data.loc[data["date"].notna()].copy()
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    in_window = data[data["date"].between(start, end)]
    first = data["date"].min() if not data.empty else pd.NaT
    last = data["date"].max() if not data.empty else pd.NaT
    return pd.DataFrame([{
        "analysis_start": start.date(),
        "analysis_end": end.date(),
        "first_news_date": first.date() if pd.notna(first) else None,
        "last_news_date": last.date() if pd.notna(last) else None,
        "days_before_first_news": max(0, int((first - start).days)) if pd.notna(first) else None,
        "days_after_last_news": max(0, int((end - last).days)) if pd.notna(last) else None,
        "days_with_news": int(in_window["news_count"].gt(0).sum()) if "news_count" in in_window else 0,
        "articles": int(in_window["news_count"].sum(skipna=True)) if "news_count" in in_window else None,
        "masked_coverage_days": int(in_window.get("news_coverage_masked", pd.Series(False, index=in_window.index)).sum()),
        "masked_coverage_runs": int(
            in_window.get("news_coverage_masked", pd.Series(False, index=in_window.index))
            .astype(bool).ne(
                in_window.get("news_coverage_masked", pd.Series(False, index=in_window.index)).astype(bool).shift()
            ).cumsum().where(
                in_window.get("news_coverage_masked", pd.Series(False, index=in_window.index)).astype(bool)
            ).nunique()
        ),
        "has_window_coverage": bool(in_window["news_count"].notna().any()) if "news_count" in in_window else False,
    }])


def news_input_fingerprint(files: Iterable[str | Path], settings: dict) -> str:
    """Hash of the news input files' contents and the settings that shape them."""
    import hashlib
    import json

    digest = hashlib.sha256()
    digest.update(json.dumps(settings, sort_keys=True, default=str).encode("utf-8"))
    for path in sorted(Path(item) for item in files):
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def write_news_tables(articles: pd.DataFrame, daily: pd.DataFrame, articles_path: str | Path,
                      daily_path: str | Path) -> None:
    """Atomically write silver article and gold daily news tables."""
    for table, destination in ((articles, Path(articles_path)), (daily, Path(daily_path))):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.stem}.tmp{destination.suffix}")
        table.to_csv(temporary, index=False)
        os.replace(temporary, destination)
