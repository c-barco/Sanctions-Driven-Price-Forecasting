"""Offline checks for the GDELT transformations used by the forecasting model."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import news  # noqa: E402
from src.news import (  # noqa: E402
    aggregate_daily_news,
    clean_gdelt_articles,
    clean_prepared_gdelt_articles,
    discover_news_files,
    prepare_gdelt_news,
)


def _raw_gdelt() -> pd.DataFrame:
    """Small fixture in the same shape exported by the DM&ML BigQuery query."""
    return pd.DataFrame(
        {
            "GKGRECORDID": ["a", "b", "duplicate-a", "too-short", "wrong-source", "wrong-theme"],
            # 19:00 UTC is 14:00 New York in March 2022; 22:00 UTC is after
            # the NYSE close and must not become a same-session feature.
            "DATE": [20220301190000, 20220301220000, 20220301230000, 20220301190000, 20220301190000, 20220301190000],
            "SourceCommonName": ["Reuters.com", "reuters.com", "reuters.com", "reuters.com", "example.com", "reuters.com"],
            "DocumentIdentifier": [
                "https://example.test/a",
                "https://example.test/b",
                "https://example.test/a",
                "https://example.test/short",
                "https://example.test/not-allowed",
                "https://example.test/not-selected-theme",
            ],
            "V2Themes": [
                "SANCTIONS,10;ENV_OIL,12",
                "MILITARY,10",
                "SANCTIONS,10",
                "SANCTIONS,10",
                "SANCTIONS,10",
                "SPORTS,10",
            ],
            "V2Tone": [
                "2.0,3.0,1.0,4.0,5.0,6.0,150",
                "-1.0,1.0,3.0,-2.0,5.0,6.0,120",
                "9.0,1.0,1.0,1.0,1.0,1.0,200",
                "0,0,0,0,0,0,99",
                "0,0,0,0,0,0,200",
                "0,0,0,0,0,0,200",
            ],
            "TranslationInfo": [pd.NA, "", pd.NA, pd.NA, pd.NA, pd.NA],
        }
    )


def _prepared_gdelt() -> pd.DataFrame:
    """Small version of the project's already-cleaned Data_news.parquet schema."""
    return pd.DataFrame(
        {
            "GKGRECORDID": ["prepared-a", "prepared-b", "duplicate-a", "too-short"],
            "SourceCommonName": ["reuters.com", "Reuters.com", "reuters.com", "reuters.com"],
            "DocumentIdentifier": [
                "https://example.test/a", "https://example.test/b", "https://example.test/a", "https://example.test/short",
            ],
            "ts_utc": [
                "2022-03-01T19:00:00+00:00", "2022-03-01T22:00:00+00:00",
                "2022-03-01T23:00:00+00:00", "2022-03-01T19:00:00+00:00",
            ],
            # The real Parquet has mixed EST/EDT offsets, so exercise strings
            # rather than assuming pandas receives one fixed timezone dtype.
            "ts_ny": [
                "2022-03-01T14:00:00-05:00", "2022-03-01T17:00:00-05:00",
                "2022-03-01T18:00:00-05:00", "2022-03-01T14:00:00-05:00",
            ],
            "tone": [2.0, -1.0, 9.0, 0.0],
            "positive": [3.0, 1.0, 1.0, 0.0],
            "negative": [1.0, 3.0, 1.0, 0.0],
            "polarity": [4.0, -2.0, 1.0, 0.0],
            "activity_density": [5.0, 5.0, 1.0, 0.0],
            "self_group_density": [6.0, 6.0, 1.0, 0.0],
            "word_count": [150, 120, 200, 99],
            "original_english": [True, True, True, True],
            "is_sanctions": [True, False, True, True],
            "is_military": [False, True, False, False],
            "is_env_oil": [True, False, False, False],
        }
    )


def test_clean_gdelt_articles_applies_notebook_filters_and_close_cutoff():
    articles = clean_gdelt_articles(
        _raw_gdelt(),
        sources=["reuters.com"],
        themes=["SANCTIONS", "MILITARY", "ENV_OIL"],
        close_hour=16,
    )

    # Same URL is deduplicated; short fragments, sources outside the notebook
    # whitelist, and rows outside its selected themes are removed.
    assert list(articles["url"]) == ["https://example.test/a", "https://example.test/b"]
    assert articles["word_count"].tolist() == [150.0, 120.0]
    assert articles["tone"].tolist() == [2.0, -1.0]
    assert articles.loc[0, "is_sanctions"]
    assert articles.loc[0, "is_env_oil"]
    assert articles.loc[1, "is_military"]

    # An article at 17:00 New York is only available for the following
    # trading session, preventing look-ahead in a close-to-close forecast.
    assert articles.loc[0, "available_date"] == pd.Timestamp("2022-03-01")
    assert articles.loc[1, "available_date"] == pd.Timestamp("2022-03-02")
    # 19:00 UTC is 20:00 in Berlin, after XETRA's 17:30 close.  The same
    # article is therefore unavailable to RHM until the next XETRA session.
    assert articles.loc[0, "available_date_europe"] == pd.Timestamp("2022-03-02")
    assert str(articles.loc[0, "ts_ny"].tz) == "America/New_York"


def test_daily_news_features_are_aggregated_by_available_not_publication_date():
    articles = clean_gdelt_articles(
        _raw_gdelt(),
        sources=["reuters.com"],
        themes=["SANCTIONS", "MILITARY", "ENV_OIL"],
        close_hour=16,
    )
    daily = aggregate_daily_news(articles, themes=["SANCTIONS", "MILITARY", "ENV_OIL"])

    assert list(daily["date"]) == [pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02")]
    assert daily["news_count"].tolist() == [1, 1]
    assert daily["news_tone"].tolist() == [2.0, -1.0]
    # `sentiment` remains available as a compatibility alias for existing
    # model code, while the explicit GDELT columns retain their provenance.
    assert daily["sentiment"].tolist() == daily["news_tone"].tolist()
    assert daily["news_sanctions_count"].tolist() == [1, 0]
    assert daily["news_military_count"].tolist() == [0, 1]


def test_prepared_parquet_schema_uses_the_same_close_rule_and_aggregation():
    articles = clean_prepared_gdelt_articles(
        _prepared_gdelt(),
        sources=["reuters.com"],
        themes=["SANCTIONS", "MILITARY", "ENV_OIL"],
        close_hour=16,
    )

    assert list(articles["url"]) == ["https://example.test/a", "https://example.test/b"]
    assert articles["available_date"].tolist() == [pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02")]
    assert str(articles.loc[0, "ts_ny"].tz) == "America/New_York"
    daily = aggregate_daily_news(articles, themes=["SANCTIONS", "MILITARY", "ENV_OIL"])
    assert daily["news_count"].tolist() == [1, 1]
    assert daily["news_tone"].tolist() == [2.0, -1.0]


def test_multi_day_near_empty_news_run_is_masked_not_zero_filled():
    articles = pd.DataFrame({
        "available_date": [pd.Timestamp("2025-06-14")] * 5 + [pd.Timestamp("2025-07-02")] * 5,
        "source": ["reuters.com"] * 10,
        "tone": [-2.0] * 5 + [-1.0] * 5,
        "positive": [1.0] * 10,
        "negative": [3.0] * 5 + [2.0] * 5,
        "polarity": [-2.0] * 5 + [-1.0] * 5,
        "activity_density": [1.0] * 10,
        "self_group_density": [1.0] * 10,
        "word_count": [200.0] * 10,
        "original_english": [True] * 10,
    })

    daily = aggregate_daily_news(
        articles, themes=[], coverage_gap_min_days=3, coverage_near_zero_max_articles=4
    ).set_index("date")

    gap = daily.loc["2025-06-15":"2025-07-01"]
    assert gap["news_coverage_masked"].all()
    assert gap["news_coverage_run_days"].eq(len(gap)).all()
    assert gap["news_count"].isna().all()
    assert gap["news_tone"].isna().all()
    assert daily.loc[pd.Timestamp("2025-06-14"), "news_coverage_masked"] == False
    assert daily.loc[pd.Timestamp("2025-07-02"), "news_count"] == 5


def test_prepared_parquet_file_is_discovered_and_loaded_without_a_real_engine(tmp_path, monkeypatch):
    parquet = tmp_path / "Data_news.parquet"
    csv = tmp_path / "raw.csv"
    ignored = tmp_path / "notes.txt"
    parquet.touch()
    csv.touch()
    ignored.touch()
    assert discover_news_files(tmp_path) == [parquet, csv]

    # The adapter owns format dispatch; mocking the reader keeps this test
    # offline even before a contributor installs the declared pyarrow extra.
    monkeypatch.setattr("src.news.pd.read_parquet", lambda _: _prepared_gdelt())
    articles, daily = prepare_gdelt_news(
        parquet, sources=["reuters.com"], themes=["SANCTIONS", "MILITARY", "ENV_OIL"], close_hour=16
    )
    assert len(articles) == 2
    assert daily["date"].tolist() == [pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02")]


def test_prepared_parquet_missing_required_fields_fails_clearly():
    with pytest.raises(ValueError, match="Prepared GDELT input is missing required columns"):
        clean_prepared_gdelt_articles(_prepared_gdelt().drop(columns="ts_ny"))


def test_configured_close_minute_and_timezone_are_honoured():
    """Regression (m-09): the US close ignored its minutes and timezone setting."""
    articles = pd.DataFrame({"ts_utc": pd.to_datetime(["2024-03-11 20:15:00"], utc=True)})  # 16:15 EDT
    default = news._assign_available_date(articles, 16)
    later_close = news._assign_available_date(articles, 16, close_minute=30)
    london = news._assign_available_date(articles, 16, market_tz="Europe/London")  # 20:15 GMT

    assert default.loc[0, "available_date"] == pd.Timestamp("2024-03-12")
    assert later_close.loc[0, "available_date"] == pd.Timestamp("2024-03-11")
    assert london.loc[0, "available_date"] == pd.Timestamp("2024-03-12")


def test_gold_news_is_rebuilt_when_inputs_or_settings_change(tmp_path, monkeypatch):
    """Regression (M-11): gold news was reused whenever the file merely existed."""
    import json

    import config
    import run_pipeline

    source = tmp_path / "news.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    gold = tmp_path / "news_daily.csv"
    meta = tmp_path / "news_daily.meta.json"
    gold.write_text("date\n", encoding="utf-8")
    monkeypatch.setattr(config, "GOLD_NEWS", gold)
    monkeypatch.setattr(config, "GOLD_NEWS_META", meta)
    settings = {"min_words": 100}

    assert run_pipeline._news_is_stale([source], settings)  # no fingerprint yet
    meta.write_text(json.dumps({"fingerprint": news.news_input_fingerprint([source], settings)}), encoding="utf-8")
    assert not run_pipeline._news_is_stale([source], settings)
    assert run_pipeline._news_is_stale([source], {"min_words": 150})
    source.write_text("a,b\n1,3\n", encoding="utf-8")
    assert run_pipeline._news_is_stale([source], settings)
