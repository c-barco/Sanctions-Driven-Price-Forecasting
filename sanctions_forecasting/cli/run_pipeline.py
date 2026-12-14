#!/usr/bin/env python
"""Run the bronze -> silver -> gold sanctions/news forecasting pipeline.

    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --refresh-prices --refresh-news
    python scripts/run_pipeline.py --news-input data/bronze/news/gdelt
    python scripts/run_pipeline.py --deep
    python scripts/run_pipeline.py --skip-ofac --use-saved-events
    python scripts/run_pipeline.py --offline --use-saved-events   # no network access at all

The analysis dates and retained instruments come from ``../config/config.yaml``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import event_study as es
from sanctions_forecasting import events as ev
from sanctions_forecasting import features_models as fm
from sanctions_forecasting import news as gdelt_news
from sanctions_forecasting import prices as px
from sanctions_forecasting import utils


def _default_news_inputs() -> list[Path]:
    """Prefer raw bronze exports, with the tracked prepared Parquet as fallback."""
    if gdelt_news.discover_news_files(config.BRONZE_NEWS):
        return [config.BRONZE_NEWS]
    if config.MANUAL_NEWS.exists():
        return [config.MANUAL_NEWS]
    return []


def _news_settings() -> dict:
    """Every configuration value that changes the cleaned/daily news tables."""
    close_hour, close_minute = map(int, config.NEWS_MARKET_CLOSE.split(":", maxsplit=1))
    europe_close_hour, europe_close_minute = map(int, config.NEWS_EUROPE_MARKET_CLOSE.split(":", maxsplit=1))
    return {
        "sources": config.NEWS_SOURCES,
        "themes": config.NEWS_THEMES,
        "market_tz": config.NEWS_TIMEZONE,
        "close_hour": close_hour,
        "close_minute": close_minute,
        "min_words": config.NEWS_MIN_WORD_COUNT,
        "coverage_gap_min_days": config.NEWS_COVERAGE_GAP_MIN_DAYS,
        "coverage_near_zero_max_articles": config.NEWS_COVERAGE_NEAR_ZERO_MAX_ARTICLES,
        "europe_tz": config.NEWS_EUROPE_TIMEZONE,
        "europe_close_hour": europe_close_hour,
        "europe_close_minute": europe_close_minute,
    }


def _news_is_stale(files: list[Path], settings: dict) -> bool:
    """True when gold news is missing or was built from other inputs/settings."""
    if not config.GOLD_NEWS.exists() or not config.GOLD_NEWS_META.exists():
        return True
    try:
        stored = json.loads(config.GOLD_NEWS_META.read_text(encoding="utf-8")).get("fingerprint")
    except (OSError, ValueError):
        return True
    return stored != gdelt_news.news_input_fingerprint(files, settings)


def _prepare_news(inputs: list[Path], refresh: bool, log: logging.Logger, start, end,
                  allow_no_news: bool = False) -> pd.DataFrame | None:
    """Build silver/gold news tables and require in-window data by default.

    The tables are rebuilt whenever the input files or the news settings in
    config/config.yaml differ from those recorded next to the gold table.
    """
    files = gdelt_news.discover_news_files(inputs) if inputs else []
    settings = _news_settings()
    should_build = refresh or (_news_is_stale(files, settings) if files else not config.GOLD_NEWS.exists())
    if should_build:
        if files:
            log.info("   cleaning %d GDELT news input(s)", len(files))
            articles, daily = gdelt_news.prepare_gdelt_news(files, **settings)
            gdelt_news.write_news_tables(articles, daily, config.SILVER_NEWS, config.GOLD_NEWS)
            config.GOLD_NEWS_META.write_text(json.dumps({
                "fingerprint": gdelt_news.news_input_fingerprint(files, settings),
                "inputs": [str(path.relative_to(config.ROOT)) if path.is_relative_to(config.ROOT) else str(path)
                           for path in files],
                "settings": settings,
            }, indent=2), encoding="utf-8")
            log.info("   wrote %d cleaned articles and %d daily news rows", len(articles), len(daily))
        else:
            message = (
                "No supported news input found. Add raw GDELT CSVs to "
                f"{config.BRONZE_NEWS} or restore {config.MANUAL_NEWS}."
            )
            if not allow_no_news:
                raise FileNotFoundError(message)
            log.warning("%s Running without news because --allow-no-news was supplied.", message)

    news_features = fm.load_news_features() if config.GOLD_NEWS.exists() else None
    if news_features is None or news_features.empty:
        if allow_no_news:
            log.warning("No usable news features available; continuing because --allow-no-news was supplied.")
            return None
        raise ValueError("News input produced no usable daily features. Use --allow-no-news only for a deliberate ablation.")
    audit = gdelt_news.audit_daily_news(news_features, start, end)
    if not bool(audit.loc[0, "has_window_coverage"]):
        if allow_no_news:
            log.warning("News features do not overlap the analysis window; continuing by explicit opt-out.")
            return None
        raise ValueError(
            f"News features do not overlap the analysis period {pd.Timestamp(start).date()} through "
            f"{pd.Timestamp(end).date()}."
        )
    config.GOLD_QUALITY.mkdir(parents=True, exist_ok=True)
    audit.to_csv(config.GOLD_NEWS_COVERAGE, index=False)
    log.info("   news coverage: %s through %s (%d days with articles; %d masked outage days)",
             audit.loc[0, "first_news_date"], audit.loc[0, "last_news_date"], audit.loc[0, "days_with_news"],
             audit.loc[0, "masked_coverage_days"])
    return news_features


def load_saved_events(path: Path) -> pd.DataFrame:
    """Read the saved silver event table, failing loudly if it is absent."""
    if not path.exists():
        raise SystemExit(
            f"--use-saved-events was given but {path} does not exist. "
            "Run once without --use-saved-events to build it (requires the OFAC cache or network)."
        )
    events = pd.read_csv(path, parse_dates=["date"])
    for column in ev.FLAG_COLUMNS + ["tightening", "easing"]:
        events[column] = events[column].astype(bool)
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=config.START, help="analysis-window start; defaults to config/config.yaml")
    parser.add_argument("--end", default=config.END, help="analysis-window end; defaults to config/config.yaml")
    parser.add_argument("--deep", action="store_true", help="download each OFAC action page")
    parser.add_argument("--skip-ofac", action="store_true", help="do not scrape OFAC")
    parser.add_argument("--use-saved-events", action="store_true", help="reuse silver sanctions events")
    parser.add_argument("--refresh-prices", action="store_true", help="download the requested price period again")
    parser.add_argument("--refresh-news", action="store_true",
                        help="rebuild silver/gold news data from raw CSV or prepared Parquet inputs")
    parser.add_argument("--news-input", type=Path, nargs="+", metavar="CSV_PARQUET_OR_DIR",
                        help="override news input location(s) for this run")
    parser.add_argument("--allow-no-news", action="store_true",
                        help="deliberately run only price/sanctions ablations when no usable news input exists")
    parser.add_argument("--allow-incomplete-prices", action="store_true",
                        help="explicitly exclude instruments that fail the configured price-quality gate")
    parser.add_argument("--refresh-web", action="store_true", help="ignore cached bronze HTML and download again")
    parser.add_argument("--offline", action="store_true",
                        help="never use the network: fail on any price or web-page cache miss")
    args = parser.parse_args(argv)
    if args.offline and (args.refresh_prices or args.refresh_web):
        parser.error("--offline cannot be combined with --refresh-prices or --refresh-web")
    utils.OFFLINE = args.offline

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("pipeline")
    utils.ensure_dirs()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if end < start:
        raise SystemExit("--end must be on or after --start")
    price_start = start - pd.Timedelta(days=config.PRICE_BUFFER_DAYS)
    price_end = end + pd.Timedelta(days=config.FORWARD_BUFFER_DAYS)

    # 1. Bronze Yahoo adjusted closes, then validated silver prices/returns.
    log.info("1/6 prices: %s through %s (with model buffers)", start.date(), end.date())
    # A deliberate incomplete-price diagnostic should be reproducible offline.
    # Re-querying all Yahoo symbols because one known-bad series is incomplete
    # is both noisy and unnecessary; a user can still request a fresh supplier
    # attempt with --refresh-prices.
    cached_prices = px.read_prices(config.BRONZE_PRICES, px.all_tickers())
    if args.allow_incomplete_prices and not args.refresh_prices and not cached_prices.empty:
        prices = cached_prices.loc[(cached_prices.index >= price_start) & (cached_prices.index <= price_end)].copy()
        log.info("   using existing bronze prices for the explicit incomplete-price diagnostic run")
    else:
        prices = px.load_prices(px.all_tickers(), price_start, price_end, refresh=args.refresh_prices,
                                offline=args.offline)
    px.write_silver_prices(prices)
    config.GOLD_QUALITY.mkdir(parents=True, exist_ok=True)
    px.audit_prices(prices).to_csv(config.GOLD_PRICE_AUDIT, index=False)
    configured_assets = [asset for group in config.ASSETS.values() for asset in group]
    coverage = px.price_coverage(prices, configured_assets, start, end)
    coverage.to_csv(config.GOLD_PRICE_COVERAGE, index=False)
    invalid_assets = coverage.loc[~coverage["usable"], "asset"].tolist()
    if invalid_assets and not args.allow_incomplete_prices:
        raise SystemExit(
            "Price-quality gate failed for " + ", ".join(invalid_assets) + ". "
            "Repair the source or explicitly rerun with --allow-incomplete-prices to exclude them. "
            f"See {config.GOLD_PRICE_COVERAGE}."
        )
    if invalid_assets:
        log.warning("Excluding incomplete price series by explicit opt-out: %s", ", ".join(invalid_assets))
    assets = coverage.loc[coverage["usable"], "asset"].tolist()
    if not assets:
        raise SystemExit("No configured assets passed the price-quality gate.")
    analysis_columns = [column for column in [*assets, *config.BENCHMARKS] if column in prices.columns]
    analysis_prices = prices.loc[:, analysis_columns]

    # 2. Bronze BigQuery GDELT export -> silver articles -> gold daily features.
    log.info("2/6 GDELT news")
    news_inputs = args.news_input or _default_news_inputs()
    news_features = _prepare_news(
        news_inputs, args.refresh_news or bool(args.news_input), log, start, end, args.allow_no_news
    )

    # 3. Sanctions events: cached source HTML lives in bronze/web; standardised
    # event tables live in silver/sanctions.
    log.info("3/6 sanctions events")
    saved = config.SILVER_EVENTS
    if args.use_saved_events:
        events = load_saved_events(saved)
    else:
        events = ev.build_events(start, end, deep=args.deep, skip_ofac=args.skip_ofac,
                                 refresh=args.refresh_web)
        saved.parent.mkdir(parents=True, exist_ok=True)
        events.to_csv(saved, index=False)
    relevant = ev.filter_relevant(events)
    relevant.to_csv(config.SILVER_EVENTS_RELEVANT, index=False)
    counts = relevant["authority"].value_counts().to_dict() if not relevant.empty else {}
    log.info("   %d events, %d relevant (%s)", len(events), len(relevant), counts)
    event_audit = ev.audit_event_coverage(relevant, start, end)
    event_audit.to_csv(config.GOLD_EVENT_COVERAGE, index=False)
    for row in event_audit.itertuples(index=False):
        if row.relevant_events == 0 or row.days_from_last_event_to_end is None or row.days_from_last_event_to_end > 180:
            log.warning(
                "   %s event coverage is incomplete: %d relevant events; last event %s.",
                row.authority, row.relevant_events, row.last_event_date,
            )

    # 4. Asset-specific event dates are silver, since exchange calendars vary.
    log.info("4/6 align events to trading days")
    aligned = ev.align_events(relevant, analysis_prices, assets)
    aligned.to_csv(config.SILVER_EVENTS_ALIGNED, index=False)

    # 5. Gold event-study tables.
    log.info("5/6 event study")
    config.GOLD_EVENT_STUDY.mkdir(parents=True, exist_ok=True)
    cars = es.attach_event_info(es.run_event_study(aligned, analysis_prices), relevant)
    cars.to_csv(config.GOLD_EVENT_STUDY_CARS, index=False)
    if not cars.empty:
        es.summarize_cars(cars).to_csv(config.GOLD_EVENT_STUDY_SUMMARY, index=False)
        es.summarize_cars(es.explode_sectors(cars), by=("asset", "sector", "direction", "window")) \
            .to_csv(config.GOLD_EVENT_STUDY_BY_SECTOR, index=False)
    # Coverage: an event without any CAR must be visible, never silently lost.
    config.GOLD_QUALITY.mkdir(parents=True, exist_ok=True)
    coverage = es.event_study_coverage(aligned, cars)
    coverage.to_csv(config.GOLD_EVENT_STUDY_COVERAGE, index=False)
    coverage_problems = es.coverage_warnings(coverage)
    for problem in coverage_problems:
        log.warning("Event study dropped events: %s (see %s)", problem, config.GOLD_EVENT_STUDY_COVERAGE)
    # Robustness: also keep the windows of severity-3 releases out of estimation.
    if "severity" in relevant:
        major = relevant.loc[pd.to_numeric(relevant["severity"], errors="coerce") >= 3, "event_id"]
        robust = es.attach_event_info(
            es.run_event_study(aligned, analysis_prices, exclude_event_ids=major), relevant
        )
        robust.to_csv(config.GOLD_EVENT_STUDY_CARS_EXCL_MAJOR, index=False)
        if not robust.empty:
            es.summarize_cars(robust).to_csv(config.GOLD_EVENT_STUDY_SUMMARY_EXCL_MAJOR, index=False)

    # 6. Gold modelling panel. Models are evaluated only by run_evaluation.py
    # (expanding walk-forward folds); the former single-split ablation was
    # removed because it could not handle masked news-coverage days.
    log.info("6/6 gold feature panel")
    event_features = aligned.merge(relevant, on="event_id")
    panel = fm.build_panel(analysis_prices, event_features, news_features, start, end)
    config.GOLD_FEATURES.mkdir(parents=True, exist_ok=True)
    panel.to_csv(config.GOLD_PANEL)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\nEvents per direction:\n", relevant["direction"].value_counts().to_string())
    totals = coverage[["n_aligned", "n_with_car"]].sum() if not coverage.empty else None
    if totals is not None:
        print(f"\nEvent study coverage: {int(totals['n_with_car'])} of {int(totals['n_aligned'])} "
              f"asset-event pairs have a CAR" + ("" if not coverage_problems else "  ** WARNING: see log **"))
    if not cars.empty:
        print("\nAverage CAR by asset and direction (reaction window [0,1]):")
        summary = es.summarize_cars(cars)
        print(summary[summary["window"] == "[0,1]"].to_string(index=False))
    print(f"\nGold panel: {len(panel)} rows for {panel['asset'].nunique() if not panel.empty else 0} assets.")
    print(f"Gold datasets written under {config.DATA_GOLD}")
    print("Next step: python scripts/run_evaluation.py  (walk-forward model evaluation)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
