#!/usr/bin/env python
"""Build the multi-year adjusted-close cache used by ``run_pipeline.py``.

Examples
--------
From the ``sanctions_forecasting`` directory:

    python scripts/download_prices.py
    python scripts/download_prices.py --start 2020-01-01 --end 2026-10-28

The output is the bronze table ``data/bronze/prices/yahoo_adjusted_close.csv``
only; silver prices/returns and the price audit are produced by
``run_pipeline.py``.  Columns use the stable analytical identifiers configured
in ``config/config.yaml`` (for example ``BRENT`` rather than Yahoo's ``BZ=F``).
Downloading a subset with ``--tickers`` updates only those series and keeps
every other series already in the cache.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting.prices import (
    all_tickers, close_from_yahoo_response, merge_prices, normalise_prices, read_price_cache, write_prices,
)


log = logging.getLogger(__name__)

def _download_once(
    downloader: Callable[..., pd.DataFrame], tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp | None
) -> pd.DataFrame:
    """Request adjusted closes once, treating a supplied end date as inclusive."""
    request = {
        "tickers": list(tickers),
        "start": start.strftime("%Y-%m-%d"),
        "auto_adjust": True,
        "progress": False,
        "group_by": "column",
    }
    # Yahoo's end argument is exclusive.  Omitting it deliberately means
    # "latest available close", which is useful for a routinely refreshed cache.
    if end is not None:
        request["end"] = (end + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return close_from_yahoo_response(downloader(**request), tickers)


def download_adjusted_closes(
    tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp | None, downloader: Callable[..., pd.DataFrame] | None = None
) -> pd.DataFrame:
    """Download canonical columns in bulk, then retry omitted Yahoo symbols."""
    if not tickers:
        raise ValueError("At least one ticker is required.")

    if downloader is None:
        import yfinance as yf  # kept local so offline tests do not need yfinance

        downloader = yf.download

    canonical = list(tickers)
    yahoo_symbols = [config.yahoo_symbol(ticker) for ticker in canonical]
    prices = _download_once(downloader, yahoo_symbols, start, end)
    prices = prices.rename(columns={config.yahoo_symbol(ticker): ticker for ticker in canonical})
    missing = [ticker for ticker in canonical if ticker not in prices or prices[ticker].dropna().empty]

    # A bulk Yahoo request can occasionally omit an otherwise valid symbol.
    # Retrying just those symbols avoids discarding the successfully downloaded
    # portion of a large dataset.
    for ticker in missing:
        yahoo_symbol = config.yahoo_symbol(ticker)
        retried = _download_once(downloader, [yahoo_symbol], start, end)
        if yahoo_symbol in retried and not retried[yahoo_symbol].dropna().empty:
            prices[ticker] = retried[yahoo_symbol]

    return normalise_prices(prices, canonical)


def parse_date(value: str, option: str) -> pd.Timestamp:
    """Give a concise CLI error for invalid date arguments."""
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{option} must be a date such as 2022-01-01") from error
    if pd.isna(parsed):
        raise argparse.ArgumentTypeError(f"{option} must be a date such as 2022-01-01")
    if parsed.tz is not None:
        parsed = parsed.tz_localize(None)
    return parsed.normalize()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=parse_date(config.PRICE_START, "--start"),
                        type=lambda value: parse_date(value, "--start"),
                        help=f"first requested date, including history buffer (default: {config.PRICE_START})")
    parser.add_argument("--end", default=parse_date(config.PRICE_END, "--end"),
                        type=lambda value: parse_date(value, "--end"),
                        help=f"last requested date, including target buffer (default: {config.PRICE_END})")
    parser.add_argument("--output", type=Path, default=config.BRONZE_PRICES,
                        help="pipeline price-cache CSV to write")
    parser.add_argument("--tickers", nargs="+", default=all_tickers(), metavar="TICKER",
                        help="canonical instrument ids to download (default: retained assets and benchmarks)")
    parser.add_argument("--no-merge", action="store_true",
                        help="discard older history of the downloaded series (other series are kept)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.end is not None and args.end < args.start:
        raise SystemExit("--end must be on or after --start")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    tickers = list(dict.fromkeys(args.tickers))
    downloaded = download_adjusted_closes(tickers, args.start, args.end)
    if downloaded.empty:
        raise RuntimeError("Yahoo Finance returned no usable close prices; the existing cache was not changed.")

    missing_from_download = [ticker for ticker in tickers if downloaded[ticker].dropna().empty]
    if missing_from_download:
        log.warning("No usable Yahoo Finance data returned for: %s", ", ".join(missing_from_download))

    cache = read_price_cache(args.output)
    if args.no_merge and not cache.empty:
        cache = cache.drop(columns=[ticker for ticker in tickers if ticker in cache.columns])
    prices = merge_prices(cache, downloaded, tickers)
    write_prices(prices, args.output)
    first, last = prices.index.min().date(), prices.index.max().date()
    log.info("Wrote %d dates x %d series to %s (%s to %s); updated: %s", len(prices), len(prices.columns),
             args.output, first, last, ", ".join(tickers))
    log.info("Run scripts/run_pipeline.py to rebuild silver prices and the price audit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
