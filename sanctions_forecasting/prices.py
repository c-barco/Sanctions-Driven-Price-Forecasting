"""Price ingestion, standardisation, and quality checks.

Bronze holds the adjusted-close series returned by Yahoo Finance.  It is
written only when a download actually happens (``download_prices.py`` or
``run_pipeline.py --refresh-prices``/an uncovered period) and is never pruned:
retiring an instrument in config only removes it from silver and gold.  Silver
holds the validated canonical price table and its daily returns.  The mapping
from analytical identifiers (``BRENT``) to Yahoo symbols (``BZ=F``) is kept in
``config/config.yaml`` so downstream modelling never depends on provider names.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Sequence

import pandas as pd

from sanctions_forecasting import config


log = logging.getLogger(__name__)


def all_tickers() -> list[str]:
    """Canonical analytical columns: retained assets plus required benchmarks."""
    assets = [ticker for group in config.ASSETS.values() for ticker in group]
    return list(dict.fromkeys(assets + config.BENCHMARKS))


def normalise_prices(prices: pd.DataFrame, tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Validate dates, provider aliases, order, and numeric price columns."""
    out = prices.copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out = out.loc[out.index.notna()]
    out = out.loc[~out.index.duplicated(keep="last")].sort_index()
    out = out.loc[:, ~out.columns.duplicated(keep="last")]

    # Old caches may still contain Yahoo symbols.  Rename them once while
    # retaining values if a canonical and supplier-named column both exist.
    renamed = {column: config.canonical_symbol(str(column)) for column in out.columns}
    out = out.rename(columns=renamed)
    if out.columns.duplicated().any():
        out = out.T.groupby(level=0, sort=False).first().T

    wanted = list(tickers) if tickers is not None else all_tickers()
    out = out.reindex(columns=wanted).apply(pd.to_numeric, errors="coerce")
    out.index.name = "Date"
    return out.dropna(how="all")


def close_from_yahoo_response(raw: pd.DataFrame | pd.Series, yahoo_symbols: Sequence[str]) -> pd.DataFrame:
    """Extract close values from yfinance's flat and multi-index responses."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    requested = list(yahoo_symbols)
    if isinstance(raw, pd.Series):
        return raw.to_frame(name=requested[0]) if len(requested) == 1 else pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        values: dict[str, pd.Series] = {}
        for symbol in requested:
            matches = [column for column in raw.columns if symbol in column and "Close" in column]
            if matches:
                values[symbol] = raw[matches[0]]
        return pd.DataFrame(values, index=raw.index)
    if "Close" in raw.columns and len(requested) == 1:
        return raw["Close"].to_frame(name=requested[0])
    present = [symbol for symbol in requested if symbol in raw.columns]
    return raw[present].copy() if present else pd.DataFrame(index=raw.index)


def _download_closes(tickers: Sequence[str], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Download a period once and return canonical, not Yahoo-named, columns."""
    import yfinance as yf  # local import keeps offline parsing/tests lightweight

    requested = list(tickers)
    yahoo_symbols = [config.yahoo_symbol(ticker) for ticker in requested]
    raw = yf.download(
        yahoo_symbols,
        start=start.strftime("%Y-%m-%d"),
        # Yahoo treats ``end`` as exclusive; the research-period end is inclusive.
        end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
        group_by="column",
    )
    close = close_from_yahoo_response(raw, yahoo_symbols)
    close = close.rename(columns={config.yahoo_symbol(ticker): ticker for ticker in requested})
    # Yahoo occasionally omits one symbol from a successful bulk response.
    # Retry only the missing item so a temporary supplier quirk does not drop a
    # configured asset from the canonical cache.
    for ticker in requested:
        if ticker in close and not close[ticker].dropna().empty:
            continue
        symbol = config.yahoo_symbol(ticker)
        retry_raw = yf.download(
            [symbol],
            start=start.strftime("%Y-%m-%d"),
            end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            auto_adjust=True,
            progress=False,
            group_by="column",
        )
        retry_close = close_from_yahoo_response(retry_raw, [symbol])
        if symbol in retry_close and not retry_close[symbol].dropna().empty:
            close[ticker] = retry_close[symbol]
    return normalise_prices(close, requested)


def read_prices(path: str | Path, tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Read either a canonical cache or an older Yahoo-symbol cache safely."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=list(tickers) if tickers is not None else all_tickers())
    return normalise_prices(pd.read_csv(path, index_col=0, parse_dates=True), tickers)


def read_price_cache(path: str | Path) -> pd.DataFrame:
    """Read every series stored in a bronze cache, with canonical column names."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path, index_col=0, parse_dates=True)
    columns = list(dict.fromkeys(config.canonical_symbol(str(column)) for column in raw.columns))
    return normalise_prices(raw, columns)


def write_prices(prices: pd.DataFrame, path: str | Path) -> None:
    """Atomically write the bronze adjusted-close table."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    prices.to_csv(temporary, index_label="Date")
    os.replace(temporary, path)


def cache_covers(prices: pd.DataFrame, tickers: Sequence[str], start, end) -> bool:
    """True only if every requested series materially covers the period."""
    if prices.empty or not set(tickers).issubset(prices.columns):
        return False
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    tolerance = pd.Timedelta(days=5)  # market holidays/weekends
    for ticker in tickers:
        series = prices[ticker].dropna()
        if series.empty or series.index.min() > start + tolerance or series.index.max() < end - tolerance:
            return False
    return True


def merge_prices(existing: pd.DataFrame, downloaded: pd.DataFrame,
                 tickers: Sequence[str] | None = None) -> pd.DataFrame:
    """Update a cache with freshly downloaded series without splicing vintages.

    Yahoo's ``auto_adjust`` closes are rescaled after every dividend or split,
    so an older download is on a different adjustment basis.  For each fresh
    series, older history is rescaled by the median fresh/old ratio on the
    overlapping dates before it fills dates the fresh pull does not cover.
    Columns that were not downloaded are kept unchanged.
    """
    old_columns = [str(column) for column in existing.columns] if not existing.empty else []
    fresh_columns = list(tickers) if tickers is not None else [str(column) for column in downloaded.columns]
    columns = list(dict.fromkeys([*old_columns, *fresh_columns]))
    old = normalise_prices(existing, columns) if not existing.empty else pd.DataFrame(columns=columns, dtype=float)
    fresh = normalise_prices(downloaded, fresh_columns)
    index = old.index.union(fresh.index)
    out = old.reindex(index=index, columns=columns)
    for ticker in fresh_columns:
        new = fresh[ticker].dropna()
        if new.empty:
            continue
        previous = old[ticker].dropna() if ticker in old else pd.Series(dtype=float)
        overlap = new.index.intersection(previous.index)
        if len(overlap):
            ratio = float((new.loc[overlap] / previous.loc[overlap]).median())
            if abs(ratio - 1) > 1e-9:
                log.info("Rescaled cached %s history by %.6f to the fresh adjustment basis.", ticker, ratio)
            previous = previous * ratio
        elif not previous.empty:
            log.warning("Fresh %s download does not overlap the cache; older history kept unscaled.", ticker)
        out[ticker] = new.combine_first(previous).reindex(index)
    return normalise_prices(out, columns)


def load_prices(tickers: Sequence[str], start, end, cache_path: str | Path | None = None,
                refresh: bool = False, offline: bool = False) -> pd.DataFrame:
    """Load prices for a requested inclusive period, downloading only when needed.

    The bronze cache is written only after a download, keeps every series it
    already holds, and is never pruned to the configured universe; the
    returned frame contains only ``tickers``.  ``offline=True`` never contacts
    Yahoo and fails if the cache does not cover the period.
    """
    requested = list(dict.fromkeys(tickers))
    if not requested:
        raise ValueError("At least one price column is required.")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        raise ValueError("end must be on or after start")
    cache_path = Path(cache_path or config.BRONZE_PRICES)
    cached = read_prices(cache_path, requested)
    if not refresh and cache_covers(cached, requested, start, end):
        prices = cached
    elif offline:
        raise RuntimeError(
            f"Offline run: the bronze price cache {cache_path} does not cover {start.date()} to {end.date()} "
            "for every requested series. Run download_prices.py with network access first."
        )
    else:
        fresh = _download_closes(requested, start, end)
        if fresh.empty:
            if cached.empty:
                raise RuntimeError("Yahoo Finance returned no usable close prices.")
            log.warning("Yahoo Finance returned no usable prices; using existing bronze cache.")
            prices = cached
        else:
            full_cache = merge_prices(read_price_cache(cache_path), fresh, requested)
            write_prices(full_cache, cache_path)
            prices = normalise_prices(full_cache, requested)
        missing = [ticker for ticker in requested if ticker not in prices or prices[ticker].dropna().empty]
        if missing:
            log.warning("No usable Yahoo Finance data returned for: %s", ", ".join(missing))
    return prices.loc[(prices.index >= start) & (prices.index <= end), requested]


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns, computed separately on each asset's trading dates."""
    return prices.pct_change(fill_method=None)


def write_silver_prices(prices: pd.DataFrame, prices_path: str | Path | None = None,
                        returns_path: str | Path | None = None) -> None:
    """Materialise validated prices and returns in the silver layer."""
    clean = normalise_prices(prices, prices.columns)
    write_prices(clean, prices_path or config.SILVER_PRICES)
    write_prices(compute_returns(clean), returns_path or config.SILVER_RETURNS)


def audit_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """One quality-audit row per retained price series."""
    rets = compute_returns(prices)
    rows = []
    for ticker in prices.columns:
        series = prices[ticker]
        returns = rets[ticker].dropna()
        rows.append({
            "ticker": ticker,
            "first_date": series.first_valid_index(),
            "last_date": series.last_valid_index(),
            "n_rows": int(series.count()),
            "missing_pct": round(100 * series.isna().mean(), 2),
            "zero_return_days": int((returns == 0).sum()),
            "max_abs_return_pct": round(100 * returns.abs().max(), 2) if len(returns) else None,
            "days_over_10pct": int((returns.abs() > 0.10).sum()),
        })
    return pd.DataFrame(rows)


def price_coverage(prices: pd.DataFrame, assets: Sequence[str], start, end,
                   min_coverage: float | None = None, min_observations: int | None = None) -> pd.DataFrame:
    """Report whether each analytical asset has enough in-window price data.

    The wide Yahoo table has a union of exchange trading dates, so coverage is
    intentionally measured against the available table dates rather than a
    single exchange calendar.  This tolerates normal holiday differences while
    exposing unusable series such as an almost entirely missing ticker.
    """
    min_coverage = config.MIN_PRICE_COVERAGE if min_coverage is None else float(min_coverage)
    min_observations = config.MIN_PRICE_OBSERVATIONS if min_observations is None else int(min_observations)
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if min_observations < 1:
        raise ValueError("min_observations must be positive")

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    window = prices.loc[(prices.index >= start) & (prices.index <= end)]
    total_dates = len(window)
    rows = []
    for asset in assets:
        values = window[asset] if asset in window.columns else pd.Series(dtype=float)
        observations = int(values.notna().sum())
        coverage = observations / total_dates if total_dates else 0.0
        rows.append({
            "asset": asset,
            "analysis_start": start.date(),
            "analysis_end": end.date(),
            "available_dates": total_dates,
            "observations": observations,
            "coverage_pct": round(100 * coverage, 2),
            "min_coverage_pct": round(100 * min_coverage, 2),
            "min_observations": min_observations,
            "usable": bool(observations >= min_observations and coverage >= min_coverage),
        })
    return pd.DataFrame(rows)


def validate_price_coverage(prices: pd.DataFrame, assets: Sequence[str], start, end,
                            min_coverage: float | None = None,
                            min_observations: int | None = None) -> pd.DataFrame:
    """Raise a clear error when an analytical asset cannot support modelling."""
    coverage = price_coverage(prices, assets, start, end, min_coverage, min_observations)
    invalid = coverage.loc[~coverage["usable"], "asset"].tolist()
    if invalid:
        details = coverage.loc[~coverage["usable"], ["asset", "observations", "coverage_pct"]]
        raise ValueError(
            "Price-quality gate failed for: " + ", ".join(invalid) + ". "
            "Repair or explicitly exclude these instruments before modelling. "
            f"Details: {details.to_dict(orient='records')}"
        )
    return coverage
