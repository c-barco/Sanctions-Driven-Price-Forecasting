"""Offline checks for the pipeline-compatible Yahoo Finance downloader."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from download_prices import download_adjusted_closes  # noqa: E402
from src import prices as pipeline_prices  # noqa: E402
from src.prices import close_from_yahoo_response, merge_prices, normalise_prices  # noqa: E402


def test_close_from_multiindex_yfinance_response():
    index = pd.to_datetime(["2022-03-01", "2022-03-02"])
    columns = pd.MultiIndex.from_tuples([
        ("Close", "LMT"), ("Close", "RTX"), ("Open", "LMT"), ("Open", "RTX"),
    ])
    raw = pd.DataFrame([[10, 20, 9, 19], [11, 21, 10, 20]], index=index, columns=columns)

    close = close_from_yahoo_response(raw, ["LMT", "RTX"])

    assert list(close.columns) == ["LMT", "RTX"]
    assert close.loc[pd.Timestamp("2022-03-02"), "RTX"] == 21


def test_merge_prices_rescales_history_to_the_fresh_adjustment_basis():
    """Regression (M-08): splicing two adjusted-close vintages created a
    spurious return at the boundary."""
    tickers = ["LMT", "RTX"]
    old = pd.DataFrame({"LMT": [100, 101], "RTX": [200, 201]},
                       index=pd.to_datetime(["2022-03-01", "2022-03-02"]))
    fresh = pd.DataFrame({"LMT": [102, 103], "RTX": [None, 202]},
                         index=pd.to_datetime(["2022-03-02", "2022-03-03"]))

    merged = merge_prices(old, fresh, tickers)

    assert list(merged.columns) == tickers
    assert merged.index.name == "Date"
    # Fresh/old ratio on the overlapping date is 102/101; older history follows it.
    assert merged.loc[pd.Timestamp("2022-03-01"), "LMT"] == pytest.approx(100 * 102 / 101)
    assert merged.loc[pd.Timestamp("2022-03-02"), "LMT"] == 102
    returns = merged["LMT"].pct_change().dropna()
    assert returns.iloc[0] == pytest.approx(101 / 100 - 1)
    assert merged.loc[pd.Timestamp("2022-03-02"), "RTX"] == 201
    assert merged.loc[pd.Timestamp("2022-03-03"), "RTX"] == 202


def test_normalise_prices_deduplicates_and_removes_timezone():
    index = pd.DatetimeIndex(["2022-03-02 00:00:00+00:00", "2022-03-01 00:00:00+00:00",
                              "2022-03-02 00:00:00+00:00"])
    raw = pd.DataFrame({"LMT": [101, 100, 102]}, index=index)

    prices = normalise_prices(raw, ["LMT", "RTX"])

    assert prices.index.tz is None
    assert list(prices.index.strftime("%Y-%m-%d")) == ["2022-03-01", "2022-03-02"]
    assert prices.loc[pd.Timestamp("2022-03-02"), "LMT"] == 102
    assert prices["RTX"].isna().all()


def test_download_uses_yahoo_symbol_but_emits_canonical_column():
    calls = []

    def downloader(**kwargs):
        calls.append(kwargs)
        index = pd.to_datetime(["2022-03-01", "2022-03-02"])
        columns = pd.MultiIndex.from_tuples([("Close", "BZ=F")])
        return pd.DataFrame([[100.0], [101.0]], index=index, columns=columns)

    prices = download_adjusted_closes(["BRENT"], pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02"), downloader)

    assert calls[0]["tickers"] == ["BZ=F"]
    assert list(prices.columns) == ["BRENT"]
    assert prices.loc[pd.Timestamp("2022-03-02"), "BRENT"] == 101.0


def test_cached_run_neither_rewrites_nor_prunes_bronze(tmp_path):
    """Regression (M-08): every pipeline run rewrote bronze and deleted the
    history of instruments no longer in the configured universe."""
    index = pd.bdate_range("2022-03-01", periods=8)
    cache = tmp_path / "prices.csv"
    pipeline_prices.write_prices(pd.DataFrame({"LMT": range(1, 9), "RETIRED": range(10, 18)}, index=index), cache)
    before = cache.read_bytes()

    prices = pipeline_prices.load_prices(["LMT"], index.min(), index.max(), cache_path=cache)

    assert list(prices.columns) == ["LMT"]
    assert cache.read_bytes() == before


def test_offline_load_fails_instead_of_downloading(tmp_path):
    index = pd.bdate_range("2022-03-01", periods=8)
    cache = tmp_path / "prices.csv"
    pipeline_prices.write_prices(pd.DataFrame({"LMT": range(1, 9)}, index=index), cache)
    with pytest.raises(RuntimeError, match="Offline"):
        pipeline_prices.load_prices(["LMT", "RTX"], index.min(), index.max(), cache_path=cache, offline=True)


def test_subset_download_keeps_other_cached_series():
    """Regression (M-09): `download_prices.py --tickers X` replaced the cache with one column."""
    index = pd.to_datetime(["2022-03-01", "2022-03-02"])
    cache = pd.DataFrame({"LMT": [100.0, 101.0], "RTX": [200.0, 201.0]}, index=index)
    fresh = pd.DataFrame({"LMT": [101.0, 102.0]}, index=pd.to_datetime(["2022-03-02", "2022-03-03"]))

    merged = merge_prices(cache, fresh, ["LMT"])

    assert list(merged.columns) == ["LMT", "RTX"]
    assert merged.loc[pd.Timestamp("2022-03-02"), "RTX"] == 201.0


def test_cli_no_longer_carries_its_own_price_helpers():
    import download_prices

    for name in ("normalise_prices", "merge_prices", "read_prices", "write_prices"):
        assert getattr(download_prices, name, None) in (None, getattr(pipeline_prices, name, None))


def test_price_coverage_flags_an_effectively_empty_configured_asset():
    index = pd.bdate_range("2022-03-01", periods=10)
    prices = pd.DataFrame({"LMT": range(100, 110), "MISSING_ASSET": [None] * 9 + [50.0]}, index=index)

    coverage = pipeline_prices.price_coverage(
        prices, ["LMT", "MISSING_ASSET"], index.min(), index.max(), min_coverage=0.9, min_observations=5
    )

    assert coverage.set_index("asset").loc["LMT", "usable"]
    assert not coverage.set_index("asset").loc["MISSING_ASSET", "usable"]
    with pytest.raises(ValueError, match="MISSING_ASSET"):
        pipeline_prices.validate_price_coverage(
            prices, ["LMT", "MISSING_ASSET"], index.min(), index.max(), min_coverage=0.9, min_observations=5
        )
