"""Pre-registered reaction tests on Russia-exposed instruments (decision log DL-024).

A new question on new instruments: CARs and abnormal log-variance (as in
DL-023) around sanctions releases, pooled by economic channel.  The original
seven-instrument universe is untouched; the extension prices live in
``data/bronze/prices/extension/``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import event_study as es
from sanctions_forecasting import events as ev
from sanctions_forecasting import reactions as rx
from sanctions_forecasting import targeted_event_study as tes
from sanctions_forecasting.evaluate import holm_adjust

EXTENSION_DIR = config.DATA_BRONZE / "prices" / "extension"
EXTENSION_PRICES = EXTENSION_DIR / "yahoo_adjusted_close_extension.csv"

# channel -> (instruments, linked sector tag)
CHANNELS = {
    "tankers": (["FRO", "STNG", "TNK", "DHT", "INSW"], "energy"),
    "european_gas": (["TTF", "OMV", "EQNR"], "energy"),
    "russia_banks": (["RBI", "UCG", "OTP"], "finance"),
    "metals": (["ALUMINIUM", "PALLADIUM", "AA", "CENX"], "metals"),
    "fertiliser": (["NTR", "MOS", "CF", "YAR"], "grain"),
}
BENCHMARKS = {
    "FRO": "SPY", "STNG": "SPY", "TNK": "SPY", "DHT": "SPY", "INSW": "SPY",
    "TTF": None, "OMV": "^STOXX50E", "EQNR": "SPY",
    "RBI": "^STOXX50E", "UCG": "^STOXX50E", "OTP": "^STOXX50E",
    "ALUMINIUM": None, "PALLADIUM": None, "AA": "SPY", "CENX": "SPY",
    "NTR": "SPY", "MOS": "SPY", "CF": "SPY", "YAR": "^STOXX50E",
}
WINDOWS = [(0, 1), (0, 5)]
OUTCOMES = ("car", "alv")


def instruments() -> list[str]:
    return [a for members, _ in CHANNELS.values() for a in members]


def channel_of() -> dict[str, str]:
    return {a: ch for ch, (members, _) in CHANNELS.items() for a in members}


def register_benchmarks() -> None:
    """Make ``event_study.benchmark_for`` know the extension instruments."""
    config.BENCHMARK_FOR.update(BENCHMARKS)


def load_prices(extension_path=EXTENSION_PRICES, silver_path=config.SILVER_PRICES) -> pd.DataFrame:
    """Extension closes plus the SPY and STOXX 50 benchmarks from the silver prices."""
    from sanctions_forecasting.prices import read_prices
    ext = pd.read_csv(extension_path, index_col=0, parse_dates=True)[instruments()]
    bench = read_prices(silver_path)[["SPY", "^STOXX50E"]]
    return pd.concat([ext, bench], axis=1).sort_index()


def _tags(value) -> set[str]:
    return {t.strip() for t in str(value).split(";") if t.strip()}


def subset_mask(events: pd.DataFrame, subset: str, tag: str) -> pd.Series:
    tight = events["direction"] == "tightening"
    if subset == "S":
        return tight & (pd.to_numeric(events["severity"], errors="coerce") >= 3)
    if subset == "L":
        return tight & events["sector_tags"].map(lambda v: tag in _tags(v))
    raise ValueError(f"Unknown subset {subset!r}")


def aligned_events(events: pd.DataFrame, prices: pd.DataFrame, cutoff, span: int = 5) -> pd.DataFrame:
    """(event, instrument, session) rows whose [0, span] window ends before ``cutoff``."""
    aligned = ev.align_events(events, prices, instruments()).dropna(subset=["event_day"])
    keep = []
    for asset, day in zip(aligned["asset"], aligned["event_day"]):
        sessions = prices[asset].dropna().index
        i = sessions.get_loc(day)
        keep.append(i + span < len(sessions) and sessions[i + span] < pd.Timestamp(cutoff))
    return aligned.loc[keep].reset_index(drop=True)


def outcome_rows(aligned: pd.DataFrame, prices: pd.DataFrame, events: pd.DataFrame, cutoff) -> pd.DataFrame:
    """CAR and ALV per (event, instrument, window) in one long table."""
    cars = es.run_event_study(aligned, prices, windows=WINDOWS)
    cars = cars[["event_id", "asset", "event_day", "event_position", "window", "car"]].assign(outcome="car")
    alv = rx.volatility_rows(aligned, prices, events, cutoff=cutoff)
    alv = alv[["event_id", "asset", "event_day", "event_position", "window", "car"]].assign(outcome="alv")
    rows = pd.concat([cars, alv], ignore_index=True).dropna(subset=["car"])
    rows["event_day"] = pd.to_datetime(rows["event_day"])
    rows["channel"] = rows["asset"].map(channel_of())
    return rows


def run_tests(rows: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The 40 channel-pooled tests and the per-instrument description."""
    info = events[["event_id", "direction", "severity", "sector_tags"]].drop_duplicates("event_id")
    tests, by_asset = [], []
    for channel, (members, tag) in CHANNELS.items():
        for subset in ("S", "L"):
            ids = set(info.loc[subset_mask(info, subset, tag), "event_id"])
            for outcome in OUTCOMES:
                for window in map(rx.window_label, WINDOWS):
                    cell = rows.loc[(rows["channel"] == channel) & (rows["outcome"] == outcome)
                                    & (rows["window"] == window) & rows["event_id"].isin(ids)]
                    cell = cell.drop_duplicates(subset=["asset", "event_day"])
                    result = tes.pooled_test(cell, window)
                    tests.append({"channel": channel, "tag": tag, "subset": subset, "outcome": outcome,
                                  "window": window, "estimate": result["cluster_mean"], "se": result["se"],
                                  "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                                  "t_stat": result["t_stat"], "p_value": result["p_value"],
                                  "n_clusters": result["n_clusters"], "n_event_days": result["n_event_days"]})
                    for asset in members:
                        part = cell.loc[cell["asset"] == asset]
                        r = tes._cluster_test(part["car"], part["event_position"], window) if len(part) > 1 else {}
                        by_asset.append({"channel": channel, "asset": asset, "subset": subset, "outcome": outcome,
                                         "window": window, "n_event_days": len(part),
                                         "mean": float(part["car"].mean()) if len(part) else np.nan,
                                         "cluster_mean": r.get("cluster_mean", np.nan),
                                         "ci_low": r.get("ci_low", np.nan), "ci_high": r.get("ci_high", np.nan),
                                         "p_value": r.get("p_value", np.nan)})
    return pd.DataFrame(tests), pd.DataFrame(by_asset)


def finalize(tests: pd.DataFrame, earlier_p: pd.Series | None = None) -> pd.DataFrame:
    t = tests.reset_index(drop=True).copy()
    t["p_holm"] = holm_adjust(t["p_value"])
    direction_ok = np.where(t["outcome"] == "alv", t["estimate"] > 0, True)
    t["works"] = (t["p_holm"] < 0.05) & direction_ok
    if earlier_p is not None:
        joint = pd.concat([earlier_p.reset_index(drop=True), t["p_value"]], ignore_index=True)
        t["p_holm_cumulative"] = holm_adjust(joint).iloc[len(earlier_p):].to_numpy()
    return t


def placebo_alv(prices: pd.DataFrame, cutoff, start="2022-01-01", n: int = 150, seed: int = 0) -> pd.DataFrame:
    """Descriptive: mean ALV on random sessions, per channel (DL-023 placebo)."""
    rng = np.random.default_rng(seed)
    fake = []
    for asset in instruments():
        s = prices[asset].dropna()
        s = s[(s.index >= pd.Timestamp(start)) & (s.index < pd.Timestamp(cutoff))]
        days = rng.choice(s.index, min(n, len(s)), replace=False)
        fake.append(pd.DataFrame({"event_id": [f"placebo-{asset}-{i}" for i in range(len(days))],
                                  "asset": asset, "event_day": days}))
    fake = pd.concat(fake, ignore_index=True)
    info = pd.DataFrame({"event_id": fake["event_id"], "direction": "placebo"})
    rows = rx.volatility_rows(fake, prices, info, cutoff=cutoff)
    rows["channel"] = rows["asset"].map(channel_of())
    return rows.groupby(["channel", "window"])["car"].agg(placebo_mean="mean", n="size").reset_index()
