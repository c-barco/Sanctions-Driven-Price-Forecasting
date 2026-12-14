"""Event study: how did each asset move around each sanctions event?

For every (event, asset):
  1. Fit a 'normal return' model on an estimation sample well before the event
     (market model: asset return = alpha + beta * benchmark return; commodities
     use a constant-mean model because they have no natural benchmark: their
     ``benchmark`` is left empty in ``config/config.yaml``).
  2. Abnormal return = actual return - normal return.
  3. CAR (cumulative abnormal return) = sum of abnormal returns over a window,
     e.g. (0, 1) = event day and the next day.

Returns are computed on each asset's own trading calendar, and the benchmark
return is measured over the same interval (the benchmark's last close on or
before each asset session), so exchange holidays never drop an event.

The estimation sample is the classic fixed window ``config.EST_WINDOW``
(sessions -120 to -21).  Sanctions releases arrive every three to four
sessions on average, so the CAR windows of all events cover more than 80% of
the calendar: excluding every one of them leaves no clean estimation data after
2022 (the mistake corrected in December 2026).  As a robustness check,
``exclude_event_ids`` removes only the windows of the listed events (the
pipeline passes the severity-3 releases) and searches back up to
``ESTIMATION_LOOKBACK`` sessions for a full clean sample.

:func:`event_study_coverage` reports how many aligned events received a CAR,
so silently dropped events are visible.  :func:`summarize_cars` reports a
cluster-robust t-statistic in which events with overlapping windows form one
cluster.

The sign of the average CAR answers 'good or bad, for which asset'.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from sanctions_forecasting import config


#: Sessions searched backwards for a clean estimation sample when some events'
#: windows are excluded (robustness variant only).
ESTIMATION_LOOKBACK = 250
#: Share of aligned events an asset may lose (no CAR at all) before the
#: pipeline warns.  Losses come from missing price history or estimation data.
MAX_EVENT_DROP_SHARE = 0.10


def benchmark_for(asset: str) -> str | None:
    """Configured benchmark, or ``None`` for a constant-mean (commodity) model.

    An asset listed in config with an empty ``benchmark`` deliberately has no
    market model; only assets missing from the config fall back to SPY.
    """
    return config.BENCHMARK_FOR.get(asset, config.BENCHMARK_FOR["default"])


def asset_returns(prices: pd.DataFrame, asset: str) -> pd.Series:
    """Simple returns on the asset's own trading calendar."""
    return prices[asset].dropna().pct_change(fill_method=None).dropna()


def benchmark_returns(prices: pd.DataFrame, benchmark: str, sessions: pd.DatetimeIndex) -> pd.Series:
    """Benchmark returns over the same intervals as the asset's sessions."""
    closes = prices[benchmark].dropna().sort_index()
    on_sessions = closes.reindex(closes.index.union(sessions)).ffill().reindex(sessions)
    return on_sessions.pct_change(fill_method=None)


def _event_window_span(windows) -> tuple[int, int]:
    return min(a for a, _ in windows), max(b for _, b in windows)


def run_event_study(aligned: pd.DataFrame, prices: pd.DataFrame, windows=None, est=None,
                    min_obs: int | None = None, exclude_event_ids=None) -> pd.DataFrame:
    """CAR for every (event, asset, window). ``aligned`` comes from events.align_events().

    By default the normal-return model is estimated on the fixed window ``est``.
    ``exclude_event_ids`` (robustness) drops the CAR-window sessions of those
    events from every estimation sample and looks further back to refill it.
    """
    excluded = set(exclude_event_ids) if exclude_event_ids is not None else set()
    windows = windows or config.CAR_WINDOWS
    est = est or config.EST_WINDOW
    min_obs = min_obs or config.MIN_EST_OBS
    estimation_length = est[1] - est[0]
    span_lo, span_hi = _event_window_span(windows)
    out = []

    for asset, grp in aligned.groupby("asset"):
        if asset not in prices:
            continue
        s = asset_returns(prices, asset)
        bench_name = benchmark_for(asset)
        b = benchmark_returns(prices, bench_name, s.index) if bench_name and bench_name in prices else None

        # Sessions inside the CAR windows of excluded events (none by default).
        event_positions = sorted({s.index.get_loc(day) for day, event_id in zip(grp["event_day"], grp["event_id"])
                                  if event_id in excluded and pd.notna(day) and day in s.index})
        contaminated = np.zeros(len(s), dtype=bool)
        for position in event_positions:
            contaminated[max(position + span_lo, 0):position + span_hi + 1] = True

        for r in grp.itertuples():
            if pd.isna(r.event_day) or r.event_day not in s.index:
                continue
            i = s.index.get_loc(r.event_day)
            # The most recent `estimation_length` clean sessions that end at
            # i + est[1].  With nothing excluded this is exactly the fixed window.
            lookback = ESTIMATION_LOOKBACK if excluded else estimation_length
            candidates = np.arange(max(i + est[1] - lookback, 0), max(i + est[1], 0))
            candidates = candidates[~contaminated[candidates]][-estimation_length:]
            y = s.iloc[candidates]
            if b is not None:
                x = b.iloc[candidates]
                mask = x.notna() & y.notna()
                if mask.sum() < min_obs:
                    continue
                beta, alpha = np.polyfit(x[mask], y[mask], 1)
            else:
                if len(y) < min_obs:
                    continue
                beta, alpha = 0.0, float(y.mean())

            for a_, b_ in windows:
                j0, j1 = i + a_, i + b_
                if j0 < 0 or j1 >= len(s):
                    car = np.nan
                else:
                    w = s.iloc[j0:j1 + 1]
                    bw = b.iloc[j0:j1 + 1] if b is not None else 0.0
                    ab = w - (alpha + beta * bw)
                    car = float(ab.sum()) if np.all(np.isfinite(ab)) else np.nan
                out.append({"event_id": r.event_id, "asset": asset, "event_day": r.event_day,
                            "event_position": int(i), "benchmark": bench_name or "constant_mean",
                            "window": f"[{a_},{b_}]", "car": car, "beta": beta, "alpha": alpha,
                            "n_estimation": int(len(y))})
    return pd.DataFrame(out, columns=["event_id", "asset", "event_day", "event_position", "benchmark",
                                      "window", "car", "beta", "alpha", "n_estimation"])


def event_study_coverage(aligned: pd.DataFrame, cars: pd.DataFrame) -> pd.DataFrame:
    """Per asset and year: aligned events, events with at least one CAR, share dropped."""
    base = aligned.dropna(subset=["event_day"]).drop_duplicates(["event_id", "asset"]).copy()
    if base.empty:
        return pd.DataFrame(columns=["asset", "year", "n_aligned", "n_with_car", "share_dropped"])
    base["year"] = pd.to_datetime(base["event_day"]).dt.year
    done = set() if cars.empty else set(map(tuple, cars.dropna(subset=["car"])[["event_id", "asset"]].to_numpy()))
    base["has_car"] = [(e, a) in done for e, a in zip(base["event_id"], base["asset"])]
    out = base.groupby(["asset", "year"]).agg(n_aligned=("event_id", "size"), n_with_car=("has_car", "sum")).reset_index()
    out["share_dropped"] = (1 - out["n_with_car"] / out["n_aligned"]).round(3)
    return out


def coverage_warnings(coverage: pd.DataFrame, max_drop: float = MAX_EVENT_DROP_SHARE) -> list[str]:
    """Assets that lost more than ``max_drop`` of their aligned events."""
    totals = coverage.groupby("asset")[["n_aligned", "n_with_car"]].sum()
    dropped = 1 - totals["n_with_car"] / totals["n_aligned"]
    return [f"{asset}: {int(totals.loc[asset, 'n_aligned'] - totals.loc[asset, 'n_with_car'])} of "
            f"{int(totals.loc[asset, 'n_aligned'])} events ({share:.0%}) have no CAR"
            for asset, share in dropped.items() if share > max_drop]


def attach_event_info(cars: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    cols = ["event_id", "authority", "date", "title", "direction", "sector_tags", "n_designated"]
    return cars.merge(events[cols], on="event_id", how="left")


def _window_bounds(window: str) -> tuple[int, int]:
    left, right = window.strip("[]").split(",")
    return int(left), int(right)


def overlap_clusters(positions: pd.Series, window: str) -> pd.Series:
    """Label events whose CAR windows share a session with the same cluster id."""
    left, right = _window_bounds(window)
    width = right - left
    order = positions.sort_values()
    cluster, labels, last = -1, {}, None
    for index, position in order.items():
        if last is None or position - last > width:
            cluster += 1
        labels[index] = cluster
        last = position
    return pd.Series(labels).reindex(positions.index)


def _clustered_t(group: pd.DataFrame) -> tuple[int, float, float]:
    if "event_position" not in group or group["event_position"].isna().all():
        return len(group), np.nan, np.nan
    clusters = overlap_clusters(group["event_position"], str(group["window"].iloc[0]))
    means = group["car"].groupby(clusters).mean()
    n = len(means)
    if n < 2 or means.std(ddof=1) == 0:
        return n, np.nan, np.nan
    t_stat = float(means.mean() / (means.std(ddof=1) / np.sqrt(n)))
    return n, t_stat, float(2 * stats.t.sf(abs(t_stat), df=n - 1))


def summarize_cars(cars: pd.DataFrame, by=("asset", "direction", "window")) -> pd.DataFrame:
    """Average CAR with a naive and a cluster-robust cross-event t-statistic.

    Events falling on the same trading day give identical CARs, so they are
    counted once.  ``t_stat`` treats the remaining events as independent;
    ``t_stat_clustered`` first averages events whose CAR windows overlap
    (``n_clusters`` clusters), which is the statistic to use for inference.
    """
    d = cars.dropna(subset=["car"]).copy()
    d = d.drop_duplicates(subset=[c for c in ("asset", "event_day", "direction", "window", "sector") if c in d.columns])
    g = d.groupby(list(by))["car"]
    out = g.agg(n="count", mean_car="mean", median_car="median", std_car="std").reset_index()
    out["pct_positive"] = g.apply(lambda x: (x > 0).mean()).values
    out["t_stat"] = out["mean_car"] / (out["std_car"] / np.sqrt(out["n"]))
    clustered = [_clustered_t(group) for _, group in d.groupby(list(by))]
    out["n_clusters"] = [item[0] for item in clustered]
    out["t_stat_clustered"] = [item[1] for item in clustered]
    out["p_value_clustered"] = [item[2] for item in clustered]
    out["mean_car_pct"] = (100 * out["mean_car"]).round(3)
    return out.round({"median_car": 5, "std_car": 5, "pct_positive": 3, "t_stat": 2,
                      "t_stat_clustered": 2, "p_value_clustered": 4})


def explode_sectors(cars: pd.DataFrame) -> pd.DataFrame:
    """One row per (event, sector) so CARs can be summarised by sector ('energy' vs 'defence')."""
    d = cars.copy()
    d["sector"] = d["sector_tags"].fillna("").apply(lambda s: [x for x in s.split(";") if x] or ["unspecified"])
    return d.explode("sector")
