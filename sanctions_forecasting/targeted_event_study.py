"""Pre-registered targeted event study (decision log DL-017, H2).

Re-uses the main event study's CARs (fixed estimation window) and asks two
narrower questions than the all-events average:

``S``  severity-3 tightening releases, on every asset of a sector;
``L``  releases whose ``linked_assets`` include the asset (energy/grain
       sanctions on BRENT/WHEAT, defence sanctions on the defence stocks).

Inference is pooled by sector: on each event day the CAR is averaged over the
sector's (linked) assets, event days whose CAR windows overlap form one
cluster, and the t-statistic is taken over the cluster means.  The ten
primary tests of DL-017 are Holm-adjusted together; everything else is
descriptive.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from sanctions_forecasting import config
from sanctions_forecasting.event_study import overlap_clusters

WINDOWS = ("[0,1]", "[0,5]")
# (subset, direction, sector) -> primary test?  Defence-linked easing is shown only.
DESIGN = [
    ("S", "tightening", "defence", True),
    ("S", "tightening", "commodity", True),
    ("L", "tightening", "defence", True),
    ("L", "tightening", "commodity", True),
    ("L", "easing", "commodity", True),
    ("L", "easing", "defence", False),
]
SUBSET_LABELS = {
    "S": "severity-3 releases, all sector assets",
    "L": "releases linked to the asset",
}
_ORIGIN = np.datetime64("2000-01-03")


def sector_assets(sector: str) -> list[str]:
    return list(config.ASSETS.get(sector, []))


def _linked(value) -> set[str]:
    return {part.strip() for part in str(value).split(";") if part.strip() and str(value) != "nan"}


def targeted_rows(cars: pd.DataFrame, events: pd.DataFrame, subset: str, direction: str,
                  sector: str, window: str) -> pd.DataFrame:
    """CAR rows of one design cell, one per (asset, event day)."""
    info = events[["event_id", "severity", "linked_assets"]].drop_duplicates("event_id")
    d = cars.loc[(cars["window"] == window) & (cars["direction"] == direction)
                 & cars["asset"].isin(sector_assets(sector))].dropna(subset=["car"])
    d = d.merge(info, on="event_id", how="left", validate="many_to_one")
    if subset == "S":
        d = d.loc[pd.to_numeric(d["severity"], errors="coerce") >= 3]
    elif subset == "L":
        keep = [asset in _linked(linked) for asset, linked in zip(d["asset"], d["linked_assets"])]
        d = d.loc[keep]
    else:
        raise ValueError(f"Unknown subset {subset!r}")
    # Several releases on one day give the same CAR for an asset: count it once.
    return d.drop_duplicates(subset=["asset", "event_day"])


def _cluster_test(values: pd.Series, positions: pd.Series, window: str) -> dict:
    clusters = overlap_clusters(positions, window)
    means = values.groupby(clusters).mean()
    n = len(means)
    out = {"n_clusters": n, "mean_car": float(values.mean()) if len(values) else np.nan}
    if n < 2 or means.std(ddof=1) == 0:
        return out | {"cluster_mean": np.nan, "se": np.nan, "t_stat": np.nan, "p_value": np.nan,
                      "ci_low": np.nan, "ci_high": np.nan}
    mean, se = float(means.mean()), float(means.std(ddof=1) / np.sqrt(n))
    t = mean / se
    q = stats.t.ppf(0.975, df=n - 1)
    return out | {"cluster_mean": mean, "se": se, "t_stat": t,
                  "p_value": float(2 * stats.t.sf(abs(t), df=n - 1)),
                  "ci_low": mean - q * se, "ci_high": mean + q * se}


def pooled_test(rows: pd.DataFrame, window: str) -> dict:
    """Sector-pooled cluster t-test: average over assets per event day, then cluster days."""
    days = rows.assign(event_day=pd.to_datetime(rows["event_day"])).groupby("event_day")["car"].agg(["mean", "size"])
    positions = pd.Series(
        np.busday_count(_ORIGIN, days.index.values.astype("datetime64[D]")), index=days.index
    )
    result = _cluster_test(days["mean"], positions, window)
    return result | {"n_event_days": len(days), "mean_assets_per_day": float(days["size"].mean()) if len(days) else np.nan}


def run_targeted_event_study(cars: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sector-pooled tests, per-asset description) for the DL-017 design."""
    pooled, by_asset = [], []
    for subset, direction, sector, primary in DESIGN:
        for window in WINDOWS:
            rows = targeted_rows(cars, events, subset, direction, sector, window)
            pooled.append({
                "subset": subset, "subset_label": SUBSET_LABELS[subset], "direction": direction,
                "sector": sector, "window": window, "role": "primary" if primary else "descriptive",
                **pooled_test(rows, window),
            })
            for asset in sector_assets(sector):
                part = rows.loc[rows["asset"] == asset]
                result = _cluster_test(part["car"], part["event_position"], window) if len(part) else {
                    "n_clusters": 0, "mean_car": np.nan, "cluster_mean": np.nan, "se": np.nan,
                    "t_stat": np.nan, "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                }
                by_asset.append({
                    "subset": subset, "direction": direction, "sector": sector, "asset": asset,
                    "window": window, "n_event_days": len(part), **result,
                })
    pooled = pd.DataFrame(pooled)
    primary = pooled["role"] == "primary"
    pooled["p_holm"] = np.nan
    valid = primary & pooled["p_value"].notna()
    ordered = pooled.loc[valid, "p_value"].sort_values()
    m, running = len(ordered), 0.0
    for rank, (index, value) in enumerate(ordered.items()):
        running = max(running, min(1.0, (m - rank) * float(value)))
        pooled.loc[index, "p_holm"] = running
    pooled["significant_after_holm"] = pooled["p_holm"] < 0.05
    return pooled, pd.DataFrame(by_asset)
