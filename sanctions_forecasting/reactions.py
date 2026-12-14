"""Pre-registered reaction tests of decision log DL-023.

Three questions, all about *reaction* rather than prediction:

1. ``volatility``  abnormal log-variance of the event-study residual on and
   after a release, against a direct HAR forecast made at day -1;
2. ``news``        abnormal GDELT topic share / tone around the release date;
3. ``tails``       whether walk-forward HAR one-day variance forecasts are
   exceeded more often on release days.

Subsets follow DL-017 H2 (``S`` severity-3 tightening on every sector asset,
``L`` releases linked to the asset).  Nothing on or after the hold-out start
is used.  The 22 primary tests are Holm-adjusted together.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from sanctions_forecasting import config
from sanctions_forecasting import event_study as es
from sanctions_forecasting import targeted_event_study as tes
from sanctions_forecasting.evaluate import holm_adjust

WINDOWS = ((0, 1), (0, 5))
HAR_LAGS = (1, 5, 22)
C_SHARE = 0.01                 # c = 1% of the mean squared residual (estimation window)
NEWS_BASELINE = (-30, -6)      # calendar days
NEWS_MIN_BASELINE_DAYS = 15
EXCEEDANCE_Z = 1.96
DEFENCE = tuple(config.ASSETS.get("defence", []))

VOLATILITY_DESIGN = [  # (subset, direction, sector, expected sign or 0 for two-sided)
    ("S", "tightening", "defence", 1),
    ("S", "tightening", "commodity", 1),
    ("L", "tightening", "defence", 1),
    ("L", "tightening", "commodity", 1),
    ("L", "easing", "commodity", 0),
]
NEWS_DESIGN = [  # (subset label, event filter, outcome, expected sign)
    ("S", "severity3", "sanctions_share", 1),
    ("S", "severity3", "sanctions_tone", -1),
    ("L", "linked_BRENT", "energy_share", 1),
    ("L", "linked_defence", "defence_share", 1),
]
TAIL_DESIGN = [
    ("S", "tightening", "defence", 1),
    ("S", "tightening", "commodity", 1),
    ("L", "tightening", "defence", 1),
    ("L", "tightening", "commodity", 1),
]


def window_label(window: tuple[int, int]) -> str:
    return f"[{window[0]},{window[1]}]"


# --------------------------------------------------------------------------- (1)
def _har_design(log_e2: np.ndarray, e2: np.ndarray, origin: int) -> np.ndarray | None:
    """[1, log mean e^2 over the last 1/5/22 sessions] at ``origin`` (inclusive)."""
    if origin - max(HAR_LAGS) + 1 < 0:
        return None
    return np.array([1.0] + [np.log(e2[origin - k + 1:origin + 1].mean()) for k in HAR_LAGS])


def abnormal_log_variance(residual: np.ndarray, position: int, est=None,
                          windows=WINDOWS) -> dict[str, float]:
    """ALV per window for one event at ``position`` of the residual series.

    ``residual`` must be finite on [position + est[0] - 21, position + max window].
    The HAR regression is fitted on origins whose targets lie inside the
    estimation window, then evaluated at origin ``position - 1``.
    """
    est = est or config.EST_WINDOW
    lo, hi = position + est[0], position + est[1]          # estimation sessions [lo, hi)
    e2_est = residual[lo:hi] ** 2
    c = C_SHARE * float(np.mean(e2_est))
    e2 = residual ** 2 + c
    y = np.log(e2)
    out = {}
    for a, b in windows:
        h = b - a + 1
        rows, targets = [], []
        for origin in range(lo - 1, hi - h):
            x = _har_design(y, e2, origin)
            if x is None:
                continue
            rows.append(x)
            targets.append(y[origin + 1:origin + 1 + h].mean())
        x0 = _har_design(y, e2, position - 1)
        if len(rows) < 30 or x0 is None or position + b >= len(residual):
            out[window_label((a, b))] = np.nan
            continue
        coef, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(targets), rcond=None)
        out[window_label((a, b))] = float(y[position + a:position + b + 1].mean() - x0 @ coef)
    return out


def volatility_rows(aligned: pd.DataFrame, prices: pd.DataFrame, events: pd.DataFrame,
                    cutoff=None, est=None) -> pd.DataFrame:
    """One ALV row per (event, asset, window), shaped like event-study CAR rows."""
    est = est or config.EST_WINDOW
    cutoff = pd.Timestamp(cutoff) if cutoff is not None else None
    info = events[["event_id", "direction"]].drop_duplicates("event_id")
    aligned = aligned.merge(info, on="event_id", how="inner")
    span = max(b for _, b in WINDOWS)
    out = []
    for asset, grp in aligned.groupby("asset"):
        if asset not in prices:
            continue
        s = es.asset_returns(prices, asset)
        bench = es.benchmark_for(asset)
        b = es.benchmark_returns(prices, bench, s.index) if bench and bench in prices else None
        for event_day, day_rows in grp.groupby("event_day"):
            event_day = pd.Timestamp(event_day)
            if event_day not in s.index:
                continue
            i = s.index.get_loc(event_day)
            if i + est[0] - max(HAR_LAGS) < 0 or i + span >= len(s):
                continue
            if cutoff is not None and s.index[i + span] >= cutoff:
                continue
            est_idx = np.arange(i + est[0], i + est[1])
            y_est = s.iloc[est_idx]
            if b is not None:
                x_est = b.iloc[est_idx]
                mask = x_est.notna() & y_est.notna()
                if mask.sum() < config.MIN_EST_OBS:
                    continue
                beta, alpha = np.polyfit(x_est[mask], y_est[mask], 1)
            else:
                beta, alpha = 0.0, float(y_est.mean())
            start = i + est[0] - max(HAR_LAGS) + 1
            seg = s.iloc[start:i + span + 1]
            bench_seg = b.iloc[start:i + span + 1] if b is not None else 0.0
            residual = (seg - (alpha + beta * bench_seg)).to_numpy(dtype=float)
            if not np.all(np.isfinite(residual)):
                continue
            alv = abnormal_log_variance(residual, i - start, est)
            for event_id, direction in zip(day_rows["event_id"], day_rows["direction"]):
                for window, value in alv.items():
                    out.append({"event_id": event_id, "asset": asset, "event_day": event_day,
                                "event_position": int(i), "direction": direction,
                                "window": window, "car": value})
    return pd.DataFrame(out, columns=["event_id", "asset", "event_day", "event_position",
                                      "direction", "window", "car"])


def volatility_tests(rows: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    tests = []
    for subset, direction, sector, sign in VOLATILITY_DESIGN:
        for window in map(window_label, WINDOWS):
            cell = tes.targeted_rows(rows, events, subset, direction, sector, window)
            result = tes.pooled_test(cell, window)
            tests.append({"analysis": "1_volatility", "subset": subset, "direction": direction,
                          "sector": sector, "outcome": "abnormal_log_variance", "window": window,
                          "expected_sign": sign, "estimate": result["cluster_mean"],
                          "se": result["se"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                          "t_stat": result["t_stat"], "p_value": result["p_value"],
                          "n_units": result["n_clusters"], "n_events": result["n_event_days"]})
    return pd.DataFrame(tests)


# --------------------------------------------------------------------------- (2)
def news_outcomes(news: pd.DataFrame) -> pd.DataFrame:
    """Daily outcomes on a full calendar; masked or missing days become NaN."""
    n = news.assign(date=pd.to_datetime(news["date"])).set_index("date").sort_index()
    total = n["news_count"].where(n["news_count"] > 0)
    out = pd.DataFrame({
        "sanctions_share": n["news_sanctions_count"] / total,
        "sanctions_tone": n["news_sanctions_tone"],
        "energy_share": n["news_energy_count"] / total,
        "defence_share": n["news_defence_count"] / total,
    })
    if "news_coverage_masked" in n:
        out = out.where(~n["news_coverage_masked"].fillna(False).astype(bool))
    full = pd.date_range(out.index.min(), out.index.max(), freq="D")
    return out.reindex(full)


def news_event_dates(events: pd.DataFrame, rule: str) -> pd.DatetimeIndex:
    e = events.assign(date=pd.to_datetime(events["date"]))
    tight = e["direction"] == "tightening"
    linked = e["linked_assets"].map(tes._linked)
    if rule == "severity3":
        keep = tight & (pd.to_numeric(e["severity"], errors="coerce") >= 3)
    elif rule == "linked_BRENT":
        keep = tight & linked.map(lambda s: "BRENT" in s)
    elif rule == "linked_defence":
        keep = tight & linked.map(lambda s: bool(s & set(DEFENCE)))
    else:
        raise ValueError(f"Unknown event rule {rule!r}")
    return pd.DatetimeIndex(sorted(e.loc[keep, "date"].unique()))


def news_abnormal(series: pd.Series, dates: pd.DatetimeIndex, window: tuple[int, int],
                  cutoff=None) -> pd.Series:
    """Window mean minus the [-30,-6] calendar-day baseline, one value per date."""
    values = {}
    for day in dates:
        if cutoff is not None and day + pd.Timedelta(days=window[1]) >= pd.Timestamp(cutoff):
            continue
        base = series.reindex(pd.date_range(day + pd.Timedelta(days=NEWS_BASELINE[0]),
                                            day + pd.Timedelta(days=NEWS_BASELINE[1])))
        win = series.reindex(pd.date_range(day + pd.Timedelta(days=window[0]),
                                           day + pd.Timedelta(days=window[1])))
        if base.notna().sum() < NEWS_MIN_BASELINE_DAYS or win.isna().any():
            continue
        values[day] = float(win.mean() - base.mean())
    return pd.Series(values, dtype=float)


def news_tests(news: pd.DataFrame, events: pd.DataFrame, cutoff=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    outcomes = news_outcomes(news)
    tests, detail = [], []
    for subset, rule, outcome, sign in NEWS_DESIGN:
        dates = news_event_dates(events, rule)
        for window in WINDOWS:
            label = window_label(window)
            ab = news_abnormal(outcomes[outcome], dates, window, cutoff)
            positions = pd.Series((ab.index - pd.Timestamp("2000-01-01")).days, index=ab.index)
            result = tes._cluster_test(ab, positions, label) if len(ab) else {
                "n_clusters": 0, "cluster_mean": np.nan, "se": np.nan, "t_stat": np.nan,
                "p_value": np.nan, "ci_low": np.nan, "ci_high": np.nan}
            baseline = float(outcomes[outcome].mean())
            tests.append({"analysis": "2_news", "subset": subset, "direction": "tightening",
                          "sector": rule, "outcome": outcome, "window": label, "expected_sign": sign,
                          "estimate": result["cluster_mean"], "se": result["se"],
                          "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                          "t_stat": result["t_stat"], "p_value": result["p_value"],
                          "n_units": result["n_clusters"], "n_events": len(ab),
                          "outcome_mean": baseline})
            detail.extend({"rule": rule, "outcome": outcome, "window": label, "date": d, "abnormal": v}
                          for d, v in ab.items())
    return pd.DataFrame(tests), pd.DataFrame(detail)


# --------------------------------------------------------------------------- (3)
def event_sessions(aligned: pd.DataFrame, events: pd.DataFrame, prices: pd.DataFrame,
                   subset: str, direction: str, sector: str, window=(0, 1)) -> set[tuple[str, pd.Timestamp]]:
    """(asset, session) pairs that fall in the window of a qualifying release."""
    info = events[["event_id", "severity", "linked_assets", "direction"]].drop_duplicates("event_id")
    d = aligned.merge(info, on="event_id", how="inner")
    d = d.loc[(d["direction"] == direction) & d["asset"].isin(tes.sector_assets(sector))]
    if subset == "S":
        d = d.loc[pd.to_numeric(d["severity"], errors="coerce") >= 3]
    elif subset == "L":
        d = d.loc[[a in tes._linked(l) for a, l in zip(d["asset"], d["linked_assets"])]]
    pairs = set()
    for asset, grp in d.groupby("asset"):
        sessions = prices[asset].dropna().index
        for day in pd.to_datetime(grp["event_day"].dropna().unique()):
            if day not in sessions:
                continue
            i = sessions.get_loc(day)
            for k in range(window[0], window[1] + 1):
                if 0 <= i + k < len(sessions):
                    pairs.add((asset, sessions[i + k]))
    return pairs


def exceedance_panel(predictions: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Log-HAR V1 one-day forecasts with the target session and the exceedance flag."""
    p = predictions.loc[(predictions["spec"] == "log") & (predictions["model"] == "V1")
                        & (predictions["horizon"] == 1)].copy()
    p["date"] = pd.to_datetime(p["date"])
    target = []
    for asset, origin in zip(p["asset"], p["date"]):
        sessions = prices[asset].dropna().index
        i = sessions.searchsorted(origin, side="right")
        target.append(sessions[i] if i < len(sessions) else pd.NaT)
    p["target_day"] = target
    p["exceed"] = (p["actual_var"] > EXCEEDANCE_Z ** 2 * p["forecast_var"]).astype(float)
    return p.dropna(subset=["target_day"])


def tail_tests(panel: pd.DataFrame, aligned: pd.DataFrame, events: pd.DataFrame,
               prices: pd.DataFrame, cutoff=None) -> pd.DataFrame:
    if cutoff is not None:
        panel = panel.loc[panel["target_day"] < pd.Timestamp(cutoff)]
    tests = []
    for subset, direction, sector, sign in TAIL_DESIGN:
        pairs = event_sessions(aligned, events, prices, subset, direction, sector)
        part = panel.loc[panel["asset"].isin(tes.sector_assets(sector))]
        flag = np.array([(a, d) in pairs for a, d in zip(part["asset"], part["target_day"])], dtype=float)
        row = {"analysis": "3_tails", "subset": subset, "direction": direction, "sector": sector,
               "outcome": "exceedance_rate", "window": "[0,1]", "expected_sign": sign,
               "n_events": int(flag.sum()), "n_units": int(part.loc[flag == 1, "target_day"].nunique()),
               "rate_event": float(part["exceed"][flag == 1].mean()) if flag.sum() else np.nan,
               "rate_other": float(part["exceed"][flag == 0].mean())}
        if flag.sum() < 2:
            tests.append(row | {"estimate": np.nan, "se": np.nan, "t_stat": np.nan, "p_value": np.nan,
                                "ci_low": np.nan, "ci_high": np.nan})
            continue
        groups = pd.factorize(part["target_day"])[0]
        fit = sm.OLS(part["exceed"].to_numpy(), sm.add_constant(flag)).fit(
            cov_type="cluster", cov_kwds={"groups": groups})
        ci = fit.conf_int()[1]
        tests.append(row | {"estimate": float(fit.params[1]), "se": float(fit.bse[1]),
                            "t_stat": float(fit.tvalues[1]), "p_value": float(fit.pvalues[1]),
                            "ci_low": float(ci[0]), "ci_high": float(ci[1])})
    return pd.DataFrame(tests)


# --------------------------------------------------------------------------- family
def finalize(tests: pd.DataFrame, earlier_p: pd.Series | None = None) -> pd.DataFrame:
    """Holm over the DL-023 family (and, if given, over earlier tests as well)."""
    t = tests.reset_index(drop=True).copy()
    t["p_holm"] = holm_adjust(t["p_value"])
    sign = np.sign(t["estimate"])
    t["in_expected_direction"] = np.where(t["expected_sign"] == 0, True, sign == t["expected_sign"])
    t["works"] = (t["p_holm"] < 0.05) & t["in_expected_direction"]
    if earlier_p is not None:
        joint = pd.concat([earlier_p.reset_index(drop=True), t["p_value"]], ignore_index=True)
        t["p_holm_cumulative"] = holm_adjust(joint).iloc[len(earlier_p):].to_numpy()
    return t


def placebo_alv(prices: pd.DataFrame, assets, cutoff, start="2022-01-01", n: int = 150,
                seed: int = 0) -> pd.DataFrame:
    """Descriptive (post hoc): mean ALV on random sessions, i.e. the test's value with no event."""
    rng = np.random.default_rng(seed)
    fake = []
    for asset in assets:
        s = prices[asset].dropna()
        s = s[(s.index >= pd.Timestamp(start)) & (s.index < pd.Timestamp(cutoff))]
        days = rng.choice(s.index, min(n, len(s)), replace=False)
        fake.append(pd.DataFrame({"event_id": [f"placebo-{asset}-{i}" for i in range(len(days))],
                                  "asset": asset, "event_day": days}))
    fake = pd.concat(fake, ignore_index=True)
    info = pd.DataFrame({"event_id": fake["event_id"], "direction": "placebo"})
    rows = volatility_rows(fake, prices, info, cutoff=cutoff)
    sector = {a: s for s, members in config.ASSETS.items() for a in members}
    rows["sector"] = rows["asset"].map(sector)
    out = rows.groupby(["sector", "window"])["car"].agg(placebo_mean="mean", placebo_sd="std", n="size")
    return out.reset_index()
