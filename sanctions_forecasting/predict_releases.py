"""Can GDELT news predict sanctions releases? (decision log DL-025).

One row per weekday t.  Labels: a release dated t (target A) or on t or the
next two weekdays (target B).  News features use calendar days up to t-1
only; history features use releases dated before t.  Models are compared on
walk-forward folds by average precision, with a paired moving-block
bootstrap; the hold-out is never used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sanctions_forecasting import evaluate as ev
from sanctions_forecasting.evaluate import holm_adjust

START = pd.Timestamp("2022-04-01")
TOPICS = ("sanctions", "energy", "defence", "conflict", "military", "armedconflict", "env_oil")
TONES = {"tone_all": "news_tone", "tone_sanctions": "news_sanctions_tone",
         "tone_energy": "news_energy_tone", "tone_defence": "news_defence_tone"}
WEEKDAYS = [f"dow_{d}" for d in range(5)]
HISTORY = ["hist_log_days_since", "hist_n_5d", "hist_n_20d"]
TARGETS = {"A": "release_t", "B": "release_t_to_t2", "major": "major_t_to_t2"}
MODELS = ("R0", "R1", "R2", "R3", "R4")
PRIMARY = [(model, target) for target in ("A", "B") for model in ("R3", "R4")]


# --------------------------------------------------------------------------- data
def news_base(news: pd.DataFrame) -> pd.DataFrame:
    """Daily news variables on a full calendar; masked or missing days are NaN."""
    n = news.assign(date=pd.to_datetime(news["date"])).set_index("date").sort_index()
    total = n["news_count"].where(n["news_count"] > 0)
    base = {f"share_{t}": n[f"news_{t}_count"] / total for t in TOPICS}
    base |= {name: n[col] for name, col in TONES.items()}
    base["log_count"] = np.log(total)
    eu_total = n["eu_news_count"].where(n["eu_news_count"] > 0)
    base["eu_share_sanctions"] = n["eu_news_sanctions_count"] / eu_total
    base["eu_log_count"] = np.log(eu_total)
    out = pd.DataFrame(base)
    if "news_coverage_masked" in n:
        out = out.where(~n["news_coverage_masked"].fillna(False).astype(bool))
    return out.reindex(pd.date_range(out.index.min(), out.index.max(), freq="D"))


def news_features(base: pd.DataFrame, lead: int = 1) -> pd.DataFrame:
    """Four views of each variable, all from calendar days up to t - lead."""
    shifted = base.shift(lead)                       # value on day t - lead
    parts = {}
    for col in base:
        s = shifted[col]
        parts[f"news_{col}_lag"] = s
        parts[f"news_{col}_m3"] = s.rolling(3, min_periods=3).mean()
        parts[f"news_{col}_m7"] = s.rolling(7, min_periods=7).mean()
        background = s.shift(7).rolling(23, min_periods=23).mean()    # t-lead-7 .. t-lead-29
        parts[f"news_{col}_surprise"] = parts[f"news_{col}_m3"] - background
    return pd.DataFrame(parts)


def build_rows(events: pd.DataFrame, news: pd.DataFrame, cutoff, lead: int = 1) -> pd.DataFrame:
    """Weekday rows with labels, calendar, history and news features (complete rows only)."""
    e = events.assign(date=pd.to_datetime(events["date"]).dt.normalize())
    all_dates = pd.DatetimeIndex(sorted(e["date"].unique()))
    weekday_dates = set(all_dates[all_dates.day_of_week < 5])
    major = e.loc[(e["direction"] == "tightening") & (pd.to_numeric(e["severity"], errors="coerce") >= 3), "date"]
    major_dates = set(major[major.dt.day_of_week < 5])

    cutoff = pd.Timestamp(cutoff)
    days = pd.bdate_range(START, cutoff - pd.Timedelta(days=1))
    rows = pd.DataFrame(index=days)
    rows.index.name = "date"
    nxt = list(days[1:]) + [pd.NaT]
    nxt2 = list(days[2:]) + [pd.NaT, pd.NaT]
    rows["window_end"] = nxt2
    rows["release_t"] = [d in weekday_dates for d in days]
    rows["release_t_to_t2"] = [any(x in weekday_dates for x in (d, a, b)) for d, a, b in zip(days, nxt, nxt2)]
    rows["major_t_to_t2"] = [any(x in major_dates for x in (d, a, b)) for d, a, b in zip(days, nxt, nxt2)]
    rows = rows.loc[rows["window_end"].notna() & (rows["window_end"] < cutoff)].drop(columns="window_end")

    for d in range(5):
        rows[f"dow_{d}"] = (rows.index.day_of_week == d).astype(float)
    release_days = all_dates.to_numpy()
    since, n5, n20 = [], [], []
    for day in rows.index:
        past = release_days[release_days < day.to_datetime64()]
        since.append(np.log1p((day - pd.Timestamp(past[-1])).days) if len(past) else np.log1p(365))
        n5.append(int(((past >= (day - pd.Timedelta(days=5)).to_datetime64())).sum()))
        n20.append(int(((past >= (day - pd.Timedelta(days=20)).to_datetime64())).sum()))
    rows["hist_log_days_since"], rows["hist_n_5d"], rows["hist_n_20d"] = since, n5, n20

    feats = news_features(news_base(news), lead).reindex(rows.index)
    rows = rows.join(feats).dropna()
    for col in TARGETS.values():
        rows[col] = rows[col].astype(int)
    return rows


def feature_sets(rows: pd.DataFrame) -> dict[str, list[str]]:
    news = [c for c in rows if c.startswith("news_")]
    return {"R0": [], "R1": WEEKDAYS, "R2": WEEKDAYS + HISTORY,
            "R3": WEEKDAYS + HISTORY + news, "R4": WEEKDAYS + HISTORY + news}


# --------------------------------------------------------------------------- models
def _model(name: str):
    if name == "R4":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def walk_forward(rows: pd.DataFrame, target: str, models=MODELS) -> pd.DataFrame:
    """Out-of-sample probabilities for every model, pooled over the folds."""
    folds = ev.walk_forward_splits(rows.index, 504, 21, 5, 0)
    sets = feature_sets(rows)
    y = rows[TARGETS[target]]
    out = []
    for fold in folds:
        train, test = rows.loc[fold.train_dates], rows.loc[fold.test_dates]
        y_train = y.loc[fold.train_dates].to_numpy()
        pred = {"date": test.index, "fold": fold.number, "y": y.loc[fold.test_dates].to_numpy()}
        for name in models:
            if name == "R0" or y_train.min() == y_train.max():
                pred[name] = np.full(len(test), y_train.mean())
                continue
            model = _model(name).fit(train[sets[name]].to_numpy(), y_train)
            pred[name] = model.predict_proba(test[sets[name]].to_numpy())[:, 1]
        out.append(pd.DataFrame(pred))
    return pd.concat(out, ignore_index=True).assign(target=target)


def scores(pred: pd.DataFrame, models=MODELS) -> pd.DataFrame:
    rows = []
    for name in models:
        rows.append({"target": pred["target"].iloc[0], "model": name, "n_days": len(pred),
                     "n_positive": int(pred["y"].sum()), "base_rate": float(pred["y"].mean()),
                     "average_precision": average_precision_score(pred["y"], pred[name]),
                     "roc_auc": roc_auc_score(pred["y"], pred[name]),
                     "brier": brier_score_loss(pred["y"], pred[name])})
    return pd.DataFrame(rows)


def block_bootstrap_ap(y: np.ndarray, a: np.ndarray, b: np.ndarray, block: int = 10,
                       reps: int = 2000, seed: int = 0) -> tuple[float, float, float, float]:
    """AP(a) - AP(b): point estimate, 95% interval and two-sided p (moving blocks)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diff = average_precision_score(y, a) - average_precision_score(y, b)
    draws = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        if y[idx].sum() == 0:
            continue
        draws.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    draws = np.asarray(draws)
    p = float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())))
    return diff, float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), p


def primary_tests(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tests = []
    for model, target in PRIMARY:
        pred = predictions[target]
        diff, lo, hi, p = block_bootstrap_ap(pred["y"].to_numpy(), pred[model].to_numpy(), pred["R2"].to_numpy())
        tests.append({"target": target, "model": model, "baseline": "R2", "ap_gain": diff,
                      "ci_low": lo, "ci_high": hi, "p_value": p})
    t = pd.DataFrame(tests)
    t["p_holm"] = holm_adjust(t["p_value"])
    t["works"] = (t["p_holm"] < 0.05) & (t["ap_gain"] > 0)
    return t


def descriptive_tests(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for target, pred in predictions.items():
        for model in ("R1", "R2", "R3", "R4"):
            for base in ("R0", "R1"):
                if model == base:
                    continue
                diff, lo, hi, p = block_bootstrap_ap(pred["y"].to_numpy(), pred[model].to_numpy(),
                                                     pred[base].to_numpy())
                rows.append({"target": target, "model": model, "baseline": base, "ap_gain": diff,
                             "ci_low": lo, "ci_high": hi, "p_value": p})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- lead / profile
def lead_curve(events: pd.DataFrame, news: pd.DataFrame, cutoff, leads=range(1, 11)) -> pd.DataFrame:
    out = []
    for k in leads:
        rows = build_rows(events, news, cutoff, lead=k)
        pred = walk_forward(rows, "A", models=("R2", "R3"))
        out.append({"lead_days": k, "n_days": len(pred),
                    "ap_news": average_precision_score(pred["y"], pred["R3"]),
                    "ap_history": average_precision_score(pred["y"], pred["R2"]),
                    "base_rate": float(pred["y"].mean())})
    return pd.DataFrame(out)


def release_profile(events: pd.DataFrame, news: pd.DataFrame, cutoff,
                    offsets=range(-10, 4), baseline=(-30, -11)) -> pd.DataFrame:
    """Mean sanctions-topic share by day around releases, minus each release's baseline."""
    share = news_base(news)["share_sanctions"]
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(events["date"]).dt.normalize().unique()))
    dates = dates[(dates >= START) & (dates + pd.Timedelta(days=max(offsets)) < pd.Timestamp(cutoff))]
    rows = []
    for d in dates:
        base = share.reindex(pd.date_range(d + pd.Timedelta(days=baseline[0]), d + pd.Timedelta(days=baseline[1])))
        if base.notna().sum() < 10:
            continue
        for k in offsets:
            v = share.get(d + pd.Timedelta(days=k), np.nan)
            rows.append({"release_date": d, "offset": k, "abnormal_share": v - base.mean()})
    r = pd.DataFrame(rows).dropna()
    g = r.groupby("offset")["abnormal_share"]
    return pd.DataFrame({"mean": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.size()), "n": g.size()}).reset_index()
