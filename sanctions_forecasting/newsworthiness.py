"""What makes a sanction newsworthy? (decision log DL-026).

One row per release date: the abnormal sanctions-topic share over days 0
and +1 (DL-023 definition) explained by the releases' attributes.  Boosting
and OLS are compared with a mean baseline on time-ordered folds; OLS with
HAC errors tests the severity and fading-attention hypotheses; SHAP
describes the boosting model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from sanctions_forecasting import reactions as rx
from sanctions_forecasting.evaluate import holm_adjust

INVASION = pd.Timestamp("2022-02-24")
SECTORS = ("finance", "energy", "defence", "technology", "human_rights", "trade", "media", "cyber",
           "territorial_integrity", "transport", "grain", "metals")
TARGET = "abnormal_outcome"
OUTCOME_UNITS = {"sanctions_share": "pp", "energy_share": "pp", "defence_share": "pp", "sanctions_tone": "tone points"}
WEEKDAY_COLS = ["dow_mon", "dow_tue", "dow_wed", "dow_thu", "dow_fri", "dow_weekend"]
INITIAL_SHARE = 0.4
N_BLOCKS = 6


def _tags(value) -> set[str]:
    return {t.strip() for t in str(value).split(";") if t.strip()}


def release_features(events: pd.DataFrame) -> pd.DataFrame:
    """Attributes of each release date (releases on one date combined)."""
    e = events.assign(date=pd.to_datetime(events["date"]).dt.normalize(),
                      severity=pd.to_numeric(events["severity"], errors="coerce"),
                      n_designated=pd.to_numeric(events["n_designated"], errors="coerce").fillna(0),
                      tags=events["sector_tags"].map(_tags))
    all_dates = np.sort(e["date"].unique())
    rows = []
    for date, g in e.groupby("date"):
        tags = set().union(*g["tags"])
        dow = date.day_of_week
        prior = all_dates[all_dates < date.to_datetime64()]
        row = {"date": date,
               "severity_max": float(g["severity"].max()),
               "issuer_ofac": float((g["authority"] == "OFAC").any()),
               "issuer_eu": float((g["authority"] == "EU").any()),
               "dir_tightening": float((g["direction"] == "tightening").any()),
               "dir_easing": float((g["direction"] == "easing").any()),
               "dir_mixed": float((g["direction"] == "mixed").any()),
               "log_designated": float(np.log1p(g["n_designated"].sum())),
               "n_releases_today": float(len(g)),
               "prior_7d": float((prior >= (date - pd.Timedelta(days=7)).to_datetime64()).sum()),
               "prior_30d": float((prior >= (date - pd.Timedelta(days=30)).to_datetime64()).sum()),
               "days_since_invasion": float((date - INVASION).days)}
        row |= {f"sector_{s}": float(s in tags) for s in SECTORS}
        row |= {c: float(c == WEEKDAY_COLS[min(dow, 5)]) for c in WEEKDAY_COLS}
        rows.append(row)
    return pd.DataFrame(rows).set_index("date").sort_index()


def build_dataset(events: pd.DataFrame, news: pd.DataFrame, cutoff,
                  outcome: str = "sanctions_share") -> pd.DataFrame:
    """Features plus one abnormal news outcome (shares in pp, tone in points), complete rows only.

    ``outcome`` is a column of ``reactions.news_outcomes``: sanctions_share (DL-026),
    energy_share, defence_share or sanctions_tone (DL-027).
    """
    features = release_features(events)
    series = rx.news_outcomes(news)[outcome]
    target = rx.news_abnormal(series, features.index, (0, 1), cutoff=cutoff)
    scale = 100.0 if outcome.endswith("_share") else 1.0
    data = features.join((scale * target).rename(TARGET), how="inner")
    return data.dropna()


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [c for c in data.columns if c != TARGET]


def _boosting():
    return HistGradientBoostingRegressor(max_depth=2, learning_rate=0.05, max_iter=300,
                                         min_samples_leaf=10, random_state=0)


def time_folds(n: int, initial_share: float = INITIAL_SHARE, n_blocks: int = N_BLOCKS):
    start = int(np.floor(n * initial_share))
    edges = np.linspace(start, n, n_blocks + 1).round().astype(int)
    return [(np.arange(0, a), np.arange(a, b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def out_of_sample(data: pd.DataFrame) -> pd.DataFrame:
    """Mean, OLS and boosting predictions on time-ordered test blocks."""
    x, y = data[feature_columns(data)].to_numpy(), data[TARGET].to_numpy()
    out = []
    for block, (train, test) in enumerate(time_folds(len(data))):
        pred = {"date": data.index[test], "block": block, "y": y[test],
                "mean": np.full(len(test), y[train].mean()),
                "ols": LinearRegression().fit(x[train], y[train]).predict(x[test]),
                "boosting": _boosting().fit(x[train], y[train]).predict(x[test])}
        out.append(pd.DataFrame(pred))
    return pd.concat(out, ignore_index=True)


def oos_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    sse_mean = float(((pred["y"] - pred["mean"]) ** 2).sum())
    rows = []
    for model in ("mean", "ols", "boosting"):
        err = pred["y"] - pred[model]
        rows.append({"model": model, "n": len(pred), "r2_oos": 1 - float((err ** 2).sum()) / sse_mean,
                     "mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean()))})
    return pd.DataFrame(rows)


def block_bootstrap_mse_gain(y, a, b, block: int = 5, reps: int = 2000, seed: int = 0):
    """MSE(b) - MSE(a) (positive = a better): estimate, 95% interval, two-sided p."""
    rng = np.random.default_rng(seed)
    loss = (y - b) ** 2 - (y - a) ** 2
    n = len(loss)
    draws = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        draws.append(loss[idx].mean())
    draws = np.asarray(draws)
    p = float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())))
    return float(loss.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), p


def ols_inference(data: pd.DataFrame):
    x = sm.add_constant(data[feature_columns(data)].drop(columns=["dow_mon"]))   # Monday = reference day
    x["days_since_invasion"] = x["days_since_invasion"] / 365.25                 # per year
    x = x.rename(columns={"days_since_invasion": "years_since_invasion"})
    return sm.OLS(data[TARGET], x).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


def primary_tests(data: pd.DataFrame, pred: pd.DataFrame, fit) -> pd.DataFrame:
    gain, lo, hi, p = block_bootstrap_mse_gain(pred["y"].to_numpy(), pred["boosting"].to_numpy(),
                                               pred["mean"].to_numpy())
    rows = [{"test": "boosting beats mean (MSE gain, pp^2)", "estimate": gain, "ci_low": lo, "ci_high": hi,
             "p_value": p, "expected_sign": 1}]
    ci = fit.conf_int()
    for name, label, sign in (("severity_max", "severity coefficient (pp per level)", 1),
                              ("years_since_invasion", "time trend (pp per year)", -1)):
        rows.append({"test": label, "estimate": float(fit.params[name]), "ci_low": float(ci.loc[name, 0]),
                     "ci_high": float(ci.loc[name, 1]), "p_value": float(fit.pvalues[name]), "expected_sign": sign})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm_adjust(t["p_value"])
    t["works"] = (t["p_holm"] < 0.05) & (np.sign(t["estimate"]) == t["expected_sign"])
    return t


def shap_values(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SHAP values of the boosting model fitted on the whole sample (descriptive)."""
    import shap
    cols = feature_columns(data)
    model = _boosting().fit(data[cols].to_numpy(), data[TARGET].to_numpy())
    values = shap.TreeExplainer(model).shap_values(data[cols].to_numpy())
    frame = pd.DataFrame(values, columns=cols, index=data.index)
    summary = (frame.abs().mean().rename("mean_abs_shap").to_frame()
               .assign(mean_shap_when_on=[frame.loc[data[c] == data[c].max(), c].mean() for c in cols])
               .sort_values("mean_abs_shap", ascending=False))
    return frame, summary


# --------------------------------------------------------------------------- DL-027
TOPIC_HYPOTHESES = {  # outcome -> (OLS coefficient, expected sign)
    "energy_share": ("sector_energy", 1),
    "defence_share": ("sector_defence", 1),
    "sanctions_tone": ("severity_max", -1),
}


def topic_tests(fits: dict, predictions: dict) -> pd.DataFrame:
    """The 6 DL-027 tests: one matched coefficient and one forecast test per outcome."""
    rows = []
    for outcome, (coef, sign) in TOPIC_HYPOTHESES.items():
        fit = fits[outcome]
        ci = fit.conf_int()
        rows.append({"outcome": outcome, "test": f"OLS {coef}", "expected_sign": sign,
                     "estimate": float(fit.params[coef]), "ci_low": float(ci.loc[coef, 0]),
                     "ci_high": float(ci.loc[coef, 1]), "p_value": float(fit.pvalues[coef])})
    for outcome in TOPIC_HYPOTHESES:
        pred = predictions[outcome]
        gain, lo, hi, p = block_bootstrap_mse_gain(pred["y"].to_numpy(), pred["boosting"].to_numpy(),
                                                   pred["mean"].to_numpy())
        rows.append({"outcome": outcome, "test": "boosting beats mean (MSE gain)", "expected_sign": 1,
                     "estimate": gain, "ci_low": lo, "ci_high": hi, "p_value": p})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm_adjust(t["p_value"])
    t["works"] = (t["p_holm"] < 0.05) & (np.sign(t["estimate"]) == t["expected_sign"])
    return t
