"""Offline checks for the iterative evaluation (DL-018 onwards)."""

import numpy as np
import pandas as pd

from sanctions_forecasting import experiments as xp
from sanctions_forecasting import iteration_features as itf
from tests.test_followups import vol_panel


def _data(n=700, seed=5, signal=True):
    """One asset with an origin-known feature that predicts the next return."""
    rng = np.random.default_rng(seed)
    raw = vol_panel(n=n, news_drives_vol=False, seed=seed)
    x = rng.normal(size=n)
    ret = rng.normal(scale=0.01, size=n)
    if signal:
        ret[1:] += 0.01 * x[:-1]  # ret[t+1] depends on x[t]
    raw["ret"] = ret
    raw["fwd1"] = np.r_[ret[1:], np.nan]
    raw["fwd5"] = pd.Series(ret).rolling(5).sum().shift(-5).to_numpy()
    data = xp.prepare(raw)
    data["known_x"] = x
    return data


def _experiment():
    return xp.Experiment(99, "test", lambda asset: ("known_x",))


def test_planted_return_signal_is_found_and_disappears_when_permuted():
    data = _data()
    folds = data["date"].unique()
    from sanctions_forecasting import evaluate as ev
    folds = ev.walk_forward_splits(folds, 300, 40, 5, 40)
    tests = xp.test_table(xp.run_experiment(data, _experiment(), folds))
    cell = tests.query("target == 'return' and horizon == 1").iloc[0]
    assert cell["candidate_better"] and cell["p_value"] < 0.001
    shuffled = xp.test_table(xp.run_experiment(data, _experiment(), folds, shuffle_added=True))
    cell = shuffled.query("target == 'return' and horizon == 1").iloc[0]
    assert not (cell["candidate_better"] and cell["p_value"] < 0.05)


def test_no_signal_gives_no_significant_gain():
    from sanctions_forecasting import evaluate as ev
    data = _data(signal=False)
    folds = ev.walk_forward_splits(data["date"].unique(), 300, 40, 5, 40)
    tests = xp.test_table(xp.run_experiment(data, _experiment(), folds))
    assert not ((tests["p_value"] < 0.01) & tests["candidate_better"]).any()


def test_baseline_and_candidate_are_scored_on_the_same_rows():
    from sanctions_forecasting import evaluate as ev
    data = _data(n=500)
    data.loc[data.index[::7], "known_x"] = np.nan  # candidate-only gaps must also drop baseline rows
    folds = ev.walk_forward_splits(data["date"].unique(), 300, 40, 5, 40)
    losses = xp.run_experiment(data, _experiment(), folds)
    assert losses[["baseline_loss", "candidate_loss"]].notna().all().all()
    dropped = set(data.loc[data["known_x"].isna(), "date"])
    assert not dropped & set(losses["date"])


def test_cumulative_holm_spans_all_iterations():
    tests = pd.DataFrame({"p_value": [0.001, 0.02, 0.5], "candidate_better": [True, True, False]})
    out = xp.cumulative_holm(tests)
    assert np.allclose(out["p_holm_cumulative"], [0.003, 0.04, 0.5])
    assert out["good"].tolist() == [True, True, False]


def test_severe_features_match_assets_and_start_the_session_after_release():
    dates = pd.bdate_range("2024-01-01", periods=30)
    data = pd.DataFrame({"date": list(dates) * 3, "asset": ["BRENT"] * 30 + ["WHEAT"] * 30 + ["LMT"] * 30})
    events = pd.DataFrame({
        "event_id": ["A", "B", "C", "D"], "authority": ["EU", "OFAC", "OFAC", "EU"],
        "date": ["2024-01-06", "2024-01-10", "2024-01-15", "2024-01-17"],  # A is a Saturday
        "severity": [3, 3, 1, 3], "direction": ["tightening", "mixed", "tightening", "easing"],
        "sector_tags": ["energy", "defence", "energy", "energy"], "measure_types": ["", "", "", ""],
        "programs": ["Russia", "Iran", "Russia", "Russia"],
    })
    out = itf.add_severe_sanction_features(data, events).set_index(["asset", "date"])
    brent = out.loc["BRENT", "known_sev3_matched_n"]
    # A (energy, Saturday 6 Jan) -> event day Monday 8 Jan -> usable Tuesday 9 Jan.
    assert brent[brent > 0].index.tolist() == [pd.Timestamp("2024-01-09")]
    wheat = out.loc["WHEAT", "known_sev3_matched_n"]  # Russia programme: A only (C is severity 1, D easing)
    assert wheat[wheat > 0].index.tolist() == [pd.Timestamp("2024-01-09")]
    lmt = out.loc["LMT", "known_sev3_matched_n"]  # B: defence-tagged, mixed
    assert lmt[lmt > 0].index.tolist() == [pd.Timestamp("2024-01-11")]
    since = out.loc["LMT", "known_sev3_matched_days_since"]
    assert since.loc["2024-01-11"] == 0 and since.loc["2024-01-12"] == 1 and since.loc["2024-01-10"] == 60


def test_topic_surprise_uses_only_earlier_days_in_its_baseline():
    from sanctions_forecasting import config
    dates = pd.bdate_range("2024-01-01", periods=40)
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"date": dates, "asset": "BRENT"})
    for topic in {t for ts in config.NEWS_ASSET_TOPICS.values() for t in ts}:
        data[f"known_news_{topic}_tone"] = rng.normal(size=40)
    out = itf.add_topic_surprise_features(data)
    tone = data["known_news_energy_tone"]
    t = 30
    assert np.isclose(out.loc[t, "known_topic_energy_tone_surprise_5"], tone[t] - tone[t - 5:t].mean())
    assert np.isclose(out.loc[t, "known_topic_energy_tone_surprise_20"], tone[t] - tone[t - 20:t].mean())
    assert out["known_topic_energy_tone_surprise_20"].iloc[:20].isna().all()
    # A later tone change leaves earlier surprises untouched.
    changed = data.copy(); changed.loc[t + 1:, "known_news_energy_tone"] += 10
    again = itf.add_topic_surprise_features(changed)
    assert np.allclose(out.loc[:t, "known_topic_energy_tone_surprise_5"], again.loc[:t, "known_topic_energy_tone_surprise_5"], equal_nan=True)
    assert itf.topic_surprise_features("BRENT") == (
        "known_topic_energy_tone_surprise_5", "known_topic_energy_tone_surprise_20",
        "known_topic_sanctions_tone_surprise_5", "known_topic_sanctions_tone_surprise_20")


def test_gpr_features_use_only_index_days_before_the_origin():
    days = pd.date_range("2023-12-01", "2024-02-29", freq="D")
    rng = np.random.default_rng(3)
    gpr = pd.DataFrame({"GPRD": rng.uniform(50, 150, len(days)), "GPRD_THREAT": rng.uniform(50, 150, len(days))},
                       index=days)
    data = pd.DataFrame({"date": pd.bdate_range("2024-01-15", "2024-02-15"), "asset": "LMT"})
    out = itf.add_gpr_features(data, gpr).set_index("date")
    monday = pd.Timestamp("2024-01-22")
    # Monday uses index days through Sunday 21 January.
    expected = np.log1p(gpr.loc["2024-01-15":"2024-01-21", "GPRD"].mean())
    assert np.isclose(out.loc[monday, "known_gpr_log7"], expected)
    log_level = np.log1p(gpr["GPRD"])
    surprise = log_level.loc["2024-01-21"] - log_level.loc["2023-12-22":"2024-01-20"].mean()
    assert np.isclose(out.loc[monday, "known_gpr_surprise30"], surprise)
    # Changing the index on the origin day itself leaves the features unchanged.
    changed = gpr.copy(); changed.loc[monday:, "GPRD"] *= 5
    again = itf.add_gpr_features(data, changed).set_index("date")
    assert np.isclose(again.loc[monday, "known_gpr_log7"], expected)


def test_trend_features_use_only_closes_up_to_the_origin():
    dates = pd.bdate_range("2023-01-02", periods=200)
    rng = np.random.default_rng(4)
    prices = pd.DataFrame({"LMT": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 200)))}, index=dates)
    data = pd.DataFrame({"date": dates[150:180], "asset": "LMT"})
    out = itf.add_trend_features(data, prices).set_index("date")
    t = dates[160]
    p = prices["LMT"]
    assert np.isclose(out.loc[t, "known_trend_mom60"], np.log(p.loc[t] / p.iloc[160 - 60]))
    assert np.isclose(out.loc[t, "known_trend_ma50_gap"], np.log(p.loc[t] / p.iloc[111:161].mean()))
    changed = prices.copy(); changed.iloc[161:] *= 3
    again = itf.add_trend_features(data, changed).set_index("date")
    assert np.allclose(out.loc[:t, list(itf.TREND_FEATURES)], again.loc[:t, list(itf.TREND_FEATURES)])
