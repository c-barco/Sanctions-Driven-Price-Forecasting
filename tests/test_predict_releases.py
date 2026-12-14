"""Offline tests for DL-025 (news -> sanctions releases)."""
import numpy as np
import pandas as pd

from sanctions_forecasting import predict_releases as pr

CUTOFF = pd.Timestamp("2026-08-03")


def _news(release_dates, signal=0.0, seed=0):
    days = pd.date_range("2022-01-01", "2026-08-10", freq="D")
    rng = np.random.default_rng(seed)
    count = np.full(len(days), 1000.0)
    sanc = 60 + rng.normal(0, 4, len(days))
    before = set(d - pd.Timedelta(days=1) for d in release_dates)
    sanc += signal * np.array([d in before for d in days])
    frame = pd.DataFrame({"date": days, "news_count": count, "news_coverage_masked": False,
                          "eu_news_count": 200.0, "eu_news_sanctions_count": 20 + rng.normal(0, 2, len(days))})
    for t in pr.TOPICS:
        frame[f"news_{t}_count"] = 100 + rng.normal(0, 4, len(days))
    frame["news_sanctions_count"] = sanc
    for col in pr.TONES.values():
        frame[col] = rng.normal(-3, 0.3, len(days))
    return frame


def _events(seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-02-01", "2026-07-31")
    dates = pd.DatetimeIndex(sorted(rng.choice(days, 200, replace=False)))
    return pd.DataFrame({"date": dates, "direction": "tightening", "severity": 1})


def test_news_features_use_only_past_days():
    events = _events()
    news = _news(events["date"])
    a = pr.build_rows(events, news, CUTOFF)
    changed = news.copy()
    day = a.index[300]
    changed.loc[changed["date"] >= day, "news_sanctions_count"] += 500   # day t and later
    b = pr.build_rows(events, changed, CUTOFF)
    cols = [c for c in a if c.startswith("news_")]
    pd.testing.assert_frame_equal(a.loc[[day], cols], b.loc[[day], cols])


def test_planted_pre_release_news_is_found_and_absent_signal_is_not():
    events = _events()
    found = pr.walk_forward(pr.build_rows(events, _news(events["date"], signal=40.0), CUTOFF), "A")
    null = pr.walk_forward(pr.build_rows(events, _news(events["date"], signal=0.0), CUTOFF), "A")
    gain = lambda p: pr.block_bootstrap_ap(p["y"].to_numpy(), p["R3"].to_numpy(), p["R2"].to_numpy(), reps=300)
    d, lo, hi, p = gain(found)
    assert d > 0.3 and p < 0.01
    d, lo, hi, p = gain(null)
    assert p > 0.05


def test_labels_respect_cutoff_and_two_weekday_window():
    events = pd.DataFrame({"date": pd.to_datetime(["2024-03-04", "2026-08-03"]), "direction": "tightening",
                           "severity": 1})
    rows = pr.build_rows(events, _news(events["date"]), CUTOFF)
    assert rows.index.max() < CUTOFF - pd.Timedelta(days=2)
    # Thursday 29 Feb and Friday 1 Mar see Monday 4 Mar inside t..t+2; Wednesday does not.
    assert rows.loc["2024-02-29", "release_t_to_t2"] == 1 and rows.loc["2024-03-01", "release_t_to_t2"] == 1
    assert rows.loc["2024-02-28", "release_t_to_t2"] == 0
    assert rows["release_t"].sum() == 1
