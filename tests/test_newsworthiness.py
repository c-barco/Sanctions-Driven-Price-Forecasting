"""Offline tests for DL-026 (what makes a sanction newsworthy)."""
import numpy as np
import pandas as pd

from sanctions_forecasting import newsworthiness as nw


def _setup(effect_per_severity=2.0, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.DatetimeIndex(sorted(rng.choice(pd.bdate_range("2022-04-01", "2026-06-30"), 250, replace=False)))
    sev = rng.integers(1, 4, len(dates))
    events = pd.DataFrame({"date": dates, "severity": sev, "authority": "OFAC", "direction": "tightening",
                           "n_designated": 3, "sector_tags": "energy"})
    days = pd.date_range("2022-01-01", "2026-08-10", freq="D")
    share = 0.10 + rng.normal(0, 0.003, len(days))
    lift = pd.Series(0.0, index=days)
    for d, s in zip(dates, sev):
        lift.loc[[d, d + pd.Timedelta(days=1)]] += effect_per_severity / 100 * s
    news = pd.DataFrame({"date": days, "news_count": 1000.0, "news_sanctions_count": 1000 * (share + lift.to_numpy()),
                         "news_sanctions_tone": -3.0, "news_energy_count": 100.0, "news_defence_count": 300.0,
                         "news_coverage_masked": False})
    return events, news


def test_planted_severity_effect_is_recovered_and_cutoff_respected():
    events, news = _setup()
    data = nw.build_dataset(events, news, cutoff="2026-08-03")
    assert data.index.max() < pd.Timestamp("2026-08-02")
    fit = nw.ols_inference(data)
    assert fit.params["severity_max"] > 1.0 and fit.pvalues["severity_max"] < 0.001
    pred = nw.out_of_sample(data)
    metrics = nw.oos_metrics(pred).set_index("model")
    assert metrics.loc["boosting", "r2_oos"] > 0.3


def test_no_effect_gives_no_out_of_sample_skill():
    events, news = _setup(effect_per_severity=0.0)
    data = nw.build_dataset(events, news, cutoff="2026-08-03")
    pred = nw.out_of_sample(data)
    gain, lo, hi, p = nw.block_bootstrap_mse_gain(pred["y"].to_numpy(), pred["boosting"].to_numpy(),
                                                  pred["mean"].to_numpy(), reps=300)
    assert not (gain > 0 and p < 0.05)


def test_time_folds_are_ordered_and_cover_the_tail():
    folds = nw.time_folds(100)
    assert folds[0][1][0] == 40 and folds[-1][1][-1] == 99
    assert all(train.max() < test.min() for train, test in folds)
