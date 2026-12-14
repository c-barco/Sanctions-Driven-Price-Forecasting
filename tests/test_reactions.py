"""Offline tests for the DL-023 reaction analyses."""
import numpy as np
import pandas as pd
import pytest

from sanctions_forecasting import reactions as rx


def _residual(n, position, jump=1.0, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.01, n)
    e[position:position + 6] *= jump
    return e


def test_alv_finds_planted_volatility_jump_and_is_centred_without_one():
    position = 160
    planted = [rx.abnormal_log_variance(_residual(170, position, 4.0, s), position)["[0,5]"]
               for s in range(40)]
    null = [rx.abnormal_log_variance(_residual(170, position, 1.0, s), position)["[0,5]"]
            for s in range(200)]
    assert np.mean(planted) > 2.0          # log(16) ~ 2.8
    assert abs(np.mean(null)) < 0.2


def test_alv_expected_value_uses_no_event_window_data():
    position = 160
    base = _residual(170, position, 1.0, 1)
    changed = base.copy()
    changed[position:] *= 3.0
    a = rx.abnormal_log_variance(base, position)
    b = rx.abnormal_log_variance(changed, position)
    y = lambda e, lo, hi: np.log(e ** 2 + rx.C_SHARE * np.mean(base[position - 120:position - 20] ** 2))[lo:hi].mean()
    # Only the actual changes: ALV difference equals the change in mean y.
    expected = y(changed, position, position + 6) - y(base, position, position + 6)
    assert b["[0,5]"] - a["[0,5]"] == pytest.approx(expected)


def _news(days=200, spike_day=None, spike=0.0, masked=()):
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    rng = np.random.default_rng(3)
    count = np.full(days, 1000.0)
    sanc = 50 + rng.normal(0, 2, days)
    frame = pd.DataFrame({"date": dates, "news_count": count, "news_sanctions_count": sanc,
                          "news_sanctions_tone": -3.0, "news_energy_count": 80.0,
                          "news_defence_count": 300.0, "news_coverage_masked": False})
    if spike_day is not None:
        hit = frame["date"].isin([spike_day, spike_day + pd.Timedelta(days=1)])
        frame.loc[hit, "news_sanctions_count"] += spike
    frame.loc[frame["date"].isin(masked), "news_coverage_masked"] = True
    return frame


def test_news_abnormal_share_recovers_spike_and_respects_masks_and_cutoff():
    day = pd.Timestamp("2023-04-01")
    out = rx.news_outcomes(_news(spike_day=day, spike=100.0))
    ab = rx.news_abnormal(out["sanctions_share"], pd.DatetimeIndex([day]), (0, 1))
    assert ab.loc[day] == pytest.approx(0.1, abs=0.01)
    masked = rx.news_outcomes(_news(spike_day=day, spike=100.0, masked=[day]))
    assert rx.news_abnormal(masked["sanctions_share"], pd.DatetimeIndex([day]), (0, 1)).empty
    assert rx.news_abnormal(out["sanctions_share"], pd.DatetimeIndex([day]), (0, 1),
                            cutoff=day + pd.Timedelta(days=1)).empty


def test_tail_test_detects_more_exceedances_on_event_days():
    sessions = pd.bdate_range("2024-01-01", periods=400)
    prices = pd.DataFrame({"BRENT": 1.0, "WHEAT": 1.0}, index=sessions)
    rng = np.random.default_rng(7)
    event_days = sessions[20:380:12]
    rows = []
    for asset in ("BRENT", "WHEAT"):
        for origin, target in zip(sessions[:-1], sessions[1:]):
            hot = target in set(event_days) or (target in set(sessions[sessions.get_indexer(event_days) + 1]))
            z = rng.normal(0, 3.0 if hot else 1.0)
            rows.append({"spec": "log", "model": "V1", "horizon": 1, "asset": asset, "date": origin,
                         "actual_var": z ** 2, "forecast_var": 1.0})
    panel = rx.exceedance_panel(pd.DataFrame(rows), prices)
    events = pd.DataFrame({"event_id": [f"E{i}" for i in range(len(event_days))], "severity": 3,
                           "linked_assets": "BRENT;WHEAT", "direction": "tightening", "date": event_days})
    aligned = pd.concat([events[["event_id"]].assign(asset=a, event_day=event_days) for a in ("BRENT", "WHEAT")])
    tests = rx.tail_tests(panel, aligned, events, prices).set_index(["subset", "sector"])
    hit = tests.loc[("S", "commodity")]
    assert hit["rate_event"] > hit["rate_other"] and hit["p_value"] < 0.001
    assert np.isnan(tests.loc[("S", "defence"), "p_value"])   # no defence data


def test_finalize_holm_and_direction():
    t = pd.DataFrame({"estimate": [0.5, -0.5, 0.1], "expected_sign": [1, 1, 0],
                      "p_value": [0.001, 0.001, 0.5]})
    out = rx.finalize(t, earlier_p=pd.Series([0.9] * 10))
    assert out["works"].tolist() == [True, False, False]
    assert out["p_holm"].iloc[0] == pytest.approx(0.003)
    assert out["p_holm_cumulative"].iloc[0] == pytest.approx(0.013)
