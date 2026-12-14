"""Offline checks for the DL-017 follow-up tests: volatility (H1) and targeted event study (H2)."""

import numpy as np
import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import evaluate as ev
from sanctions_forecasting import targeted_event_study as tes
from sanctions_forecasting import volatility as vol
from tests.test_evaluate import synthetic_panel


def vol_panel(n=760, news_drives_vol=True, seed=3):
    """One asset whose next-session volatility is set by origin-day sector news."""
    rng = np.random.default_rng(seed)
    data = synthetic_panel(n=n, signal=False, seed=seed)
    news = rng.normal(size=n)
    scale = 0.01 * np.exp(0.6 * np.roll(news, 1)) if news_drives_vol else np.full(n, 0.01)
    ret = rng.normal(size=n) * scale  # ret[t+1] has volatility set by news[t]
    data["ret"] = ret
    data["fwd1"] = np.roll(ret, -1)
    data.iloc[-1, data.columns.get_loc("fwd1")] = np.nan
    data["news_sector_tone"] = news
    return data


def test_har_features_use_only_past_returns_and_targets_only_future_returns():
    data = ev.prepare_evaluation_panel(vol_panel(n=120))
    out = vol.add_har_columns(data, horizons=(1, 5)).reset_index(drop=True)
    r2 = out["ret"] ** 2
    t = 60
    assert np.isclose(out.loc[t, "known_har_d"], r2[t])
    assert np.isclose(out.loc[t, "known_har_w"], r2[t - 4:t + 1].mean())
    assert np.isclose(out.loc[t, "known_har_m"], r2[t - 21:t + 1].mean())
    assert np.isclose(out.loc[t, "rv_fwd1"], r2[t + 1])
    assert np.isclose(out.loc[t, "rv_fwd5"], r2[t + 1:t + 6].mean())
    assert out["rv_fwd5"].iloc[-5:].isna().all()

    # Changing every return after the origin leaves the origin's features unchanged.
    changed = data.copy()
    changed.loc[changed.index > t, "ret"] *= 7
    again = vol.add_har_columns(changed, horizons=(1, 5)).reset_index(drop=True)
    for name in vol.HAR_FEATURES:
        assert np.allclose(out.loc[:t, name], again.loc[:t, name], equal_nan=True)


def test_qlike_is_smallest_at_the_true_variance():
    y = np.full(5, 2e-4)
    grid = np.array([0.5e-4, 1e-4, 2e-4, 4e-4, 8e-4])
    losses = [vol.qlike(y, np.full(5, f)).mean() for f in grid]
    assert int(np.argmin(losses)) == 2


def test_news_volatility_signal_is_found_and_reported_in_both_specs():
    result = vol.run_volatility(vol_panel(), horizons=(1,), initial_train=300, test_step=40, final_holdout=40)
    assert set(result.predictions["spec"]) == {"level", "log"}
    sig = result.significance
    assert (sig["role"] == "primary").sum() == 3  # one sector x one horizon x V2/V3/V4
    pooled = sig.loc[(sig["pooling"] == "sector") & (sig["model"] == "V2")].set_index(["spec", "loss"])
    # The log specification and the MSE loss find the planted signal.
    assert pooled.loc[("log", "qlike"), "candidate_better"] and pooled.loc[("log", "qlike"), "p_value"] < 0.01
    assert pooled.loc[("level", "sq_error"), "candidate_better"]
    # Known weakness, recorded in DL-017: the linear-in-variance forecast can go
    # non-positive, is floored, and QLIKE then penalises the larger model.
    assert result.metrics.query("spec == 'level' and model == 'V2'")["share_floored"].iloc[0] > 0
    assert (result.metrics.query("spec == 'log'")["share_floored"] == 0).all()
    assert (result.predictions["forecast_var"] > 0).all()


def test_no_volatility_signal_when_news_is_unrelated():
    result = vol.run_volatility(vol_panel(news_drives_vol=False), horizons=(1,),
                                initial_train=300, test_step=40, final_holdout=40)
    primary = result.significance.loc[result.significance["role"] == "primary"]
    assert not primary["significant_after_holm"].any()


def _cars_and_events():
    defence, commodity = config.ASSETS["defence"], config.ASSETS["commodity"]
    events = pd.DataFrame({
        "event_id": ["E1", "E2", "E3", "E4"],
        "severity": [3, 1, 3, 1],
        "linked_assets": ["BRENT", ";".join(defence), np.nan, "BRENT"],
    })
    days = {"E1": "2023-01-02", "E2": "2023-03-01", "E3": "2023-01-02", "E4": "2023-06-01"}
    direction = {"E1": "tightening", "E2": "tightening", "E3": "tightening", "E4": "easing"}
    rows = []
    for event_id, day in days.items():
        for i, asset in enumerate(defence + commodity):
            for window in tes.WINDOWS:
                rows.append({"event_id": event_id, "asset": asset, "event_day": day,
                             "event_position": 100 + 30 * list(days).index(event_id),
                             "window": window, "car": 0.01 * (i + 1), "direction": direction[event_id]})
    return pd.DataFrame(rows), events


def test_targeted_subsets_select_severity_and_linked_assets_and_count_days_once():
    cars, events = _cars_and_events()
    s = tes.targeted_rows(cars, events, "S", "tightening", "commodity", "[0,1]")
    # E1 and E3 are both severity 3 on the same day: one row per asset.
    assert sorted(s["asset"]) == sorted(config.ASSETS["commodity"])
    linked = tes.targeted_rows(cars, events, "L", "tightening", "commodity", "[0,1]")
    assert set(linked["asset"]) == {"BRENT"} and set(linked["event_id"]) == {"E1"}
    defence = tes.targeted_rows(cars, events, "L", "tightening", "defence", "[0,1]")
    assert set(defence["event_id"]) == {"E2"} and len(defence) == len(config.ASSETS["defence"])
    easing = tes.targeted_rows(cars, events, "L", "easing", "commodity", "[0,1]")
    assert set(easing["event_id"]) == {"E4"}


def test_pooled_test_averages_assets_per_day_and_clusters_overlapping_days():
    rows = pd.DataFrame({
        "asset": ["A", "B", "A", "B", "A"],
        "event_day": ["2023-01-02", "2023-01-02", "2023-01-03", "2023-01-03", "2023-03-01"],
        "car": [0.01, 0.03, 0.02, 0.02, -0.01],
    })
    result = tes.pooled_test(rows, "[0,1]")
    assert result["n_event_days"] == 3
    assert result["n_clusters"] == 2  # 2 and 3 January share a [0,1] window
    assert np.isclose(result["cluster_mean"], (0.02 + -0.01) / 2)


def test_targeted_study_holm_covers_only_the_ten_primary_tests():
    cars, events = _cars_and_events()
    pooled, by_asset = tes.run_targeted_event_study(cars, events)
    assert (pooled["role"] == "primary").sum() == 10
    assert pooled.loc[pooled["role"] != "primary", "p_holm"].isna().all()
    assert set(by_asset["asset"]) == set(config.ASSETS["defence"] + config.ASSETS["commodity"])
