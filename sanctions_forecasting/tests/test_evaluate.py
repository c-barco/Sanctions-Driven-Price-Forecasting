"""Synthetic, offline checks for the walk-forward evaluation layer."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate as ev  # noqa: E402


def synthetic_panel(n=260, signal=True, seed=7):
    """One asset with an optional news signal available one session earlier."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    news = rng.normal(size=n)
    noise = rng.normal(scale=0.01, size=n)
    target = noise.copy()
    if signal:
        target[1:] += 0.05 * news[:-1]

    data = pd.DataFrame(index=dates)
    data.index.name = "date"
    data["asset"] = "TEST"
    data["asset_type"] = "synthetic"
    data["ret"] = rng.normal(scale=0.01, size=n)
    for lag in range(1, 6):
        data[f"ret_lag{lag}"] = rng.normal(scale=0.01, size=n)
    data["fwd1"] = target
    data["fwd5"] = target + rng.normal(scale=0.002, size=n)
    # These are raw same-date source features. The evaluator must lag them
    # internally before modelling, so target[t] depends on news[t - 1].
    data["news_tone"] = news
    data["news_count"] = rng.poisson(10, size=n)
    data["sent"] = news
    # Active M1 consumes the sector-filtered stream, while global GDELT tone
    # remains available only as a raw pipeline diagnostic.
    data["news_sector_tone"] = news
    data["news_sector_count"] = rng.poisson(10, size=n)
    data["news_sector_share"] = 0.5
    for column in (
        "ev_targeted_n", "ev_tightening", "ev_easing", "ev_targeted_3d", "ev_targeted_5d",
        "ev_tightening_3d", "ev_tightening_5d", "ev_tightening_3d_decay", "ev_tightening_5d_decay",
        "ev_easing_3d", "ev_easing_5d", "ev_easing_3d_decay", "ev_easing_5d_decay",
    ):
        data[column] = 0.0
    data["ev_days_since_tightening"] = 30.0
    for column in ("ev_severity_5d", "ev_severity_20d", "ev_major_20d",
                   "ev_log_designated_5d", "ev_trade_measure_5d"):
        data[column] = 0.0
    data["ev_days_since_major"] = 60.0
    return data


def test_walk_forward_splits_embargo_and_reserves_final_holdout():
    dates = pd.bdate_range("2020-01-01", periods=120)
    folds = ev.walk_forward_splits(
        dates, initial_train=40, test_step=10, embargo=5, final_holdout=20, include_final=False
    )

    assert folds
    assert not any(fold.is_final for fold in folds)
    reserved = set(dates[-20:])
    for fold in folds:
        assert set(fold.test_dates).isdisjoint(reserved)
        assert dates.get_loc(fold.test_dates.min()) - dates.get_loc(fold.train_dates.max()) >= 5

    with_final = ev.walk_forward_splits(
        dates, initial_train=40, test_step=10, embargo=5, final_holdout=20, include_final=True
    )
    final = [fold for fold in with_final if fold.is_final]
    assert len(final) == 1
    assert set(final[0].test_dates) == reserved


def test_lagged_feature_guard_rejects_unlagged_predictors():
    ev.assert_lagged_features(["ret_lag1", "ret_lag5", "lag_news_tone", "lag_ev_n"])
    with pytest.raises(ValueError, match="lagged"):
        ev.assert_lagged_features(["ret_lag1", "news_tone"])
    with pytest.raises(ValueError, match="target|future"):
        ev.assert_lagged_features(["ret_lag1", "fwd1"])


def test_injected_lagged_news_signal_is_detected_and_leakage_checks_pass():
    result = ev.run_walk_forward(
        synthetic_panel(signal=True),
        initial_train=80,
        test_step=20,
        embargo=5,
        final_holdout=20,
        include_final=False,
        bootstrap_reps=80,
        random_state=13,
    )
    metrics = result.metrics
    b1 = metrics.query("asset == 'TEST' and horizon == 1 and model == 'B1' and status == 'ok'").iloc[0]
    m1 = metrics.query("asset == 'TEST' and horizon == 1 and model == 'M1' and status == 'ok'").iloc[0]

    assert m1["directional_accuracy"] > b1["directional_accuracy"] + 0.20
    assert m1["oos_r2"] > b1["oos_r2"] + 0.20
    assert result.leakage["passes"].all()


def test_no_signal_does_not_show_material_m1_gain_and_shuffles_are_near_chance():
    result = ev.run_walk_forward(
        synthetic_panel(signal=False, seed=77),
        initial_train=80,
        test_step=20,
        embargo=5,
        final_holdout=20,
        include_final=False,
        bootstrap_reps=80,
        random_state=19,
    )
    metrics = result.metrics
    b1 = metrics.query("asset == 'TEST' and horizon == 1 and model == 'B1' and status == 'ok'").iloc[0]
    m1 = metrics.query("asset == 'TEST' and horizon == 1 and model == 'M1' and status == 'ok'").iloc[0]

    assert m1["directional_accuracy"] <= b1["directional_accuracy"] + 0.15
    assert m1["oos_r2"] <= b1["oos_r2"] + 0.20
    assert result.leakage["passes"].all()
    assert (result.leakage["directional_accuracy"] - result.leakage["majority_class_rate"]).abs().max() <= 0.15


def test_m3_combines_gdelt_and_sanctions_without_an_external_lexicon():
    panel = synthetic_panel(signal=True)
    result = ev.run_walk_forward(
        panel,
        initial_train=80,
        test_step=20,
        embargo=5,
        final_holdout=20,
        bootstrap_reps=20,
        random_state=29,
    )

    statuses = result.metrics.groupby("model")["status"].first().to_dict()
    assert statuses["M3"] == "ok"
    assert set(statuses) == set(ev.MODEL_ORDER)
    # Without the clean war-news columns the separation models are reported
    # as unavailable rather than silently fitted on something else.
    assert {statuses[name] for name in ("W1", "M5", "M6", "M7", "M8", "M9")} == {"unavailable"}


def test_lagged_news_coverage_gap_is_excluded_instead_of_zero_imputed():
    panel = synthetic_panel(signal=True)
    panel["news_coverage_masked"] = False
    panel.loc[panel.index[110:116], "news_coverage_masked"] = True
    panel.loc[panel.index[110:116], [
        "news_tone", "news_count", "sent", "news_sector_tone",
        "news_sector_count", "news_sector_share",
    ]] = np.nan

    prepared = ev.prepare_evaluation_panel(panel)
    masked_prediction_dates = set(prepared.loc[prepared["lag_news_coverage_masked"], "date"])
    assert masked_prediction_dates
    assert prepared.loc[prepared["lag_news_coverage_masked"], "lag_news_tone"].isna().all()

    result = ev.run_walk_forward(
        panel, initial_train=80, test_step=20, embargo=5, final_holdout=20,
        include_final=False, bootstrap_reps=20, random_state=31,
    )
    assert not set(result.predictions["date"]).intersection(masked_prediction_dates)


def test_regime_metrics_use_included_release_weeks_without_expanding_m2_features():
    panel = synthetic_panel(signal=True)
    panel["ev_sanctions_event_5d"] = 0.0
    panel.loc[panel.index[140:145], "ev_sanctions_event_5d"] = 1.0
    result = ev.run_walk_forward(
        panel, initial_train=80, test_step=20, embargo=5, final_holdout=20,
        include_final=False, bootstrap_reps=20, random_state=39,
    )

    assert {"sanctions_event_week", "non_event_week"} <= set(result.regime_metrics["regime"])
    m2 = ev.model_specs(ev.prepare_evaluation_panel(panel))["M2"]
    assert "lag_ev_sanctions_event_5d" not in m2.features


def test_fold_local_news_surprises_do_not_change_when_future_news_changes():
    prepared = ev.prepare_evaluation_panel(synthetic_panel(signal=True))
    base = ev._add_fold_news_surprises(prepared)
    changed = prepared.copy()
    changed.loc[changed.index[40]:, "lag_news_sector_tone"] += 100.0
    changed = ev._add_fold_news_surprises(changed)

    columns = [
        "lag_news_sector_tone_surprise_5", "lag_news_sector_tone_surprise_10",
        "lag_news_sector_intensity_5", "lag_news_sector_intensity_10",
    ]
    pd.testing.assert_frame_equal(base.loc[:39, columns], changed.loc[:39, columns])


def test_event_study_uses_included_events_and_splits_direction():
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2020-01-01", periods=180)
    market = rng.normal(0.0003, 0.01, len(dates))
    asset = 0.0002 + 0.9 * market + rng.normal(0, 0.001, len(dates))
    event_day = dates[130]
    asset[130:132] += 0.04
    prices = pd.DataFrame({
        "LMT": 100 * np.cumprod(1 + asset),
        "SPY": 100 * np.cumprod(1 + market),
    }, index=dates)
    events = pd.DataFrame([
        {"event_id": "INCLUDED", "include": 1, "tightening": True, "easing": False},
        {"event_id": "EXCLUDED", "include": 0, "tightening": False, "easing": True},
    ])
    aligned = pd.DataFrame([
        {"event_id": "INCLUDED", "asset": "LMT", "event_day": event_day},
        {"event_id": "EXCLUDED", "asset": "LMT", "event_day": dates[135]},
    ])

    cars = ev.market_model_event_study(prices, events, aligned)

    assert set(cars["event_id"]) == {"INCLUDED"}
    assert set(cars["direction"]) == {"tightening"}
    assert set(cars["window"]) == {"[0,1]", "[0,5]", "[-5,-1]"}
    assert cars.loc[cars["window"] == "[0,1]", "car"].item() > 0.05


def war_confounded_panel(n=320, seed=11, sanctions_noise=0.3):
    """Sanctions that only proxy for war news: the target depends on war news alone."""
    data = synthetic_panel(n=n, signal=False, seed=seed)
    rng = np.random.default_rng(seed + 1)
    war = rng.normal(size=n)
    target = rng.normal(scale=0.01, size=n)
    target[1:] += 0.05 * war[:-1]
    data["fwd1"] = target
    data["fwd5"] = target + rng.normal(scale=0.002, size=n)
    data["news_war_tone"] = war
    data["news_war_count"] = rng.poisson(20, size=n)
    # The sanctions feature follows war news closely but adds nothing of its own.
    data["ev_tightening_5d"] = war + sanctions_noise * rng.normal(size=n)
    for column in ("ev_tightening_sched_5d", "ev_tightening_sched_5d_decay",
                   "ev_tightening_surprise_5d", "ev_tightening_surprise_5d_decay",
                   "ev_tightening_primed_5d", "ev_tightening_primed_5d_decay",
                   "ev_tightening_unprimed_5d", "ev_tightening_unprimed_5d_decay"):
        data[column] = 0.0
    return data


def test_separation_models_expose_a_sanctions_effect_that_is_only_war_news():
    result = ev.run_walk_forward(
        war_confounded_panel(), horizons=(1,), initial_train=100, test_step=20, embargo=5,
        final_holdout=20, bootstrap_reps=20, random_state=43,
    )
    statuses = result.metrics.groupby("model")["status"].first().to_dict()
    assert {statuses[name] for name in ev.MODEL_ORDER} == {"ok"}

    significance = ev.significance_tests(result.predictions, bootstrap_reps=20)
    comparisons = significance.drop_duplicates("model").set_index("model")["comparison"].to_dict()
    assert comparisons["M2"] == "vs_B1" and comparisons["M5"] == "vs_W1" and comparisons["M7"] == "vs_W1"
    assert "clark_west" in set(significance.loc[significance["model"] == "M5", "test"])

    summary = ev.separation_summary(significance)
    basic = summary.query("sanctions_set == 'basic' and horizon == 1 and split == 'cv'").iloc[0]
    # Without separation the proxy looks useful; with war news held fixed, or
    # after residualizing it on war news, almost nothing is left.
    assert basic["gain_without"] > 0
    assert basic["gain_with"] < 0.3 * basic["gain_without"]
    assert basic["gain_residualized"] < 0.3 * basic["gain_without"]
    assert basic["share_surviving"] < 0.3

    assert {"high_war_news", "calm_war_news"} <= set(
        result.regime_metrics.loc[result.regime_metrics["regime_split"] == "war_news", "regime"]
    )
    assert result.leakage["passes"].all()


def test_residualization_uses_training_rows_only():
    rng = np.random.default_rng(3)
    z_train, z_test = rng.normal(size=(50, 2)), rng.normal(size=(10, 2))
    x_train = z_train @ np.array([[1.0], [-2.0]]) + 0.5 + rng.normal(scale=0.1, size=(50, 1))
    x_test = rng.normal(size=(10, 1))
    r_train, r_test, coef = ev.residualize_features(x_train, x_test, z_train, z_test)
    _, r_test_changed, coef_changed = ev.residualize_features(x_train, x_test + 100.0, z_train, z_test * 5)

    np.testing.assert_allclose(coef, coef_changed)
    np.testing.assert_allclose(coef.ravel(), [0.5, 1.0, -2.0], atol=0.1)
    np.testing.assert_allclose(r_test, x_test - np.column_stack([np.ones(10), z_test]) @ coef)
    assert abs(float(np.corrcoef(r_train.ravel(), z_train[:, 0])[0, 1])) < 1e-8
    assert not np.allclose(r_test, r_test_changed)


def test_fold_local_war_shock_does_not_change_when_future_war_news_changes():
    prepared = ev.prepare_evaluation_panel(war_confounded_panel())
    base = ev._add_fold_news_surprises(prepared)
    changed = prepared.copy()
    changed.loc[changed.index[60]:, "lag_news_war_count"] += 500
    changed = ev._add_fold_news_surprises(changed)
    columns = list(ev.WAR_DYNAMIC_FEATURES)
    pd.testing.assert_frame_equal(base.loc[:59, columns], changed.loc[:59, columns])
    assert base["lag_news_war_shock_20"].iloc[:21].isna().all()


def test_m6_residualizes_sanctions_on_war_news_and_m7_replaces_the_unsplit_tightening():
    specs = ev.model_specs(ev.prepare_evaluation_panel(war_confounded_panel()))
    assert specs["M6"].residualize == tuple(c for c in ev.SANCTION_MODEL_FEATURES)
    assert specs["M6"].residualize_on == ev.WAR_MODEL_FEATURES
    assert set(specs["M6"].features) == set(specs["M2"].features)
    assert set(specs["W1"].features) < set(specs["M5"].features)
    assert set(specs["W1"].features) < set(specs["M7"].features)
    assert not set(ev.SPLIT_REPLACES) & set(specs["M7"].features)
    assert set(ev.SCHEDULE_MODEL_FEATURES) <= set(specs["M7"].features)
    assert set(ev.PRIMED_MODEL_FEATURES) <= set(specs["M9"].features)
