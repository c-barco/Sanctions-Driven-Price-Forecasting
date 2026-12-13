"""Synthetic, offline checks for the walk-forward evaluation layer."""

import numpy as np
import pandas as pd
import pytest


from sanctions_forecasting import evaluate as ev


def synthetic_panel(n=260, signal=True, seed=7, news_offset=0):
    """One asset with an optional news signal.

    ``news_offset=0`` plants news published before the origin close t that
    predicts fwd1[t] (the t -> t+1 return); ``news_offset=-1`` plants a signal
    from news that only appears *after* the origin (must not be usable).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    news = rng.normal(size=n)
    noise = rng.normal(scale=0.01, size=n)
    target = noise.copy()
    if signal:
        target += 0.05 * np.roll(news, news_offset)

    data = pd.DataFrame(index=dates)
    data.index.name = "date"
    data["asset"] = "TEST"
    data["asset_type"] = "synthetic"
    data["ret"] = rng.normal(scale=0.01, size=n)
    for lag in range(1, 6):
        data[f"ret_lag{lag}"] = rng.normal(scale=0.01, size=n)
    data["fwd1"] = target
    data["fwd5"] = target + rng.normal(scale=0.002, size=n)
    # Gold-panel news on row t was published before close t, so the evaluator
    # may use it at origin t; fwd1[t] is the following session's return.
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


def test_feature_guard_rejects_unprepared_predictors():
    ev.assert_known_features(["ret_lag0", "ret_lag4", "known_news_tone", "known_ev_n"])
    with pytest.raises(ValueError, match="lagged"):
        ev.assert_known_features(["ret_lag1", "news_tone"])
    with pytest.raises(ValueError, match="target|future"):
        ev.assert_known_features(["ret_lag1", "fwd1"])


def test_origin_features_use_close_t_prices_and_news_but_shift_sanctions():
    """Regression (M-01): features were lagged twice, so h=1 used only t-1 data."""
    panel = synthetic_panel(signal=False)
    panel.loc[panel.index[100], "ev_tightening"] = 1.0
    prepared = ev.prepare_evaluation_panel(panel)

    assert np.allclose(prepared["ret_lag0"], prepared["ret"])
    assert np.allclose(prepared["ret_lag1"].iloc[1:], prepared["ret"].iloc[:-1])
    assert "ret_lag5" not in prepared.columns
    assert np.allclose(prepared["known_news_sector_tone"], prepared["news_sector_tone"])
    # Sanctions carry no release time: the event dated row 100 is first usable at row 101.
    assert prepared.loc[100, "known_ev_tightening"] == 0.0
    assert prepared.loc[101, "known_ev_tightening"] == 1.0
    specs = ev.model_specs(prepared)
    assert "ret_lag0" in specs["B1"].features


def test_news_published_after_the_origin_is_not_exploitable():
    result = ev.run_walk_forward(
        synthetic_panel(signal=True, news_offset=-1, seed=11), initial_train=80, test_step=20,
        embargo=5, final_holdout=20, bootstrap_reps=20, random_state=17,
    )
    metrics = result.metrics
    b1 = metrics.query("horizon == 1 and model == 'B1' and status == 'ok'").iloc[0]
    m1 = metrics.query("horizon == 1 and model == 'M1' and status == 'ok'").iloc[0]
    assert m1["directional_accuracy"] <= b1["directional_accuracy"] + 0.15
    assert m1["oos_r2"] <= b1["oos_r2"] + 0.20


def test_injected_origin_news_signal_is_detected_and_leakage_checks_pass():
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
    # Leakage would push shuffled accuracy *above* the majority rate; falling
    # below it is ordinary noise (a classifier whose calls are independent of
    # the outcome averages ~0.5, not the majority rate), so the bound is one-sided.
    assert (result.leakage["directional_accuracy"] - result.leakage["majority_class_rate"]).max() <= 0.15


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
    assert all(status == "ok" for status in statuses.values())


def test_news_coverage_gap_is_excluded_instead_of_zero_imputed():
    panel = synthetic_panel(signal=True)
    panel["news_coverage_masked"] = False
    panel.loc[panel.index[110:116], "news_coverage_masked"] = True
    panel.loc[panel.index[110:116], [
        "news_tone", "news_count", "sent", "news_sector_tone",
        "news_sector_count", "news_sector_share",
    ]] = np.nan

    prepared = ev.prepare_evaluation_panel(panel)
    masked_prediction_dates = set(prepared.loc[prepared["known_news_coverage_masked"], "date"])
    assert masked_prediction_dates
    assert prepared.loc[prepared["known_news_coverage_masked"], "known_news_tone"].isna().all()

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
    assert "known_ev_sanctions_event_5d" not in m2.features


def test_fold_local_news_surprises_do_not_change_when_future_news_changes():
    prepared = ev.prepare_evaluation_panel(synthetic_panel(signal=True))
    base = ev._add_fold_news_surprises(prepared)
    changed = prepared.copy()
    changed.loc[changed.index[40]:, "known_news_sector_tone"] += 100.0
    changed = ev._add_fold_news_surprises(changed)

    columns = [
        "known_news_sector_tone_surprise_5", "known_news_sector_tone_surprise_10",
        "known_news_sector_intensity_5", "known_news_sector_intensity_10",
    ]
    pd.testing.assert_frame_equal(base.loc[:39, columns], changed.loc[:39, columns])


def test_shuffle_check_tolerance_scales_with_sample_size_and_overlap():
    """Regression (m-08): a fixed 0.10 tolerance was too loose for large h=1
    samples and too tight for overlapping h=5 targets."""
    h1 = ev.shuffle_check_tolerance(0.5, 480, 1)
    h5 = ev.shuffle_check_tolerance(0.5, 480, 5)
    assert h1 == pytest.approx(3 * 0.5 / np.sqrt(480))
    assert h5 == pytest.approx(3 * 0.5 / np.sqrt(96))
    assert h1 < 0.10 < h5


def test_training_rows_are_purged_when_their_target_spans_the_test_start():
    """Regression (m-06): RHM's 5-session target can cross more than the
    5-date embargo around its own holidays."""
    dates = pd.DatetimeIndex(pd.to_datetime([
        "2024-12-18", "2024-12-19", "2024-12-20", "2024-12-23", "2024-12-27",
        "2024-12-30", "2025-01-02", "2025-01-03", "2025-01-06",
    ]))
    rows = pd.DataFrame({"date": dates})
    target_end = rows["date"].shift(-5)
    train = rows.iloc[:4]
    kept = ev.purge_overlapping_training_rows(train, target_end, pd.Timestamp("2025-01-02"))
    # Row 0's target ends on 2024-12-30 (before test start); rows 1-3 end on or after 2025-01-02.
    assert kept["date"].tolist() == [pd.Timestamp("2024-12-18")]


def test_significance_uses_one_holm_family_and_no_mcnemar_for_overlapping_targets():
    """Regression (M-05)."""
    result = ev.run_walk_forward(
        synthetic_panel(signal=True), initial_train=80, test_step=20, embargo=5,
        final_holdout=20, bootstrap_reps=10, random_state=3,
    )
    tests = ev.significance_tests(result.predictions, bootstrap_reps=10)
    assert "mcnemar_exact" not in set(tests.loc[tests["horizon"] == 5, "test"])
    assert "mcnemar_exact" in set(tests.loc[tests["horizon"] == 1, "test"])
    assert tests["holm_family_size"].nunique() == 1
    assert tests["holm_family_size"].iloc[0] == tests["p_value"].notna().sum()


def test_new_model_families_share_folds_rows_and_leave_the_holdout_untouched():
    panel = synthetic_panel(signal=False, seed=5)
    panel["news_coverage_masked"] = False
    panel.loc[panel.index[150:155], "news_coverage_masked"] = True
    panel.loc[panel.index[150:155], ["news_sector_tone", "news_sector_count", "news_sector_share"]] = np.nan
    result = ev.run_walk_forward(panel, initial_train=80, test_step=20, embargo=5,
                                 final_holdout=20, bootstrap_reps=5, random_state=2)
    predictions = result.predictions
    reserved = set(pd.bdate_range("2020-01-01", periods=260)[-20:])
    assert not set(predictions["date"]).intersection(reserved)
    masked = set(pd.bdate_range("2020-01-01", periods=260)[150:155])
    assert not set(predictions["date"]).intersection(masked)
    for horizon, frame in predictions.groupby("horizon"):
        rows = {model: set(zip(group["date"], group["fold"])) for model, group in frame.groupby("model")}
        assert set(rows) == set(ev.MODEL_ORDER)
        assert all(value == rows["B1"] for value in rows.values()), horizon


def test_injected_news_signal_is_found_by_gbm_and_arimax_with_passing_shuffles():
    result = ev.run_walk_forward(synthetic_panel(signal=True), initial_train=80, test_step=20,
                                 embargo=5, final_holdout=20, bootstrap_reps=5, random_state=13)
    h1 = result.metrics.query("horizon == 1 and status == 'ok'").set_index("model")
    assert h1.loc["G3", "directional_accuracy"] > h1.loc["G1", "directional_accuracy"] + 0.20
    assert h1.loc["A3", "directional_accuracy"] > h1.loc["A1", "directional_accuracy"] + 0.20
    assert h1.loc["A3", "oos_r2"] > h1.loc["A1", "oos_r2"] + 0.20
    assert {"G1", "G3", "A1", "A3"} <= set(result.leakage["model"])
    assert result.leakage["passes"].all()


def test_arima_forecasts_do_not_use_returns_after_the_origin():
    """Changing returns realised after origin t must not move forecasts made at t."""
    prepared = ev.prepare_evaluation_panel(synthetic_panel(signal=False, seed=3))
    prepared = ev._add_fold_news_surprises(prepared)
    train_mask = (prepared.index < 120) & prepared["known_news_sector_tone_surprise_10"].notna().to_numpy()
    exog = ("known_news_sector_tone", "known_news_sector_tone_surprise_5")
    rng = np.random.default_rng(0)
    base = ev.arima_path_means(prepared, train_mask, exog, (1, 0, 1), 5, rng)
    changed = prepared.copy()
    # fwd1[t] is the t -> t+1 return, so it is unknown at every origin <= t.
    changed.loc[changed.index >= 180, "fwd1"] += 0.5
    changed.loc[changed.index >= 180, "known_news_sector_tone"] += 10.0
    moved = ev.arima_path_means(changed, train_mask, exog, (1, 0, 1), 5, rng)

    pd.testing.assert_frame_equal(base.loc[:179], moved.loc[:179])
    assert not np.allclose(base.loc[181:, "step1"], moved.loc[181:, "step1"])


def test_significance_pairs_each_family_with_its_own_price_only_model():
    result = ev.run_walk_forward(synthetic_panel(signal=True), initial_train=80, test_step=20, embargo=5,
                                 final_holdout=20, bootstrap_reps=5, random_state=3)
    tests = ev.significance_tests(result.predictions, bootstrap_reps=5)
    pairs = set(zip(tests["model"], tests["baseline"]))
    assert pairs == {("B0", "B1"), ("M1", "B1"), ("M2", "B1"), ("M3", "B1"), ("M4", "B1"), ("G3", "G1"), ("A3", "A1")}
    assert "clark_west" not in set(tests.loc[tests["model"] == "G3", "test"])
    assert "clark_west" in set(tests.loc[tests["model"] == "A3", "test"])
    assert tests["holm_family_size"].nunique() == 1


def test_model_subset_scores_the_same_rows_as_the_full_suite():
    panel = synthetic_panel(signal=True, seed=21)
    full = ev.run_walk_forward(panel, initial_train=80, test_step=20, embargo=5,
                               final_holdout=20, bootstrap_reps=5, random_state=4)
    subset = ev.run_walk_forward(panel, initial_train=80, test_step=20, embargo=5,
                                 final_holdout=20, bootstrap_reps=5, random_state=4, models=["B1", "G1"])
    assert set(subset.predictions["model"]) == {"B1", "G1"}
    key = ["horizon", "date", "fold"]
    full_b1 = full.predictions.loc[full.predictions["model"] == "B1", key].reset_index(drop=True)
    pd.testing.assert_frame_equal(full_b1, subset.predictions.loc[subset.predictions["model"] == "B1", key]
                                  .reset_index(drop=True))
    with pytest.raises(ValueError, match="Unknown model"):
        ev.run_walk_forward(panel, initial_train=80, test_step=20, models=["XGB"])
