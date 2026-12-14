"""Offline checks: no internet needed. Run with:  python -m pytest -q

They use small fake pages that copy the structure of the real OFAC / Council
pages, and synthetic prices, to check the logic (parsing, alignment, CAR, models).
"""

import numpy as np
import pandas as pd
import pytest


from sanctions_forecasting import config
from sanctions_forecasting import event_study as es
from sanctions_forecasting import events as ev
from sanctions_forecasting import features_models as fm
from sanctions_forecasting import prices as px
from sanctions_forecasting import sanctions_eu, sanctions_ofac

LISTING_HTML = """
<div><a href="https://ofac.treasury.gov/recent-actions/20220324">Russia-related Designations; Issuance of Russia-related General License</a>
<span>March 24, 2022 - <a href="https://ofac.treasury.gov/recent-actions/sanctions-list-updates">Sanctions List Updates</a></span></div>
<div><a href="/recent-actions/20220308">Issuance of Russia-related Executive Order</a>
<span>March 08, 2022 - <a href="/recent-actions/regulations-and-guidance">Regulations and Guidance</a></span></div>
<div><a href="/recent-actions/20220301_33">Settlement Agreement with Example Corp.</a>
<span>March 01, 2022 - <a href="/recent-actions/enforcement-actions">Enforcement Actions</a></span></div>
<ul><li><a href="/recent-actions?page=0">1</a></li><li><a href="/recent-actions?page=318">319</a></li></ul>
<a href="/recent-actions">Recent Actions</a>
"""

ACTION_HTML = """
<h1>Russia-related Designations</h1>
Recent Actions Body
<p>The following entities have been added to OFAC's SDN List:</p>
<p>ALPHA OIL LLC, Moscow, Russia [RUSSIA-EO14024].</p>
<p>BETA BANK, Moscow, Russia [RUSSIA-EO14024] (Linked To: ALPHA OIL LLC).</p>
<p>The following deletions have been made to OFAC's SDN List:</p>
<p>GAMMA, Minsk, Belarus (individual) [BELARUS].</p>
<p>* * *</p>
<p>Unrelated Administrative List Changes: None</p>
Filter by Category
"""

COUNCIL_HTML = """
<a href="/en/press/press-releases/2022/03/15/russia-s-military-aggression-against-ukraine-fourth-eu-package-of-sectoral-and-individual-measures/">Fourth EU package of sectoral and individual measures</a>
<a href="/de/press/press-releases/2022/03/15/x-sanctions/">German copy</a>
<a href="/en/press/press-releases/2022/07/26/russia-council-prolongs-restrictive-measures/">Council prolongs restrictive measures</a>
<a href="/en/press/press-releases/2022/05/05/a-cooking-event/">Informal cooking event</a>
"""


def synthetic_prices(seed=0, n=400):
    idx = pd.bdate_range("2021-03-01", periods=n)
    rng = np.random.default_rng(seed)
    spy = rng.normal(0.0004, 0.01, n)
    data = {"SPY": spy, "^STOXX50E": spy * 0.8 + rng.normal(0, 0.005, n), "^FTSE": spy * 0.7 + rng.normal(0, 0.005, n)}
    for t in config.ASSETS["defence"]:
        data[t] = 0.9 * spy + rng.normal(0, 0.008, n)
    for t in config.ASSETS["commodity"]:
        data[t] = rng.normal(0, 0.02, n)
    rets = pd.DataFrame(data, index=idx)
    # planted effect: defence stocks jump on the day after 2022-03-15 (EU fourth package)
    day = idx[idx.searchsorted(pd.Timestamp("2022-03-15"))]
    rets.loc[day, ["LMT", "RTX", "NOC"]] += 0.06
    return 100 * (1 + rets).cumprod()


def test_ofac_listing_parser():
    rows = sanctions_ofac.parse_listing(LISTING_HTML)
    assert [r["date"].strftime("%Y-%m-%d") for r in rows] == ["2022-03-24", "2022-03-08", "2022-03-01"]
    assert rows[0]["category"] == "sanctions-list-updates"
    assert rows[1]["url"] == "https://ofac.treasury.gov/recent-actions/20220308"
    assert sanctions_ofac.last_page_index(LISTING_HTML) == 318


def test_ofac_action_parser():
    out = sanctions_ofac.parse_action_page(ACTION_HTML)
    assert out["n_added"] == 2 and out["n_removed"] == 1
    assert "RUSSIA-EO14024" in out["tags"] and "BELARUS" in out["tags"]


def test_title_classification():
    f = ev.classify_title("Iran-related Designations; Belarus Designations Removals; Issuance of Russia-related General Licenses")
    assert f["is_designation"] and f["is_removal"] and f["is_general_license"]
    assert ev.classify_title("Settlement Agreement with X")["is_enforcement"]
    assert ev.direction_from_flags(True, True, True) == "mixed"
    assert ev.tag_programs("Russia-related Designations", "") == "Russia"
    assert ev.tag_programs("Designations", "IRAN-EO13902;DPRK3") == "Iran;North Korea"
    assert "energy" in ev.tag_sectors("ban on Russian oil and LNG imports")
    assert "energy" not in ev.tag_sectors("soil and foil")


def test_council_parser():
    df = sanctions_eu.parse_press_links(COUNCIL_HTML)
    assert len(df) == 2                       # German copy and cooking page ignored
    assert df.loc[df["date"] == "2022-03-15", "tightening"].iloc[0] == 1
    assert df.loc[df["date"] == "2022-07-26", "include"].iloc[0] == 0   # renewal


def test_alignment_rolls_weekend_forward():
    idx = pd.bdate_range("2022-03-01", "2022-03-31")
    assert ev.align_to_trading_day("2022-03-12", idx) == pd.Timestamp("2022-03-14")   # Saturday -> Monday
    assert ev.align_to_trading_day("2022-03-15", idx) == pd.Timestamp("2022-03-15")
    assert ev.align_to_trading_day("2022-03-15", idx, after_close=True) == pd.Timestamp("2022-03-16")
    assert pd.isna(ev.align_to_trading_day("2022-04-15", idx))


def test_manual_eu_calendar_loads():
    df = sanctions_eu.build_eu_events("2022-03-01", "2022-03-31")
    assert set(df["date"].dt.strftime("%m-%d")) >= {"03-02", "03-09", "03-15"}


def test_event_study_detects_planted_effect_and_models_run():
    prices = synthetic_prices()
    eu = ev.standardise_eu(sanctions_eu.build_eu_events("2022-03-01", "2022-03-31"))
    eu["direction"] = [ev.direction_from_flags(t, e, False) for t, e in zip(eu["tightening"], eu["easing"])]
    eu["event_id"] = [f"EU-{i}" for i in range(len(eu))]
    events = ev.filter_relevant(eu)
    assert len(events) >= 3
    assets = [a for g in config.ASSETS.values() for a in g]
    aligned = ev.align_events(events, prices, assets)
    cars = es.attach_event_info(es.run_event_study(aligned, prices), events)
    assert not cars.empty
    lmt = cars[(cars.asset == "LMT") & (cars.window == "[0,1]") & (cars.date == "2022-03-15")]
    other = cars[(cars.asset == "ITA") & (cars.window == "[0,1]") & (cars.date == "2022-03-15")]
    assert lmt["car"].iloc[0] > 0.04 > abs(other["car"].iloc[0])      # planted +6% found, control not
    summary = es.summarize_cars(cars)
    assert {"mean_car", "t_stat", "n"} <= set(summary.columns)
    by_sector = es.summarize_cars(es.explode_sectors(cars), by=("asset", "sector", "direction", "window"))
    assert "energy" in set(by_sector["sector"])

    panel = fm.build_panel(prices, aligned.merge(events, on="event_id"), None, "2022-03-01", "2022-03-31")
    assert set(fm.SANCTION_COLS) <= set(panel.columns)

    sent = pd.DataFrame({"date": pd.bdate_range("2022-03-01", "2022-03-31"), "sentiment": 0.1})
    panel = fm.build_panel(prices, aligned.merge(events, on="event_id"), sent, "2022-03-01", "2022-03-31")
    assert set(fm.SENTIMENT_COLS) <= set(panel.columns)


def test_price_audit():
    audit = px.audit_prices(synthetic_prices())
    assert {"ticker", "missing_pct", "days_over_10pct"} <= set(audit.columns)


def test_unknown_designation_counts_are_not_misrepresented_as_zero():
    prices = synthetic_prices()
    event_day = pd.Timestamp("2022-03-15")
    unknown_count_event = pd.DataFrame({
        "event_id": ["OFAC-unknown"],
        "asset": ["LMT"],
        "event_day": [event_day],
        "tightening": [True],
        "easing": [False],
        "n_designated": [np.nan],
    })

    panel = fm.build_panel(prices, unknown_count_event, None, "2022-03-01", "2022-03-31")

    assert "ev_designated" not in panel.columns
    assert "ev_designated" not in fm.SANCTION_COLS


def test_targeted_sanctions_are_directional_and_persistent():
    index = pd.bdate_range("2022-03-14", periods=6)
    events = pd.DataFrame({
        "event_id": ["defence-tightening", "energy-easing"],
        "event_day": [index[1], index[1]],
        "sector_tags": ["defence", "energy"],
        "tightening": [True, False],
        "easing": [False, True],
    })

    features = fm._event_features(index, events, "LMT")

    # LMT receives its defence tightening, but never BRENT's energy easing.
    assert features.loc[index[1], "ev_tightening"] == 1
    assert features.loc[index[1], "ev_easing"] == 0
    assert features.loc[index[1], "ev_targeted_n"] == 1
    assert features.loc[index[3], "ev_tightening_3d"] == 1
    assert features.loc[index[3], "ev_tightening_3d_decay"] > 0
    assert features.loc[index[5], "ev_tightening_5d"] == 1
    # Both releases remain available to the regime report, without leaking
    # the unrelated energy release into LMT's M2 predictors.
    assert features.loc[index[1], "ev_sanctions_event_n"] == 2
    assert features.loc[index[3], "ev_sanctions_event_5d"] == 2


def test_rhm_uses_european_close_calendar_for_sector_news():
    index = pd.DatetimeIndex([pd.Timestamp("2022-03-01"), pd.Timestamp("2022-03-02")])
    news = pd.DataFrame({
        "date": [pd.Timestamp("2022-03-01")],
        "news_count": [10.0], "news_tone": [5.0],
        "news_defence_count": [10.0], "news_defence_tone": [5.0],
        "news_coverage_masked": [False],
        "eu_news_count": [10.0], "eu_news_tone": [-5.0],
        "eu_news_defence_count": [10.0], "eu_news_defence_tone": [-5.0],
        "eu_news_coverage_masked": [False],
    })

    rhm = fm._align_news_to_trading_days(index, news, "RHM")
    lmt = fm._align_news_to_trading_days(index, news, "LMT")

    assert rhm.loc[index[0], "news_sector_tone"] == -5.0
    assert lmt.loc[index[0], "news_sector_tone"] == 5.0


def test_news_panel_excludes_dates_before_the_news_corpus_begins():
    prices = synthetic_prices()
    empty_events = pd.DataFrame(columns=["event_id", "asset", "event_day", "tightening", "easing", "n_designated"])
    news = pd.DataFrame({"date": [pd.Timestamp("2022-03-15")], "sentiment": [0.2]})

    panel = fm.build_panel(prices, empty_events, news, "2022-03-01", "2022-03-31")

    assert panel.index.min() >= pd.Timestamp("2022-03-15")


def test_news_coverage_gap_remains_missing_after_trading_day_alignment():
    prices = synthetic_prices()
    empty_events = pd.DataFrame(columns=["event_id", "asset", "event_day", "tightening", "easing", "n_designated"])
    dates = pd.date_range("2022-03-01", "2022-03-31", freq="D")
    news = pd.DataFrame({
        "date": dates,
        "news_count": 10.0,
        "news_source_count": 2.0,
        "news_tone": -1.0,
        "sentiment": -1.0,
        "news_positive": 1.0,
        "news_negative": 2.0,
        "news_polarity": -1.0,
        "news_activity_density": 1.0,
        "news_self_group_density": 1.0,
        "news_word_count": 100.0,
        "news_english_share": 1.0,
        "news_coverage_masked": False,
    })
    gap = news["date"].between(pd.Timestamp("2022-03-10"), pd.Timestamp("2022-03-15"))
    news["news_sector_tone"] = news["news_tone"]
    news["news_sector_count"] = news["news_count"]
    news["news_sector_share"] = 1.0
    news.loc[gap, [column for column in news if column.startswith("news_") and column != "news_coverage_masked"]] = np.nan
    news.loc[gap, "sentiment"] = np.nan
    news.loc[gap, "news_coverage_masked"] = True

    panel = fm.build_panel(prices, empty_events, news, "2022-03-01", "2022-03-31")
    lmt = panel.loc[panel["asset"] == "LMT"]

    assert lmt.loc["2022-03-10":"2022-03-15", "news_coverage_masked"].all()
    assert lmt.loc["2022-03-10":"2022-03-15", "news_tone"].isna().all()
    assert pd.isna(lmt.loc["2022-03-16", "news_tone_roll3"])


def test_event_coverage_audit_reports_missing_authority_metadata():
    events = pd.DataFrame({
        "authority": ["OFAC"],
        "date": ["2022-03-01"],
        "url": [""],
        "sector_tags": [""],
        "n_designated": [np.nan],
    })

    audit = ev.audit_event_coverage(events, "2022-01-01", "2022-03-31")
    by_authority = audit.set_index("authority")

    assert by_authority.loc["OFAC", "missing_source_url_pct"] == 100.0
    assert by_authority.loc["OFAC", "missing_designation_count_pct"] == 100.0
    assert by_authority.loc["EU", "relevant_events"] == 0


def test_masked_news_panel_runs_through_walk_forward_evaluation():
    """Regression (C-01): masked coverage days are NaN in the gold panel and
    must be excluded by the evaluator rather than crash model fitting."""
    from sanctions_forecasting import evaluate

    prices = synthetic_prices()
    empty_events = pd.DataFrame(columns=["event_id", "asset", "event_day", "tightening", "easing", "n_designated"])
    dates = pd.date_range(prices.index.min(), prices.index.max(), freq="D")
    news = pd.DataFrame({"date": dates, "news_count": 10.0, "news_tone": -1.0, "sentiment": -1.0,
                         "news_coverage_masked": False})
    gap = news["date"].between(pd.Timestamp("2021-09-01"), pd.Timestamp("2021-09-10"))
    news.loc[gap, ["news_count", "news_tone", "sentiment"]] = np.nan
    news.loc[gap, "news_coverage_masked"] = True

    panel = fm.build_panel(prices, empty_events, news, prices.index.min(), prices.index.max())
    assert panel["news_tone"].isna().any()

    result = evaluate.run_walk_forward(panel, initial_train=150, test_step=40, embargo=5,
                                       final_holdout=20, bootstrap_reps=5, random_state=1)
    assert not result.metrics.empty
    assert set(result.metrics.loc[result.metrics["status"] == "ok", "model"]) >= {"B0", "B1"}


def test_asset_without_news_topics_keeps_unmasked_rows_and_stays_in_evaluation(monkeypatch):
    """Regression: one masked day must not blank the whole sector-news stream
    of an asset without configured topics, which silently removed it from
    every model's common evaluation sample."""
    from sanctions_forecasting import evaluate

    monkeypatch.delitem(config.NEWS_ASSET_TOPICS, "WHEAT")
    prices = synthetic_prices()
    empty_events = pd.DataFrame(columns=["event_id", "asset", "event_day", "tightening", "easing", "n_designated"])
    dates = pd.date_range(prices.index.min(), prices.index.max(), freq="D")
    news = pd.DataFrame({"date": dates, "news_count": 10.0, "news_tone": -1.0, "sentiment": -1.0,
                         "news_conflict_count": 3.0, "news_conflict_tone": -1.5,
                         "news_coverage_masked": False})
    gap = news["date"].between(pd.Timestamp("2021-09-01"), pd.Timestamp("2021-09-10"))
    news.loc[gap, ["news_count", "news_tone", "sentiment", "news_conflict_count", "news_conflict_tone"]] = np.nan
    news.loc[gap, "news_coverage_masked"] = True

    panel = fm.build_panel(prices, empty_events, news, prices.index.min(), prices.index.max())
    wheat = panel.loc[panel["asset"] == "WHEAT"]
    masked = wheat["news_coverage_masked"].astype(bool)
    assert masked.any()
    assert wheat.loc[masked, fm.SECTOR_NEWS_COLS].isna().all().all()
    assert wheat.loc[~masked, fm.SECTOR_NEWS_COLS].eq(0.0).all().all()

    result = evaluate.run_walk_forward(panel, initial_train=150, test_step=40, embargo=5,
                                       final_holdout=20, bootstrap_reps=5, random_state=1)
    ok = result.metrics.loc[result.metrics["status"] == "ok"]
    assert {"B0", "B1", "M1"} <= set(ok.loc[ok["asset"] == "WHEAT", "model"])


def test_config_rejects_an_instrument_without_topics_or_sectors():
    instruments = {"LMT": {}, "GOLD": {}}
    topics = {"LMT": ("defence",)}
    sectors = {"LMT": ("defence",), "GOLD": ()}
    with pytest.raises(ValueError, match=r"news\.asset_topics has no entry for: GOLD.*sanctions\.asset_sectors has no entry for: GOLD"):
        config.validate_asset_mappings(instruments, topics, sectors)
    config.validate_asset_mappings(instruments, {**topics, "GOLD": ("energy",)}, {**sectors, "GOLD": ("metals",)})


def test_event_study_uses_own_calendar_constant_mean_and_clean_estimation_sample(monkeypatch):
    """Regressions M-03/M-04/M-12: commodities use a constant mean, an asset
    holiday does not drop the next event, and excluded events' windows are kept
    out of the estimation sample in the robustness variant."""
    dates = pd.bdate_range("2021-01-01", periods=320)
    rng = np.random.default_rng(3)
    market = rng.normal(0.0003, 0.01, len(dates))
    prices = pd.DataFrame({
        "SPY": 100 * np.cumprod(1 + market),
        "LMT": 100 * np.cumprod(1 + 0.9 * market + rng.normal(0, 0.002, len(dates))),
        "BRENT": 100 * np.cumprod(1 + rng.normal(0, 0.02, len(dates))),
    }, index=dates)
    holiday = dates[279]
    prices.loc[holiday, "LMT"] = np.nan          # LMT closed, SPY open
    event_day = dates[280]                        # first LMT session after its holiday
    nearby = dates[250]                           # another event inside the estimation range
    aligned = pd.DataFrame([
        {"event_id": "E1", "asset": "LMT", "event_day": event_day},
        {"event_id": "E2", "asset": "LMT", "event_day": nearby},
        {"event_id": "E1", "asset": "BRENT", "event_day": event_day},
    ])

    cars = es.run_event_study(aligned, prices)

    lmt = cars[(cars.asset == "LMT") & (cars.event_id == "E1")]
    assert not lmt.empty and lmt["car"].notna().all()      # not dropped after the holiday
    assert (lmt["benchmark"] == "SPY").all()
    brent = cars[cars.asset == "BRENT"]
    assert (brent["benchmark"] == "constant_mean").all() and (brent["beta"] == 0.0).all()
    # Default: the classic fixed window (sessions -120..-21), even though E2
    # falls inside it.
    e1 = cars[(cars.asset == "LMT") & (cars.event_id == "E1")]
    assert (e1["n_estimation"] == 100).all()
    # Robustness variant: with E2 excluded and a 100-session lookback, E2's
    # 7-session reaction window (-1..+5) is removed from E1's estimation range.
    monkeypatch.setattr(es, "ESTIMATION_LOOKBACK", 100)
    narrow = es.run_event_study(aligned, prices, min_obs=60, exclude_event_ids={"E2"})
    e1 = narrow[(narrow.asset == "LMT") & (narrow.event_id == "E1")]
    assert e1["n_estimation"].iloc[0] == 100 - 7


def test_event_study_keeps_every_event_when_events_are_dense():
    """Regression: excluding every event's window from estimation left no clean
    data once releases arrived every few sessions, so the real study silently
    kept only 2022.  With one event every 3 sessions every event must get a CAR,
    and the coverage check must flag an asset that loses events."""
    dates = pd.bdate_range("2021-01-01", periods=900)
    rng = np.random.default_rng(11)
    market = rng.normal(0.0003, 0.01, len(dates))
    prices = pd.DataFrame({"SPY": 100 * np.cumprod(1 + market),
                           "LMT": 100 * np.cumprod(1 + market + rng.normal(0, 0.005, len(dates)))}, index=dates)
    days = dates[130:880:3]
    aligned = pd.DataFrame({"event_id": [f"E{i}" for i in range(len(days))], "asset": "LMT", "event_day": days})

    cars = es.run_event_study(aligned, prices)
    coverage = es.event_study_coverage(aligned, cars)
    assert coverage["n_with_car"].sum() == len(days)
    assert es.coverage_warnings(coverage) == []

    # Excluding every event's window reproduces the old failure, and the
    # coverage check reports it instead of letting it pass silently.
    starved = es.run_event_study(aligned, prices, exclude_event_ids=set(aligned["event_id"]))
    starved_coverage = es.event_study_coverage(aligned, starved)
    assert starved_coverage["n_with_car"].sum() < 0.5 * len(days)
    assert es.coverage_warnings(starved_coverage) and "LMT" in es.coverage_warnings(starved_coverage)[0]


def test_cluster_robust_t_stat_merges_overlapping_event_windows():
    cars = pd.DataFrame({
        "asset": "LMT", "direction": "tightening", "window": "[0,5]",
        "event_day": pd.to_datetime(["2022-01-03", "2022-01-04", "2022-02-01", "2022-03-01"]),
        "event_position": [10, 11, 30, 50],
        "car": [0.01, 0.012, -0.002, 0.004],
    })
    summary = es.summarize_cars(cars)
    assert summary.loc[0, "n"] == 4
    assert summary.loc[0, "n_clusters"] == 3


def test_offline_fetch_refuses_network_and_cache_writes_are_atomic(tmp_path, monkeypatch):
    """Regressions M-07/m-10."""
    import pytest
    from sanctions_forecasting import utils

    cache = tmp_path / "page.html"
    monkeypatch.setattr(utils, "OFFLINE", True)
    with pytest.raises(utils.OfflineCacheMiss):
        utils.fetch_cached("https://example.invalid/x", cache)

    class Response:
        text = "<html>ok</html>"

        def raise_for_status(self):
            return None

    class Session:
        def get(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(utils, "OFFLINE", False)
    monkeypatch.setattr(utils, "get_session", lambda: Session())
    monkeypatch.setattr(config, "REQUEST_DELAY_SECONDS", 0)
    assert utils.fetch_cached("https://example.invalid/x", cache) == "<html>ok</html>"
    assert cache.read_text(encoding="utf-8") == "<html>ok</html>"
    assert list(tmp_path.iterdir()) == [cache]


def test_use_saved_events_fails_loudly_when_the_table_is_missing(tmp_path):
    """Regression (M-07): a missing saved table silently fell back to scraping OFAC."""
    import pytest
    from sanctions_forecasting.cli import run_pipeline

    with pytest.raises(SystemExit, match="use-saved-events"):
        run_pipeline.load_saved_events(tmp_path / "missing.csv")


def test_weekend_news_combines_counts_sources_and_averages_correctly():
    """Regression (m-05): Monday rows summed per-article word counts and
    distinct-source counts across Saturday/Sunday/Monday."""
    index = pd.DatetimeIndex([pd.Timestamp("2024-03-08"), pd.Timestamp("2024-03-11")])  # Friday, Monday
    news = pd.DataFrame({
        "date": pd.to_datetime(["2024-03-09", "2024-03-11"]),  # Saturday, Monday
        "news_count": [1.0, 3.0],
        "news_source_count": [1.0, 2.0],
        "news_word_count": [600.0, 600.0],
        "news_tone": [4.0, 0.0],
        "news_defence_count": [1.0, 0.0],
        "news_defence_tone": [2.0, 0.0],
        "news_coverage_masked": [False, False],
    })

    monday = fm._align_news_to_trading_days(index, news, "LMT").loc[pd.Timestamp("2024-03-11")]

    assert monday["news_count"] == 4
    assert monday["news_source_count"] == 2
    assert monday["news_word_count"] == 600
    assert monday["news_tone"] == pytest.approx(1.0)          # (1*4 + 3*0) / 4
    assert monday["news_defence_tone"] == pytest.approx(2.0)  # only Saturday had defence articles


def test_repository_root_is_found_from_config_yaml_or_environment(tmp_path, monkeypatch):
    """m-13: ROOT must not depend on how deep config.py sits in the package."""
    assert (config.ROOT / "config" / "config.yaml").is_file()
    assert config.RESULTS == config.ROOT / "results"
    monkeypatch.setenv("SANCTIONS_FORECASTING_ROOT", str(tmp_path))
    assert config._find_root() == tmp_path.resolve()
