"""Derived sanctions-event attributes and intensity features (offline)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import events as ev  # noqa: E402
from src import features_models as fm  # noqa: E402


def _events() -> pd.DataFrame:
    base = dict.fromkeys(ev.FLAG_COLUMNS, False)
    rows = [
        {**base, "authority": "OFAC", "title": "Russia-related Designations; Russia-related General License",
         "url": "https://ofac.treasury.gov/recent-actions/20240101", "is_designation": True,
         "is_general_license": True, "tightening": True, "easing": True, "n_designated": 150,
         "sector_tags": "energy", "measures": "price_cap;swift", "n_vessels": 3,
         "executive_orders": "EO 14024", "general_licenses": "GL 8L", "directives": ""},
        {**base, "authority": "EU", "title": "EU adopts 12th package of economic and individual sanctions",
         "url": "https://example.eu/12th", "tightening": True, "easing": False, "n_designated": np.nan,
         "sector_tags": "defense;trade", "regime_type": "economic", "notes": "import ban on diamonds"},
        {**base, "authority": "EU", "title": "Human rights violations in Russia: EU lists further five individuals",
         "url": "https://example.eu/hr", "tightening": True, "easing": False, "n_designated": 5,
         "sector_tags": "human_rights", "regime_type": "other", "notes": ""},
    ]
    return pd.DataFrame(rows)


def test_attributes_follow_rubric():
    out = ev.add_attributes(_events(), overrides=pd.DataFrame(columns=["url", "severity"]))
    ofac, eu_pkg, eu_hr = out.iloc[0], out.iloc[1], out.iloc[2]
    assert ofac["severity"] == 3 and ofac["action"] == "mixed"
    assert "swift" not in ofac["measure_types"] and {"price_cap", "shipping", "licence"} <= set(ofac["measure_types"].split(";"))
    assert ofac["legal_basis"] == "EO 14024;GL 8L"
    assert ofac["linked_assets"] == "BRENT"
    assert eu_pkg["eu_package_no"] == 12 and eu_pkg["severity"] == 3
    assert "import_ban" in eu_pkg["measure_types"]
    assert set(eu_pkg["linked_assets"].split(";")) == {"LMT", "NOC", "RTX", "RHM", "ITA"}
    assert eu_hr["severity"] == 1 and eu_hr["linked_assets"] == ""
    assert out["anticipated"].isna().all()


def test_overrides_replace_only_filled_cells():
    overrides = pd.DataFrame({"url": ["https://example.eu/hr/"], "severity": ["2"], "anticipated": [""]})
    out = ev.add_attributes(_events(), overrides=overrides)
    assert out.iloc[2]["severity"] == 2
    assert pd.isna(out.iloc[2]["anticipated"])
    assert out.iloc[0]["severity"] == 3


def test_intensity_features_are_causal_and_targeted():
    index = pd.bdate_range("2024-01-01", periods=30)
    events = ev.add_attributes(_events(), overrides=pd.DataFrame(columns=["url"]))
    events["event_id"] = ["a", "b", "c"]
    events["event_day"] = [index[10], index[10], index[12]]
    events["include"] = 1
    brent = fm._event_features(index, events, "BRENT")
    assert (brent.loc[: index[9], fm.INTENSITY_COLS[:3]] == 0).all().all()
    assert brent.loc[index[10], "ev_severity_5d"] == 3
    assert brent.loc[index[14], "ev_severity_5d"] == 3 and brent.loc[index[15], "ev_severity_5d"] == 0
    assert brent.loc[index[10], "ev_trade_measure_5d"] == 1
    assert brent.loc[index[9], "ev_days_since_major"] == 60 and brent.loc[index[13], "ev_days_since_major"] == 3
    lmt = fm._event_features(index, events, "LMT")
    assert lmt.loc[index[10], "ev_severity_5d"] == 3  # EU 12th package only
    assert lmt.loc[index[12], "ev_severity_20d"] == 3  # human-rights listing is not targeted


def test_sector_labels_share_one_vocabulary_across_authorities():
    assert ev.normalise_sector_tags("finance;defense;Defence;agriculture;media") == "finance;defence;grain;media"
    assert ev.normalise_sector_tags("") == ""


def test_eu_designation_counts_come_from_titles_when_missing():
    assert ev.count_listed_in_title("EU lists additional 69 individuals and 47 entities") == 116
    assert ev.count_listed_in_title("Council imposes sanctions on 26 persons and one entity") == 27
    assert ev.count_listed_in_title("Human rights violations in Russia: EU lists further five individuals") == 5
    assert pd.isna(ev.count_listed_in_title("EU adopts 13th package of individual and economic sanctions"))
    raw = pd.DataFrame({
        "date": ["2024-06-24", "2024-06-24"], "title": ["EU lists additional 69 individuals and 47 entities",
                                                        "EU adopts 14th package"],
        "programs": ["Russia", "Russia"], "tightening": [1, 1], "easing": [0, 0], "sector_tags": ["", ""],
        "n_designated": [np.nan, 7], "include": [1, 1], "source_url": ["a", "b"],
    })
    out = ev.standardise_eu(raw)
    assert out["n_designated"].tolist() == [116, 7]


def test_anticipated_rule_marks_eu_packages_and_coordinated_ofac_rounds():
    events = _events()
    events["date"] = pd.to_datetime(["2024-02-23", "2024-02-23", "2024-03-15"])
    out = ev.add_attributes(events, overrides=pd.DataFrame(columns=["url"]))
    # OFAC on the anniversary and next to an EU numbered package; EU 12th package.
    assert out["anticipated"].tolist() == [1, 1, 0]

    events["date"] = pd.to_datetime(["2024-06-10", "2024-06-11", "2024-06-11"])
    out = ev.add_attributes(events, overrides=pd.DataFrame(columns=["url"]))
    assert out.iloc[0]["anticipated"] == 1  # one day before the EU package
    events["date"] = pd.to_datetime(["2024-06-05", "2024-06-11", "2024-06-11"])
    out = ev.add_attributes(events, overrides=pd.DataFrame(columns=["url"]))
    assert out.iloc[0]["anticipated"] == 0  # a surprise OFAC action

    # The February 2022 actions answered the invasion itself: not scheduled.
    events["date"] = pd.to_datetime(["2022-02-24", "2022-03-15", "2022-03-15"])
    out = ev.add_attributes(events, overrides=pd.DataFrame(columns=["url"]))
    assert out.iloc[0]["anticipated"] == 0

    override = pd.DataFrame({"url": ["https://ofac.treasury.gov/recent-actions/20240101"], "anticipated": ["1"]})
    out = ev.add_attributes(events, overrides=override)
    assert out.iloc[0]["anticipated"] == 1  # hand override wins over the rule


def test_scheduled_and_surprise_tightening_are_split_and_causal():
    index = pd.bdate_range("2024-01-01", periods=30)
    events = ev.add_attributes(_events(), overrides=pd.DataFrame(columns=["url"]))
    events["event_id"] = ["a", "b", "c"]
    events["event_day"] = [index[10], index[10], index[12]]
    events["include"] = 1
    events["anticipated"] = [0, 1, 0]
    lmt = fm._event_features(index, events, "LMT")
    # Only the EU package (anticipated) targets LMT.
    assert lmt.loc[index[10], "ev_tightening_sched_5d"] == 1
    assert lmt["ev_tightening_surprise_5d"].eq(0).all()
    brent = fm._event_features(index, events, "BRENT")
    assert brent.loc[index[10], "ev_tightening_surprise_5d"] == 1
    assert brent["ev_tightening_sched_5d"].eq(0).all()
    assert (brent.loc[: index[9], fm.SCHEDULE_COLS] == 0).all().all()
    # Sched + surprise always add up to the existing tightening count.
    total = brent["ev_tightening_sched_5d"] + brent["ev_tightening_surprise_5d"]
    assert (total == brent["ev_tightening_5d"]).all()


def test_news_primed_label_uses_only_pre_event_sanctions_news():
    index = pd.bdate_range("2024-01-01", periods=120)
    news = pd.Series(10.0, index=index)
    news.iloc[::7] = 12.0  # some variation so the baseline has a spread
    news.iloc[95:100] = 200.0  # heavy coverage in the five sessions before day 100
    days = pd.Series([index[100], index[110]])
    flags = fm.news_primed_flags(days, news)
    assert flags.tolist() == [True, False]

    # A spike on or after the event day must not prime it.
    late = news.copy()
    late.iloc[95:100] = news.iloc[90:95].to_numpy()
    late.iloc[100:105] = 500.0
    assert not fm.news_primed_flags(pd.Series([index[100]]), late).iloc[0]
    # Missing news leaves the event unprimed instead of guessing.
    assert not fm.news_primed_flags(days, None).any()
