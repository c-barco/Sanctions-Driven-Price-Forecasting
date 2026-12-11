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
