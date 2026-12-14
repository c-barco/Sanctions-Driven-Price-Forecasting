"""Offline checks for the sector-tag review (DL-022)."""

import pandas as pd

from sanctions_forecasting import events as ev
from sanctions_forecasting import sector_review as sr


def test_lead_mention_gives_a_high_confidence_tag_and_passing_mentions_are_ignored():
    title = "Treasury Targets Russian Oil Exports and Shadow Fleet Tankers"
    text = ("Today the Department sanctioned two oil traders. Russia's military aggression continues. "
            "The war machine depends on revenue.")
    out = sr.propose(title, text)
    assert out["proposed_tags"].split(";")[0] == "energy" and out["confidence"] == "high"
    assert "defence" not in out["proposed_tags"]
    assert "[energy]" in out["evidence"]


def test_no_sector_words_gives_no_tag():
    out = sr.propose("Publication of Frequently Asked Questions", "OFAC is publishing amended FAQs on reporting. "
                     "These replace the earlier guidance in full.")
    assert out["proposed_tags"] == "" and out["confidence"] == "none"


def test_reviewed_sector_tags_override_before_assets_are_linked():
    events = pd.DataFrame({
        "authority": ["OFAC", "OFAC"], "url": ["https://x/1", "https://x/2/"], "title": ["A", "B"],
        "sector_tags": ["", "finance"], "tightening": [True, True], "easing": [False, False],
        "n_designated": [1, 1], "programs": ["Russia", "Russia"], "date": ["2024-01-02", "2024-01-03"],
    })
    for flag in ev.FLAG_COLUMNS:
        events[flag] = flag == "is_designation"
    overrides = pd.DataFrame({"url": ["https://x/1", "https://x/2"], "sector_tags": ["defense", "none"]})
    out = ev.add_attributes(events, overrides=overrides)
    assert out.loc[0, "sector_tags"] == "defence"
    assert "LMT" in out.loc[0, "linked_assets"]
    assert out.loc[1, "sector_tags"] == "" and out.loc[1, "linked_assets"] == ""


def test_only_approved_rows_reach_the_manual_file(tmp_path):
    review = pd.DataFrame({
        "url": ["https://x/1", "https://x/2", "https://x/3"], "review_status": ["approved", "", "approved"],
        "suggested_tags": ["energy", "defence", "finance"], "reviewer_tags": ["", "", "none"],
        "review_notes": ["", "", "FAQ only"],
    })
    review_path, attributes = tmp_path / "review.csv", tmp_path / "attributes.csv"
    review.to_csv(review_path, index=False)
    pd.DataFrame({"url": ["https://x/1"], "severity": ["3"], "notes": ["kept"]}).to_csv(attributes, index=False)
    assert sr.apply_approved(review_path, attributes) == 2
    out = pd.read_csv(attributes, dtype=str, keep_default_na=False).set_index("url")
    assert out.loc["https://x/1", "sector_tags"] == "energy" and out.loc["https://x/1", "severity"] == "3"
    assert out.loc["https://x/3", "sector_tags"] == "none"
    assert "https://x/2" not in out.index
