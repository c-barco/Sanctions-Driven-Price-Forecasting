"""Offline tests for the reviewed EU-calendar discovery workflow."""
import logging
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import update_eu_calendar as updater  # noqa: E402
from src import sanctions_eu  # noqa: E402


LISTING_PAGE_0 = """
<a href="/en/press/press-releases/2026/03/15/russia-eu-adopts-new-restrictive-measures/">
Russia: EU adopts new restrictive measures</a>
<a href="/en/press/press-releases/2026/03/14/iran-council-lists-individuals/">
Iran: Council lists individuals</a>
<a href="/en/press/press-releases/?topic=130644&page=1">2</a>
"""
LISTING_PAGE_1 = """
<a href="/en/press/press-releases/2021/12/01/russia-old-measures/">Russia: old measures</a>
<a href="/en/press/press-releases/?topic=130644&page=1">2</a>
"""


def discovered_row(
    date="2024-01-15",
    title="Russia: EU adopts a new package",
    source_url="https://example.test/release",
    include=1,
):
    """Return one parser-shaped row without reaching the network."""
    return {
        "date": date,
        "ojl_date": "",
        "published_time": "",
        "title": title,
        "programs": "Russia",
        "regime_type": "",
        "tightening": 1,
        "easing": 0,
        "sector_tags": "energy",
        "n_designated": None,
        "include": include,
        "source_url": source_url,
        "notes": "fixture",
    }


def manual_row(**overrides):
    row = discovered_row(include=1, source_url="https://example.test/manual")
    row.update({"regime_type": "economic", "notes": "curated"})
    row.update(overrides)
    return row


def approved_candidates(*rows):
    candidates = updater.to_candidates(pd.DataFrame(rows))
    candidates["review_status"] = "approved"
    candidates["include"] = 1
    candidates["tightening"] = 1
    candidates["regime_type"] = "economic"
    return candidates


def test_council_listing_discovery_is_paginated_and_scope_limited(monkeypatch):
    def fake_fetch(url, cache_path, params=None, refresh=False):
        return LISTING_PAGE_0 if cache_path.name.endswith("0000.html") else LISTING_PAGE_1

    monkeypatch.setattr(sanctions_eu, "fetch_cached", fake_fetch)
    found = sanctions_eu.discover_council_sanctions("2022-01-01", "2026-12-31")

    assert found["title"].tolist() == ["Russia: EU adopts new restrictive measures"]
    assert found["programs"].tolist() == ["Russia"]
    assert found["source_url"].str.startswith("https://www.consilium.europa.eu/").all()


def test_pagination_logs_detected_pages_and_truncation(monkeypatch, caplog):
    first_page = """
    <a href="/en/press/press-releases/2026/03/15/russia-eu-adopts-new-restrictive-measures/">Russia</a>
    <a href="/en/press/press-releases/?topic=130644&page=4">5</a>
    """
    monkeypatch.setattr(sanctions_eu, "fetch_cached", lambda *args, **kwargs: first_page)

    with caplog.at_level(logging.INFO, logger="src.sanctions_eu"):
        sanctions_eu.discover_council_sanctions("2022-01-01", "2026-12-31", max_pages=1)

    assert "pager exposes 5 page(s)" in caplog.text
    assert "truncated to 1 of 5" in caplog.text


def test_candidates_keep_suggestion_but_leave_include_for_reviewer():
    html = """
    <a href="/en/press/press-releases/2026/01/01/russia-prolongs-economic-sanctions-until-31-january-2027/">
    Council prolongs economic sanctions until 31 January 2027</a>
    <a href="/en/press/press-releases/2026/01/02/russia-adopts-a-new-package/">
    Council adopts a new package</a>
    """
    candidates = updater.to_candidates(sanctions_eu.parse_press_links(html, require_sanction_words=False))

    suggestions = dict(zip(candidates["title"], candidates["suggested_include"]))
    assert suggestions["Council prolongs economic sanctions until 31 January 2027"] == 0
    assert suggestions["Council adopts a new package"] == 1
    assert candidates["include"].isna().all()


def test_two_append_runs_sort_dates_and_preserve_existing_review(tmp_path, monkeypatch):
    output = tmp_path / "candidates.csv"
    discovered = iter([
        pd.DataFrame([discovered_row(pd.Timestamp("2024-02-01"), source_url="https://example.test/existing")]),
        pd.DataFrame([discovered_row(pd.Timestamp("2024-01-01"), source_url="https://example.test/earlier")]),
        pd.DataFrame([discovered_row("2024-03-01", source_url="https://example.test/later")]),
    ])
    monkeypatch.setattr(updater.sanctions_eu, "discover_council_sanctions", lambda *args, **kwargs: next(discovered))

    updater.main(["--output", str(output)])
    existing = pd.read_csv(output)
    existing["regime_type"] = existing["regime_type"].astype("object")
    existing.loc[0, "review_status"] = "approved"
    existing.loc[0, "include"] = 1
    existing.loc[0, "tightening"] = 1
    existing.loc[0, "regime_type"] = "economic"
    existing.loc[0, "notes"] = "reviewed annotation"
    existing.to_csv(output, index=False)
    updater.main(["--output", str(output), "--append"])
    updater.main(["--output", str(output), "--append"])

    appended = pd.read_csv(output, parse_dates=["date"])
    assert appended["date"].tolist() == [
        pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01"),
    ]
    existing_row = appended.loc[appended["source_url"] == "https://example.test/existing"].iloc[0]
    assert existing_row["review_status"] == "approved"
    assert existing_row["include"] == 1
    assert existing_row["notes"] == "reviewed annotation"


@pytest.mark.parametrize(
    ("column", "value"),
    [("include", pd.NA), ("tightening", pd.NA), ("regime_type", "")],
)
def test_merge_rejects_incomplete_approved_classification(tmp_path, column, value):
    reviewed_path = tmp_path / "reviewed.csv"
    reviewed = approved_candidates(discovered_row(source_url="https://example.test/new"))
    candidate_id = reviewed.loc[0, "candidate_id"]
    reviewed.loc[0, column] = value
    reviewed.to_csv(reviewed_path, index=False)

    with pytest.raises(ValueError, match=rf"{candidate_id}"):
        updater.merge_reviewed_candidates(reviewed_path, tmp_path / "manual.csv")


def test_merge_dedupes_approved_urls_and_preserves_curated_and_unapproved_rows(tmp_path):
    manual_path = tmp_path / "eu_events_manual.csv"
    manual = pd.DataFrame([manual_row()])
    manual.to_csv(manual_path, index=False)
    existing_url = "https://example.test/manual"
    reviewed = pd.concat([
        approved_candidates(discovered_row(title="Attempted overwrite", source_url=existing_url)),
        approved_candidates(discovered_row(title="First duplicate wins", source_url="https://example.test/new")),
        approved_candidates(discovered_row(title="Second duplicate loses", source_url="https://example.test/new")),
        updater.to_candidates(pd.DataFrame([discovered_row(
            title="Unapproved", source_url="https://example.test/unapproved"
        )])),
    ], ignore_index=True)
    reviewed_path = tmp_path / "reviewed.csv"
    reviewed.to_csv(reviewed_path, index=False)

    merged, added = updater.merge_reviewed_candidates(reviewed_path, manual_path)

    assert added == 1
    assert merged.loc[merged["source_url"] == existing_url, "title"].item() == manual.loc[0, "title"]
    assert merged.loc[merged["source_url"] == "https://example.test/new", "title"].item() == "First duplicate wins"
    assert "https://example.test/unapproved" not in set(merged["source_url"])
    unchanged_review = pd.read_csv(reviewed_path)
    assert unchanged_review.loc[
        unchanged_review["source_url"] == "https://example.test/unapproved", "review_status"
    ].item() == "needs_review"


def test_build_eu_events_uses_only_included_curated_rows_by_default(tmp_path, monkeypatch):
    manual_path = tmp_path / "eu_events_manual.csv"
    pd.DataFrame([
        manual_row(date="2024-01-01", title="Included", source_url="https://example.test/included", include=1),
        manual_row(date="2024-01-02", title="Excluded", source_url="https://example.test/excluded", include=0),
    ]).to_csv(manual_path, index=False)
    monkeypatch.setattr(sanctions_eu.config, "EU_CALENDAR", manual_path)

    included = sanctions_eu.build_eu_events("2024-01-01", "2024-01-31")
    all_rows = sanctions_eu.build_eu_events("2024-01-01", "2024-01-31", include_all=True)

    assert included["title"].tolist() == ["Included"]
    assert set(all_rows["title"]) == {"Included", "Excluded"}


def test_renewal_and_tightening_heuristics():
    html = """
    <a href="/en/press/press-releases/2026/01/01/russia-prolongs-economic-sanctions/">
    Council prolongs economic sanctions until 31 January 2027</a>
    <a href="/en/press/press-releases/2026/01/02/russia-extends-restrictive-measures/">
    Council extends restrictive measures to additional persons</a>
    <a href="/en/press/press-releases/2026/01/03/russia-background-note/">Council background note</a>
    """
    parsed = sanctions_eu.parse_press_links(html, require_sanction_words=False)
    rows = parsed.set_index("title")

    assert rows.loc["Council prolongs economic sanctions until 31 January 2027", "include"] == 0
    assert rows.loc["Council prolongs economic sanctions until 31 January 2027", "tightening"] == 0
    assert rows.loc["Council extends restrictive measures to additional persons", "include"] == 1
    assert rows.loc["Council extends restrictive measures to additional persons", "tightening"] == 1
    assert pd.isna(rows.loc["Council background note", "tightening"])


def test_listing_dates_uses_only_english_parser_links_and_keeps_longest_duplicate_title():
    html = """
    <a href="/en/press/press-releases/2026/01/01/russia-package/">Short</a>
    <a href="/en/press/press-releases/2026/01/01/russia-package/">Longer title for the same release</a>
    <a href="/de/press/press-releases/2020/02/02/russia-package/">German copy</a>
    """
    parsed = sanctions_eu.parse_press_links(html, require_sanction_words=False)

    assert parsed["title"].tolist() == ["Longer title for the same release"]
    assert sanctions_eu.listing_dates(html) == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-01")]


def test_forced_program_ignores_navigation_and_sidebar_links(tmp_path):
    timeline = tmp_path / "russia-timeline.html"
    timeline.write_text("""
    <nav><a href="/en/press/press-releases/2026/01/01/navigation/">Navigation</a></nav>
    <main><a href="/en/press/press-releases/2026/01/02/main-release/">Main release</a></main>
    <aside><a href="/en/press/press-releases/2026/01/03/related/">Related</a></aside>
    <footer><a href="/en/press/press-releases/2026/01/04/footer/">Footer</a></footer>
    """, encoding="utf-8")

    found = sanctions_eu.discover_council_sanctions_from_html(
        timeline, "2026-01-01", "2026-12-31", force_program="Russia"
    )

    assert found["title"].tolist() == ["Main release"]
    assert found["programs"].tolist() == ["Russia"]


def test_calendar_cli_turns_council_403_into_a_clear_offline_handoff(tmp_path, monkeypatch):
    response = requests.Response()
    response.status_code = 403

    def blocked(*args, **kwargs):
        raise requests.HTTPError(response=response)

    monkeypatch.setattr(updater, "_has_placeholder_contact", lambda: False)
    monkeypatch.setattr(updater.sanctions_eu, "discover_council_sanctions", blocked)
    output = tmp_path / "candidates.csv"

    with pytest.raises(SystemExit, match="HTTP 403"):
        updater.main(["--output", str(output)])
    assert not output.exists()


def test_write_csv_atomic_removes_temporary_file_after_success(tmp_path):
    output = tmp_path / "candidates.csv"
    updater.write_csv_atomic(pd.DataFrame({"value": [1]}), output)

    assert output.exists()
    assert not (tmp_path / ".candidates.tmp.csv").exists()
    assert pd.read_csv(output)["value"].tolist() == [1]


def test_discovery_defaults_to_staging_and_refuses_to_overwrite_reviews(tmp_path, monkeypatch):
    """Regression (M-10): the default run replaced human-reviewed rows in data/manual."""
    import config

    assert config.EU_CALENDAR_CANDIDATES.parent == config.DATA_STAGING
    output = tmp_path / "candidates.csv"
    monkeypatch.setattr(
        updater.sanctions_eu, "discover_council_sanctions",
        lambda *args, **kwargs: pd.DataFrame([discovered_row(source_url="https://example.test/a")]),
    )
    updater.main(["--output", str(output)])
    reviewed = pd.read_csv(output)
    reviewed["reviewer_comment"] = "keep me"
    reviewed.to_csv(output, index=False)

    with pytest.raises(SystemExit, match="already exists"):
        updater.main(["--output", str(output)])
    updater.main(["--output", str(output), "--append"])
    assert pd.read_csv(output)["reviewer_comment"].tolist() == ["keep me"]
    updater.main(["--output", str(output), "--force"])
    assert "reviewer_comment" not in pd.read_csv(output).columns


def test_merge_fails_loudly_when_reviewed_rows_are_not_marked_approved(tmp_path):
    """Regression (M-02): 122 rows with review_status='reviewed' merged 0 rows silently."""
    reviewed = approved_candidates(discovered_row(source_url="https://example.test/new"))
    reviewed["review_status"] = "reviewed"
    reviewed_path = tmp_path / "reviewed.csv"
    reviewed.to_csv(reviewed_path, index=False)

    with pytest.raises(ValueError, match="approved"):
        updater.merge_reviewed_candidates(reviewed_path, tmp_path / "manual.csv")


def test_merge_treats_trailing_slash_and_case_as_the_same_source_url(tmp_path):
    """Regression (M-02): manual URLs end in '/', reviewed candidates do not."""
    manual_path = tmp_path / "eu_events_manual.csv"
    manual = pd.DataFrame([manual_row()])
    manual.loc[0, "source_url"] = "https://Example.test/release/"
    manual.to_csv(manual_path, index=False)
    reviewed = approved_candidates(discovered_row(title="Same release", source_url="https://example.test/release"))
    reviewed_path = tmp_path / "reviewed.csv"
    reviewed.to_csv(reviewed_path, index=False)

    merged, added = updater.merge_reviewed_candidates(reviewed_path, manual_path)

    assert added == 0
    assert len(merged) == 1
