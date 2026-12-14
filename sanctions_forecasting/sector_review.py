"""Propose sector tags for releases linked to no asset (decision log DL-022).

Reads the documents saved by ``scripts/fetch_sanction_documents.py`` and
writes ``data/staging/sector_tag_review.csv``: one row per release with the
proposed tags, a confidence level and the sentence that supports each tag.
Nothing here changes the event tables; approved rows are applied by
:func:`apply_approved`.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from sanctions_forecasting import config
from sanctions_forecasting.events import linked_assets

DOCS = config.DATA_BRONZE / "web" / "documents"
REVIEW = config.DATA / "staging" / "sector_tag_review.csv"

# Keyword patterns per sector (case-insensitive, word-start anchored).
SECTOR_PATTERNS = {
    "energy": r"oil|crude|petroleum|natural gas|\bgas\b|lng|liquefied|energy sector|energy compan|refiner|"
              r"tanker|shadow fleet|price cap|coal|pipeline|rosneft|lukoil|gazprom|novatek|surgutneftegas|"
              r"transneft|sovcomflot|arctic lng",
    "defence": r"defen[cs]e (?:sector|industr|compan|firm|procurement)|military[- ]industrial|weapon|"
               r"\barms\b|missile|drone|\buav|munition|ammunition|rostec|helicopter|military end[- ]user|"
               r"military procurement|for the russian military|russia's military supply",
    "grain": r"grain|wheat|fertili[sz]er|agricultur|\bfood\b",
    "metals": r"steel|\biron\b|nickel|alumin|\bgold\b|metals? and mining|mining|diamond|alrosa|palladium",
    "finance": r"\bbank|financial institution|swift|central bank|securities|payment system|investment fund|"
               r"cryptocurrency|virtual currency|money launder",
    "technology": r"technolog|electronic|semiconductor|microelectronic|dual[- ]use|quantum|software",
    "transport": r"aviation|airline|aircraft|railway|logistics|freight",
    "human_rights": r"human rights|repression|political prisoner|navalny|kara-murza|torture|deportation of",
    "cyber": r"cyber|ransomware|hacker|malicious cyber",
    "media": r"disinformation|propaganda|media outlet|broadcast",
    "territorial_integrity": r"territorial integrity|annexation|occupied territor|crimea",
}
# Phrases that mention a sector only in passing; removed before matching.
PASSING = re.compile(
    r"military aggression|war of aggression|war machine|war effort|military campaign|"
    r"military forces|full[- ]scale (?:military )?invasion|military operation", re.I)
LEAD_CHARS = 900  # title + opening paragraph count as the "lead"


def document_text(path: Path) -> tuple[str, str]:
    """(title, main text) of a saved press release or action page."""
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "form"]):
        tag.decompose()
    title = soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else ""
    main = (soup.find("article") or soup.find("main") or soup.body or soup)
    text = re.sub(r"\s+", " ", main.get_text(" ", strip=True))
    if "Recent Actions Body" in text:  # OFAC action page
        text = text.split("Recent Actions Body", 1)[1].split("Filter by Category", 1)[0]
    return title, text


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if len(s.strip()) > 20]


def propose(title: str, text: str) -> dict:
    """Proposed tags with evidence; 'high' if a tag appears in the lead, 'medium' if 2+ body sentences."""
    clean = PASSING.sub(" ", f"{title}. {text}")
    lead = clean[:LEAD_CHARS]
    sentences = _sentences(clean)
    tags, evidence, levels = [], [], []
    for sector, pattern in SECTOR_PATTERNS.items():
        regex = re.compile(r"\b(?:" + pattern + ")", re.I)
        hits = [s for s in sentences if regex.search(s)]
        in_lead = bool(regex.search(lead))
        if in_lead or len(hits) >= 2:
            tags.append(sector)
            levels.append("high" if in_lead else "medium")
            sentence = next((s for s in hits if regex.search(s)), lead)
            evidence.append(f"[{sector}] {sentence[:280]}")
    confidence = "none" if not tags else ("high" if "high" in levels else "medium")
    return {"proposed_tags": ";".join(tags), "confidence": confidence, "evidence": " | ".join(evidence)}


def build_review(events: pd.DataFrame, index_path: Path = DOCS / "index.json") -> pd.DataFrame:
    index = {entry["event_id"]: entry for entry in json.loads(index_path.read_text(encoding="utf-8"))}
    rows = []
    for event in events.itertuples():
        entry = index.get(event.event_id, {})
        press = [p for p in entry.get("press", []) if p.get("file")]
        source = press[0] if press else ({"url": event.url, "file": entry.get("page")} if entry.get("page") else None)
        if source is None:
            proposal, source_url = {"proposed_tags": "", "confidence": "no document", "evidence": ""}, ""
        else:
            title, text = document_text(DOCS / source["file"])
            proposal, source_url = propose(title, text), source["url"]
        current = "" if pd.isna(event.sector_tags) else str(event.sector_tags)
        suggested = ";".join(dict.fromkeys(
            [t for t in current.split(";") if t] + [t for t in proposal["proposed_tags"].split(";") if t]))
        rows.append({
            "event_id": event.event_id, "date": event.date, "authority": event.authority,
            "direction": event.direction, "severity": event.severity, "title": event.title, "url": event.url,
            "current_tags": current,
            **proposal,
            # Current tags are kept: the proposal only adds sectors the document supports.
            "suggested_tags": suggested,
            "suggested_linked_assets": linked_assets(suggested),
            "source_url": source_url, "review_status": "", "reviewer_tags": "", "review_notes": "",
        })
    return pd.DataFrame(rows)


def apply_approved(review_path: Path = REVIEW, attributes_path: Path | None = None) -> int:
    """Copy reviewed tags of rows marked ``approved`` into the manual attributes file.

    The reviewer's own tags win over the suggestion; an approved row with both
    empty records "no sector".  Returns the number of rows written.
    """
    attributes_path = attributes_path or config.EVENT_ATTRIBUTES
    review = pd.read_csv(review_path, dtype=str, keep_default_na=False)
    approved = review.loc[review["review_status"].str.strip().str.lower().eq("approved")]
    if approved.empty:
        return 0
    tags = approved["reviewer_tags"].where(approved["reviewer_tags"].str.strip().ne(""), approved["suggested_tags"])
    # "none" is stored explicitly: a blank cell would mean "keep the derived tag".
    tags = tags.str.strip().replace("", "none")
    updates = pd.DataFrame({"url": approved["url"].str.rstrip("/"), "sector_tags": tags.to_numpy(),
                            "notes_sector": ("sector tags reviewed (DL-022): " + approved["review_notes"]).str.strip()})
    try:
        attributes = pd.read_csv(attributes_path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        attributes = pd.DataFrame(columns=["url"])
    for column in ("sector_tags", "notes"):
        if column not in attributes:
            attributes[column] = ""
    attributes["url"] = attributes["url"].str.rstrip("/")
    existing = attributes.set_index("url")
    for row in updates.itertuples():
        if row.url in existing.index:
            existing.loc[row.url, "sector_tags"] = row.sector_tags
            note = existing.loc[row.url, "notes"]
            existing.loc[row.url, "notes"] = row.notes_sector if not note else f"{note}; {row.notes_sector}"
        else:
            existing.loc[row.url] = {**{c: "" for c in existing.columns}, "sector_tags": row.sector_tags,
                                     "notes": row.notes_sector}
    existing.reset_index().to_csv(attributes_path, index=False)
    return len(updates)
