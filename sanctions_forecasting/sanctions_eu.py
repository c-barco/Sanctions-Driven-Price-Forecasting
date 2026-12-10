"""Curated EU sanctions events and Council discovery helpers.

``data/manual/eu_events_manual.csv`` is the only EU event source consumed by
the research pipeline. ``update_eu_calendar.py`` may discover Council press
releases as review candidates, but discovery never writes the curated calendar.
Events are dated by the Council press-release date; an Official Journal
publication date, when relevant, is retained separately in ``ojl_date`` for
review rather than replacing the event date.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import pandas as pd
from bs4 import BeautifulSoup

from sanctions_forecasting import config
from sanctions_forecasting.utils import fetch_cached

log = logging.getLogger(__name__)

COUNCIL_BASE = "https://www.consilium.europa.eu"
COUNCIL_SANCTIONS_LISTING = f"{COUNCIL_BASE}/en/press/press-releases/?topic=130644"
PRESS_HREF = re.compile(r"/press/press-releases/(\d{4})/(\d{2})/(\d{2})/([^/?#]+)")
# Council titles do not always say "sanctions" (e.g. "...fourth EU package of sectoral and individual
# measures"), so package wording is matched too. Review scraped rows by hand.
SANCTION_WORDS = re.compile(
    r"sanction|restrictive[- ]measures|asset[- ]freeze|swift|embargo|eu[- ]package|individual[- ]measures", re.I)
RENEWAL_WORDS = re.compile(
    r"\b(?:prolong(?:s|ed|ation)?|renew(?:s|ed|al)?)\b"
    r"|\bextend(?:s|ed)?\s+(?:the\s+)?(?:(?:economic|restrictive)\s+)?"
    r"(?:sanctions|measures)\s+(?:for|until)\b"
    r"|\buntil(?:[-\s]+\d{1,2})?[-\s]+\w+[-\s]+20\d{2}\b",
    re.I,
)
EASING_WORDS = re.compile(r"\blift|delist|remov|\bease|suspend", re.I)
TIGHTENING_WORDS = re.compile(
    r"\b(?:adopt(?:s|ed|ing)?|new\s+listings?|package|additional)\b", re.I
)
PROGRAM_WORDS = {"Russia": r"russia|ukraine", "Belarus": r"belarus", "Iran": r"\biran"}

MANUAL_COLUMNS = [
    "date", "ojl_date", "published_time", "title", "programs", "regime_type",
    "tightening", "easing", "sector_tags", "n_designated", "include", "source_url", "notes",
]


def _iter_press_anchors(soup: BeautifulSoup, *, main_content_only: bool = False):
    """Yield dated English Council press-release anchors accepted by the parser."""
    has_main = main_content_only and soup.find("main") is not None
    for anchor in soup.find_all("a", href=PRESS_HREF):
        href = str(anchor.get("href", ""))
        match = PRESS_HREF.search(href)
        if match is None or "/en/" not in href:
            continue
        if main_content_only:
            if anchor.find_parent(["nav", "aside", "footer"]) is not None:
                continue
            if has_main and anchor.find_parent("main") is None:
                continue
        yield anchor, href, match


def parse_press_links(html: str, *, require_sanction_words: bool = True,
                      require_relevant_program: bool = False,
                      main_content_only: bool = False) -> pd.DataFrame:
    """Extract dated English Council press-release links from one listing page.

    ``require_sanction_words`` is useful for a broad Council listing. The
    dedicated sanctions-topic listing has already applied that filter, so its
    calendar collector can disable it and avoid losing package titles that do
    not literally say "sanctions". ``require_relevant_program`` narrows the
    discovery feed to the Russia/Belarus study scope; final classification is
    still a human review step.
    """
    soup = BeautifulSoup(html, "html.parser")
    selected: dict[str, tuple[str, re.Match[str], str, list[str]]] = {}
    for anchor, href, match in _iter_press_anchors(soup, main_content_only=main_content_only):
        m = match
        slug = m.group(4)
        title = anchor.get_text(" ", strip=True) or slug.replace("-", " ")
        text = f"{title} {slug}".lower()
        program_list = [p for p, pat in PROGRAM_WORDS.items() if re.search(pat, text)]
        if require_sanction_words and not SANCTION_WORDS.search(f"{title} {slug}"):
            continue
        if require_relevant_program and not (set(program_list) & set(config.RELEVANT_PROGRAMS)):
            continue
        url = urljoin(COUNCIL_BASE, href)
        existing = selected.get(url)
        if existing is None or len(title) > len(existing[0]):
            selected[url] = (title, m, text, program_list)

    rows = []
    for url, (title, match, text, program_list) in selected.items():
        renewal = bool(RENEWAL_WORDS.search(text))
        easing = bool(EASING_WORDS.search(text))
        tightening = (
            0 if renewal or easing else 1 if TIGHTENING_WORDS.search(text) else pd.NA
        )
        rows.append({
            "date": pd.Timestamp(int(match.group(1)), int(match.group(2)), int(match.group(3))),
            "ojl_date": "",
            "published_time": "",
            "title": title,
            "programs": ";".join(program_list),
            "regime_type": "",
            "tightening": tightening,
            "easing": int(easing),
            "sector_tags": "",
            "n_designated": None,
            "include": 0 if renewal else 1,   # prolongations carry little new information
            "source_url": url,
            "notes": "scraped; check classification by hand",
        })
    return pd.DataFrame(rows, columns=MANUAL_COLUMNS)


def council_sanctions_listing_url(page: int = 0) -> str:
    """Official Council sanctions-topic listing URL for a zero-based page."""
    if page < 0:
        raise ValueError("page must not be negative")
    return COUNCIL_SANCTIONS_LISTING if page == 0 else f"{COUNCIL_SANCTIONS_LISTING}&page={page}"


def last_listing_page(html: str) -> int:
    """Return the highest zero-based page link advertised by a Council listing.

    The Council pager may expose only a window of pages, so this is not
    necessarily the full archive length.
    """
    soup = BeautifulSoup(html, "html.parser")
    pages = []
    for anchor in soup.find_all("a", href=True):
        query = parse_qs(urlparse(anchor["href"]).query)
        if "page" not in query:
            continue
        try:
            pages.append(int(query["page"][0]))
        except (TypeError, ValueError, IndexError):
            continue
    last = max(pages, default=0)
    log.info("Council listing pager exposes %d page(s)", last + 1)
    return last


def listing_dates(html: str) -> list[pd.Timestamp]:
    """Dates embedded in English press-release links accepted by the parser."""
    soup = BeautifulSoup(html, "html.parser")
    return [
        pd.Timestamp(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        for _, _, match in _iter_press_anchors(soup)
    ]


def discover_council_sanctions(start, end, refresh: bool = False,
                               max_pages: int | None = None) -> pd.DataFrame:
    """Discover Russia/Belarus candidate releases from the paginated official listing.

    This is discovery only. It returns candidate-shaped rows and does not
    modify the curated manual calendar; reviewers decide whether a row is a
    material event and how to classify it.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        raise ValueError("end must be on or after start")
    if max_pages is not None and max_pages < 1:
        raise ValueError("max_pages must be positive")

    def fetch_page(page: int) -> str:
        return fetch_cached(
            council_sanctions_listing_url(page),
            config.BRONZE_EU_LISTING / f"sanctions_{page:04d}.html",
            refresh=refresh,
        )

    first_html = fetch_page(0)
    last = last_listing_page(first_html)
    if max_pages is not None:
        if max_pages < last + 1:
            log.warning(
                "Council listing pagination truncated to %d of %d detected page(s)", max_pages, last + 1
            )
        last = min(last, max_pages - 1)
    frames = []
    for page in range(last + 1):
        html = first_html if page == 0 else fetch_page(page)
        dates = listing_dates(html)
        rows = parse_press_links(html, require_sanction_words=False, require_relevant_program=True)
        if not rows.empty:
            frames.append(rows)
        # The official listing is newest first. Once every link on a page is
        # older than the requested window, later pages cannot contribute.
        if dates and max(dates) < start:
            break
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    found = pd.concat(frames, ignore_index=True)
    found = found[(found["date"] >= start) & (found["date"] <= end)]
    return found.drop_duplicates(subset="source_url", keep="first").sort_values("date").reset_index(drop=True)


def discover_council_sanctions_from_html(inputs: str | Path | list[str | Path], start, end,
                                         force_program: str | None = None) -> pd.DataFrame:
    """Discover review candidates from Council listing/timeline HTML saved in a browser.

    This offline route is for environments where the Council blocks automated
    HTTP with a 403. ``force_program`` is appropriate only for a page whose
    scope is already official and explicit, such as the Russia or Belarus
    sanctions timeline. It narrows nothing by title because the reviewer still
    decides which candidate is a material event.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        raise ValueError("end must be on or after start")
    values = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    files: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_dir():
            files.extend(candidate for candidate in path.rglob("*")
                         if candidate.is_file() and candidate.suffix.lower() in {".html", ".htm"})
        elif path.is_file() and path.suffix.lower() in {".html", ".htm"}:
            files.append(path)
        elif path.exists():
            raise ValueError(f"Saved Council input must be an HTML file or directory: {path}")
        else:
            raise FileNotFoundError(f"Saved Council HTML input does not exist: {path}")
    if not files:
        raise FileNotFoundError("No .html or .htm Council listing files were found.")

    frames = []
    for path in sorted(set(files), key=lambda item: str(item).lower()):
        html = path.read_text(encoding="utf-8", errors="replace")
        rows = parse_press_links(
            html,
            require_sanction_words=False,
            require_relevant_program=force_program is None,
            main_content_only=force_program is not None,
        )
        if force_program and not rows.empty:
            rows["programs"] = force_program
            rows["notes"] = f"saved Council {force_program} timeline; check classification by hand"
        if not rows.empty:
            frames.append(rows)
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    found = pd.concat(frames, ignore_index=True)
    found = found[(found["date"] >= start) & (found["date"] <= end)]
    return found.drop_duplicates(subset="source_url", keep="first").sort_values("date").reset_index(drop=True)


def load_manual(path=None) -> pd.DataFrame:
    path = path or config.EU_CALENDAR
    try:
        df = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        log.warning("No manual EU calendar at %s", path)
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    for col in MANUAL_COLUMNS:
        if col not in df.columns:
            df[col] = None
    return df[MANUAL_COLUMNS]


def build_eu_events(start, end, include_all: bool = False) -> pd.DataFrame:
    """Return dated curated EU calendar rows, normally only ``include == 1``.

    ``include_all`` is for diagnostics only; it does not alter the curated
    source and does not re-enable discovery or scraping.
    """
    df = load_manual().copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.loc[df["date"].between(pd.Timestamp(start), pd.Timestamp(end))].copy()
    if not include_all:
        include = pd.to_numeric(df["include"], errors="coerce")
        df = df.loc[include.eq(1)].copy()
    has_url = df["source_url"].fillna("").astype(str).str.strip().ne("")
    parts = [
        frame for frame in (
            df.loc[has_url].drop_duplicates(subset="source_url", keep="first"),
            df.loc[~has_url],
        ) if not frame.empty
    ]
    if not parts:
        df = df.iloc[0:0].copy()
    elif len(parts) == 1:
        df = parts[0].copy()
    else:
        df = pd.concat(parts, ignore_index=True)
    df["category"] = "council"
    return df.sort_values("date").reset_index(drop=True)
