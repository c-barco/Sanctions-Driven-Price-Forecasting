"""Scrape OFAC 'Recent Actions' (https://ofac.treasury.gov/recent-actions).

What the site looks like (checked in November 2026):
  * The listing is paginated, newest first, 10 actions per page (?page=0, 1, 2, ...).
  * Every action is a link to /recent-actions/YYYYMMDD (sometimes YYYYMMDD_NN),
    followed by its date and a category link (Sanctions List Updates, General Licenses, ...).
  * Each action page has a 'Release Date' and a body listing SDN additions/deletions,
    where every entry ends with a program tag such as [RUSSIA-EO14024].

The parser relies on those link patterns rather than on CSS classes, so it
should survive small layout changes. If OFAC changes the URL scheme, edit the
regular expressions below. The RSS feed was retired in 2025, so it is not used.
"""
from __future__ import annotations

import logging
import re
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup

from sanctions_forecasting import config
from sanctions_forecasting.utils import fetch_cached

log = logging.getLogger(__name__)

BASE = "https://ofac.treasury.gov"
LIST_URL = f"{BASE}/recent-actions"
ACTION_HREF = re.compile(r"/recent-actions/(\d{8})(?:_\d+)?/?$")
CATEGORY_HREF = re.compile(r"/recent-actions/([a-z][a-z\-]*)/?$")
PAGE_PARAM = re.compile(r"[?&]page=(\d+)")
TAG_RE = re.compile(r"\[([A-Z][A-Z0-9.\-]{1,40})\]")


# ---------------------------------------------------------------- parsing --
def parse_listing(html: str) -> list[dict]:
    """Extract (date, title, url, category) for every action on one listing page."""
    soup = BeautifulSoup(html, "html.parser")
    rows, seen = [], set()
    for a in soup.find_all("a", href=ACTION_HREF):
        href = a["href"]
        title = a.get_text(" ", strip=True)
        if href in seen or not title:
            continue
        seen.add(href)
        m = ACTION_HREF.search(href)
        cat = a.find_next("a", href=CATEGORY_HREF)
        rows.append({
            "date": pd.to_datetime(m.group(1), format="%Y%m%d"),  # date is encoded in the URL
            "title": title,
            "url": urljoin(BASE, href),
            "category": CATEGORY_HREF.search(cat["href"]).group(1) if cat else None,
        })
    return rows


def last_page_index(html: str) -> int:
    soup = BeautifulSoup(html, "html.parser")
    pages = [int(m.group(1)) for a in soup.find_all("a", href=True)
             if (m := PAGE_PARAM.search(a["href"]))]
    return max(pages) if pages else 0


def parse_action_page(html: str) -> dict:
    """Pull simple counts and program tags out of one action page.

    n_added / n_removed count SDN entries (one entry = one line ending in a [TAG]).
    """
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    s, e = text.find("Recent Actions Body"), text.find("Filter by Category")
    body = text[s + len("Recent Actions Body"):e] if 0 <= s < e else text

    mode, n_added, n_removed, tags = None, 0, 0, set()
    for line in (l.strip() for l in body.splitlines()):
        if not line:
            continue
        low = line.lower()
        if "been added to" in low:
            mode = "added"
            continue
        if "deletions have been made" in low or "been removed from" in low:
            mode = "removed"
            continue
        if "have been updated" in low or "has been updated" in low:
            mode = "updated"
            continue
        if low.startswith("unrelated administrative") or line.startswith("* * *"):
            mode = None
            continue
        found = TAG_RE.findall(line)
        if found:
            tags.update(found)
            if mode == "added":
                n_added += 1
            elif mode == "removed":
                n_removed += 1
    return {"n_added": n_added, "n_removed": n_removed, "tags": ";".join(sorted(tags)), "body": body}


# --------------------------------------------------------------- crawling --
def _get_page(p: int, refresh: bool = False) -> list[dict]:
    html = fetch_cached(LIST_URL, config.BRONZE_OFAC_LISTING / f"page_{p:04d}.html",
                        params={"page": p}, refresh=refresh)
    return parse_listing(html)


def _last_page(refresh: bool = False) -> int:
    html = fetch_cached(LIST_URL, config.BRONZE_OFAC_LISTING / "page_0000.html",
                        params={"page": 0}, refresh=refresh)
    return last_page_index(html)


def _first_page_reaching(end: pd.Timestamp, last: int, refresh: bool) -> int:
    """Binary search: smallest page whose oldest action is on or before `end`.

    The listing is sorted newest first, so we can jump close to the wanted
    dates in about nine requests instead of crawling hundreds of pages.
    """
    lo, hi = 0, last
    while lo < hi:
        mid = (lo + hi) // 2
        dates = [r["date"] for r in _get_page(mid, refresh)]
        if not dates or min(dates) <= end:
            hi = mid
        else:
            lo = mid + 1
    return lo


SNAPSHOT_COUNT_COLUMNS = ["n_added", "n_removed", "n_individuals", "n_entities", "n_vessels"]


def load_snapshot(start, end, path=None) -> pd.DataFrame:
    """OFAC actions from the curated snapshot in ``data/manual/ofac_actions.csv``.

    The snapshot holds every Russia/Belarus-relevant action (by title, program
    tag or Executive Order) with the counts and tags that ``--deep`` would
    collect, plus precomputed ``sector_tags`` and ``measures``. It lets the
    pipeline run where ofac.treasury.gov blocks automated access.
    """
    path = path or config.OFAC_SNAPSHOT
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["date"] = pd.to_datetime(df["date"])
    for col in SNAPSHOT_COUNT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
    return df.sort_values("date").reset_index(drop=True)


def scrape_ofac(start, end, deep: bool = False, refresh: bool = False) -> pd.DataFrame:
    """All OFAC actions between `start` and `end` (inclusive).

    deep=True also downloads every action page (one request each) to count
    SDN additions/removals, collect program tags and capture the body text.
    Unless ``refresh`` is set, the curated snapshot is used when it exists.
    """
    if not refresh and config.OFAC_SNAPSHOT.exists():
        snap = load_snapshot(start, end)
        log.info("Using OFAC snapshot %s (%d actions)", config.OFAC_SNAPSHOT.name, len(snap))
        return snap
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    last = _last_page(refresh)
    p = _first_page_reaching(end, last, refresh)
    rows: list[dict] = []
    while p <= last:
        page_rows = _get_page(p, refresh)
        if not page_rows:
            break
        rows += [r for r in page_rows if start <= r["date"] <= end]
        if max(r["date"] for r in page_rows) < start:
            break
        if min(r["date"] for r in page_rows) < start:
            break  # this page already reaches below the window
        p += 1

    df = pd.DataFrame(rows).drop_duplicates(subset="url")
    if df.empty:
        log.warning("No OFAC actions found between %s and %s", start.date(), end.date())
        return pd.DataFrame(columns=["date", "title", "url", "category"])

    if deep:
        extra = []
        for url in df["url"]:
            name = url.rstrip("/").split("/")[-1]
            html = fetch_cached(url, config.BRONZE_OFAC_ACTIONS / f"{name}.html", refresh=refresh)
            extra.append(parse_action_page(html))
        df = pd.concat([df.reset_index(drop=True), pd.DataFrame(extra)], axis=1)

    return df.sort_values("date").reset_index(drop=True)
