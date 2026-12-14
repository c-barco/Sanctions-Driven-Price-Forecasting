#!/usr/bin/env python
"""Download the source documents of relevant releases that reach no asset (DL-022).

    python scripts/fetch_sanction_documents.py

For each OFAC release: the action page and the press release(s) it links to;
for each EU release: the Council press release.  Files are saved unchanged
under ``data/bronze/web/documents/`` and are skipped if already present, so
the script can be re-run.  Network access; one request every 1.5 seconds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

from sanctions_forecasting import config

log = logging.getLogger("fetch_sanction_documents")
DOCS = config.DATA_BRONZE / "web" / "documents"
PRESS_LINK = re.compile(r"(home\.treasury\.gov/news/press-releases/|state\.gov/.+)", re.I)
HEADERS = {"User-Agent": "sanctions-forecasting research pipeline (academic)"}
DELAY = 1.5


def doc_path(url: str) -> Path:
    return DOCS / (hashlib.sha1(url.encode()).hexdigest()[:16] + ".html")


def fetch(url: str, session: requests.Session) -> Path | None:
    path = doc_path(url)
    if path.exists():
        return path
    time.sleep(DELAY)
    try:
        response = session.get(url, timeout=45)
        response.raise_for_status()
    except requests.RequestException as error:
        log.warning("Failed %s: %s", url, error)
        return None
    path.write_bytes(response.content)
    return path


def press_links(html: bytes) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = [a["href"] for a in soup.find_all("a", href=True) if PRESS_LINK.search(a["href"])]
    links = [l for l in links if not l.rstrip("/").endswith(("/news", "/press-releases"))]
    return list(dict.fromkeys(links))[:3]


def unlinked_events() -> pd.DataFrame:
    events = pd.read_csv(config.SILVER_EVENTS_RELEVANT)
    return events.loc[events["linked_assets"].isna()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    DOCS.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    index = []
    for event in unlinked_events().itertuples():
        page = fetch(event.url, session)
        entry = {"event_id": event.event_id, "url": event.url, "page": page.name if page else None, "press": []}
        if page is not None and event.authority == "OFAC":
            for link in press_links(page.read_bytes()):
                press = fetch(link, session)
                entry["press"].append({"url": link, "file": press.name if press else None})
        index.append(entry)
    (DOCS / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    fetched = sum(1 for e in index if e["page"])
    with_press = sum(1 for e in index if any(p["file"] for p in e["press"]))
    log.info("Pages: %d of %d; OFAC releases with a press release: %d", fetched, len(index), with_press)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
