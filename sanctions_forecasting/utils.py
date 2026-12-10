"""Small helpers: polite cached HTTP downloads and folder setup."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import requests

from sanctions_forecasting import config

log = logging.getLogger(__name__)
_session: requests.Session | None = None

#: When true, ``fetch_cached`` never contacts the network and a cache miss is
#: an error (``run_pipeline.py --offline``).
OFFLINE = False


class OfflineCacheMiss(RuntimeError):
    """A page was not cached and the run forbids network access."""


def get_session() -> requests.Session:
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": config.USER_AGENT})
    return _session


def fetch_cached(url: str, cache_path: Path, params: dict | None = None, refresh: bool = False) -> str:
    """Download a page once, store the raw HTML on disk, and reuse it on later runs.

    Keeping raw HTML makes the analysis reproducible and means we never hit the
    same page twice. Pass refresh=True to force a new download.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        return cache_path.read_text(encoding="utf-8")
    if OFFLINE:
        raise OfflineCacheMiss(
            f"Offline run: {cache_path} is not cached ({url} {params or ''}). "
            "Rerun without --offline to download it."
        )
    time.sleep(config.REQUEST_DELAY_SECONDS)
    log.info("GET %s %s", url, params or "")
    resp = get_session().get(url, params=params, timeout=30)
    resp.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    # Write atomically so an interrupted download never leaves a truncated
    # page that later runs would silently reuse.
    temporary = cache_path.with_name(f".{cache_path.name}.tmp")
    temporary.write_text(resp.text, encoding="utf-8")
    os.replace(temporary, cache_path)
    return resp.text


def ensure_dirs() -> None:
    for d in (
        config.DATA_BRONZE, config.DATA_SILVER, config.DATA_GOLD, config.DATA_MANUAL,
        config.BRONZE_PRICES.parent, config.BRONZE_NEWS, config.BRONZE_WEB,
        config.SILVER_PRICES.parent, config.SILVER_NEWS.parent, config.SILVER_SANCTIONS,
        config.GOLD_NEWS.parent, config.GOLD_FEATURES, config.GOLD_EVENT_STUDY,
        config.GOLD_QUALITY,
    ):
        d.mkdir(parents=True, exist_ok=True)
