"""Caldara-Iacoviello daily Geopolitical Risk (GPR) index.

Bronze holds the publisher's file unchanged; :func:`load_gpr` reads it into a
date-indexed frame.  The daily index for day *d* counts newspaper articles
published on *d*, so it is treated as known only from the next session
(see ``iteration_features.add_gpr_features``).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests

from sanctions_forecasting import config

log = logging.getLogger(__name__)


def download_gpr(path: Path = config.BRONZE_GPR, url: str = config.GPR_URL, timeout: int = 60) -> Path:
    """Download the daily GPR file to bronze (ingestion step)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "sanctions-forecasting research pipeline"})
    response.raise_for_status()
    path.write_bytes(response.content)
    log.info("Wrote %s (%d bytes)", path, len(response.content))
    return path


def load_gpr(path: Path = config.BRONZE_GPR) -> pd.DataFrame:
    """Daily GPR series indexed by date, columns as published (upper case)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; run scripts/download_gpr.py first.")
    raw = pd.read_excel(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    date_col = next(c for c in raw.columns if c.lower() in {"date", "day"})
    values = raw[date_col]
    # The publisher stores the day as an integer YYYYMMDD.
    if pd.api.types.is_numeric_dtype(values):
        values = values.astype("Int64").astype(str)
        raw["date"] = pd.to_datetime(values, format="%Y%m%d", errors="coerce")
    else:
        raw["date"] = pd.to_datetime(values, errors="coerce")
    out = raw.dropna(subset=["date"]).drop_duplicates("date").set_index("date").sort_index()
    return out.drop(columns=[c for c in (date_col,) if c in out.columns and c != "date"])
