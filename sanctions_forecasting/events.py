"""Turn raw OFAC / EU rows into one clean event table and align it to trading days.

Event table columns
-------------------
event_id, authority (OFAC/EU), date, title, url, category, programs, sector_tags,
is_designation, is_removal, is_general_license, is_directive, is_determination,
is_regulation, is_faq, is_enforcement, tightening, easing, direction,
n_designated, n_removed, include
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import sanctions_eu, sanctions_ofac

log = logging.getLogger(__name__)

FLAG_COLUMNS = ["is_designation", "is_removal", "is_general_license", "is_directive",
                "is_determination", "is_regulation", "is_faq", "is_enforcement"]


# --------------------------------------------------------------- tagging ---
def classify_title(title: str) -> dict:
    """Flags from an OFAC action title. Titles are split at ';' and each part is read on its own.

    Example: 'Iran-related Designations; Belarus Designations Removals; Issuance of
    Russia-related General Licenses' -> designation + removal + general license.
    """
    flags = dict.fromkeys(FLAG_COLUMNS, False)
    for clause in str(title).split(";"):
        c = clause.lower()
        if "removal" in c or "delist" in c:
            flags["is_removal"] = True
        elif "designation" in c:
            flags["is_designation"] = True
        if "general license" in c:
            flags["is_general_license"] = True
        if "directive" in c:
            flags["is_directive"] = True
        if "determination" in c:
            flags["is_determination"] = True
        if "regulation" in c or "executive order" in c:
            flags["is_regulation"] = True
        if "frequently asked" in c or re.search(r"\bfaqs?\b", c):
            flags["is_faq"] = True
        if "settlement" in c or "penalt" in c or "enforcement" in c:
            flags["is_enforcement"] = True
    return flags


def direction_from_flags(tightening: bool, easing: bool, removal: bool = False) -> str:
    if tightening and (easing and removal):
        return "mixed"
    if tightening:
        return "tightening"
    if easing:
        return "easing"
    return "neutral"


def tag_programs(title: str, tags: str = "") -> str:
    found = [p for p in config.PROGRAM_NAMES if re.search(rf"\b{re.escape(p)}\b", str(title), re.I)]
    for tag in filter(None, str(tags).split(";")):
        for prefix, prog in config.TAG_PREFIX_TO_PROGRAM.items():
            if tag.upper().startswith(prefix) and prog not in found:
                found.append(prog)
    return ";".join(found)


def tag_sectors(text: str) -> str:
    """Sector labels whose keywords appear in `text` (see config.SECTOR_KEYWORDS)."""
    text = str(text).lower()
    hits = []
    for sector, words in config.SECTOR_KEYWORDS.items():
        for w in words:
            pat = r"\b" + re.escape(w.rstrip("*")) + ("" if w.endswith("*") else r"\b")
            if re.search(pat, text):
                hits.append(sector)
                break
    return ";".join(hits)


# ---------------------------------------------------------- standardising --
def standardise_ofac(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    flags = pd.DataFrame([classify_title(t) for t in df["title"]], index=df.index)
    df = pd.concat([df, flags], axis=1)
    tags = df["tags"] if "tags" in df else pd.Series("", index=df.index)
    body = df["body"] if "body" in df else pd.Series("", index=df.index)
    df["programs"] = [tag_programs(t, g) for t, g in zip(df["title"], tags.fillna(""))]
    df["sector_tags"] = [tag_sectors(f"{t} {b}") for t, b in zip(df["title"], body.fillna(""))]
    df["tightening"] = df["is_designation"] | df["is_directive"] | df["is_determination"]
    df["easing"] = df["is_removal"] | df["is_general_license"]
    df["authority"] = "OFAC"
    df["n_designated"] = df["n_added"] if "n_added" in df else np.nan
    df["n_removed"] = df["n_removed"] if "n_removed" in df else np.nan
    df["include"] = 1
    return df


def standardise_eu(raw: pd.DataFrame) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    df = df.rename(columns={"source_url": "url"})
    for col in FLAG_COLUMNS:
        df[col] = False
    df["tightening"] = df["tightening"].fillna(0).astype(int).astype(bool)
    df["easing"] = df["easing"].fillna(0).astype(int).astype(bool)
    df["sector_tags"] = df["sector_tags"].fillna("")
    df["programs"] = df["programs"].fillna("")
    df["authority"] = "EU"
    df["n_removed"] = np.nan
    df["include"] = df["include"].fillna(1).astype(int)
    return df


def build_events(start, end, deep: bool = False, skip_ofac: bool = False,
                 refresh: bool = False) -> pd.DataFrame:
    frames = []
    if not skip_ofac:
        frames.append(standardise_ofac(sanctions_ofac.scrape_ofac(start, end, deep=deep, refresh=refresh)))
    frames.append(standardise_eu(sanctions_eu.build_eu_events(start, end)))
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("No sanctions events found. Check the date range and your internet connection.")
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "authority"]).reset_index(drop=True)
    df["direction"] = [direction_from_flags(t, e, r) for t, e, r in zip(df["tightening"], df["easing"], df["is_removal"])]
    for col in FLAG_COLUMNS + ["tightening", "easing"]:
        df[col] = df[col].fillna(False).astype(bool)
    df["event_id"] = [f"{a}-{d:%Y%m%d}-{i}" for i, (a, d) in enumerate(zip(df["authority"], df["date"]))]
    df["category"] = df["category"] if "category" in df else None
    cols = ["event_id", "authority", "date", "title", "url", "category", "programs", "sector_tags",
            *FLAG_COLUMNS, "tightening", "easing", "direction", "n_designated", "n_removed", "include"]
    return df[cols]


def filter_relevant(events: pd.DataFrame) -> pd.DataFrame:
    """Keep events that plausibly move energy/defence prices (see config.RELEVANT_*)."""
    wanted = set(config.RELEVANT_PROGRAMS)
    prog_ok = events["programs"].apply(lambda s: bool(set(filter(None, str(s).split(";"))) & wanted))
    cat_ok = events["category"].isna() | events["category"].isin(config.RELEVANT_CATEGORY_SLUGS | {"council"})
    keep = prog_ok & cat_ok & ~events["is_enforcement"] & (events["direction"] != "neutral")
    keep &= events["include"].fillna(1).astype(int) == 1
    return events[keep].copy()


def audit_event_coverage(events: pd.DataFrame, start, end,
                         authorities: tuple[str, ...] = ("OFAC", "EU")) -> pd.DataFrame:
    """Expose source coverage and missing enrichment before results are interpreted.

    This deliberately reports rather than fills missing values: a blank source
    URL, sector tag, or designation count is unknown research metadata, not a
    zero.  The audit makes incomplete authority coverage visible in gold
    outputs so a partial calendar cannot be mistaken for a full comparison.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    rows = []
    for authority in authorities:
        group = events.loc[events["authority"] == authority].copy()
        date_values = group["date"] if "date" in group else pd.Series(index=group.index, dtype=object)
        dates = pd.to_datetime(date_values, errors="coerce")
        last = dates.max() if not dates.empty else pd.NaT
        urls = group.get("url", pd.Series(index=group.index, dtype=object)).fillna("").astype(str).str.strip()
        tags = group.get("sector_tags", pd.Series(index=group.index, dtype=object)).fillna("").astype(str).str.strip()
        designated = pd.to_numeric(group.get("n_designated", pd.Series(index=group.index, dtype=float)), errors="coerce")
        rows.append({
            "authority": authority,
            "analysis_start": start.date(),
            "analysis_end": end.date(),
            "relevant_events": int(len(group)),
            "first_event_date": dates.min().date() if not dates.empty and pd.notna(dates.min()) else None,
            "last_event_date": last.date() if pd.notna(last) else None,
            "days_from_last_event_to_end": int((end - last).days) if pd.notna(last) else None,
            "missing_source_url_pct": round(100 * float(urls.eq("").mean()), 2) if len(group) else 100.0,
            "missing_sector_tags_pct": round(100 * float(tags.eq("").mean()), 2) if len(group) else 100.0,
            "missing_designation_count_pct": round(100 * float(designated.isna().mean()), 2) if len(group) else 100.0,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------- alignment ---
def align_to_trading_day(event_date, trading_index: pd.DatetimeIndex, after_close: bool = False):
    """First trading day on/after the event date (one more day if released after the close).

    Weekends and holidays roll forward to the next trading day automatically,
    which is what prevents look-ahead bias.
    """
    pos = trading_index.searchsorted(pd.Timestamp(event_date), side="left")
    if pos >= len(trading_index):
        return pd.NaT
    if after_close and trading_index[pos] == pd.Timestamp(event_date):
        pos += 1
        if pos >= len(trading_index):
            return pd.NaT
    return trading_index[pos]


def align_events(events: pd.DataFrame, prices: pd.DataFrame, assets: list[str]) -> pd.DataFrame:
    """One row per (event, asset) with the asset's own event trading day.

    Using each asset's own price index handles different exchange holidays
    (e.g. NYSE vs Xetra vs ICE futures) without a separate calendar library.
    """
    rows = []
    for asset in assets:
        if asset not in prices.columns:
            continue
        idx = prices[asset].dropna().index
        for ev in events.itertuples():
            rows.append({
                "event_id": ev.event_id,
                "asset": asset,
                "event_day": align_to_trading_day(ev.date, idx, config.AFTER_CLOSE.get(ev.authority, False)),
            })
    return pd.DataFrame(rows, columns=["event_id", "asset", "event_day"])
