"""Turn raw OFAC / EU rows into one clean event table and align it to trading days.

Event table columns
-------------------
event_id, authority (OFAC/EU), date, title, url, category, programs, sector_tags,
is_designation, is_removal, is_general_license, is_directive, is_determination,
is_regulation, is_faq, is_enforcement, tightening, easing, direction,
n_designated, n_removed, include,
plus derived attributes (see ``add_attributes``): legal_basis, eu_package_no,
measure_types, action, severity, anticipated, effective_date, linked_assets
"""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

import config
from src import sanctions_eu, sanctions_ofac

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


# Both authorities feed one event table, so sector labels must use one
# vocabulary. EU reviewers wrote ``defense``/``agriculture`` while the OFAC
# snapshot uses ``defence``/``grain``; without this the event study reports
# them as separate sectors. Canonical labels follow ``config.yaml``.
SECTOR_CANONICAL = {
    "defense": "defence", "aerospace": "defence", "military": "defence",
    "agriculture": "grain", "food": "grain",
    "oil": "energy", "gas": "energy",
}
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_COUNT = r"(\d+|" + "|".join(NUMBER_WORDS) + r")"
_LISTED = re.compile(_COUNT + r"\s+(?:additional\s+|further\s+|more\s+)?"
                     r"(individuals?|persons?|entit(?:y|ies)|vessels?)\b", re.I)


def normalise_sector_tags(tags: str) -> str:
    """Map synonyms onto the canonical sector vocabulary, keeping order and other tags."""
    parts = [part.strip().lower() for part in str(tags or "").split(";") if part.strip()]
    return ";".join(dict.fromkeys(SECTOR_CANONICAL.get(part, part) for part in parts))


def count_listed_in_title(title: str):
    """Persons + entities (+ vessels) named in a Council title, e.g. '69 individuals and 47 entities'.

    Returns NA when the title states no count, so an unknown stays unknown.
    """
    found = _LISTED.findall(str(title))
    if not found:
        return pd.NA
    return sum(int(n) if n.isdigit() else NUMBER_WORDS[n.lower()] for n, _ in found)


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
    computed = [tag_sectors(f"{t} {b}") for t, b in zip(df["title"], body.fillna(""))]
    if "sector_tags" in df:  # the snapshot carries tags read from the full action page
        df["sector_tags"] = df["sector_tags"].fillna("").astype(str)
        df.loc[df["sector_tags"].str.strip().eq(""), "sector_tags"] = pd.Series(computed, index=df.index)
    else:
        df["sector_tags"] = computed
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
    designated = pd.to_numeric(df["n_designated"], errors="coerce")
    parsed = pd.to_numeric(df["title"].map(count_listed_in_title), errors="coerce")
    df["n_designated"] = designated.fillna(parsed)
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
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["sector_tags"] = df["sector_tags"].map(normalise_sector_tags)
    df = df.sort_values(["date", "authority"]).reset_index(drop=True)
    df["direction"] = [direction_from_flags(t, e, r) for t, e, r in zip(df["tightening"], df["easing"], df["is_removal"])]
    for col in FLAG_COLUMNS + ["tightening", "easing"]:
        df[col] = df[col].fillna(False).astype(bool)
    df["event_id"] = [f"{a}-{d:%Y%m%d}-{i}" for i, (a, d) in enumerate(zip(df["authority"], df["date"]))]
    df["category"] = df["category"] if "category" in df else None
    cols = ["event_id", "authority", "date", "title", "url", "category", "programs", "sector_tags",
            *FLAG_COLUMNS, "tightening", "easing", "direction", "n_designated", "n_removed", "include"]
    return add_attributes(df)[cols + ATTRIBUTE_COLUMNS]


# ------------------------------------------------------------ attributes ---
ATTRIBUTE_COLUMNS = ["legal_basis", "eu_package_no", "measure_types", "action", "severity",
                     "anticipated", "effective_date", "linked_assets"]
# OFAC snapshot measures that are reliable from the page text. ``swift`` is
# left out because SWIFT/BIC codes appear inside ordinary SDN entries.
OFAC_MEASURES = {"price_cap", "import_ban", "export_ban", "investment_ban", "services_ban",
                 "sovereign_debt", "central_bank"}
EU_MEASURE_PATTERNS = {
    "asset_freeze": r"individual|persons|entit(?:y|ies)|listings?|blacklist|lists",
    "import_ban": r"import",
    "export_ban": r"export",
    "price_cap": r"price cap",
    "swift": r"swift",
    "investment_ban": r"investment",
    "shipping": r"shadow fleet|vessel|tanker|maritime|port",
    "services_ban": r"services",
    "central_bank": r"central bank",
}
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10}
TRADE_MEASURES = {"import_ban", "export_ban", "price_cap"}


def _eu_package_no(title: str):
    t = str(title).lower()
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\b[^.;]{0,30}\b(?:package|round)", t)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(" + "|".join(ORDINALS) + r")\b[^.;]{0,30}\b(?:package|round)", t)
    return ORDINALS[m.group(1)] if m else pd.NA


def linked_assets(sector_tags: str) -> str:
    """Configured assets whose sector synonyms match the event's sector tags."""
    tags = {part.strip().lower() for part in str(sector_tags).split(";") if part.strip()}
    return ";".join(asset for asset, sectors in config.SANCTIONS_ASSET_SECTORS.items() if tags & set(sectors))


def _ofac_attributes(row) -> dict:
    measures = []
    if row.is_designation:
        measures.append("asset_freeze")
    if row.is_removal:
        measures.append("delisting")
    if row.is_general_license:
        measures.append("licence")
    if row.is_directive:
        measures.append("directive")
    if row.is_determination:
        measures.append("determination")
    measures += [m for m in str(getattr(row, "measures", "") or "").split(";") if m in OFAC_MEASURES]
    if pd.to_numeric(getattr(row, "n_vessels", 0), errors="coerce") > 0:
        measures.append("shipping")
    added = pd.to_numeric(row.n_designated, errors="coerce")
    added = 0 if pd.isna(added) else added
    if row.tightening and (added >= 100 or "price_cap" in measures):
        severity = 3
    elif row.tightening and (added >= 20 or row.is_directive or row.is_determination or row.is_regulation):
        severity = 2
    else:
        severity = 1
    basis = [str(getattr(row, c, "") or "") for c in ("executive_orders", "general_licenses", "directives")]
    return {"legal_basis": ";".join(b for b in basis if b), "eu_package_no": pd.NA,
            "measure_types": ";".join(dict.fromkeys(measures)), "severity": severity}


def _eu_attributes(row) -> dict:
    text = f"{row.title} {getattr(row, 'notes', '') or ''}".lower()
    measures = [m for m, pat in EU_MEASURE_PATTERNS.items() if re.search(pat, text)]
    regime = str(getattr(row, "regime_type", "") or "").lower()
    package = _eu_package_no(row.title)
    designated = pd.to_numeric(row.n_designated, errors="coerce")
    if regime == "economic" and (pd.notna(package) or re.search(r"package|sectoral|economic", text)):
        severity = 3
    elif regime == "economic" or (pd.notna(designated) and designated >= 50):
        severity = 2
    else:
        severity = 1
    return {"legal_basis": "", "eu_package_no": package,
            "measure_types": ";".join(measures), "severity": severity}


# OFAC Russia actions bunched around the invasion anniversary are announced in
# advance by the G7 and widely trailed in the press.
ANNIVERSARY_WINDOW = ((2, 22), (2, 26))
FIRST_ANNIVERSARY_YEAR = 2023
COORDINATION_DAYS = 1


def label_anticipated(df: pd.DataFrame) -> pd.Series:
    """Rule-based scheduled (1) vs surprise (0) label for each sanctions event.

    * EU numbered packages are negotiated in public among member states and
      their content usually leaks before adoption: anticipated.
    * OFAC actions dated 22-26 February from 2023 on (invasion anniversary) or within one
      calendar day of an EU numbered package (coordinated G7/EU rounds):
      anticipated.
    * Everything else is a surprise.

    The rule is a documented starting point, not ground truth; hand overrides
    in ``data/manual/sanctions_event_attributes.csv`` win over it, and the
    evaluation also has a data-driven (news-primed) label as a cross-check.
    An existing non-blank ``anticipated`` value is kept.
    """
    existing = pd.to_numeric(df.get("anticipated", pd.Series(pd.NA, index=df.index)), errors="coerce")
    if df.empty or "date" not in df or "authority" not in df:
        return existing.astype("Int64")
    dates = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    authority = df["authority"].astype(str)
    package = pd.to_numeric(df.get("eu_package_no", pd.Series(pd.NA, index=df.index)), errors="coerce")
    eu_package = authority.eq("EU") & package.notna()
    package_dates = dates[eu_package].dropna().unique()
    (start_month, start_day), (end_month, end_day) = ANNIVERSARY_WINDOW
    month_day = dates.dt.month * 100 + dates.dt.day
    # Only from 2023: the February 2022 actions answered the invasion itself
    # and were not scheduled.
    anniversary = month_day.between(start_month * 100 + start_day, end_month * 100 + end_day) \
        & dates.dt.year.ge(FIRST_ANNIVERSARY_YEAR)
    if len(package_dates):
        gaps = np.abs(dates.to_numpy()[:, None] - np.asarray(package_dates)[None, :])
        near_package = pd.Series(
            (gaps <= np.timedelta64(COORDINATION_DAYS, "D")).any(axis=1), index=df.index
        )
    else:
        near_package = pd.Series(False, index=df.index)
    ofac = authority.eq("OFAC") & (anniversary | near_package)
    rule = (eu_package | ofac).astype(int).where(dates.notna())
    return existing.where(existing.notna(), rule).astype("Int64")


def load_attribute_overrides(path=None) -> pd.DataFrame:
    """Hand-entered attribute values keyed by ``url``; blank cells mean 'keep derived'."""
    path = path or config.EVENT_ATTRIBUTES
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        return pd.DataFrame(columns=["url", *ATTRIBUTE_COLUMNS])


def add_attributes(df: pd.DataFrame, overrides: pd.DataFrame | None = None) -> pd.DataFrame:
    """Derive measure type, severity (1-3), action and linked assets for each event.

    Derived values follow a written rubric (see PIPELINE.md). ``anticipated``
    follows :func:`label_anticipated`; ``effective_date`` stays blank unless
    entered in ``data/manual/sanctions_event_attributes.csv`` (EU: OJ date).
    """
    df = df.copy()
    derived = [(_ofac_attributes if a == "OFAC" else _eu_attributes)(row)
               for a, row in zip(df["authority"], df.itertuples())]
    derived = pd.DataFrame(derived, index=df.index)
    for col in derived:
        df[col] = derived[col]
    renewal = df["title"].astype(str).str.contains(r"renew|prolong|extend", case=False, regex=True)
    df["action"] = np.select(
        [df["tightening"] & df["easing"], df["tightening"], df["easing"], renewal],
        ["mixed", "new", "ease", "extend"], default="other")
    df["anticipated"] = label_anticipated(df)
    df["effective_date"] = df["ojl_date"] if "ojl_date" in df else pd.NA
    df["linked_assets"] = df["sector_tags"].map(linked_assets)
    overrides = load_attribute_overrides() if overrides is None else overrides
    if not overrides.empty:
        key = df["url"].fillna("").astype(str).str.rstrip("/")
        ov = overrides.assign(url=overrides["url"].astype(str).str.rstrip("/")).drop_duplicates("url").set_index("url")
        for col in ATTRIBUTE_COLUMNS:
            if col in ov:
                values = key.map(ov[col]).replace("", pd.NA)
                df[col] = values.where(values.notna(), df[col])
    df["severity"] = pd.to_numeric(df["severity"], errors="coerce").astype("Int64")
    df["anticipated"] = pd.to_numeric(df["anticipated"], errors="coerce").astype("Int64")
    return df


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
