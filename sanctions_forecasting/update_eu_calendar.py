#!/usr/bin/env python
"""Discover and safely merge EU sanctions-calendar candidates.

Examples
--------
From the repository root:

    python sanctions_forecasting/update_eu_calendar.py --start 2022-01-01 --end 2026-10-28
    python sanctions_forecasting/update_eu_calendar.py --refresh
    python sanctions_forecasting/update_eu_calendar.py --input-html C:\\Downloads\\russia-timeline.html --program Russia
    python sanctions_forecasting/update_eu_calendar.py --input-html C:\\Downloads\\belarus-timeline.html --program Belarus --append
    python sanctions_forecasting/update_eu_calendar.py --merge-reviewed data/manual/eu_events_candidates_reviewed.csv

Discovery crawls the official Council sanctions-topic listing, caches the HTML
under ``data/bronze/web/eu/listing/``, and writes review candidates only, by
default to the gitignored staging file ``data/staging/eu_events_candidates.csv``.
It refuses to overwrite an existing candidate file unless ``--append`` (keep
existing review decisions) or ``--force`` is given, and it never overwrites
``eu_events_manual.csv``. A reviewer must mark rows
``approved`` and explicitly run ``--merge-reviewed`` to update the curated
calendar used by the research pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
from pathlib import Path

import pandas as pd
import requests

import config
from src import sanctions_eu


CANDIDATE_COLUMNS = [
    *sanctions_eu.MANUAL_COLUMNS,
    "suggested_include",
    "candidate_id",
    "source_kind",
    "review_status",
]
SOURCE_KIND = "council_sanctions_listing"
NEEDS_REVIEW = "needs_review"
APPROVED = "approved"


def to_candidates(discovered: pd.DataFrame) -> pd.DataFrame:
    """Turn Council discovery rows into a review-only candidate table."""
    if discovered.empty:
        return pd.DataFrame(columns=CANDIDATE_COLUMNS)
    out = discovered.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    suggested = pd.to_numeric(out.get("include", pd.Series(pd.NA, index=out.index)), errors="coerce")
    out["suggested_include"] = suggested.where(suggested.isin([0, 1]), pd.NA).astype("Int64")
    out["include"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out["notes"] = "Discovered from Council sanctions listing; review classification and source detail."
    out["candidate_id"] = out["source_url"].astype(str).map(
        lambda url: "EU-CAND-" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    )
    out["source_kind"] = SOURCE_KIND
    out["review_status"] = NEEDS_REVIEW
    return out.reindex(columns=CANDIDATE_COLUMNS).drop_duplicates("source_url", keep="first").sort_values(
        ["date", "source_url"], na_position="last"
    ).reset_index(drop=True)


def normalise_url(url: object) -> str:
    """Comparison key for a source URL: trimmed, lower-case, no trailing slash."""
    if url is None or (isinstance(url, float) and pd.isna(url)) or url is pd.NA:
        return ""
    return str(url).strip().rstrip("/").lower()


def write_csv_atomic(table: pd.DataFrame, path: Path) -> None:
    """Write a calendar table atomically so an interrupted run leaves no partial CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp{path.suffix}")
    table.to_csv(temporary, index=False)
    os.replace(temporary, path)


def append_candidates(candidates: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Append candidates without discarding prior review decisions.

    This supports collecting separately saved Russia and Belarus timeline pages
    into one review CSV. Existing rows win on a duplicate source URL so a
    reviewer cannot accidentally lose an approval or annotation by re-running
    discovery.
    """
    path = Path(path)
    incoming = candidates.reindex(columns=CANDIDATE_COLUMNS).copy()
    incoming["date"] = pd.to_datetime(incoming["date"], errors="coerce")
    if not path.exists():
        return incoming.sort_values(["date", "source_url"], na_position="last").reset_index(drop=True)
    existing = pd.read_csv(path, parse_dates=["date"])
    missing = sorted(set(CANDIDATE_COLUMNS) - set(existing.columns))
    if missing:
        raise ValueError(
            f"Cannot append to {path}: it is missing candidate columns: {', '.join(missing)}"
        )
    # Keep any extra reviewer columns (e.g. annotations) after the standard ones.
    extra = [column for column in existing.columns if column not in CANDIDATE_COLUMNS]
    existing = existing.reindex(columns=[*CANDIDATE_COLUMNS, *extra]).copy()
    existing["date"] = pd.to_datetime(existing["date"], errors="coerce")
    parts = [frame for frame in (existing, incoming) if not frame.empty]
    combined = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=CANDIDATE_COLUMNS)
    return combined.drop_duplicates("source_url", keep="first").sort_values(
        ["date", "source_url"], na_position="last"
    ).reset_index(drop=True)


def merge_reviewed_candidates(reviewed_path: str | Path, manual_path: str | Path | None = None) -> tuple[pd.DataFrame, int]:
    """Merge explicitly approved candidate rows into the curated EU calendar.

    Existing manual rows remain authoritative. Candidates without a source URL
    or date are rejected, and unapproved rows are ignored rather than inferred
    as research events.
    """
    reviewed_path = Path(reviewed_path)
    manual_path = Path(manual_path or config.EU_CALENDAR)
    reviewed = pd.read_csv(reviewed_path)
    required = {"candidate_id", "review_status", "date", "source_url", *sanctions_eu.MANUAL_COLUMNS}
    missing = sorted(required - set(reviewed.columns))
    if missing:
        raise ValueError(f"Reviewed candidate file is missing columns: {', '.join(missing)}")
    status = reviewed["review_status"].astype("string").fillna("").str.strip().str.lower()
    approved = reviewed.loc[status.eq(APPROVED)].copy()
    if approved.empty:
        other = sorted(set(status) - {"", NEEDS_REVIEW})
        if other:
            # A silent "merged 0 rows" hid a reviewed calendar whose status
            # vocabulary did not match; make the mismatch explicit instead.
            raise ValueError(
                f"{reviewed_path} has no rows with review_status='{APPROVED}', but has "
                f"status value(s) {other}. Mark the rows to merge as '{APPROVED}'."
            )
        return sanctions_eu.load_manual(manual_path), 0
    approved["date"] = pd.to_datetime(approved["date"], errors="coerce")
    approved["source_url"] = approved["source_url"].astype("string").fillna("").str.strip()
    invalid = approved[approved["date"].isna() | approved["source_url"].eq("")]
    if not invalid.empty:
        raise ValueError("Approved rows require both a valid date and a source_url.")
    candidate_ids = lambda rows: ", ".join(
        rows["candidate_id"].astype("string").fillna("<missing>").astype(str).tolist()
    )
    include = pd.to_numeric(approved["include"], errors="coerce")
    invalid_include = include.isna() | ~include.isin([0, 1])
    if invalid_include.any():
        raise ValueError(
            "Approved rows require include to be explicitly 0 or 1; offending candidate_id(s): "
            + candidate_ids(approved.loc[invalid_include])
        )
    approved["include"] = include.astype("Int64")
    tightening = pd.to_numeric(approved["tightening"], errors="coerce")
    invalid_tightening = tightening.isna() | ~tightening.isin([0, 1])
    if invalid_tightening.any():
        raise ValueError(
            "Approved rows require tightening to be explicitly 0 or 1; offending candidate_id(s): "
            + candidate_ids(approved.loc[invalid_tightening])
        )
    approved["tightening"] = tightening.astype("Int64")
    allowed_regime_types = {"economic", "individual_listing", "military_support", "other"}
    regime_type = approved["regime_type"].astype("string").fillna("").str.strip().str.lower()
    invalid_regime_type = ~regime_type.isin(allowed_regime_types)
    if invalid_regime_type.any():
        raise ValueError(
            "Approved rows require regime_type to be one of "
            f"{', '.join(sorted(allowed_regime_types))}; offending candidate_id(s): "
            + candidate_ids(approved.loc[invalid_regime_type])
        )
    approved["regime_type"] = regime_type
    approved = approved.loc[~approved["source_url"].map(normalise_url).duplicated(keep="first")]
    approved = approved[sanctions_eu.MANUAL_COLUMNS]

    manual = sanctions_eu.load_manual(manual_path)
    # Compare URLs without case/trailing-slash differences so the same Council
    # release is never added twice.
    existing_urls = set(manual["source_url"].map(normalise_url)) - {""}
    additions = approved.loc[~approved["source_url"].map(normalise_url).isin(existing_urls)].copy()
    parts = [frame for frame in (manual, additions) if not frame.empty]
    merged = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=sanctions_eu.MANUAL_COLUMNS)
    merged["date"] = pd.to_datetime(merged["date"], errors="coerce")
    merged = merged.sort_values(["date", "source_url"], na_position="last").reset_index(drop=True)
    write_csv_atomic(merged, manual_path)
    return merged, len(additions)


def _has_placeholder_contact() -> bool:
    return "YOUR-EMAIL@example.com" in config.USER_AGENT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default=config.START, help="first Council release date to discover")
    parser.add_argument("--end", default=config.END, help="last Council release date to discover")
    parser.add_argument("--output", type=Path, default=config.EU_CALENDAR_CANDIDATES,
                        help="review-candidate CSV to write")
    parser.add_argument("--refresh", action="store_true", help="refresh cached Council listing pages")
    parser.add_argument("--max-pages", type=int, help="cap pages for a small discovery run")
    parser.add_argument("--input-html", type=Path, nargs="+", metavar="HTML_OR_DIR",
                        help="parse Council listing/timeline HTML saved in a browser; never contacts the network")
    parser.add_argument("--program", choices=config.RELEVANT_PROGRAMS,
                        help="force the programme for a saved official Russia/Belarus timeline")
    parser.add_argument("--append", action="store_true",
                        help="add candidates to an existing output without overwriting its review decisions")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing candidate file (its review decisions are lost)")
    parser.add_argument("--merge-reviewed", type=Path, metavar="CSV",
                        help="merge only rows marked approved from a reviewed candidate CSV")
    parser.add_argument("--manual-output", type=Path, default=config.EU_CALENDAR,
                        help="curated EU calendar written by --merge-reviewed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger("eu-calendar")
    if args.merge_reviewed:
        if args.append or args.force:
            raise SystemExit("--append/--force only apply when generating review candidates, not --merge-reviewed.")
        _, added = merge_reviewed_candidates(args.merge_reviewed, args.manual_output)
        log.info("Merged %d approved EU calendar row(s) into %s", added, args.manual_output)
        return 0
    if args.input_html:
        discovered = sanctions_eu.discover_council_sanctions_from_html(
            args.input_html, args.start, args.end, force_program=args.program
        )
    else:
        if _has_placeholder_contact():
            raise SystemExit(
                "Set a real contact address in sanctions_forecasting/config.py USER_AGENT before contacting the Council."
            )
        try:
            discovered = sanctions_eu.discover_council_sanctions(
                args.start, args.end, refresh=args.refresh, max_pages=args.max_pages
            )
        except requests.HTTPError as error:
            status = error.response.status_code if error.response is not None else None
            if status == 403:
                raise SystemExit(
                    "The Council returned HTTP 403 and blocked automated access; no calendar was changed. "
                    "Save the official Council sanctions listing or timeline page in a browser, then rerun with "
                    "--input-html PATH [--program Russia|Belarus]."
                ) from error
            raise
    candidates = to_candidates(discovered)
    if args.append:
        candidates = append_candidates(candidates, args.output)
    elif args.output.exists() and not args.force:
        raise SystemExit(
            f"{args.output} already exists and may contain review decisions. "
            "Use --append to add new candidates, or --force to replace it."
        )
    write_csv_atomic(candidates, args.output)
    log.info("Wrote %d EU sanctions candidate(s) to %s", len(candidates), args.output)
    log.info("Review rows, set review_status=approved where appropriate, then use --merge-reviewed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
