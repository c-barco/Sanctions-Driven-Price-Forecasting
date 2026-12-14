# Manual source inputs

## `Data_news.parquet`

This is the project’s prepared, article-level GDELT input. It is the automatic
news fallback when `data/bronze/news/gdelt/` contains no raw CSV export.

- Format: Parquet; install the root `requirements.txt` to obtain `pyarrow`.
- Coverage after the pipeline’s availability rule: 1 March 2022 through
  1 November 2026.
- Required fields: GKG record ID, source, document URL, UTC/New York
  timestamps, the seven GDELT tone fields, original-language indicator, and
  available topic flags.
- The source lacks the stored `POLITICAL_TURMOIL` topic flag. The pipeline logs
  this and omits that unmeasured feature; it never replaces it with a zero.
- SHA-256: `F660975EF1F1E6DD72EFF398AA24237CD62519FD8C318DCB506EBAFA1BCAD90A`

The pipeline reapplies the configured source whitelist, minimum word count,
URL de-duplication, and New York market-close rule before writing silver and
gold news tables. See `sanctions_forecasting/news.py` and
`docs/PIPELINE.md`.

## `eu_events_manual.csv`

This is a hand-curated EU sanctions calendar. It must retain a source URL and
review note for each material event. The pipeline emits
`data/gold/quality/sanctions_event_coverage.csv` to expose date, source, and
metadata gaps; it cannot infer missing historical events.

Use `python scripts/update_eu_calendar.py` to generate
`data/staging/eu_events_candidates.csv` from the official Council sanctions
listing. The candidate file is review-only (`include=0`,
`review_status=needs_review`) and is not overwritten without `--append` or
`--force`. Copy reviewed candidates to `eu_events_candidates_reviewed.csv` in
this folder; only rows marked `approved`, with a date and source URL, are
merged into this calendar.

Current state: 95 approved Council releases from 23 February 2022 to
15 October 2026 (94 included); the 10 original curated rows were folded into
their matching releases. Superseded candidate files are in `_archive/data/manual/`.
If the Council blocks automated access with HTTP 403, save its Russia or Belarus
sanctions timeline in a browser and pass that file through `--input-html` with
the matching `--program` option. To collect both timelines in the same
candidate file, use `--append` on the second command so the first source's
candidates (and any review decisions) remain intact.

## `ofac_actions.csv`

Snapshot of Russia/Belarus-relevant OFAC Recent Actions (2022-01-20 to
2026-10-21), read from each action page on 7 December 2026: SDN additions and
removals (split into individuals, entities, vessels), program tags, sector
tags, measure keywords, and cited Executive Orders, General Licenses and
Directives. Used instead of live scraping unless `refresh=True`. Additions
counts on administrative list updates (e.g. 3 July 2024) reflect re-listed
records, not new designations; those actions are not tagged as designations.

## `sanctions_event_attributes.csv`

Hand-entered overrides for derived event attributes (`severity`,
`anticipated`, `effective_date`, `measure_types`, ...), keyed by source URL.
Blank cells keep the derived value. Add a `notes` reason for every override.

`sector_tags` holds reviewed sector tags (decision log DL-022); they replace
the derived tags before assets are linked, so they change both the sanctions
features and the event study. `none` records a reviewed "no sector". Rows are
added by `python scripts/review_sector_tags.py --apply-approved`, which copies
only the rows a reviewer marked `approved` in
`data/staging/sector_tag_review.csv`.
