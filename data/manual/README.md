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

Current state: the original curated rows cover 23 February to 21 July 2022 and
remain authoritative for that period; 77 reviewed releases dated after
21 July 2022 were approved and merged (86 included events through
15 October 2026). Superseded candidate files are in `_archive/data/manual/`.
If the Council blocks automated access with HTTP 403, save its Russia or Belarus
sanctions timeline in a browser and pass that file through `--input-html` with
the matching `--program` option. To collect both timelines in the same
candidate file, use `--append` on the second command so the first source's
candidates (and any review decisions) remain intact.
