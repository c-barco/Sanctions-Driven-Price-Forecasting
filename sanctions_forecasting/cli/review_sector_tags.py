#!/usr/bin/env python
"""Sector-tag review for releases linked to no asset (decision log DL-022).

    python scripts/review_sector_tags.py --build            # write data/staging/sector_tag_review.csv
    python scripts/review_sector_tags.py --apply-approved   # copy approved rows to data/manual/

``--build`` needs the documents from ``scripts/fetch_sanction_documents.py``.
Review the CSV by hand: set ``review_status`` to ``approved`` (or
``rejected``), and put your own tags in ``reviewer_tags`` if they differ from
``suggested_tags`` (``none`` = no sector).  Then run ``--apply-approved`` and
``scripts/run_pipeline.py --offline``.
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from sanctions_forecasting import config
from sanctions_forecasting import sector_review as sr


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--apply-approved", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("review_sector_tags")
    if args.build:
        if sr.REVIEW.exists():
            raise SystemExit(f"{sr.REVIEW} exists and may hold review decisions; move it away first.")
        events = pd.read_csv(config.SILVER_EVENTS_RELEVANT)
        review = sr.build_review(events.loc[events["linked_assets"].isna()])
        sr.REVIEW.parent.mkdir(parents=True, exist_ok=True)
        review.to_csv(sr.REVIEW, index=False)
        log.info("Wrote %s (%d rows)", sr.REVIEW, len(review))
    else:
        log.info("Applied %d approved rows to %s", sr.apply_approved(), config.EVENT_ATTRIBUTES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
