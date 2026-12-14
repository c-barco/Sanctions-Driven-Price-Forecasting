#!/usr/bin/env python
"""Download the daily Geopolitical Risk index to data/bronze/gpr/ (network)."""
from __future__ import annotations

import logging

from sanctions_forecasting import gpr


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    gpr.download_gpr()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
