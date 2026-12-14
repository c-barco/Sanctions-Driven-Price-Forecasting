"""Run the pre-registered Russia-exposed instrument tests (DL-024).  Same as ``python -m sanctions_forecasting.cli.run_extension``."""
import sys
from pathlib import Path

# Works from a fresh clone too; `pip install -r requirements.txt` makes this a no-op.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sanctions_forecasting.cli.run_extension import main

if __name__ == "__main__":
    raise SystemExit(main())