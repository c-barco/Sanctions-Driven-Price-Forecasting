"""Configuration and canonical paths for the sanctions/news forecasting pipeline.

The research-period, retained instrument universe, and GDELT filters live in
``config/config.yaml`` at the repository root.  This module only turns that
human-editable configuration into values used by the Python pipeline.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import os

import yaml


PACKAGE_ROOT = Path(__file__).resolve().parent


def _find_root() -> Path:
    """Repository root: ``$SANCTIONS_FORECASTING_ROOT`` or the nearest parent
    directory of this module that contains ``config/config.yaml``."""
    override = os.environ.get("SANCTIONS_FORECASTING_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in (PACKAGE_ROOT, *PACKAGE_ROOT.parents):
        if (candidate / "config" / "config.yaml").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate config/config.yaml above "
        f"{PACKAGE_ROOT}; set SANCTIONS_FORECASTING_ROOT to the repository root."
    )


ROOT = _find_root()
SETTINGS_FILE = ROOT / "config" / "config.yaml"


def _load_settings() -> dict:
    if not SETTINGS_FILE.exists():
        raise FileNotFoundError(f"Pipeline settings not found: {SETTINGS_FILE}")
    with SETTINGS_FILE.open(encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    required = {"analysis", "instruments", "benchmarks", "news"}
    missing = required.difference(settings)
    if missing:
        raise ValueError(f"Missing configuration sections in {SETTINGS_FILE}: {sorted(missing)}")
    return settings


SETTINGS = _load_settings()

# --------------------------------------------------------------------------
# Canonical medallion data locations
# --------------------------------------------------------------------------
DATA = ROOT / "data"
DATA_BRONZE = DATA / "bronze"       # immutable/source-shaped inputs
DATA_SILVER = DATA / "silver"       # validated, standardised datasets
DATA_GOLD = DATA / "gold"           # model-ready and presentation datasets
DATA_MANUAL = DATA / "manual"       # curated source inputs (EU calendar)
DATA_STAGING = DATA / "staging"     # generated files awaiting human review (gitignored)

BRONZE_PRICES = DATA_BRONZE / "prices" / "yahoo_adjusted_close.csv"
BRONZE_NEWS = DATA_BRONZE / "news" / "gdelt"
# Caldara-Iacoviello daily Geopolitical Risk index (downloaded by scripts/download_gpr.py).
BRONZE_GPR = DATA_BRONZE / "gpr" / "data_gpr_daily_recent.xls"
GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"
MANUAL_NEWS = DATA_MANUAL / "Data_news.parquet"
EU_CALENDAR = DATA_MANUAL / "eu_events_manual.csv"
EU_CALENDAR_CANDIDATES = DATA_STAGING / "eu_events_candidates.csv"
# Russia/Belarus-relevant OFAC actions with SDN counts, read from each action page.
OFAC_SNAPSHOT = DATA_MANUAL / "ofac_actions.csv"
# Optional hand-entered overrides of derived event attributes, keyed by source URL.
EVENT_ATTRIBUTES = DATA_MANUAL / "sanctions_event_attributes.csv"
BRONZE_WEB = DATA_BRONZE / "web"
BRONZE_OFAC_LISTING = BRONZE_WEB / "ofac" / "listing"
BRONZE_OFAC_ACTIONS = BRONZE_WEB / "ofac" / "actions"
BRONZE_EU_LISTING = BRONZE_WEB / "eu" / "listing"
SILVER_PRICES = DATA_SILVER / "prices" / "prices_clean.csv"
SILVER_RETURNS = DATA_SILVER / "prices" / "returns.csv"
SILVER_NEWS = DATA_SILVER / "news" / "gdelt_articles.csv"
SILVER_SANCTIONS = DATA_SILVER / "sanctions"
SILVER_EVENTS = SILVER_SANCTIONS / "sanctions_events.csv"
SILVER_EVENTS_RELEVANT = SILVER_SANCTIONS / "sanctions_events_relevant.csv"
SILVER_EVENTS_ALIGNED = SILVER_SANCTIONS / "events_aligned.csv"
GOLD_NEWS = DATA_GOLD / "news" / "news_daily.csv"
GOLD_NEWS_META = DATA_GOLD / "news" / "news_daily.meta.json"   # input fingerprint
GOLD_FEATURES = DATA_GOLD / "features"
GOLD_PANEL = GOLD_FEATURES / "market_news_sanctions_panel.csv"
GOLD_EVENT_STUDY = DATA_GOLD / "event_study"
GOLD_EVENT_STUDY_CARS = GOLD_EVENT_STUDY / "event_study_cars.csv"
GOLD_EVENT_STUDY_SUMMARY = GOLD_EVENT_STUDY / "event_study_summary.csv"
GOLD_EVENT_STUDY_BY_SECTOR = GOLD_EVENT_STUDY / "event_study_by_sector.csv"
# Robustness: estimation samples also exclude the windows of severity-3 releases.
GOLD_EVENT_STUDY_CARS_EXCL_MAJOR = GOLD_EVENT_STUDY / "event_study_cars_excl_major.csv"
GOLD_EVENT_STUDY_SUMMARY_EXCL_MAJOR = GOLD_EVENT_STUDY / "event_study_summary_excl_major.csv"
GOLD_EVENT_STUDY_TARGETED = GOLD_EVENT_STUDY / "targeted_event_study.csv"
GOLD_EVENT_STUDY_TARGETED_BY_ASSET = GOLD_EVENT_STUDY / "targeted_event_study_by_asset.csv"
GOLD_MODELS = DATA_GOLD / "models"
GOLD_VOLATILITY_PREDICTIONS = GOLD_MODELS / "volatility_predictions.csv"
GOLD_QUALITY = DATA_GOLD / "quality"
GOLD_PRICE_AUDIT = GOLD_QUALITY / "price_audit.csv"
GOLD_PRICE_COVERAGE = GOLD_QUALITY / "price_coverage.csv"
GOLD_NEWS_COVERAGE = GOLD_QUALITY / "news_coverage.csv"
GOLD_EVENT_COVERAGE = GOLD_QUALITY / "sanctions_event_coverage.csv"
GOLD_EVENT_STUDY_COVERAGE = GOLD_QUALITY / "event_study_coverage.csv"

# Published, tracked evaluation outputs (written only by run_evaluation.py).
RESULTS = ROOT / "results"

# --------------------------------------------------------------------------
# Analysis period and prices
# --------------------------------------------------------------------------
ANALYSIS = SETTINGS["analysis"]
START = str(ANALYSIS["start"])
END = str(ANALYSIS["end"])
PRICE_BUFFER_DAYS = int(ANALYSIS.get("price_history_days", 260))
FORWARD_BUFFER_DAYS = int(ANALYSIS.get("price_forward_days", 20))
MIN_PRICE_COVERAGE = float(ANALYSIS.get("min_price_coverage", 0.95))
MIN_PRICE_OBSERVATIONS = int(ANALYSIS.get("min_price_observations", 60))
PRICE_START = (date.fromisoformat(START) - timedelta(days=PRICE_BUFFER_DAYS)).isoformat()
PRICE_END = (date.fromisoformat(END) + timedelta(days=FORWARD_BUFFER_DAYS)).isoformat()

# Keys are stable analytical identifiers (for example ``BRENT``).  Yahoo
# symbols are deliberately kept in the YAML mapping so a supplier symbol never
# leaks into model columns or notebooks.
INSTRUMENTS: dict[str, dict] = SETTINGS["instruments"]
ASSETS: dict[str, list[str]] = {}
for _asset, _details in INSTRUMENTS.items():
    ASSETS.setdefault(str(_details["group"]), []).append(_asset)

BENCHMARKS = list(SETTINGS["benchmarks"])
YAHOO_SYMBOLS = {
    **{name: str(details["yahoo"]) for name, details in INSTRUMENTS.items()},
    **{name: str(symbol) for name, symbol in SETTINGS["benchmarks"].items()},
}
YAHOO_TO_CANONICAL = {symbol: name for name, symbol in YAHOO_SYMBOLS.items()}
BENCHMARK_FOR = {"default": "SPY"}
for _asset, _details in INSTRUMENTS.items():
    BENCHMARK_FOR[_asset] = _details.get("benchmark")


def yahoo_symbol(name: str) -> str:
    """Return the Yahoo Finance identifier for a canonical column name."""
    return YAHOO_SYMBOLS.get(name, name)


def canonical_symbol(name: str) -> str:
    """Return the canonical column name for a Yahoo identifier, if configured."""
    return YAHOO_TO_CANONICAL.get(name, name)


# --------------------------------------------------------------------------
# GDELT news collection (mirrors DM&ML_Prueba1_un_mes.ipynb)
# --------------------------------------------------------------------------
NEWS = SETTINGS["news"]
NEWS_TIMEZONE = str(NEWS.get("timezone", "America/New_York"))
NEWS_MARKET_CLOSE = str(NEWS.get("market_close", "16:00"))
NEWS_EUROPE_TIMEZONE = str(NEWS.get("europe_timezone", "Europe/Berlin"))
NEWS_EUROPE_MARKET_CLOSE = str(NEWS.get("europe_market_close", "17:30"))
NEWS_MIN_WORD_COUNT = int(NEWS.get("min_word_count", 100))
NEWS_COVERAGE_GAP_MIN_DAYS = int(NEWS.get("coverage_gap_min_days", 3))
NEWS_COVERAGE_NEAR_ZERO_MAX_ARTICLES = int(NEWS.get("coverage_near_zero_max_articles", 4))
NEWS_SOURCES = [str(source).lower() for source in NEWS.get("sources", [])]
NEWS_THEMES = [str(theme) for theme in NEWS.get("themes", [])]
NEWS_ASSET_TOPICS = {
    str(asset): tuple(str(topic) for topic in topics)
    for asset, topics in (NEWS.get("asset_topics", {}) or {}).items()
}

SANCTIONS = SETTINGS.get("sanctions", {}) or {}
SANCTIONS_ASSET_SECTORS = {
    str(asset): tuple(str(sector) for sector in sectors)
    for asset, sectors in (SANCTIONS.get("asset_sectors", {}) or {}).items()
}


def validate_asset_mappings(instruments, asset_topics, asset_sectors) -> None:
    """Fail loudly when an instrument lacks its news topics or sanctions sectors.

    Without topics an asset has no sector-news stream, and without sectors it
    receives no targeted sanctions features.  Either gap would otherwise reach
    the models silently, so a new instrument must be mapped in both sections.
    """
    problems = []
    for section, mapping in (("news.asset_topics", asset_topics), ("sanctions.asset_sectors", asset_sectors)):
        missing = [str(asset) for asset in instruments if not mapping.get(str(asset))]
        if missing:
            problems.append(f"{section} has no entry for: {', '.join(missing)}")
    if problems:
        raise ValueError(
            "config/config.yaml: every instrument needs a non-empty mapping. " + "; ".join(problems) + "."
        )


validate_asset_mappings(INSTRUMENTS, NEWS_ASSET_TOPICS, SANCTIONS_ASSET_SECTORS)

# --------------------------------------------------------------------------
# Event study
# --------------------------------------------------------------------------
EST_WINDOW = (-120, -20)
MIN_EST_OBS = 60
CAR_WINDOWS = [(-1, 0), (0, 1), (0, 5)]
AFTER_CLOSE = {"OFAC": False, "EU": False}

# --------------------------------------------------------------------------
# Which sanctions events count as relevant
# --------------------------------------------------------------------------
RELEVANT_PROGRAMS = ["Russia", "Belarus"]
RELEVANT_CATEGORY_SLUGS = {"sanctions-list-updates", "general-licenses", "regulations-and-guidance"}

PROGRAM_NAMES = ["Russia", "Belarus", "Iran", "Venezuela", "North Korea", "Cuba", "Syria", "China",
                 "Counter Terrorism", "Counter Narcotics"]
TAG_PREFIX_TO_PROGRAM = {"RUSSIA": "Russia", "UKRAINE": "Russia", "BELARUS": "Belarus", "IRAN": "Iran",
                         "VENEZUELA": "Venezuela", "DPRK": "North Korea", "CUBA": "Cuba", "SYRIA": "Syria"}

SECTOR_KEYWORDS = {
    "energy": ["oil", "gas", "petroleum", "lng", "energy", "refiner*", "crude", "tanker*", "shadow fleet",
               "lukoil", "rosneft", "gazprom", "coal", "pipeline*"],
    "defence": ["defense", "defence", "military", "arms", "weapon*", "missile*", "drone*", "uav*", "munition*"],
    "finance": ["bank*", "swift", "central bank", "financial", "credit", "securities"],
    "grain": ["wheat", "grain*", "agricultur*", "fertili*"],
    "metals": ["steel", "iron", "nickel", "aluminum", "aluminium"],
}

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
LAGS = 5
HORIZONS = [1, 5]

# --------------------------------------------------------------------------
# Web scraping etiquette
# --------------------------------------------------------------------------
USER_AGENT = "UniversityResearchProject/0.1 (student project; contact: claudia.barco.nunez@hof-university.de)"
REQUEST_DELAY_SECONDS = 1.0
