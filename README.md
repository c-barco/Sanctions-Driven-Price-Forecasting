# Sanctions-Driven-Price-Forecasting

A Python-based project exploring the impact of financial news sentiment and economic sanctions on short-term forecasts of commodity prices and defence-stock returns.

**Research question:** Do daily news sentiment and sanctions announcements (OFAC, EU) improve next-day and next-week forecasts of defence-stock returns and commodity prices. If so, how much?

**Team:** Aranza Itzel Morales Zurita · Claudia Citlali Barco Núñez · Bozhena Pushkar.
**Method:** CRISP-DM, Python

## Data sources and references

| Source | Type | Use in project | Link | Status |
|---|---|---|---|---|
| GDELT | News data | Global news events and tone | [Project site](https://docs.gdeltcloud.com/features/event-coding) | Reviewed |
| OFAC Recent Actions | Sanctions data | US sanction announcement dates | [Treasury](https://ofac.treasury.gov/recent-actions) | Reviewed |
| EU Sanctions Map | Sanctions data | EU sanction announcements | [sanctionsmap.eu](https://www.sanctionsmap.eu/) | Reviewed |
| yfinance | Price data | Defence stocks, ETFs, commodity futures | [GitHub](https://github.com/ranaroussi/yfinance) | Reviewed |
| FNSPID | Dataset and code | Reference news and price dataset, scraper | [Overview](https://github.com/Zdong104/FNSPID_Financial_News_Dataset) · [Paper](https://arxiv.org/abs/2402.06698) | Reviewed |
| Global Sanctions Data Base | Dataset | Historical context on sanctions | [GSDB](https://globalsanctionsdatabase.com/) | Reviewed |

## Quick start

One supported setup: a single virtual environment at the repository root
(`./.venv`, Python 3.14) with the pinned install.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt      # this package, editable, with pinned versions

python scripts/download_prices.py    # bronze price cache (network)
python scripts/run_pipeline.py       # silver + gold; add --offline to use only cached bronze data
python scripts/run_evaluation.py     # walk-forward evaluation -> results/
python scripts/run_followups.py      # pre-registered volatility + targeted event study (DL-017) -> results/
python scripts/download_gpr.py       # Geopolitical Risk index -> data/bronze/gpr/ (network)
python scripts/run_iterations.py --iteration 3   # iterative evaluation, 3..6 (reports/ITERATIONS.md)
python scripts/fetch_sanction_documents.py       # press releases of unlinked releases -> data/bronze/web/documents/ (network)
python scripts/review_sector_tags.py --build     # proposed sector tags -> data/staging/ for human review (DL-022)
python scripts/run_reactions.py      # volatility, news and tail reactions to releases (DL-023) -> results/reactions/
python -m pytest -q                  # offline tests
```

## Repository layout

```
sanctions_forecasting/   importable package; CLIs in sanctions_forecasting/cli/
scripts/                 entry points: run_pipeline, run_evaluation, run_followups, download_prices, update_eu_calendar, plot_current_state
tests/                   offline test suite
config/config.yaml       analysis window, instruments, GDELT filters
data/                    bronze / silver / gold (rebuilt, gitignored), manual (curated, tracked), staging (review, gitignored)
results/                 published copy of the evaluation outputs (tracked)
reports/                 RESULTS.md
docs/                    PIPELINE.md, decision_log.md, img/
notebooks/               exploratory and provenance notebooks
_archive/                superseded files kept for reference
```

## Pipeline

The runnable pipeline and its data contract are documented in
[`docs/PIPELINE.md`](docs/PIPELINE.md). The
analysis dates, configured instrument universe, Yahoo symbols, and GDELT
filters are configured in [`config/config.yaml`](config/config.yaml).

Data use a bronze/silver/gold layout under `data/`: source-shaped Yahoo,
GDELT, and web inputs in bronze; cleaned prices, articles, and sanctions tables
in silver; and daily news features, the model panel, quality checks and event
studies in gold. `results/` holds the published evaluation outputs.

The tracked `data/manual/Data_news.parquet` is an already-cleaned article-level
GDELT input. The pipeline uses it automatically when no raw CSV export is
available in `data/bronze/news/gdelt/`.

GDELT `V2Tone` is the official news-sentiment feature set. The active
walk-forward suite is B0 (naive), B1 (price only), M1 (price + GDELT), M2
(price + sanctions), M3 (price + GDELT + sanctions), and M4 (price +
sanctions + sanctions intensity: severity, entity counts, trade measures), all
Ridge-based, plus two more families that each pair a price-only model with a
news + sanctions model: gradient boosting (G1 vs G3) and ARIMA vs ARIMAX
(A1 vs A3).

The latest reproducible run and its limitations are summarised in
[`reports/RESULTS.md`](reports/RESULTS.md).

## Sprint status
- [x] Literature and dataset review
- [x] Ingest and aggregate GDELT news, including `Data_news.parquet`
- [x] Download prices, compute returns, and run baseline ablations
- [x] Add price/news/event coverage audits and offline tests
- [x] Complete and review the EU event calendar through the study end date
- [x] Remove unusable `TTF_GAS` from the active price universe
- [x] Replace the single-split evaluation with walk-forward validation and multiple-testing control

## License
MIT
