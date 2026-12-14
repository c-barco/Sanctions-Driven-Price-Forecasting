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

## Pipeline

The runnable pipeline and its data contract are documented in
[`sanctions_forecasting/PIPELINE.md`](sanctions_forecasting/PIPELINE.md). The
analysis dates, configured instrument universe, Yahoo symbols, and GDELT
filters are configured in [`config/config.yaml`](config/config.yaml).

Data use a bronze/silver/gold layout under `data/`: source-shaped Yahoo,
GDELT, and web inputs in bronze; cleaned prices, articles, and sanctions tables
in silver; and daily news features, model panels, quality checks, event studies,
and model outputs in gold.

The tracked `data/manual/Data_news.parquet` is an already-cleaned article-level
GDELT input. The pipeline uses it automatically when no raw CSV export is
available in `data/bronze/news/gdelt/`.

GDELT `V2Tone` is the official news-sentiment feature set. The active
walk-forward suite is B0 (naive), B1 (price only), M1 (price + GDELT), M2
(price + sanctions), M3 (price + GDELT + sanctions), and M4 (price +
sanctions + sanctions intensity: severity, entity counts, trade measures).
To separate sanctions from the war news that triggers them, it also runs W1
(price + war news) and M5-M9 (sanctions with war news held fixed, residualized,
or split into scheduled vs surprise events); `results/separation.csv` shows how
much of the sanctions gain survives. See
[`PIPELINE.md`](sanctions_forecasting/PIPELINE.md#separating-sanctions-from-war-news).

The latest reproducible diagnostic run and its limitations are summarised in
[`reports/RESULTS.md`](reports/RESULTS.md).

## Sprint status
- [x] Literature and dataset review
- [x] Ingest and aggregate GDELT news, including `Data_news.parquet`
- [x] Download prices, compute returns, and run baseline ablations
- [x] Add price/news/event coverage audits and offline tests
- [ ] Complete and review the EU event calendar through the study end date
- [x] Remove unusable `TTF_GAS` from the active price universe
- [ ] Upgrade the single-split evaluation before drawing research conclusions

## License
MIT
