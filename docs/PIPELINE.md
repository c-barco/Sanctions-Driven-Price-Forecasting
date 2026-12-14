# Sanctions, news, and price pipeline

The pipeline tests whether GDELT news and OFAC/EU sanctions improve short-horizon forecasts for the retained defence and commodity instruments. It uses a bronze/silver/gold layout so source material, cleaning rules, and model-ready data are not mixed together.

![Architecture](img/architecture.png)

## Configure the analysis first

Edit [`config/config.yaml`](../config/config.yaml) before downloading anything.

- `analysis.start` and `analysis.end` are the dates to analyse.
- `price_history_days` and `price_forward_days` add the history required for event-study estimation, lagged features, and forward targets.
- `min_price_coverage` and `min_price_observations` are hard quality gates. A configured asset that fails either threshold stops the normal run instead of quietly disappearing from the results.
- `instruments` is the full current price universe. Its keys are the stable names used in datasets; `yahoo` is the Yahoo Finance symbol.
- `benchmarks` and the per-instrument `benchmark` select the event-study market benchmark.
- `news` holds the exact GDELT source, theme, timing, and quality filters.

The current universe intentionally replaces the old broad basket:

| Group | Dataset column | Yahoo Finance symbol |
|---|---|---|
| Defence | `LMT`, `RTX`, `NOC`, `ITA` | same as column |
| Defence | `RHM` | `RHM.DE` |
| Commodity | `BRENT` | `BZ=F` |
| Commodity | `WHEAT` | `ZW=F` |

The price downloader writes only this configured seven-instrument universe and its required benchmarks. Symbols from the previous basket are no longer consumed by the pipeline.

## Data layers

All pipeline data live at the repository root in `data/`.

| Layer | Purpose | Main outputs |
|---|---|---|
| Bronze/manual | Source-shaped, reproducible inputs; no modelling transformations | `bronze/prices/yahoo_adjusted_close.csv`, `bronze/news/gdelt/*.csv`, `manual/Data_news.parquet`, `bronze/web/` |
| Silver | Validated and standardised tables | `silver/prices/prices_clean.csv`, `silver/prices/returns.csv`, `silver/news/gdelt_articles.csv`, `silver/sanctions/` |
| Gold | Analysis-ready features, event studies and quality checks | `gold/news/news_daily.csv`, `gold/features/`, `gold/event_study/`, `gold/quality/` |
| Staging | Generated files awaiting human review (gitignored) | `staging/eu_events_candidates.csv`, notebook scratch output |
| `results/` (repo root) | Published, tracked copy of the walk-forward evaluation, the event-study summary and the DL-017 follow-ups | written only by `scripts/run_evaluation.py` and `scripts/run_followups.py` |

`data/manual/eu_events_manual.csv` is a curated source input, rather than a derived layer. It remains editable by hand and is combined with the scraped Council material in the silver sanctions table. The pipeline never writes to `data/manual/`; only `update_eu_calendar.py --merge-reviewed` changes the calendar, and only with rows a reviewer marked `approved`.

Every path is defined once in `sanctions_forecasting/config.py`. `config.ROOT` is the folder that contains `config/config.yaml` (override with the `SANCTIONS_FORECASTING_ROOT` environment variable).

`data/manual/Data_news.parquet` is a tracked, already-cleaned article-level GDELT table. When `data/bronze/news/gdelt/` has no raw CSV export, the pipeline uses this Parquet table automatically. It covers March 2022 onward and lacks the stored `POLITICAL_TURMOIL` flag, so that unmeasured theme is omitted rather than manufactured as zero.

## What has been completed

- The analysis period, retained seven-instrument universe, Yahoo symbols, benchmarks, and GDELT filters are now configured in one place: `config/config.yaml`.
- The former broad stock basket was removed from the active pipeline. Price downloads retain only the configured instruments and benchmarks.
- Data are organised as bronze (source inputs), silver (cleaned tables), and gold (news features, model panels, audits, and results).
- The GDELT transformations from the DM&ML notebook are now reproducible Python code: source/theme filtering, URL de-duplication, tone parsing, New York-time conversion, and a no-look-ahead market-close rule.
- The pre-cleaned `Data_news.parquet` input is supported directly, using the same source, word-count, URL de-duplication, and market-close rules as a raw GDELT export.
- Price, news, and sanctions coverage audits are written to `data/gold/quality/`; missing designation counts and sustained GDELT coverage gaps are no longer treated as zero.

## Next steps

1. **Keep the EU calendar reviewed.** It now covers 23 February 2022 to 15 October 2026 (95 releases, 94 included). `sanctions_event_coverage.csv` exposes authority-level gaps. Generate review candidates with `update_eu_calendar.py`, then explicitly merge approved rows. For a detail-rich OFAC calendar, refresh with `--deep`.

2. **Inspect the combined feature panel.** Check `data/gold/quality/news_coverage.csv` and `data/gold/features/market_news_sanctions_panel.csv`. It combines return lags with GDELT tone, news volume/theme features, and aligned OFAC/EU sanctions variables. Check that after-close and weekend news are assigned to the next trading session.

3. **Read the walk-forward evidence, not a single split.** `results/metrics.csv` and `results/significance.csv` compare the Ridge (B/M), gradient-boosting (G) and ARIMA (A) families over expanding folds with Holm-adjusted tests; see `reports/RESULTS.md`. Evaluate the reserved final hold-out (`--final`) only once, after the model set is frozen.

4. **Interpret and stress-test the findings.** Compare the model results with the CAR results in `data/gold/event_study/`. Then rerun sensitivity checks with alternative analysis windows, lag lengths, and `AFTER_CLOSE` settings. Record whether the sanctions-plus-news model improves consistently rather than only for one period or asset group.

## Run it

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt   # installs this package (editable) with pinned versions

# Obtain the entire buffered price range implied by config/config.yaml.
python scripts/download_prices.py

# Build silver and gold data (prices, news, sanctions, event study, feature panel).
python scripts/run_pipeline.py

# Walk-forward model evaluation; writes the published copy in results/.
python scripts/run_evaluation.py

# Pre-registered follow-ups (DL-017): volatility forecasts and targeted event study.
python scripts/run_followups.py

# Offline checks.
python -m pytest -q
```

The normal run stops if a configured price series fails the coverage gate or if
there is no usable news input. This is intentional: it prevents a partial
research run from being labelled complete. `--allow-incomplete-prices` remains
available only for a future, explicitly documented diagnostic exclusion.

`download_prices.py --start YYYY-MM-DD --end YYYY-MM-DD` overrides the requested price dates for a one-off refresh. Its `--tickers` option accepts the configured dataset-column names (for example `BRENT`, not `BZ=F`). A supplied end date is inclusive.

Useful pipeline modes:

```bash
python scripts/run_pipeline.py --deep
python scripts/run_pipeline.py --skip-ofac
python scripts/run_pipeline.py --use-saved-events
python scripts/run_pipeline.py --refresh-prices
python scripts/run_pipeline.py --refresh-news
python scripts/run_pipeline.py --refresh-web
python scripts/run_pipeline.py --allow-no-news
python scripts/run_pipeline.py --allow-incomplete-prices
python scripts/run_pipeline.py --offline   # no network: cached bronze only
```

Before the first OFAC/Council scrape, replace the placeholder contact address in `sanctions_forecasting/config.py`'s `USER_AGENT`.

## EU calendar review workflow

The EU calendar is deliberately curated, not auto-approved. Use the separate
script to discover dated Russia/Belarus candidates from the official Council
sanctions listing and cache the listing HTML in bronze:

```bash
python scripts/update_eu_calendar.py --start 2022-01-01 --end 2026-10-28
```

It writes `data/staging/eu_events_candidates.csv` (never `data/manual/`) and refuses to
overwrite an existing candidate file unless you pass `--append` or `--force`. Every candidate has `include=0` and
`review_status=needs_review` for every candidate. Review the dates, source URLs,
direction, programme, sector tags, designation count, and inclusion choice.
Copy or rename the reviewed file, mark only verified rows `approved`, then merge
them explicitly:

```bash
python scripts/update_eu_calendar.py --merge-reviewed data/manual/eu_events_candidates_reviewed.csv
```

The merge preserves existing curated rows and rejects approved entries without
a valid date and official source URL. Duplicate checks compare URLs without
case or trailing-slash differences. If the reviewed file has review decisions
but none is `approved`, the merge stops with an error instead of silently
adding nothing. Discovery never modifies the manual calendar.

If the Council returns HTTP 403 for automated requests, the script exits
without creating or changing any calendar file. Save one of the official
Council timelines in your browser, then use it offline instead:

```bash
python scripts/update_eu_calendar.py --input-html path/to/russia-timeline.html --program Russia
python scripts/update_eu_calendar.py --input-html path/to/belarus-timeline.html --program Belarus --append
```

Useful official pages are the [Russia sanctions timeline](https://www.consilium.europa.eu/en/policies/sanctions-against-russia/timeline-sanctions-against-russia/) and the [Belarus sanctions timeline](https://www.consilium.europa.eu/en/policies/sanctions-against-belarus/timeline-eu-sanctions-against-belarus/). Browser-saved HTML is only a discovery input; every candidate still requires review before merging.

## Sanctions event attributes

Every event in `data/silver/sanctions/sanctions_events.csv` carries derived
attributes next to the original flags (`events.add_attributes`):

| Column | Meaning | How it is set |
|---|---|---|
| `legal_basis` | OFAC Executive Orders, General Licenses and Directives cited on the action page | OFAC snapshot; EU blank for now |
| `eu_package_no` | EU package/round number | parsed from the Council title |
| `measure_types` | `asset_freeze`, `delisting`, `licence`, `directive`, `determination`, `import_ban`, `export_ban`, `price_cap`, `investment_ban`, `services_ban`, `sovereign_debt`, `central_bank`, `shipping`, `swift` (EU only) | OFAC: title flags + action-page text; EU: title and review notes |
| `action` | `new`, `ease`, `mixed`, `extend`, `other` | tightening/easing flags; renewal wording |
| `severity` | 1 minor, 2 sectoral/medium, 3 major | OFAC: 3 if >=100 SDN additions or a price-cap action, 2 if >=20 additions or a directive/determination/regulation; EU: 3 for an economic package, 2 for other economic measures or >=50 listings |
| `anticipated` | 1 if pre-announced or leaked | hand-entered only |
| `effective_date` | entry into force / OJ date | EU `ojl_date`, otherwise hand-entered |
| `linked_assets` | assets whose `config.yaml` sanctions sectors match `sector_tags` | derived |

When the two authorities are combined, sector tags are mapped onto one
vocabulary (`defense`, `aerospace`, `military` to `defence`; `agriculture`,
`food` to `grain`; `oil`, `gas` to `energy`) so the event study and the
asset filters see one label per sector. Blank EU `n_designated` values are
filled from counts stated in the Council title ("69 individuals and 47
entities"); titles without a count stay blank.

Override any derived cell in `data/manual/sanctions_event_attributes.csv`
(keyed by `url`; blank cells keep the derived value).

OFAC actions come from `data/manual/ofac_actions.csv`, a snapshot of the 278
Russia/Belarus-relevant Recent Actions from 20 January 2022 to 21 October 2026
with SDN added/removed counts split into individuals, entities and vessels.
Titles drop the leading "Issuance of". `scrape_ofac(..., refresh=True)`
ignores the snapshot and scrapes live.

The panel adds intensity features for targeted tightening events
(`ev_severity_5d`, `ev_severity_20d`, `ev_major_20d`, `ev_days_since_major`,
`ev_log_designated_5d`, `ev_trade_measure_5d`). They feed the walk-forward M4 model in
`evaluate.py` (price + sanctions + intensity, tested against B1 like M1-M3).
M2 and M3 keep the original sanctions features.

## GDELT news inputs

The preferred source is the tracked prepared input:

```
data/manual/Data_news.parquet
```

It is an article-level, already-cleaned GDELT dataset. It is loaded directly,
then the pipeline reapplies the configured source whitelist, minimum word
count, URL de-duplication, and New York market-close rule. Installing from the
root `requirements.txt` installs `pyarrow`, which is required to read it.

Raw exports remain supported. [`notebooks/02_gdelt_pilot_2022_03.ipynb`](../notebooks/02_gdelt_pilot_2022_03.ipynb) documents the source whitelist and theme filters used for the BigQuery export from `gdelt-bq.gdeltv2.gkg_partitioned`; the SQL text itself is not stored in this repository, nor is the CSV-to-Parquet step that produced `Data_news.parquet`. Place the **unmodified CSV export(s)** in:

```
data/bronze/news/gdelt/
```

When raw CSVs are present they take precedence over the Parquet fallback. The
pipeline stores a fingerprint of the news inputs and settings next to the gold
news table and rebuilds silver and gold news automatically when either
changes; `--refresh-news` forces a rebuild. You can
also pass a CSV, Parquet file, or directory through `--news-input`.

Each export must contain the GDELT fields used by the notebook: `GKGRECORDID`, `DATE`, `SourceCommonName`, `DocumentIdentifier`, `V2Themes`, `V2Tone`, and `TranslationInfo`. The pipeline then performs the notebook's transformations in code:

1. Parse `V2Tone` into numeric tone components.
2. Parse the GDELT `DATE` timestamp as UTC and convert it to New York time.
3. De-duplicate articles by `DocumentIdentifier`, retain articles with at least 100 words, and apply the configured source whitelist and theme flags.
4. Treat news after the configured New York market close as available on the next session; weekend/holiday material is rolled to the next asset trading day when building the feature panel.
5. Write cleaned articles to silver and daily GDELT counts, theme coverage, and V2Tone features to gold.

This replaces the old requirement to manually create `sentiment_daily.csv`. The daily `sentiment` compatibility column is derived from GDELT tone, so the forecasting models receive explicit GDELT features as well as the historical sentiment-compatible feature. The prepared Parquet does not retain the raw `V2Themes` string or the `POLITICAL_TURMOIL` flag; that theme is omitted from its output rather than imputed.

The daily aggregation expands the observed date range to calendar days. A run
of at least three days with at most four eligible articles is a source-coverage
gap, not a zero-news signal. Those rows set `news_coverage_masked=true` and
their V2Tone/count fields to `NaN`. The trading-day panel carries that mask
forward, including the 2025-06-15 through 2025-07-01 gap. The thresholds are
explicit in `config/config.yaml`.

## Walk-forward evaluation

`run_evaluation.py` evaluates three model families. Each family has a
price-only member and a member with GDELT V2Tone and sanctions, so each one
answers the research question on its own:

| Family | Price only | + news / sanctions |
|---|---|---|
| Ridge regression + logistic direction | B1 | M1 (+ GDELT), M2 (+ sanctions), M3 (+ both), M4 (+ sanctions and sanctions intensity) |
| Histogram gradient boosting | G1 | G3 (+ both, same features as M3) |
| ARIMA on daily returns | A1 (ARIMA) | A3 (ARIMAX with news and sanctions as exogenous regressors) |

B0 (zero return, majority direction) is the shared naive benchmark. There is
no external Loughran--McDonald input. All models use the same expanding-window
folds, the same embargo, the same eligible rows and the same metrics.
`--models` runs a subset (for example `--models B0 B1 M3`) on exactly the rows
of the full run.

- **Gradient boosting.** scikit-learn `HistGradientBoostingRegressor` and
  `...Classifier` with fixed, conservative settings (depth 3, 40-row leaves,
  150 iterations at learning rate 0.05, L2 = 1). Early stopping is off,
  because its validation split is random rather than chronological.
- **ARIMA / ARIMAX.** `statsmodels` SARIMAX on percent returns with a constant
  (d = 0, because returns are stationary). The (p, q) order, each in 0..2, is
  chosen by AIC once per asset on the first training window and then kept
  fixed; A3 uses A1's order, so the two models are nested. Parameters are
  re-estimated on each fold's training rows and then held fixed while the
  Kalman filter runs through the embargo and test rows. A forecast from
  origin *t* therefore uses only returns up to *t* and the regressors known at
  *t*. ARIMAX takes a compact subset of the M3 predictors (sector tone, its
  5-day surprise, sector share, and the decayed tightening and easing counts),
  because unpenalised maximum likelihood cannot handle the full, collinear M3
  set. The 5-day forecast compounds the 1..5-step daily forecasts, holding the
  regressors at their origin values.

- **Forecast origin.** A forecast is made at the close of session *t* for the
  return from *t* to *t+h*. Features are what is known at that close: returns
  up to and including *t* (`ret_lag0`...), news assigned to session *t* (already
  shifted past the market close), and sanctions dated up to *t-1*, because
  release times are not observed. Rows whose news is masked as a coverage gap
  are excluded rather than imputed as zero.
- **Folds.** 504 initial training dates, 21 test dates per fold, a 5-date
  embargo, and the last 63 dates reserved as a final hold-out that is used only
  with `--final`. Training rows whose *h*-session target ends on or after the
  test start are purged. Ridge's inner `TimeSeriesSplit` has a gap of *h-1*.
- **Inference.** Each candidate is tested against the price-only model of its
  own family (B0, M1, M2, M3, M4 vs B1; G3 vs G1; A3 vs A1) with Diebold--Mariano
  (HAC, Harvey correction). Clark--West is added for the nested linear pairs
  (M1, M2, M3, M4, A3), and exact McNemar only for *h* = 1, because overlapping
  5-session targets break its independence assumption. Holm's correction runs
  over the whole grid of tests in a split.
- **Sanctions intensity (M4).** Severity (1-3), major-event counts, log
  designated entities and trade-measure counts over 5/20 sessions, derived per
  event from `data/manual/ofac_actions.csv`, the EU calendar and the overrides
  in `data/manual/sanctions_event_attributes.csv`. Like the other sanctions
  features they are lagged one session.
- **Leakage checks.** Shuffled-label and shuffled-feature runs must stay within
  three binomial standard errors (using effective sample size *n/h*) of the
  majority-class rate.
- **Event study.** `run_pipeline.py` writes the event study to gold;
  `run_evaluation.py` copies its summary to `results/event_study.csv` and the
  robustness variant (severity-3 windows excluded from estimation) to
  `results/event_study_excl_major.csv`. `run_evaluation.py --event-study-only`
  re-exports just these two files. Normal returns use the fixed window of
  sessions -120 to -21; `data/gold/quality/event_study_coverage.csv` shows
  how many events per asset and year received a CAR, and the pipeline warns
  if an asset loses more than 10%.
- **Follow-up tests (DL-017).** `run_followups.py` forecasts realised variance
  with a HAR model with and without news/sanctions (same folds as above; QLIKE
  loss; Diebold-Mariano pooled by sector, Holm) and re-tests the event study on
  severity-3 and sector-linked releases, pooled by sector. Volatility forecasts
  go to `data/gold/models/volatility_predictions.csv`, the targeted CARs to
  `data/gold/event_study/`, and the summary tables to `results/`.

```powershell
python scripts/run_evaluation.py
```

## Pipeline flow

| Step | Input layer | Module | Output layer |
|---|---|---|---|
| 1. Download prices | Configuration → bronze | `cli/download_prices.py`, `prices.py` | bronze adjusted-close cache only |
| 2. Validate prices | bronze prices | `cli/run_pipeline.py`, `prices.py` | silver clean prices/returns, gold price audit |
| 3. Clean and aggregate GDELT news | bronze/manual news | `news.py`, `features_models.py` | silver articles, gold daily news features |
| 4. Collect sanctions | manual + bronze web cache | `sanctions_ofac.py`, `sanctions_eu.py`, `events.py` | bronze web cache, silver sanctions tables |
| 5. Align events and run event study | silver prices/sanctions | `events.py`, `event_study.py` | gold event-study tables |
| 6. Build forecasting panel | silver/gold inputs | `features_models.py` | gold feature panel |
| 7. Walk-forward evaluation | gold panel + event-study summary | `cli/run_evaluation.py`, `evaluate.py` | `results/` (published copy) |
| 8. Follow-up tests (DL-017) | gold panel, gold CARs, silver events | `cli/run_followups.py`, `volatility.py`, `targeted_event_study.py` | gold `models/`, `event_study/`; `results/` |
| 9. Iterations (DL-018 to DL-021) | gold panel, silver events, bronze GPR | `cli/run_iterations.py`, `experiments.py`, `iteration_features.py`, `gpr.py` | gold `models/iterations/`; `results/iterations/` |
| 10. Reaction tests (DL-023) | silver prices/events, gold news, gold volatility forecasts | `cli/run_reactions.py`, `reactions.py` | gold `event_study/reactions_*`; `results/reactions/` |

Module paths are relative to `sanctions_forecasting/`.

## Add a pipeline image

Save the image in `reports/figures/`, for example
`reports/figures/pipeline_overview.png`. Add this Markdown where you want the
image to appear:

```markdown
![Bronze, silver, and gold pipeline](../reports/figures/pipeline_overview.png)
```

The `../` is needed because this guide is inside `docs/`.
Use a relative path so the image renders locally and on GitHub. If you need a
fixed display width, Markdown also permits HTML:

```html
<img src="../reports/figures/pipeline_overview.png" alt="Bronze, silver, and gold pipeline" width="900">
```

## Reproducibility notes

- Bronze files should be retained between runs. Refreshing an upstream source is explicit (`--refresh-prices` or `--refresh-web`).
- Price and GDELT raw files can be large and are ignored by Git. Keep a record of the BigQuery query period and export date with the project submission.
- GDELT's `DATE` is a processing timestamp, not necessarily the original publication time. The close-time rule is therefore conservative, but still cannot prove intraday publication availability.
- OFAC pages show dates but not reliable timestamps. Set `AFTER_CLOSE` in `config.py` if a sensitivity analysis should move an authority's events to the following trading day. The forecasting models already lag sanctions one session regardless.
- `--offline` runs with no network access: prices and web pages must already be cached in bronze, and a missing cache entry raises an error instead of downloading.
- `download_prices.py` writes only the bronze price cache; when Yahoo revises adjusted closes, older cached history is rescaled to the fresh vintage before merging.
