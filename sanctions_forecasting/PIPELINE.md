# Sanctions, news, and price pipeline

The pipeline tests whether GDELT news and OFAC/EU sanctions improve short-horizon forecasts for the retained defence and commodity instruments. It uses a bronze/silver/gold layout so source material, cleaning rules, and model-ready data are not mixed together.

![Architecture](../reports/figures/checks/architecture.png)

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
| Gold | Analysis-ready features, quality checks, and results | `gold/news/news_daily.csv`, `gold/features/`, `gold/event_study/`, `gold/models/`, `gold/quality/` |

`data/manual/eu_events_manual.csv` is a curated source input, rather than a derived layer. It remains editable by hand and is combined with the scraped Council material in the silver sanctions table.

`data/manual/Data_news.parquet` is a tracked, already-cleaned article-level GDELT table. When `data/bronze/news/gdelt/` has no raw CSV export, the pipeline uses this Parquet table automatically. It covers March 2022 onward and lacks the stored `POLITICAL_TURMOIL` flag, so that unmeasured theme is omitted rather than manufactured as zero.

## What has been completed

- The analysis period, retained seven-instrument universe, Yahoo symbols, benchmarks, and GDELT filters are now configured in one place: `config/config.yaml`.
- The former broad stock basket was removed from the active pipeline. Price downloads retain only the configured instruments and benchmarks.
- Data are organised as bronze (source inputs), silver (cleaned tables), and gold (news features, model panels, audits, and results).
- The GDELT transformations from the DM&ML notebook are now reproducible Python code: source/theme filtering, URL de-duplication, tone parsing, New York-time conversion, and a no-look-ahead market-close rule.
- The pre-cleaned `Data_news.parquet` input is supported directly, using the same source, word-count, URL de-duplication, and market-close rules as a raw GDELT export.
- Price, news, and sanctions coverage audits are written to `data/gold/quality/`; missing designation counts and sustained GDELT coverage gaps are no longer treated as zero.

## Next steps

1. **Repair the remaining external-data gap.** Complete and review the EU calendar through the analysis end date; `sanctions_event_coverage.csv` exposes the current authority-level gaps. Generate safe review candidates with `update_eu_calendar.py`, then explicitly merge approved rows. For a detail-rich OFAC calendar, refresh with `--deep`.

2. **Inspect the combined feature panel.** Check `data/gold/quality/news_coverage.csv` and `data/gold/features/market_news_sanctions_panel.csv`. It combines return lags with GDELT tone, news volume/theme features, and aligned OFAC/EU sanctions variables. Check that after-close and weekend news are assigned to the next trading session.

3. **Make the evidence more robust.** Compare the chronological GDELT-V2Tone ablations in `data/gold/models/ablation_results.csv`: `price_only`, `price+sanctions`, `price+gdelt_news`, and `price+gdelt_news+sanctions`. Add rolling-origin, asset-aware validation and uncertainty tests before claiming predictive improvement.

4. **Interpret and stress-test the findings.** Compare the model results with the CAR results in `data/gold/event_study/`. Then rerun sensitivity checks with alternative analysis windows, lag lengths, and `AFTER_CLOSE` settings. Record whether the sanctions-plus-news model improves consistently rather than only for one period or asset group.

## Run it

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Obtain the entire buffered price range implied by config/config.yaml.
python sanctions_forecasting/download_prices.py

# Build silver/gold data and models using the configured analysis dates.
python sanctions_forecasting/run_pipeline.py

# Offline checks.
python -m pytest sanctions_forecasting/tests -q
```

The normal run stops if a configured price series fails the coverage gate or if
there is no usable news input. This is intentional: it prevents a partial
research run from being labelled complete. `--allow-incomplete-prices` remains
available only for a future, explicitly documented diagnostic exclusion.

`download_prices.py --start YYYY-MM-DD --end YYYY-MM-DD` overrides the requested price dates for a one-off refresh. Its `--tickers` option accepts the configured dataset-column names (for example `BRENT`, not `BZ=F`). A supplied end date is inclusive.

Useful pipeline modes:

```bash
python sanctions_forecasting/run_pipeline.py --deep
python sanctions_forecasting/run_pipeline.py --skip-ofac
python sanctions_forecasting/run_pipeline.py --use-saved-events
python sanctions_forecasting/run_pipeline.py --refresh-prices
python sanctions_forecasting/run_pipeline.py --refresh-news
python sanctions_forecasting/run_pipeline.py --refresh-web
python sanctions_forecasting/run_pipeline.py --allow-no-news
python sanctions_forecasting/run_pipeline.py --allow-incomplete-prices
```

Before the first OFAC/Council scrape, replace the placeholder contact address in `sanctions_forecasting/config.py`'s `USER_AGENT`.

## EU calendar review workflow

The EU calendar is deliberately curated, not auto-approved. Use the separate
script to discover dated Russia/Belarus candidates from the official Council
sanctions listing and cache the listing HTML in bronze:

```bash
python sanctions_forecasting/update_eu_calendar.py --start 2022-01-01 --end 2026-10-28
```

It writes `data/manual/eu_events_candidates.csv` with `include=0` and
`review_status=needs_review` for every candidate. Review the dates, source URLs,
direction, programme, sector tags, designation count, and inclusion choice.
Copy or rename the reviewed file, mark only verified rows `approved`, then merge
them explicitly:

```bash
python sanctions_forecasting/update_eu_calendar.py --merge-reviewed data/manual/eu_events_candidates_reviewed.csv
```

The merge preserves existing curated rows and rejects approved entries without
a valid date and official source URL. It never modifies the manual calendar
during discovery.

If the Council returns HTTP 403 for automated requests, the script exits
without creating or changing any calendar file. Save one of the official
Council timelines in your browser, then use it offline instead:

```bash
python sanctions_forecasting/update_eu_calendar.py --input-html path/to/russia-timeline.html --program Russia
python sanctions_forecasting/update_eu_calendar.py --input-html path/to/belarus-timeline.html --program Belarus --append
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
| `anticipated` | 1 if pre-announced or leaked | rule: EU numbered package; OFAC action on 22-26 Feb (2023 on) or within one day of an EU package; hand overrides win |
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
`ev_log_designated_5d`, `ev_trade_measure_5d`). They feed a separate
`price+sanctions+intensity` ablation and the walk-forward M4 model in
`evaluate.py` (price + sanctions + intensity, tested against B1 like M1-M3).
M2 and M3 keep the original sanctions features. The panel also holds
`ev_tightening_{sched,surprise,primed,unprimed}_5d` (and `_decay`) for the
scheduled vs surprise models M7 and M9.

## GDELT news inputs

The preferred source is the tracked prepared input:

```
data/manual/Data_news.parquet
```

It is an article-level, already-cleaned GDELT dataset. It is loaded directly,
then the pipeline reapplies the configured source whitelist, minimum word
count, URL de-duplication, and New York market-close rule. Installing from the
root `requirements.txt` installs `pyarrow`, which is required to read it.

Raw exports remain supported. [`src/DM&ML_Prueba1_un_mes.ipynb`](src/DM&ML_Prueba1_un_mes.ipynb) defines their source contract. Use its BigQuery query against `gdelt-bq.gdeltv2.gkg_partitioned`, then place the **unmodified CSV export(s)** in:

```
data/bronze/news/gdelt/
```

When raw CSVs are present they take precedence over the Parquet fallback. Run
`python sanctions_forecasting/run_pipeline.py --refresh-news` after adding or
replacing either input so the silver and gold news tables are rebuilt. You can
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

`run_evaluation.py` evaluates B0 (naive), B1 (price only), M1 (price + GDELT
V2Tone), M2 (price + sanctions), M3 (price + GDELT V2Tone + sanctions), and M4
(price + sanctions + sanctions intensity), plus the war-news separation models
described below.
There is no external Loughran--McDonald input. All models use the same
expanding-window folds and the same eligible rows. Any date with a lagged
coverage mask is excluded rather than imputed as zero.

```powershell
python sanctions_forecasting/run_evaluation.py
```

### Separating sanctions from war news

Sanctions often follow escalation, so a sanctions feature can look useful only
because it tracks war news. Each sanctions comparison is therefore run two
ways (DL-016):

| Model | Features | Compared with | Question |
|---|---|---|---|
| M2 | price + sanctions | B1 | sanctions gain **without** separation |
| M4 | price + sanctions + intensity | B1 | intensity gain without separation |
| W1 | price + war news | B1 | how much war news alone helps |
| M5 | price + war news + sanctions | W1 | sanctions gain **with** separation (primary) |
| M6 | price + sanctions residualized on war news | B1 | gain after removing the war-predictable part |
| M7 | price + war news + scheduled/surprise tightening (rule label) | W1 | does the signal come from surprises? |
| M8 | price + war news + sanctions + intensity | W1 | intensity gain with separation |
| M9 | price + war news + news-primed/unprimed tightening | W1 | as M7, with a data-driven label |

War news is the `war` GDELT topic: ARMEDCONFLICT or MILITARY articles that are
not also flagged SANCTIONS (`news_war_count`, `news_war_tone`). The evaluator
adds a log count and a 20-session volume shock fold by fold. M6 residualizes
each sanctions column on those war features with an OLS fitted on the training
window only.

Outputs:

- `significance.csv`: each model against the model it extends (`baseline`,
  `comparison` = `vs_B1` or `vs_W1`); `mse_difference_baseline_minus_model`
  replaces the old `..._b1_minus_model` column.
- `separation.csv`: per asset and horizon, `gain_without` (B1 to M2),
  `gain_with` (W1 to M5), `share_surviving`, the M6 cross-check, and
  Holm-adjusted Clark-West and DM p-values. The same for intensity (M4, M8).
- `regime_metrics.csv`: `regime_split` = `sanctions_event` or `war_news`;
  the latter compares high-war-news with calm days.
- `plots/cumulative_oos_error_difference_vs_W1_h{1,5}.png`.

Reading `share_surviving`: close to 1 means sanctions carry their own signal;
close to 0 means the apparent effect was war news; in between means partly
separate. Read it only where `gain_without` is positive and next to the p-values.

## Pipeline flow

| Step | Input layer | Module | Output layer |
|---|---|---|---|
| 1. Download and validate prices | Configuration → bronze | `download_prices.py`, `src/prices.py` | bronze prices, silver clean prices/returns, gold price audit |
| 2. Clean and aggregate GDELT news | bronze news | `src/news.py`, `src/features_models.py` | silver articles, gold daily news features |
| 3. Collect sanctions | manual + bronze web cache | `src/sanctions_ofac.py`, `src/sanctions_eu.py`, `src/events.py` | bronze web cache, silver sanctions tables |
| 4. Align events and run event study | silver prices/sanctions | `src/events.py`, `src/event_study.py` | gold event-study tables |
| 5. Build forecasting panel and evaluate | silver/gold inputs | `src/features_models.py` | gold feature panel and model comparison |

## Add a pipeline image

Save the image in `reports/figures/`, for example
`reports/figures/pipeline_overview.png`. Add this Markdown where you want the
image to appear:

```markdown
![Bronze, silver, and gold pipeline](../reports/figures/pipeline_overview.png)
```

The `../` is needed because this guide is inside `sanctions_forecasting/`.
Use a relative path so the image renders locally and on GitHub. If you need a
fixed display width, Markdown also permits HTML:

```html
<img src="../reports/figures/pipeline_overview.png" alt="Bronze, silver, and gold pipeline" width="900">
```

## Reproducibility notes

- Bronze files should be retained between runs. Refreshing an upstream source is explicit (`--refresh-prices` or `--refresh-web`).
- Price and GDELT raw files can be large and are ignored by Git. Keep a record of the BigQuery query period and export date with the project submission.
- GDELT's `DATE` is a processing timestamp, not necessarily the original publication time. The close-time rule is therefore conservative, but still cannot prove intraday publication availability.
- OFAC pages show dates but not reliable timestamps. Set `AFTER_CLOSE` in `config.py` if a sensitivity analysis should move an authority's events to the following trading day.
