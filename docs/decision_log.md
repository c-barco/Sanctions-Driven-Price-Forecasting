# Decision log

> This is a reconstruction of the decisions expressed by the repository as of
> 11 November 2026 (DL-009, DL-010 and DL-014 updated 10 December 2026). It records current defaults and their rationale; it is not
> a contemporaneous historical record. Update the relevant entry when changing
> a material assumption, data source, model design, or evaluation rule.

## Current decisions

### DL-001 - Research scope and workflow

**Decision.** Use the CRISP-DM workflow to test whether daily sanctions events
and news sentiment add predictive value for next-day and next-week defence-stock
returns and commodity prices.

**Implementation.** The end-to-end pipeline creates event-study outputs and an
ablation comparison of price-only, sanctions, and (when available) sentiment
features. See [README.md](README.md) and
[run_pipeline.py](../sanctions_forecasting/cli/run_pipeline.py).

### DL-002 - Configure the analysis period outside the code

**Decision.** Use the analysis period in `config/config.yaml` (currently
1 January 2022 through 28 October 2026), with 260 calendar days of price
history before it and 20 calendar days after it.

**Rationale.** The extra history supports the event-study estimation window and
return lags; the forward buffer supports one- and five-day targets. Keeping the
period in a versioned configuration makes a future study-window change explicit.
See [config/config.yaml](config/config.yaml) and
[PIPELINE.md](PIPELINE.md).

### DL-003 - Keep judgement calls in one configuration file

**Decision.** Centralise the changeable period, retained instruments, Yahoo
symbols, benchmarks, and GDELT collection filters in `config/config.yaml`.
Keep event-study and modelling constants in `config.py`.

**Rationale.** This makes research choices reviewable and easy to revise without
changing pipeline logic. See [config/config.yaml](config/config.yaml).

### DL-004 - Use a fixed asset universe with market-appropriate benchmarks

**Decision.** Analyse the seven reliable instruments retained in the active
price universe:
defence instruments `LMT`, `RTX`, `NOC`, `RHM` (`RHM.DE` at Yahoo), and `ITA`;
plus commodity futures `BRENT` (`BZ=F`) and `WHEAT` (`ZW=F`). Use `SPY` for US
equities, `^STOXX50E` for `RHM`, and a
constant-mean model for commodity futures.

**Rationale.** `TTF_GAS` was removed because the configured Yahoo symbol did
not provide usable coverage. Commodity futures do not have an obvious
equity-market benchmark, while the German equity is compared with its regional market. See
[config/config.yaml](config/config.yaml) and
[event_study.py](../sanctions_forecasting/event_study.py).

### DL-005 - Use cached adjusted-close prices and audit their quality

**Decision.** Obtain adjusted-close prices through `yfinance`, store source
prices in bronze, standardised prices/returns in silver, and a
coverage/missingness/outlier audit in gold. A cache refresh also prunes retired
instruments from the canonical price table.

**Rationale.** Cached inputs make reruns stable even if the upstream provider
changes historical data. A refresh is explicit, and the audit exposes suspect
series before modelling. See [prices.py](../sanctions_forecasting/prices.py).

### DL-006 - Build a standardised, relevance-filtered sanctions calendar

**Decision.** Combine OFAC and EU material into one event table; retain events
relevant to the Russia or Belarus programmes and selected action categories;
exclude enforcement, neutral, and manually excluded events. Classify remaining
events as tightening, easing, or mixed and assign sector tags from configurable
keywords.

**Rationale.** The analysis is designed to focus on announcements plausibly
capable of moving the selected defence and commodity assets. See
[events.py](../sanctions_forecasting/events.py) and
[config.py](../sanctions_forecasting/config.py).

### DL-007 - Prefer legally meaningful announcement dates

**Decision.** Derive OFAC dates from the date encoded in action URLs. Date EU
events from Council press releases or Official Journal material, supported by a
curated manual calendar; optionally supplement it with configured Council pages.
Do not date EU events from the consolidated list or EU Sanctions Map.

**Rationale.** The latter sources can lag the underlying announcement or legal
act. The manual calendar also preserves source URLs and review notes. See
[sanctions_ofac.py](../sanctions_forecasting/sanctions_ofac.py),
[sanctions_eu.py](../sanctions_forecasting/sanctions_eu.py), and
[PIPELINE.md](PIPELINE.md).

### DL-008 - Prevent timing leakage using asset-specific trading calendars

**Decision.** Map an event to the first trading day on or after its date for
each asset separately. Treat OFAC and EU events as available on their stated
date by default; retain an `AFTER_CLOSE` switch for sensitivity analysis.

**Rationale.** Assets trade on different exchanges and calendars. Rolling
weekend and holiday events forward, rather than backward, avoids using
information before it would have been observable. See
[events.py](../sanctions_forecasting/events.py) and
[config.py](../sanctions_forecasting/config.py).

### DL-009 - Use an event-study design that separates anticipation and reaction

**Decision.** For each event, estimate normal returns on the fixed window of
sessions -120 to -21 before the event (at least 60 observations). Stocks and
ETFs use a market model against their configured
benchmark (forward-filled onto the asset's own sessions); commodity futures use
a constant-mean model. Returns are computed on each asset's own trading
calendar. Report cumulative abnormal returns over `[-1,0]`, `[0,1]`, and
`[0,5]`. Count same-day events once, and base inference on a t-statistic
clustered over events whose CAR windows overlap. As a robustness check, a second
run removes the CAR-window sessions of severity-3 releases from every
estimation sample (searching up to 250 sessions back to refill it). The
pipeline writes per-asset, per-year coverage and warns when an asset loses more
than 10% of its events.

**Rationale.** The windows expose anticipation, immediate reaction, and roughly
one trading week. Releases arrive every three to four sessions, so the CAR
windows of all events cover more than 80% of the calendar. An earlier version
excluded every one of them from estimation; that left no clean data after
2022 and silently restricted the study to January 2022 - January 2023
(corrected December 2026). Other events inside the fixed window mostly add
noise to the normal-return model; excluding only the largest releases checks
that they do not bias it. The clustered statistic avoids treating overlapping
events as independent evidence. Clusters are weighted equally, so the
clustered t can differ in sign from the event-weighted mean when one cluster is
extreme. See [config.py](../sanctions_forecasting/config.py) and
[event_study.py](../sanctions_forecasting/event_study.py).

### DL-010 - Evaluate predictive value chronologically

**Decision.** Forecast one- and five-session returns from the close of
session *t* with expanding walk-forward folds (504 initial dates, 21-date test
blocks, a 5-date embargo, and target-overlap purging), and keep the last 63
dates as a final hold-out that is evaluated only once. Features are what is
known at the forecast origin: return lags including *t*, news assigned to
session *t*, and sanctions up to *t-1*. Compare B0 (naive), B1 (price only),
M1 (+ GDELT), M2 (+ sanctions) and M3 (+ both) on identical rows, with
Diebold--Mariano (HAC, Harvey), Clark--West, McNemar for *h* = 1 only, and Holm's
correction over the whole test grid.

**Rationale.** A single 70/30 split gives one noisy estimate and was replaced.
Using news through *t* is safe because GDELT processing times are converted to
New York time and anything after the close moves to the next session;
sanctions lack release times, so they are lagged one session. Purging and
the embargo stop overlapping 5-session targets from leaking across the
train/test boundary. See [evaluate.py](../sanctions_forecasting/evaluate.py),
[features_models.py](../sanctions_forecasting/features_models.py) and
[config.py](../sanctions_forecasting/config.py).

### DL-011 - Prioritise reproducibility and offline verification

**Decision.** Cache downloaded web material, use an identifiable user agent and
a one-second request delay, and verify core parsing, alignment, event-study, and
modelling logic using offline synthetic smoke tests.

**Rationale.** The pipeline remains testable without network access and avoids
unnecessarily repeated requests. Live source parsers still require a first-run
spot check. See [utils.py](../sanctions_forecasting/utils.py),
[test_smoke.py](../tests/test_smoke.py), and
[PIPELINE.md](PIPELINE.md).

### DL-012 - Use the prepared GDELT Parquet input when raw exports are absent

**Decision.** Treat `data/manual/Data_news.parquet` as a supported
article-level GDELT source. Prefer raw CSV exports in `data/bronze/news/gdelt/`
when supplied, otherwise use the tracked Parquet input and apply the same
source, word-count, de-duplication, and market-close rules.

**Rationale.** The Parquet file holds the team's multi-year cleaned news data
and allows the news hypothesis to run without an untracked BigQuery export.
It does not retain every raw theme flag, so missing flags are reported and
omitted rather than inferred. See
[news.py](../sanctions_forecasting/news.py) and
[PIPELINE.md](PIPELINE.md).

### DL-013 - Fail visibly on incomplete modelling inputs

**Decision.** Enforce configurable price coverage and observation thresholds
before a normal run, require usable in-window news by default, and write
price/news/sanctions coverage audits to gold quality outputs. Explicit CLI
opt-outs label diagnostic partial runs.

**Rationale.** Missing input data must not silently remove an asset or turn an
unavailable feature into a zero. This exposed the unusable `TTF_GAS` series,
which was subsequently removed, and keeps EU calendar gaps visible for repair.
See
[prices.py](../sanctions_forecasting/prices.py),
[events.py](../sanctions_forecasting/events.py), and
[run_pipeline.py](../sanctions_forecasting/cli/run_pipeline.py).

### DL-014 - Discover EU events separately and merge only reviewed rows

**Decision.** Use `update_eu_calendar.py` to crawl the official Council
sanctions listing into a review-only candidate CSV in `data/staging/`. Only rows a reviewer marks
`approved`, with a date and source URL, may be explicitly merged into
`eu_events_manual.csv`.

**Rationale.** The release listing is useful for discovering missing events,
but title-only automation cannot establish research classification, materiality,
or event timing. Keeping discovery separate from the approved calendar protects
the event study from unreviewed false positives. See
[update_eu_calendar.py](../sanctions_forecasting/cli/update_eu_calendar.py) and
[sanctions_eu.py](../sanctions_forecasting/sanctions_eu.py).

**Applied (December 2026).** The 95 approved Council releases (23 February
2022 to 15 October 2026; 94 included) were merged, and the 10 legacy curated
rows were folded into their matching releases so no release is counted twice
(DL-016).

### DL-015 - Test news and sanctions in three model families

**Decision.** Add histogram gradient boosting (G1 price only, G3 with GDELT
and sanctions) and ARIMA/ARIMAX on daily returns (A1, and A3 with news and
sanctions as exogenous regressors) to the Ridge suite. They use the same folds,
embargo, eligible rows, metrics and leakage checks. Each candidate is tested
against the price-only model of its own family, inside one Holm family.

**Rationale.** Suggested in the supervisor meeting. Gradient boosting can
capture non-linear effects and interactions that Ridge cannot. ARIMA/ARIMAX is
the classical time-series benchmark, and A3 vs A1 is a direct, nested test of
the research question. Comparing within a family keeps "does the information
help?" separate from "which model class fits best?". The G1-vs-B1 and A1-vs-B1
differences are visible in `metrics.csv` but not tested, so they do not dilute
the Holm family. Settings that are fixed in advance and not tuned on test data:
gradient-boosting hyperparameters, the ARIMA order chosen by AIC on the first
training window only, and a compact ARIMAX regressor set, because unpenalised
maximum likelihood is unstable with the full collinear M3 set. See
[evaluate.py](../sanctions_forecasting/evaluate.py) and
[PIPELINE.md](PIPELINE.md).

**Update, 7 December 2026.** The 95 reviewed candidates marked `include=1` were
approved and merged, so the curated EU calendar now runs from 23 February 2022
to 15 October 2026 (95 rows, 94 included). The candidate file's regime labels
were mapped onto the merge vocabulary (`individual` to `individual_listing`;
`hybrid`, `human_rights`, `chemical_weapons` and `enforcement` to `other`). The
10 legacy rows were folded into their matching Council releases, keeping their
sector tags, counts and notes; the RT/Sputnik broadcasting ban stays excluded.
Four "defense"-tagged human-rights/chemical-weapons listings (3 Aug 2023, 28 Jun 2024,
20 May 2025, 3 Jul 2026) are flagged for a spot-check.

### DL-016 - Enrich sanctions events with intensity attributes

**Decision.** Store OFAC Russia/Belarus actions as a curated snapshot
(`data/manual/ofac_actions.csv`) with entity counts and cited legal acts, and
derive `measure_types`, `action`, `severity` (1-3), `linked_assets`,
`legal_basis` and `eu_package_no` for every event. Hand overrides live in
`data/manual/sanctions_event_attributes.csv`. Intensity features enter a
walk-forward M4 model (price + sanctions + intensity), tested against B1 like
M1-M3.

**Rationale.** Event counts treat a five-person listing like an oil embargo.
A transparent, rule-based severity score plus overrides keeps the judgement
reviewable, and a separate model keeps M2 and M3 comparable with earlier results.
`anticipated` is not inferred: it stays blank until entered by hand.
Sector tags are normalised to one vocabulary across OFAC and EU, and EU
designation counts stated in Council titles fill blank `n_designated` values. See
[events.py](../sanctions_forecasting/events.py),
[features_models.py](../sanctions_forecasting/features_models.py) and
[PIPELINE.md](PIPELINE.md).

### DL-017 - Pre-registered follow-up tests: volatility and targeted event study

*Written on 14 December 2026, before either analysis was run.* The return
forecasts and the all-events event study found nothing (see
`reports/RESULTS.md`). These two follow-ups are fixed here in advance so that
they cannot be tuned to the data.

**H1 - Volatility.** Sanctions and news may change how risky an asset is rather
than which way it moves; daily absolute returns are strongly autocorrelated,
returns are not.

- Target: realised volatility over the next *h* sessions,
  sqrt(mean of squared daily returns t+1..t+h), for *h* = 1 and 5.
- Baseline V1 is a HAR model: root-mean-square returns over the last 1, 5 and
  22 sessions, all known at close *t*. V2 adds the M1 GDELT features, V3 the
  M2 sanctions features, V4 both. V0 (the last 22-session volatility, no
  fitting) is reported for reference only.
- Same walk-forward folds, embargo, purging, origin convention and Ridge
  estimator as the return models.
- Primary loss: QLIKE on variance (log f^2 + y^2/f^2); secondary: MSE on
  variance. Both are robust to the noisy squared-return proxy.
- **Primary tests (12):** Diebold-Mariano (HAC, Harvey) on the QLIKE loss
  difference V1 - Vk, pooled by sector (each date's loss difference averaged
  over the sector's assets), for V2, V3, V4 x defence/commodity x h = 1, 5.
  Holm over these 12. Per-asset tests (42) are secondary, Holm over 42.

**H2 - Targeted event study.** Averaging every release over every asset mixes
small listings with embargoes and energy sanctions with defence stocks.

- Same CARs as the main event study (fixed estimation window, sessions
  -120..-21), windows `[0,1]` and `[0,5]`.
- Subsets: (S) severity-3 tightening releases, all assets of a sector;
  (L) releases whose `linked_assets` include the asset.
- Pooled by sector: each event's CAR is averaged over the sector's (linked)
  assets; events with overlapping windows form clusters; t-statistic on the
  cluster means.
- **Primary tests (10):** S tightening x 2 sectors x 2 windows; L tightening
  x 2 sectors x 2 windows; L easing x commodity x 2 windows. Holm over these 10.
  Defence-linked easing (7 releases) is too small to test and is shown only.
- Per-asset CARs are plotted for all seven assets as description, not tests.

**Decision rule.** An effect is claimed only if it survives Holm in its primary
family. Results are reported whatever they show. The final 63-date hold-out is
not used here.

**Implementation details fixed before the first run.** The HAR regressors and
the target enter as variances (mean squared returns; the squares of the RMS
values above), which is the standard HAR-RV form and gives the variance
forecast QLIKE needs. Forecasts are floored at 1% of the training-window mean
variance so QLIKE stays finite. Same-day releases count once per asset; for
pooling, event days are placed on the weekday calendar to form clusters.

**Results (14 December 2026; `python scripts/run_followups.py`).**

- H1: 0 of 12 primary tests significant after Holm (all Holm p >= 0.26). The
  four smallest raw p-values all point to the larger model forecasting *worse*.
  Per asset: 0 of 42 after Holm.
- H2: 0 of 10 primary tests significant after Holm; smallest raw p = 0.28.
  Per asset: no raw p < 0.05 in 42 cells.

**Deviation found after the run, reported separately.** The offline test with a
planted news-driven volatility signal showed that the linear-in-variance model
can forecast a non-positive variance (13% of test days in that test, 0.4-0.5%
for V2/V4 on the real data, concentrated in RTX in April 2025). Those days hit
the floor and QLIKE punishes them heavily, so the pre-registered QLIKE test
misses a signal that MSE and a log specification find. A robustness run fits
the same models on log variance (HAR regressors in logs, Duan smearing); it is
labelled `post_hoc_robustness` in `results/volatility_significance.csv` and
does not enter the decision rule. Its only Holm-significant cell is V3 for
commodities at h = 1, where sanctions make the forecast *worse*
(DM = -3.40, Holm p = 0.009). Conclusion unchanged: no evidence that news or
sanctions improve volatility forecasts.

### DL-018 - Iterative evaluation protocol and iteration 3 (severe, matched sanctions)

*Written on 14 December 2026, before iteration 3 was run.* Up to eight
iterations, one idea each, stopping at the first "good" result.

**Protocol (all iterations).**

- Iterations 1 and 2 are DL-017's H1 (HAR volatility) and H2 (targeted event
  study), pre-registered and run before this protocol was written.
- Every new iteration compares a candidate with its own price-only baseline on
  the unchanged walk-forward folds (504 initial dates, 21-date blocks, 5-date
  embargo, purging); the final 63 dates are never used. Two targets:
  - *returns*: B1 (Ridge on price lags) vs B1 + added features; loss = squared
    error, h = 1 and 5;
  - *volatility*: V1 (log-HAR Ridge, the specification that DL-017's planted-
    signal test showed to work) vs V1 + added features; loss = QLIKE on
    realised variance, h = 1 and 5.
  Both models of a pair use exactly the same rows. Code:
  `sanctions_forecasting/experiments.py`.
- Tests: two-sided Diebold-Mariano (HAC, Harvey) per asset x target x horizon
  (28 per comparison).
- **"Good"** = the candidate has the lower mean loss **and** Holm p < 0.05,
  where Holm runs over *every* test of every iteration so far (including all
  216 H1 tests and all 54 H2 tests, primary, secondary and post hoc alike)
  **and** the cell passes the leakage check: refitting with the added features
  permuted must show no significant gain (DM p >= 0.05 or gain <= 0).
- A null result is logged here before moving to the next idea.

**Iteration 3 - severe sanctions matched to the affected asset (idea 2).**

- Hypothesis: severity-3 sanctions (the 39 tightening and 2 mixed releases of
  the main packages and embargoes) aimed at an asset's market move that
  asset's returns or volatility in the following sessions.
- Matching: BRENT <- energy-tagged or shipping/price-cap releases (35);
  WHEAT <- Russia-programme or grain-tagged releases (41); LMT, NOC, RTX,
  RHM, ITA <- defence-tagged releases (19).
- Added features (one session lag, as for all sanctions): matched severe
  releases on the previous session, their decayed 5-session sum (half-life 2)
  and sessions since the last one (capped at 60).
- Limits: `anticipated` is empty for all 348 events, so "surprise" cannot be
  measured; 327 of 348 releases are Russia-programme, so Russia alone would
  not separate WHEAT from the other assets.
- Metric and "good" as in the protocol (28 tests).

**Iteration 3 result (`results/iterations/it03_tests.csv`): not good.** 4 of 28
tests have raw p < 0.05, all with the candidate better and all for 1- or
5-session volatility of defence stocks (RTX h5 p = 0.006, RHM h5 0.009, NOC h5
0.013, RHM h1 0.023); the 5-session gain is positive for all five defence
assets. With Holm over the 298 tests accumulated so far every adjusted p is
1.0. Returns: no raw p < 0.05. The defence-volatility pattern is recorded as
exploratory only; no later iteration is built on it, because choosing a test
after seeing this pattern would bias it.

### DL-019 - Iteration 4: topic-filtered GDELT tone surprise (idea 3)

*Written on 14 December 2026, before iteration 4 was run.*

- Hypothesis: unexpected changes in the tone of news on an asset's own topics
  carry information that the tone level does not.
- Topics per asset as configured (`config/config.yaml`, `news.asset_topics`):
  defence stocks <- defence, conflict, sanctions; BRENT <- energy, sanctions;
  WHEAT <- conflict, sanctions.
- Added features, per topic: tone surprise = topic tone on day *t* minus its
  mean over the previous 5 sessions, and the same against the previous 20
  sessions (4 features for BRENT and WHEAT, 6 for the defence stocks). No tone
  level, count or share. Tone on day *t* is news published before close *t*,
  as in the main models; days in a news-coverage gap are excluded.
- Baselines, metric, tests and "good" as in DL-018 (28 tests).

**Iteration 4 result (`results/iterations/it04_tests.csv`): not good.** 2 of 28
tests have raw p < 0.05, both with the candidate *worse* (BRENT volatility,
h1 p = 0.020 and h5 p = 0.012). All adjusted p = 1.0 with Holm over 326 tests.
No return test has raw p < 0.05.

### DL-020 - Iteration 5: Geopolitical Risk index (idea 4)

*Written on 14 December 2026, after downloading the index and checking its
columns, before any model was run.*

- Data: Caldara-Iacoviello daily GPR (`data_gpr_daily_recent.xls`, every
  calendar day, 1985 to 7 Dec 2026), saved unchanged to `data/bronze/gpr/`
  by `scripts/download_gpr.py`.
- Timing: the index for day *d* counts that day's articles, so a forecast at
  close *t* uses only days up to *t* - 1 (calendar days; weekends feed the
  next Monday).
- Three features: log(1 + mean GPRD over the 7 days to *t* - 1); GPRD surprise
  = log(1 + GPRD on *t* - 1) minus the mean of log(1 + GPRD) over the 30 days
  before that; log(1 + mean GPRD_THREAT over the 7 days to *t* - 1).
- Two comparisons, 28 tests each (56 in total):
  - (a) GPR as a predictor: B1 + GPR vs B1, V1 + GPR vs V1;
  - (b) GPR as a control: B1 + GPR + the M3 news and sanctions features vs
    B1 + GPR, and the same with V1. This asks whether news and sanctions add
    anything once general geopolitical risk is known.
- Metric, tests and "good" as in DL-018. GPR is not news or sanctions data, so
  a "good" result in (a) would show predictability but would not answer the
  project's question by itself; (b) does.

**Iteration 5 result (`results/iterations/it05_tests.csv`): not good.** 6 of 56
tests have raw p < 0.05: 4 with the candidate worse, 2 better (comparison b:
RTX return h5, WHEAT volatility h5). All adjusted p = 1.0 with Holm over 382
tests.

**End of the cycle.** The four ideas are exhausted after five iterations, and
none is good; the smallest cumulative Holm p over all 382 tests is 0.28.
GARCH-X (the alternative named in idea 1) was not run: HAR already covered
the idea in two specifications, and nothing in the results points to a gain
that a different volatility model would reveal. The hold-out was not used.
Summary: `reports/ITERATIONS.md`.

### DL-021 - Iteration 6: medium-term price trend (requested after the cycle)

*Written on 14 December 2026, before iteration 6 was run.* The price-only
baselines see only the last five daily returns plus the training-window mean,
while the assets trended strongly over the sample (RHM +705%, RTX +110%,
WHEAT -35%). If medium-term trend predicts returns or volatility, the
baselines are too weak, and gains credited to news or sanctions (or losses)
could really be trend.

- Added trend features, from each asset's adjusted close in
  `data/silver/prices/prices_clean.csv` (history from April 2021, so the
  windows are full from the first panel date), all known at close *t*:
  log(P_t / P_t-20), log(P_t / P_t-60), log(P_t / P_t-120) and
  log(P_t / mean of the last 50 closes).
- Two comparisons, both targets (returns: B1 baseline, squared error;
  volatility: log-HAR V1, QLIKE), h = 1 and 5, 28 tests each (56 in total):
  - (a) trend as a predictor: B1 + trend vs B1, V1 + trend vs V1;
  - (b) trend as a control: B1 + trend + the M3 news and sanctions features vs
    B1 + trend, and the same with V1.
- Folds, tests, leakage check and "good" as in DL-018; Holm over all tests of
  iterations 1 to 6. Trend is not news or sanctions data: a good (a) would
  mean the baselines should include trend; only (b) answers the project's
  question.

**Iteration 6 result (`results/iterations/it06_tests.csv`): not good.** 6 of 56
tests have raw p < 0.05, 5 with the candidate worse. Trend as a predictor (a)
makes volatility forecasts worse (WHEAT h5 p = 0.0005, BRENT h1 p = 0.004,
BRENT h5 p = 0.016) and does not help returns (LMT h1 worse, p = 0.009). With
trend as a control (b), news and sanctions help in one cell (WHEAT volatility
h5, p = 0.017) and hurt in one (BRENT volatility h1). With Holm over the 438
tests of iterations 1 to 6 the smallest adjusted p is 0.226, for a cell where
the candidate is worse. The five-lag price baselines were therefore not too
weak: adding medium-term trend does not improve them.

### DL-022 - Sector tags for the 174 relevant releases linked to no asset

*Written on 14 December 2026, before any tag was proposed.* 174 of the 348
relevant releases reach no asset's sanctions features: 88 have no sector tag
and 86 carry only tags of sectors outside the seven assets (finance, human
rights, ...). OFAC titles are generic and the action pages list names only, so
the sector has to come from the press release.

**Rules for proposing a tag.**

- Source: for OFAC, the Treasury (or State Department) press release linked
  from the action page; when there is none, the action page itself. For the
  EU, the Council press release. Documents are saved unchanged under
  `data/bronze/web/`.
- A tag names a sector that the measures *target*: designated companies or
  networks described as operating in it, or a licence for activity in it.
  Passing mentions (e.g. "funds the war machine") do not count.
- Vocabulary: energy (oil, gas, LNG, coal, tankers, shadow fleet, price
  cap), defence (arms, military-industrial base, procurement for weapons,
  drones, missiles), grain (grain, fertiliser, agriculture), metals, finance,
  trade, transport, technology, human_rights, territorial_integrity, cyber,
  media, hybrid, legal. Several tags are allowed.
- An administrative action (FAQ only, licence extension with no sector,
  removals with no sector) keeps an empty tag: "no sector" is a valid answer.
- Tags are proposed from the documents only, never from prices or model
  results.
- Proposals go to `data/staging/sector_tag_review.csv` with the evidence
  sentence. Only rows a person marks `approved` are copied to
  `data/manual/sanctions_event_attributes.csv` (column `sector_tags`).
- Any model re-run with the new tags is a new iteration and joins the
  cumulative Holm family.

**DL-022 outcome.** The user reviewed all 174 rows and approved them
(14 December 2026). 23 releases now link to an asset (BRENT 125 -> 136
linked releases, WHEAT 17 -> 19, defence 89 -> 99). For three rows left
undecided the automatic proposal was kept (two defence links: DPRK missile
procurement, Wagner in Mali; Paks II stays unlinked). Earlier published
results used the old tags and were not re-run.

### DL-023 - Do sanctions move volatility, news, or tail risk? (three tests)

*Written on 14 December 2026, after the reviewed tags were applied and the
pipeline was rebuilt, before any of the three analyses was run.* The
forecasting iterations asked whether sanctions *predict* returns or
volatility; they did not. These three analyses ask a weaker question: whether
anything measurably *reacts* on and just after a sanctions release.

Common rules:

- Subsets, as in DL-017 H2: **S** = severity-3 tightening releases, applied
  to every asset of a sector; **L** = releases whose reviewed `linked_assets`
  include the asset (energy/grain -> BRENT/WHEAT, defence -> the five defence
  instruments). Day 0 is the release session (`events_aligned.csv`).
- Windows [0,1] and [0,5].
- No data on or after 2026-08-03 (the start of the 63-date hold-out) are used:
  events whose window reaches that date are dropped.
- Several releases on one day count once per asset. Event days whose windows
  overlap form one cluster; t-tests are taken over cluster means (as in
  DL-017).
- **Family:** the 22 primary tests below, Holm-adjusted together. As a
  stricter secondary view they are also added to the cumulative family of
  iterations 1 to 6 (438 + 22 = 460).
- **"Works"** means Holm-adjusted p < 0.05 within the 22 tests, in the
  stated direction. Effects in the other direction are reported, not counted.

**(1) Abnormal volatility after sanctions - 10 tests.**

- Residual e_t: the event study's normal-return model (market model for the
  defence stocks, constant mean for BRENT/WHEAT), estimated on sessions
  [-120,-20].
- Outcome: y_t = log(e_t^2 + c), c = 1% of the mean e^2 over the estimation
  window.
- Expected value: a direct HAR regression, fitted by OLS on the estimation
  window. Its target is the mean of y over the next h sessions (h = 2 for
  [0,1], 6 for [0,5]). Its regressors are log mean e^2 over the last 1, 5
  and 22 sessions. It is evaluated at origin day -1, so it uses no
  event-window data.
- Abnormal log-variance (ALV) = actual mean y over the window minus the
  fitted value.
- Pooled by sector (mean over the sector's assets per event day), then the
  cluster t-test.
- Cells: S tightening x {defence, commodity}, L tightening x {defence,
  commodity}, L easing commodity; x 2 windows.
- Direction: ALV > 0 for tightening. Easing is two-sided.

**(2) News reaction - 8 tests.**

- Data: `news_daily.csv` (calendar days). Day 0 is the release calendar date.
- Outcomes:
  - topic share = topic article count / all articles that day (shares remove
    the weekday cycle in volume);
  - sanctions-topic tone.
- Abnormal = window mean minus the mean over calendar days [-30,-6].
  Masked coverage days are dropped. An event needs at least 15 observed
  baseline days and every window day observed.
- One value per release date. Clusters are overlapping windows in calendar
  days.
- Cells:
  - S tightening -> sanctions share (expected > 0) and sanctions tone
    (expected < 0);
  - L tightening linked to BRENT -> energy share (> 0);
  - L tightening linked to defence -> defence share (> 0);
  - each x 2 windows.
- The sanctions-share test is close to a manipulation check: it shows the
  news data see the releases at all.

**(3) Tail exceedances on sanction days - 4 tests.**

- Forecasts: the walk-forward log-HAR V1 one-day variance forecasts already
  in `data/gold/models/volatility_predictions.csv`. They use prices only, so
  the new tags do not change them. They cover 2024-02-20 to before the
  hold-out.
- Exceedance on the target session t+1: r_{t+1}^2 > 1.96^2 x forecast (a
  two-sided 5% normal band).
- Event indicator: the target session is day 0 or 1 of a release in the
  subset for that asset.
- Test: OLS of the exceedance indicator on the event indicator, on the
  asset-day panel of a sector, with standard errors clustered by date.
- Cells: S tightening and L tightening x {defence, commodity}, window [0,1]
  only.
- Direction: more exceedances on event days. Few event days fall in this
  window, so power is low.

**DL-023 result (`results/reactions/reaction_tests.csv`): 1 of 22 tests works.**

- **News (2): the only one that works, and it is the manipulation check.**
  - On release day and the next, the share of GDELT articles on the
    sanctions topic rises by 3.0 percentage points (95% CI 1.7 to 4.3)
    against a normal level of 9.6%.
  - Holm p = 0.001 within DL-023, and 0.021 in the cumulative family of 460.
  - It is positive after 26 of 30 severity-3 releases and in every year.
  - By [0,5] it has faded (+0.5 pp, p = 0.23).
  - Energy news after BRENT-linked tightening: +1.3 pp (raw p = 0.011,
    Holm 0.23).
  - Defence news and sanctions tone do not move.
- **Volatility (1): nothing.**
  - 8 of 10 estimates are positive, but none survives Holm. The smallest
    raw p is 0.046, for severity-3 commodities [0,1] (ALV +0.50).
  - That cell comes from the invasion period. Excluding 24 February to
    31 March 2022, it is +0.12 (p = 0.47); in 2022 alone it is +1.04.
  - A descriptive placebo, added after the results, fits ALV on 150 random
    sessions per asset (`results/reactions/volatility_placebo.csv`).
    - Commodities: about 0.
    - Defence: +0.12 ([0,1]) and +0.15 ([0,5]). Out-of-sample market-model
      residuals are wider than in-sample, so the pre-registered zero line
      is slightly favourable to finding an effect in defence.
    - The defence estimates (+0.11 to +0.32) are within noise of that
      placebo.
- **Tails (3): nothing.** Exceedance rates are 4.9% to 8.8% on release days,
  against 4.8% to 7.1% on other days. All p are above 0.17.
- **Conclusion.** Sanctions releases are visible in the news on the day they
  are published, but there is no robust reaction in volatility, news tone or
  large price moves of the seven assets.

### DL-024 - Reaction of Russia-exposed instruments to sanctions releases

*Written on 14 December 2026, after the prices were downloaded and checked for
data quality, before any return, CAR or volatility around a release was
computed.* DL-017 and DL-023 found no robust price reaction in the seven
original instruments. This is a **new question on new instruments**: does the
sanctions -> price link appear where exposure to Russia is direct? The
original universe and its results are unchanged.

**Instruments.** Chosen by economic channel only, before any reaction was
seen. Source: Yahoo adjusted closes in `data/bronze/prices/extension/`.

| Channel | Instruments | Linked sector tag | Benchmark |
|---|---|---|---|
| Tankers | FRO, STNG, TNK, DHT, INSW | energy | SPY |
| European gas | TTF=F, OMV.VI, EQNR | energy | constant mean (TTF); ^STOXX50E (OMV); SPY (EQNR) |
| Banks with Russian operations | RBI.VI, UCG.MI, OTP.BD | finance | ^STOXX50E |
| Metals | ALI=F, PA=F, AA, CENX | metals | constant mean (futures); SPY (AA, CENX) |
| Fertiliser | NTR, MOS, CF, YAR.OL | grain | SPY; ^STOXX50E (YAR) |

RUB=X is dropped before testing: Yahoo's series has one-day 15x spikes that
reverse, and the rouble has been an administered rate since 2022.

**Events.**

- The relevant releases with reviewed sector tags (DL-022), aligned to each
  instrument's own sessions (`events.align_events`).
- **L** = tightening releases whose `sector_tags` contain the channel's tag:
  energy 80, finance 93, metals 13, grain 9.
- **S** = the 39 severity-3 tightening releases, applied to every channel.
- Events whose [0,5] window reaches the hold-out start (2026-08-03) are
  dropped.

**Outcomes.**

- (a) CAR from the event-study normal-return model (estimation sessions
  [-120,-20]).
- (b) abnormal log-variance (ALV) as in DL-023.
- Windows [0,1] and [0,5].

**Tests.**

- 5 channels x 2 subsets (S, L) x 2 outcomes x 2 windows = **40 tests**.
- Each test is pooled by channel: mean over the channel's instruments per
  event day, then a t-test over clusters of overlapping windows.
- Holm over the 40 tests. As a secondary view, they are also added to the
  cumulative family (460 + 40 = 500).

**"Works".**

- CAR: Holm p < 0.05, either sign. Channels mix winners and losers, so no
  direction is imposed.
- ALV: Holm p < 0.05 with ALV > 0.
- Per-instrument results and the DL-023 random-day placebo for ALV are
  descriptive only.
- Metals (13) and grain (9) have few linked releases, so those tests have
  low power.

**DL-024 result (`results/extension/extension_tests.csv`): 0 of 40 tests work.**

- Only 1 of 40 tests has raw p < 0.05: metals, linked, ALV [0,1], +0.58,
  p = 0.048, from 12 releases. About 2 such tests are expected by chance.
  Its Holm p is 1.0.
- CAR 95% CIs have a median half-width of 1.6 pp, so pooled reactions larger
  than about 2% per release are ruled out for every channel except the small
  metals and grain cells.
- Every ALV estimate is within noise of the random-day placebo.
- The method does detect large shocks. In the invasion week (22 February to
  2 March 2022):
  - RBI: CAR -10% to -23%, ALV +3 to +4;
  - OTP: -32% on 28 February;
  - TTF: up to +61%.
  Those days are a handful of clusters among about 30 to 80 per test. The
  later releases show no reaction.
- Reading (not tested): official release dates are largely anticipated (EU
  packages and the price cap were negotiated in public for weeks), so prices
  move with the war and the news of negotiations rather than on the release
  day.

### DL-025 - Can news predict sanctions releases?

*Written on 14 December 2026, before any news before a release was looked at.*
Only the release counts were looked at: 372 releases on 318 dates; 6 on a
Saturday or Sunday; 20 on or after the hold-out start. The question is
whether GDELT news on the days before a release predicts it. If it does,
releases are anticipated, which would explain why prices do not react on
the release day (DL-017, DL-023, DL-024).

**Rows and labels.**

- One row per weekday t, from 2022-04-01 (30 days of news history are
  needed) to the hold-out start.
- A row is kept only if its whole label window ends before 2026-08-03.
  Nothing in the hold-out is used.
- **Target A:** at least one release (OFAC or EU, any of the 372) dated t.
- **Target B:** at least one release dated t, t+1 or t+2.
- **Descriptive target:** a severity-3 tightening release in t..t+2.
- The 6 weekend releases are not labels.
- Clarification, written before running: "t+1, t+2" means the next two weekdays (a Friday's window is
  Friday, Monday and Tuesday). The news and history windows (t-1..t-30, t-1..t-20) count calendar days.

**Features.**

- *News*, all from calendar days up to t-1:
  - topic shares (count / all articles): sanctions, energy, defence,
    conflict, military, armed conflict, oil;
  - tone: all articles, sanctions, energy, defence;
  - log article count;
  - the EU-source sanctions share and log count.
- Each news variable enters four ways:
  - the value on day t-1;
  - its mean over t-1..t-3;
  - its mean over t-1..t-7;
  - surprise = the t-1..t-3 mean minus the t-8..t-30 mean.
- Rows with a masked news day in the window are dropped.
- *Calendar*: weekday dummies.
- *History*: log(1 + days since the last release), and the number of
  releases in t-1..t-5 and in t-1..t-20. Past releases are public at t.

**Models.** Hyperparameters are fixed; there is no tuning.

| Name | Features | Model |
|---|---|---|
| R0 base rate | none | training prevalence |
| R1 weekday | calendar | logistic regression |
| R2 history | calendar + history | logistic regression |
| R3 news logistic | calendar + history + news | logistic regression (standardised, L2, C = 1) |
| R4 news boosting | calendar + history + news | HistGradientBoosting (depth 3, learning rate 0.05, 200 iterations) |

**Validation.**

- Walk-forward over the weekday rows, as in the main evaluation (504
  initial dates, 21-date blocks, 5-date embargo).
- Predictions are pooled over all test blocks.

**Metrics.**

- Primary: precision-recall AUC (average precision).
- Also reported: ROC AUC and Brier score.

**Tests.**

- Primary: R3 vs R2 and R4 vs R2, for targets A and B. That is 4 tests;
  they isolate what news adds beyond the release calendar.
- Method: a paired moving-block bootstrap of the difference in average
  precision over test days (blocks of 10 days, 2,000 replications,
  two-sided p). Holm over the 4 tests.
- **"Works"** = Holm p < 0.05 with higher average precision.
- R0 and R1 are reported as the naive baselines; their comparisons are
  descriptive.

**Signal lead (descriptive).**

- R3 for target A is refitted with every news feature shifted k days
  earlier (news up to t-k), for k = 1 to 10. Average precision is reported
  for each k.
- The mean sanctions-topic share from day -10 to day +3 around releases is
  also shown, relative to days -30 to -11.

**DL-025 result (`results/release_prediction/`): 0 of 4 tests work.**

- 1,095 weekday rows; 476 out-of-sample test days, 2024-03-14 to 2026-07-29.
- **Target A** (release on day t, 25% of days): average precision 0.28
  for history, logistic + news and boosting + news alike. News adds +0.006
  and +0.003 (Holm p = 1.0). ROC AUC is 0.50 to 0.53 for every model.
- **Target B** (release within t to t+2, 57% of days): history reaches
  average precision 0.68.
  - Logistic + news is *worse* (0.58, -0.105, Holm p = 0.004): about 50
    news features overfit.
  - Boosting + news: 0.65 (Holm p = 0.98).
- **Major releases within t to t+2** (31 test days, descriptive): history
  0.10, news models 0.07, base rate 0.065.
- **Lead curve:** news never beats history at any lead from 1 to 10 days.
- **News profile around releases:**
  - All releases: the sanctions share is flat or slightly below baseline
    before release, then +0.6 pp on day 0 and day +1.
  - Major releases (post hoc, 30 releases, standard errors ignore overlap):
    +0.9 to +1.8 pp from day -6 to day -1, then +3.6 pp on day 0.
  - So there is a small build-up before big packages, too weak and too
    rare for a model to use.
- **Conclusion:** GDELT topic features do not predict when sanctions are
  released. Coverage reacts on the day of release. The anticipation
  explanation for the price null is therefore at most weakly supported by
  these data; article text or announcement dates would be needed to test it
  properly.

### DL-026 - What makes a sanction newsworthy?

*Written on 14 December 2026, before the news response of any individual
release was computed.* DL-023 found that sanctions-topic coverage rises on
the release day. This analysis asks which releases get more coverage.

**Unit and sample.**

- One row per release date. The 372 releases fall on 318 dates; releases on
  the same date are combined.
- A date is kept if it has at least 15 observed baseline days and both
  window days observed, and if day +1 is before the hold-out start
  (2026-08-03).

**Target.**

- Abnormal sanctions-topic share, in percentage points: the mean share over
  days 0 and +1, minus the mean over days -30 to -6. This is the DL-023
  definition; masked news days are dropped.

**Features.**

- Highest severity that day (1 to 3).
- Issuer: any OFAC, any EU.
- Direction: any tightening, any easing, any mixed.
- Sector tags: one dummy each for finance, energy, defence, technology,
  human rights, trade, media, cyber, territorial integrity, transport,
  grain and metals.
- log(1 + number of entities designated).
- Number of releases that day.
- Weekday: Monday to Friday dummies; Saturday and Sunday together.
- Number of releases in the previous 7 days and in the previous 30 days.
- Days since 24 February 2022, so that fading attention can show up.

**Models.** Hyperparameters are fixed; there is no tuning.

- Mean baseline: the training-set mean.
- OLS on all the features.
- HistGradientBoosting regressor (depth 2, learning rate 0.05, 300
  iterations, minimum 10 rows per leaf).

**Validation.**

- Time-ordered: the first 40% of dates form the initial training set, and
  the remaining dates are split into 6 consecutive test blocks. The model
  is refitted on all earlier dates before each block.
- Metrics: out-of-sample R^2 against the training mean, and MAE.

**Primary tests (3, Holm).**

1. Boosting beats the mean baseline out of sample. Test: paired
   moving-block bootstrap of the squared-error difference (blocks of 5
   dates, 2,000 replications, two-sided).
2. Severity raises coverage. Test: OLS on the full sample, severity
   coefficient > 0, with HAC standard errors (Newey-West, 5 lags, dates in
   order).
3. Attention fades. Test: the same OLS, coefficient on days since the
   invasion < 0.

"Works" = Holm p < 0.05 in the stated direction.

**Descriptive.** Without a test:

- SHAP values of the boosting model fitted on the whole sample: mean
  absolute value per feature, and dependence plots;
- OLS coefficients for issuer, sector and earlier releases;
- OLS out-of-sample R^2.

**DL-026 result (`results/newsworthiness/`): 1 of 3 tests works.**

- 276 release dates, 2022-03-24 to 2026-07-27. The outcome has mean
  +0.59 pp and standard deviation 2.9 pp.
- **Severity works.** +1.2 pp per level (95% CI 0.5 to 1.9; Holm
  p = 0.002). Mean extra coverage is -0.1 pp at severity 1 (188 dates),
  +1.3 pp at severity 2 (55) and +3.2 pp at severity 3 (33).
- **Forecasting single releases does not work.** Out-of-sample R^2 against
  the mean, over 166 test dates from 2023-12 to 2026-07: boosting -0.04,
  OLS -0.13. The MSE gain is not significant (p = 0.71). The effects explain
  the average but are small against noise of about 3 pp.
- **Fading attention is not supported.** The trend is +0.26 pp per year,
  the wrong sign (Holm p = 0.15). 2022 has the lowest values (-0.3 pp).
- **Descriptive:**
  - More releases in the previous 30 days go with less extra coverage per
    release: +1.2 pp with 0-2 releases, -0.1 pp with 9 or more (OLS
    -0.21 pp per release, raw p = 0.012). That fits saturation rather than
    fading: when sanctions dominate the news (2022), one more release
    stands out less.
  - SHAP ranks time, severity, tightening and the number designated
    highest. Releases with more than about 20 designations add +0.6 pp.
  - Issuer, sector and weekday have no clear effect.

### DL-027 - Newsworthiness by topic: energy, defence and tone

*Written on 14 December 2026, before any of these outcomes was computed
release by release.* This extends DL-026 to other news outcomes. The
sample, features, models, validation and HAC OLS are unchanged.

**Outcomes.** All are measured over days 0 and +1, against days -30 to -6:

- abnormal energy-topic share (pp);
- abnormal defence-topic share (pp);
- abnormal sanctions-topic tone (GDELT tone points).

**Primary tests (6, Holm).**

1. Energy share: OLS coefficient on the energy sector tag > 0.
2. Defence share: OLS coefficient on the defence sector tag > 0.
3. Sanctions tone: OLS coefficient on severity < 0 (more severe, more
   negative).
4. to 6. For each of the three outcomes, boosting beats the mean baseline
   out of sample. Test: paired block bootstrap of the MSE difference.

"Works" = Holm p < 0.05 in the stated direction.

**Descriptive.** SHAP importance for each outcome, and all OLS
coefficients.

**DL-027 result (`results/newsworthiness/topics/`): 0 of 6 tests work.**

- **Matched effects:**
  - Energy tag -> energy share: +0.33 pp (p = 0.54).
  - Defence tag -> defence share: -0.84 pp (p = 0.10).
  - Severity -> sanctions tone: +0.13, the wrong sign; tone is *less*
    negative after severe releases (raw p = 0.048, Holm 0.14).
- **Forecasting fails badly for every outcome.** Out-of-sample R^2 against
  the mean:
  - energy: boosting -1.37, OLS -0.29;
  - defence: boosting -0.32, OLS -0.13;
  - tone: boosting -0.16, OLS -0.17.
  The forecast tests are "significant" only because boosting is worse than
  the mean (Holm p 0.00 to 0.02). SHAP shows every boosting model relying
  most on time since the invasion. It learns past regime levels that do not
  carry forward: a time feature in a tree model extrapolates badly.
- **Descriptive** (6 OLS coefficients with raw p < 0.05 out of about 85;
  about 4 are expected by chance):
  - severity raises energy coverage, +1.3 pp per level (p = 0.021);
  - the other five, such as energy-tagged releases having less defence
    coverage, are not interpreted.
- **Conclusion:** beyond the sanctions topic, neither the amount of topic
  coverage nor its tone can be explained by the release's sector, or
  forecast. Severity is the one attribute that moves news.

## Constraints and decisions still to make

- **Interpret small samples cautiously.** Clustered events and test samples
  below 30 rows remain indicative, even over the expanded study period.
- **Preserve the GDELT query evidence.** The SQL used for the BigQuery export
  and the CSV-to-Parquet step behind `Data_news.parquet` are not in the
  repository and should be added. The export and its query
  period should be kept in `data/bronze/news/gdelt/`; GDELT's processing time
  is a conservative availability proxy, not an original-publication timestamp.
- **Keep external source coverage reviewed.** The EU calendar is reviewed
  through October 2026. The coverage audits and candidate script identify
  gaps but cannot invent source material.
