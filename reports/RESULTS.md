# Latest pipeline snapshot

Generated on 30 November 2026 with:

```bash
python sanctions_forecasting/run_pipeline.py --use-saved-events
```

This is a seven-asset run using the configured active universe. The unusable
`TTF_GAS` Yahoo series was removed from that universe.

## Inputs used

- News: `data/manual/Data_news.parquet`, transformed into 975,734 usable
  articles and 1,690 daily rows. The modelling window begins on 1 March 2022,
  the first observed news date, rather than treating the earlier unavailable
  corpus as zero news.
- Events: 241 relevant sanctions events: 232 OFAC and 9 EU. The EU calendar
  ends on 21 July 2022, so it is not a complete 2022--2026 authority comparison.
- Prices: all seven retained assets passed the configured 95% coverage/60-observation
  gate. The detailed audits are in `data/gold/quality/`.

## Current result

The pipeline now produces price-only, sanctions, sentiment, full-GDELT-news,
and combined ablations for one- and five-session horizons. See
`data/gold/models/ablation_results.csv`.

Do not yet claim that news or sanctions improve forecasts: the current
single chronological split does not show a consistent RMSE improvement over
the zero-return benchmark, and the event calendar is incomplete. The next
research step is rolling, asset-aware validation after completing the EU
calendar and resolving the gas-price source.

## Reproduce or refresh

Install dependencies from the repository root, then run the command above for
the cached diagnostic. Use `--refresh-news` after replacing the Parquet or
adding raw GDELT CSV exports. A normal run deliberately stops if a configured
price series is incomplete or news is unavailable.

## Pending: war-news separation (DL-016)

The evaluator now runs each sanctions comparison with and without war news
held fixed (W1, M5-M9). The snapshot above predates this change and PR 1
(it has no M4 rows). Re-run `run_pipeline.py --use-saved-events` and
`run_evaluation.py`, then summarise `results/separation.csv` here. The key case
is ITA at 5 days, where M2 beat B1 (Clark-West, Holm p = 0.029) in the old run.
