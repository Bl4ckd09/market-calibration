# Are prediction market prices well calibrated, and does the bias last?

**Historical study.** The figures below come from the original run in
`results/`. That run clipped the raw log loss baseline, took the highest
price when trades shared a timestamp and included some June observations
for markets scheduled in July. The revised method has no historical score yet.

**Original result.** Polymarket prices were close to the true win rates. A correction learned from markets before July 2026 did not improve prices from July to 15 December 2026.

| Measure, newer part | Value |
|---|---|
| Log loss gain from the correction | -0.0004 (95% range -0.0011 to 0.0003) |
| Brier score, raw price against corrected | 0.1110 against 0.1113 |
| Topic and time cells in the average | 24, of which 16 gained |

The rules in [PLAN.md](PLAN.md) were fixed before any result, with one dated change made before the newer part was scored. The newer part was scored once.

![Calibration by topic](results/calibration.png)

Dashed lines are the older part, solid lines the newer part. Jagged lines come from cells with few events. Cells with fewer than 100 newer events are drawn but not counted.

## What it covers

- 1.44 billion trades from [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data), release `v2026-12-23`, MIT licence.
- 171,577 older markets and 103,039 newer markets, at 30 days, 7 days, 1 day and 1 hour before the scheduled time.

## Patterns, not tests

- In 21 of 24 newer cells the slope is above 1, so prices were slightly too close to 50%. The older part shows this in 17 of 24. These slopes have no error ranges here.
- The largest loss was in stocks and commodities at 7 days (-0.015), a cell with 159 newer events. Without it the average gain would be 0.0002. This was looked at after scoring.

## Limits

- The data has no resolution time. "Time left" is time to a scheduled time, and a result can be known before that.
- 194 of 200 topic labels were right by hand check (`topics_sample.csv`). "Other" holds some markets that belong elsewhere.
- Last trades sit on the bid or the ask. No fees or spreads are modelled, so nothing here is a trading result.
- Related markets can sit in separate events, so the range may be too narrow.
- Earlier studies measured the bias itself, for example [arXiv 2602.19520](https://arxiv.org/abs/2602.19520).

## Revised method

The revised analysis (`causal-v2`) keeps the original event split. For the
newer sample, both the snapshot and the trade supplying its price must fall
on or after July 1, 2026 at 00:00 UTC. Earlier trades can still contribute
to cumulative volume. The data lacks resolution timestamps, so this cutoff
cannot establish when every training outcome became public.

The trade files have second precision and no sequence field. When multiple
trades share the latest eligible second, each contributes equally to the
mean price. This is an estimate of the price in that second.

Raw log loss uses the observed price. Prices outside the open interval
(0, 1) stop scoring. Only the regression input uses the original clipping
limits of 0.005 and 0.995. The score reports the slope used for the
correction in `applied_slope` and identifies pooled fits in `used_pooled`.
The two diagnostic slopes describe separate fits to each period.

## Run the revised analysis

The revised commands use `data/snapshots-v2.parquet` and `results-v2/`.
Scoring checks the snapshot digest recorded during fitting and refuses
a second run in the same results directory.

```bash
bash data/fetch.sh
uv run test_calibrate.py
uv run calibrate.py snapshots
uv run calibrate.py topics-sample
uv run calibrate.py fit
```

Check the 200 labels in `data/topics_sample-v2.csv` by hand. Use the new
count of correct labels for `TOPIC_MATCHES`. Scoring requires at least 190.

```bash
uv run calibrate.py score --topic-matches "$TOPIC_MATCHES"
```
