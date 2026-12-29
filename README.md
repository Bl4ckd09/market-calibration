# Are prediction market prices well calibrated, and does the bias last?

**Result.** Polymarket prices were close to the true win rates. A correction learned from markets before July 2026 did not improve prices from July to 15 December 2026.

| Measure, newer part | Corrected method | Original run |
|---|---|---|
| Log loss gain from the correction | -0.0007 (95% range -0.0015 to 0.00004) | -0.0004 (95% range -0.0011 to 0.0003) |
| Brier score, raw price against corrected | 0.1109 against 0.1112 | 0.1110 against 0.1113 |
| Topic and time cells in the average | 23, of which 12 gained | 24, of which 16 gained |

The original run clipped the raw log loss baseline, took the highest price when trades shared a timestamp, and included some June prices for markets scheduled in July. The corrected method fixes all three. It ran on 29 December 2026, after the first score was known and on a newer data release, so it is a check on the first result and not a second independent test.

The rules in [PLAN.md](PLAN.md) were fixed before any result, with one dated change made before the first score. The rescore was planned in the same file before it ran.

![Calibration by topic](results-v2/calibration.png)

Dashed lines are the older part, solid lines the newer part. Jagged lines come from cells with few events. Cells with fewer than 100 newer events are drawn but not counted.

## What it covers

- 1.44 billion trades from [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data), release `v2026-12-24.1`, MIT licence. The original run used `v2026-12-23`, whose data files were later removed upstream.
- 171,577 older markets and 102,334 newer markets, at 30 days, 7 days, 1 day and 1 hour before the scheduled time.

## Patterns, not tests

- In 20 of 23 newer cells the slope is above 1, so prices were slightly too close to 50%. The older part shows this in 18 of 23. These slopes have no error ranges here.
- The largest loss was in stocks and commodities at 7 days (-0.015), a cell with 158 newer events. Without it the average gain would be close to zero. This was looked at after scoring.

## Limits

- The data has no resolution time. "Time left" is time to a scheduled time, and a result can be known before that.
- 194 of 200 topic labels were right when an AI assistant read them one by one (`topics_sample-v2.csv`). "Other" holds some markets that belong elsewhere.
- Last trades sit on the bid or the ask. No fees or spreads are modelled, so nothing here is a trading result.
- Related markets can sit in separate events, so the range may be too narrow.
- Earlier studies measured the bias itself, for example [arXiv 2602.19520](https://arxiv.org/abs/2602.19520).

## Corrected method

The corrected analysis (`causal-v2`) keeps the original event split. For the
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

## Run it

The commands use `data/snapshots-v2.parquet` and `results-v2/`.
Scoring checks the snapshot digest recorded during fitting and refuses
a second run in the same results directory. To repeat the published run, pass `--results-dir` with a new folder to `fit` and `score`.

```bash
bash data/fetch.sh                  # 5.8 GB, resumes by month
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
