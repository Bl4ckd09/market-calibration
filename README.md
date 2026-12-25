# Are prediction market prices well calibrated, and does the bias last?

**Result.** Polymarket prices were close to the true win rates. A correction learned from markets before July 2026 did not improve prices from July to 15 December 2026.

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

## Run it

```
bash data/fetch.sh                  # 5.8 GB, resumes by month
uv run test_calibrate.py
uv run calibrate.py snapshots       # about 2 minutes
uv run calibrate.py fit
uv run calibrate.py score --topic-matches 194   # refuses to run twice
```
