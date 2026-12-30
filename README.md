# How well calibrated are Polymarket prices, and who overpays?

This repo holds three studies of Polymarket prices. Each one had its rules written down before it was scored.

| Question | Answer |
|---|---|
| Do buyers of combos with 3 or more legs overpay? | Yes. They paid 19.5% on average for combos that won 18.4% of the time |
| Can a correction learned from old prices improve new ones? | No. Prices were already close to the true win rates |
| Does following wallets with a good record beat the price? | No. Their skill lasts, but adding it to the price did not improve it |

## Combos: longer ones cost too much

A combo is one bet that pays only if every leg wins. This test covers 463,566 combos bought from 1 September to 15 December 2026, with 3 or more legs, each from a different event. Each combo counts once, at its first purchase in the period.

| Legs | Combos | Paid | Won | Overpaid, in points (95% range) |
|---|---|---|---|---|
| 3 or more (main test) | 463,566 | 19.5% | 18.4% | 1.1 (0.2 to 1.9) |
| 3 | 146,293 | 28.1% | 27.2% | 0.9 (0.05 to 1.7) |
| 4 | 101,202 | 21.8% | 20.6% | 1.2 (0.3 to 2.1) |
| 5 | 65,527 | 17.5% | 16.5% | 1.0 (-0.05 to 2.0) |
| 6 or more | 150,544 | 10.4% | 9.2% | 1.2 (0.3 to 2.0) |
| 2 (comparison) | 214,017 | 35.9% | 36.0% | -0.1 (-0.7 to 0.5) |

- Buyers paid 5.9% more than the win rate. The plan set 5% as the line for a large gap, so this only just clears it, and the true gap could be much smaller.
- Across all purchases, a dollar spent returned about 93 cents before fees. No range was computed for that figure.
- The price was about 8% above the legs' last trade prices multiplied together, in the 248,099 combos where every leg had traded in the hour before. That comparison does not depend on who won. Part of it can be the normal gap between buying and selling prices.

The evidence has weak spots. Counting every purchase instead of each combo once, the gap is 0.8 points and the range includes zero (-0.2 to 1.9). September and November also have ranges that include zero on their own. Popular legs appear in many combos, so the ranges may be too narrow.

The rules are in [COMBO_PLAN.md](COMBO_PLAN.md). Two weeks each of July and August were explored first, and the plan says what was seen. A study of [Kalshi parlays](https://arxiv.org/abs/2607.14430) also found them overpriced.

## Wallets: skill lasts but adds nothing to the price

Wallets were ranked by their record up to the end of December 2025, then followed through January 2026. The top tenth kept doing better than the bottom tenth (gap 0.050 in the plan's skill score, 95% range 0.027 to 0.074). Adding that record to the market price did not improve it.

| Time before the scheduled end | Log loss gain (95% range) | Needed |
|---|---|---|
| 1 day | -0.00003 (-0.00014 to 0.00007) | 0.001 |
| 1 hour | 0.00002 (-0.00005 to 0.00009) | 0.001 |

The plan said to stop below 0.001, so the study stopped there. The rules are in [WALLET_PLAN.md](WALLET_PLAN.md). No single wallet is reported.

## Corrected scores

Two bugs were fixed after scoring. The combo price-to-legs ratio was an average that broke on tiny values, and the wallet test split days at noon UTC. No verdict changed. The first scores are in `score.json` and the reruns, used above, are in `score-fixed.json`, under `results-combo/` and `results-wallet/`.

Trades in the same second have no recorded order. When a combo was bought twice in its first second, a rerun can pick either purchase, so the last digits can differ slightly from the saved files.

## Calibration: does the bias last?

Polymarket prices were close to the true win rates. A correction learned from markets before July 2026 did not improve prices from July to 15 December 2026.

| Measure, newer part | Corrected method | Original run |
|---|---|---|
| Log loss gain from the correction | -0.0007 (95% range -0.0015 to 0.00004) | -0.0004 (95% range -0.0011 to 0.0003) |
| Brier score, raw price against corrected | 0.1109 against 0.1112 | 0.1110 against 0.1113 |
| Topic and time cells in the average | 23, of which 12 gained | 24, of which 16 gained |

The original run clipped the raw log loss baseline, took the highest price when trades shared a timestamp, and included some June prices for markets scheduled in July. The corrected method fixes all three. It ran on 29 December 2026, after the first score was known and on a newer data release, so it is a check on the first result and not a second independent test.

The rules in [PLAN.md](PLAN.md) were fixed before any result, with one dated change made before the first score. The rescore was planned in the same file before it ran.

![Calibration by topic](results-v2/calibration.png)

Dashed lines are the older part, solid lines the newer part. Jagged lines come from cells with few events. Cells with fewer than 100 newer events are drawn but not counted.

### What it covers

- 1.44 billion trades from [SII-WANGZJ/Polymarket_data](https://huggingface.co/datasets/SII-WANGZJ/Polymarket_data), release `v2026-12-24.1`, MIT licence. The original run used `v2026-12-23`, whose data files were later removed upstream.
- 171,577 older markets and 102,334 newer markets, at 30 days, 7 days, 1 day and 1 hour before the scheduled time.

### Patterns, not tests

- In 20 of 23 newer cells the slope is above 1, so prices were slightly too close to 50%. The older part shows this in 18 of 23. These slopes have no error ranges here.
- The largest loss was in stocks and commodities at 7 days (-0.015), a cell with 158 newer events. Without it the average gain would be close to zero. This was looked at after scoring.

### Limits

- The data has no resolution time. "Time left" is time to a scheduled time, and a result can be known before that.
- 194 of 200 topic labels were right when an AI assistant read them one by one (`topics_sample-v2.csv`). "Other" holds some markets that belong elsewhere.
- Last trades sit on the bid or the ask. No fees or spreads are modelled, so nothing here is a trading result.
- Related markets can sit in separate events, so the range may be too narrow.
- Earlier studies measured the bias itself, for example [arXiv 2602.19520](https://arxiv.org/abs/2602.19520).

### Corrected method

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

## Tried without success

These were quick checks on markets before July 2026, or on a few weeks of combos. They were not planned tests, so treat them as leads that did not work out.

- Separate corrections by topic, boosted trees and earlier prices gave no useful gain.
- Making the prices in one event add up to 100% helped slightly at 7 days and nowhere else.
- Free weather forecasts added nothing to 1-day temperature markets. The link between markets and weather stations was not checked.
- In markets with little trading, a correction helped only at 7 days with under $10 traded.
- Combo prices predicted results about as well as the legs' prices multiplied together.

## Run it

### Calibration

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

### Combos and wallets

Both need `data/markets.parquet` and `data/trades/` from `data/fetch.sh`, and the wallet study also needs `data/snapshots-v2.parquet`. Pass a new `--results-dir`, because scoring refuses to overwrite a saved result.

```bash
uv run test_combos.py
uv run combos.py fetch              # about 1 GB
uv run combos.py score --results-dir my-combo

uv run test_wallets.py
uv run wallets.py fetch
uv run wallets.py score --results-dir my-wallet
```
