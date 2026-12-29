# Test plan

Written on 25 December 2026, before any price was compared with any outcome. Only market metadata, trade times and trade volumes were looked at first.

**Question.** Polymarket prices are known to be biased in some topics. Does a correction learned from markets that ended before July 2026 still improve prices from July to December 2026?

**Data.** `SII-WANGZJ/Polymarket_data`, release `v2026-12-23` (MIT). Tables `markets` and `quant`. The price is always the price of the first listed answer (`token1`).

**Markets kept.**
- Closed, with a final price of at least 0.99 or at most 0.01 for the first answer. The outcome is 1 or 0.
- Scheduled time on or before 15 December 2026. Later markets that already closed are mostly ones that ended early, which would bias the result.

**Scheduled time.** The data has no resolution time.
- Default: the listed `end_date`.
- If the event slug holds a full date (YYYY-MM-DD) and `end_date` is not between that date 00:00 UTC and 36 hours later, use that date at 12:00 UTC. Reason: many US sports markets list an end date 7 days after the game. These fallback markets are left out of the 1 hour snapshot.
- Some topics trade for some hours after the listed end. "Time left" is therefore time to the scheduled time, not to the result.

**Snapshots.** 30 days, 7 days, 1 day and 1 hour before the scheduled time. The price is that of the last trade at or before the snapshot, at most 48, 24, 6 and 1 hours old. At least $1,000 must have traded in the market before the snapshot. Final volume is not used as a filter, because it is not known at the time.

**Topics.** Set by fixed rules on slug and title: sports, esports, weather, crypto up or down, crypto price levels, stocks and commodities, politics and world, posts and culture, other. The rules are checked by hand on 200 random markets and must be right for at least 95% before scoring.

**Split.** By event. An event belongs to the older part if all its markets are scheduled before 1 July 2026, and to the newer part if all are scheduled on or after that date. Events across the line are dropped.

**Correction.** Logistic regression of the outcome on the log odds of the price (clipped to 0.005 to 0.995), with an intercept and a slope, for each topic and snapshot. Every event has equal total weight. A cell with fewer than 200 older events uses the fit of all topics for that snapshot. No other settings are tuned.

**Main measure.** Log loss of the raw price minus log loss of the corrected price in the newer part. Each event counts equally inside a cell. Cells with at least 100 newer events count equally in the average. The 95% range redraws whole events 1,000 times, with the correction held fixed.

**The bias lasts** only if that range is above zero.

**Also reported.** Win rate against price in ten bands by topic and snapshot, the slope in each part, and Brier score. These describe the data and do not change the verdict.

**The newer part is scored once.** Any later change is reported as a later change.

**Change made on 25 December 2026, before the newer part was scored.** The 1 hour snapshot is dropped for esports. About 98% of those prices were already below 0.03 or above 0.97, and trading usually stopped about an hour before the listed end, so the matches were over. This was seen from prices and trade times, without outcomes. The older part had been fitted once by then, and is fitted again without these rows.

**Known limits.**
- The result can be known before the scheduled time in other topics too. One example is a city's highest temperature when the listed end falls in its evening.
- The last trade can sit on the bid or the ask, so a small gap is not a trading profit. No fees or spreads are modelled.
- Events are treated as independent. Markets on the same game or the same coin can be separate events, so ranges can be too narrow.
- Polymarket's mix of markets changes a lot over time.
- Published studies already report the bias itself (arXiv 2602.19520 and others). Only the later-months check is new here.

**Rescore planned on 29 December 2026, after the first score was known.** The first run had three faults, listed in the README. The corrected method (`causal-v2`) is run once on release `v2026-12-24.1`, because the files of `v2026-12-23` were removed upstream. The split, topics, snapshots, correction, main measure and pass rule stay the same. The July to December markets were already scored once, so this run is a diagnostic. It cannot count as a fresh test, whatever it shows. The original numbers stay in `results/`.
