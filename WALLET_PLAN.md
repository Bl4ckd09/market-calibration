# Wallet pilot plan

Written on 30 December 2026, before any wallet result was computed.

**Question.** Do wallets that were right before add anything to the market price?

**Data.** `quant` table, release `v2026-12-24.1`, trades from October 2025 to January 2026. Only markets scheduled before 1 February 2026 are read. April to June 2026 is kept for a full test. Wallet addresses are turned into numbers when read, and no single wallet is reported.

**Positions.** A trade counts for the maker and, with the opposite sign, for the taker. Only trades at least 1 hour before the scheduled time and priced from 0.02 to 0.98 count. `q` is YES tokens bought minus sold.

**Skill.** For each wallet and event, `z = sum(q * (outcome - price)) / sum(|q| * sqrt(price * (1 - price)))`. If prices are fair, its mean is zero. Skill is `sum(z) / (events + 20)`, for wallets with at least 10 finished events. Other wallets get no score. A market counts as finished 3 days after its scheduled time, because the data has no resolution time.

**Skill dates.** Blend training uses December markets, with skill from markets finished before 1 December. The test uses January markets, with skill from markets finished before 1 January. Skill is frozen for the month.

**Signal.** For each market and snapshot (1 day, 1 hour), using only trades at or before the snapshot: net each wallet's `q` in the market, take `risk = |q| * mean price paid for its side`, then `S = sum(skill * sign(q) * sqrt(risk)) / sum(sqrt(risk))` over scored wallets. `S` is 0 when there are none. `S` is divided by its December standard deviation for that snapshot.

**Test 1, does skill last?** Split wallets scored on 1 January into ten equal groups by skill. Take the mean January `z` per wallet and event for the top group minus the bottom group. The 95% range redraws whole dates 1,000 times. Pass if the range is above zero.

**Test 2, does it add to the price?** Fit on December, score on January, each event weighted equally. Compare logistic(logit price, S) with logistic(logit price). Gain is the log loss of the second minus the first. The 95% range redraws whole dates.

**Controls.** The same blend with skill shuffled among scored wallets that have a similar number of events, and the same blend with every scored wallet given skill 1. A signal that only the real scores carry should beat both.

**Decision.** Go to the full test only if test 1 passes, and in test 2 the gain is at least 0.001 at one snapshot and larger than both controls there. Otherwise stop. Nothing is tuned after the January result is seen. A later full test would need a gain of at least 0.002 on April to June.

**Known limits.** Positions opened before October 2025 are missed. A result can be known before the scheduled time. One person can hold many wallets. Splits and merges of tokens are not in the trade table. January is one month, so a small gain can be missed.
