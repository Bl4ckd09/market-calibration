# Combo test plan

Written on 30 December 2026, before any price paid in September to December was compared with a result.

**Question.** Do people who buy Polymarket combos with 3 or more legs pay more than the combos are worth?

**What was seen first.** Purchases of 6 to 19 July and 10 to 23 August 2026 were explored. Counting each combo once, buyers paid 2.3 points (July) and 1.6 points (August) more than the win rate. Combos with 2 legs showed no steady gap. Overall win rates by number of legs were also seen for all settled combos, September to December included, but not next to the price paid.

**Data.** `orderfilled`, `combos` and `markets`, release `v2026-12-24.1`. Purchases from 1 September to 15 December 2026 UTC.

**Purchases kept.** The buyer's own order record (the row where `taker` is the exchange), paid in USDC for the combo's YES token. The combo has 3 or more legs, each from a different event. Price is USDC divided by tokens, before fees, from 0.001 to 0.999. Every leg's listed end is on or before 15 December 2026 and every leg is settled at 0 or 1. A combo wins if every leg wins.

**Main measure.** Each combo counts once, at its first kept purchase. Overpayment is the mean of price minus result (1 or 0). The 95% range redraws blocks of 3 days, by purchase date, 2,000 times with seed 1606.

**Verdict.** Buyers overpay if the range is above zero. The result is called large only if the mean price is also at least 5% above the win rate. If the range includes zero, the answer is not shown. The period is scored once.

**Also reported, without changing the verdict.**
- The same measure for 3, 4, 5 and 6 or more legs, for 2 legs, for every purchase, and weighted by dollars.
- Money returned per dollar spent, before fees.
- Markup: price against the legs' last trade prices multiplied, where every leg traded in the hour before. This does not depend on who won, so it helps to separate the markup from lucky or unlucky legs.
- Each month on its own.
- Combos with a leg settled between 0 and 1 are left out. The main measure is repeated counting them as wins when all other legs won, which is the case most against the claim.

**Known limits.** Popular legs appear in many combos, so blocks of dates may still understate the uncertainty. Last trades are not quotes, so part of the markup can be the normal gap between buying and selling prices. Fees are left out, which makes the overpayment look smaller. Combos that were never bought are not seen.
