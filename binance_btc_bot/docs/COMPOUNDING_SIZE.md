# Dynamic BTC compounding size

Live identity: `F4H_X16_S65_N6_C98_v1`.

How to start, stop, and restart the process on the live machine: [`OPERATOR_GUIDE.md`](OPERATOR_GUIDE.md).

Authoritative runtime file: `binance_btc_bot/config/binance_bot.yaml`.
This file is the rule. The other machine should pull this repo and use this version. Do not re-introduce a fixed 0.001 BTC ticket or the old 25% / 30% exit on new trades.

Entry is unchanged: E2 signed S, new cross into S >= 0.65 on a closed 4h bar, 6 slots, one position per symbol, 2-hour same-symbol cooldown, no weekend block, spot, no leverage.

## New trades only

1. After each close, and again immediately before each new order, recompute total BTC equity from the Binance spot account.
2. Equity is free BTC + locked BTC + stables converted at BTCUSDT + open alt balances marked at their `*BTC` price. Fees held as BNB count when `BNBBTC` is in the book. Unmapped dust does not inflate equity. This account is spot, so there is no borrowed liability to subtract.
3. Deploy 98% of that equity. Leave 2% undeployed as the operational buffer.
4. Each new position targets:

   `position size = 0.98 × total BTC equity / 6`

5. The target is always that fraction of total equity. It is not `free BTC / empty slots`.
6. The order cannot spend more free BTC than the account has, and open slots already count toward the 98% cap. That is what stops the same BTC being used twice. If free BTC is below the target, the order is smaller than the target or it is skipped. It is not resized from leftover cash as the formula.
7. Apply the new size only to a new entry. Do not resize an open position.
8. New entries use a 20% hard stop and a 20% fixed take-profit. Open trades keep the stop and target stored on that trade.
9. Planned loss on a full-size new trade is `(0.98 / 6) × 20%` of equity, about 3.267%. That is the stop-based risk limit. The old T1 0.5% loss ceiling is not this book: with a 20% stop it would force every trade down to 2.5% of equity and the formula above would never trade.
10. On 0.01 BTC of total equity the next new trade targets `0.00163333` BTC. When equity rises, later trades grow by the same fraction. When equity falls, they shrink by the same fraction.

Example: equity 0.01000000 BTC → new trade 0.00163333 BTC. After the book grows to 0.01100000 BTC, the next new trade is 0.00179667 BTC. A loss that leaves equity at 0.00900000 BTC makes the next new trade 0.00147000 BTC.
