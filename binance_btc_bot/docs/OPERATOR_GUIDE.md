# How to run and restart the live bot

This is the Binance **spot** ALT/BTC compounding bot (`binance_btc_bot`).
It is not the MEXC / `btcc_m` product.

Live identity: **`F4H_X16_S65_N6_C98_v1`**.

- Entry: E2 signed S, **NEW_CROSS** into `S >= 0.65` on a closed 4h bar.
- New trades: **20% stop / 20% take-profit**, 5-day time exit.
- Size of each **new** trade: `0.98 × total BTC equity / 6`.
- Open trades keep the size and OCO they already have.
- Full size rule: [`COMPOUNDING_SIZE.md`](COMPOUNDING_SIZE.md).
- Runtime config: `binance_btc_bot/config/binance_bot.yaml` (on disk this file stays `live.enabled=false` / `dry_run=true`). Real orders only happen through `--live3-arm --authorize-live`.

If the process is not running, **nothing new is entered**, and the 5-day time exit does not fire. Exchange OCOs (stop / take-profit) stay on Binance until they fill or you cancel them.

---

## 1. On the live machine, open a terminal

Typical Linux path (change it if your clone lives elsewhere):

```bash
cd ~/Desktop/BTCC
# if the clone is elsewhere, for example:
# cd /home/reza/Desktop/BTCC

source .venv/bin/activate
```

Windows (only if that machine uses PowerShell):

```powershell
cd C:\Users\YOU\Desktop\BTCC
.\.venv\Scripts\Activate.ps1
```

---

## 2. Pull the latest rules from GitHub

Do this **before** starting, if the other computer already pushed a config change:

```bash
git status
git pull origin main
python -m binance_btc_bot --check-config
```

`--check-config` must print `STATUS: OK` and `F4H_X16_S65_N6_C98_v1`.

If `git pull` complains about local edits, do not overwrite blindly. Commit or stash them, pull, then start. Do not stash-pop old take-profit / size hacks on top of this version.

---

## 3. Is the bot already running?

In the same terminal:

```bash
pgrep -af "binance_btc_bot"
# or:
ps aux | grep -E "binance_btc_bot|live3-arm" | grep -v grep
```

If you use **tmux**:

```bash
tmux ls
tmux attach -t btcc
```

- If you see `python -m binance_btc_bot --live3-arm --authorize-live` and the log is still moving, it is already live. Leave it.
- Telegram `/status` also tells you whether the loop is up. Telegram `/stop` **stops new entries** but does **not** always kill the Python process. To fully restart after a code pull, stop the process (step 4) and arm again (step 5).

---

## 4. Stop the bot

**Preferred, if you are in that terminal:** `Ctrl+C`.

Wait until it prints that it stopped (or the prompt comes back). Open positions stay on Binance with their OCOs.

If you are in another window and it is still running:

```bash
pkill -f "python -m binance_btc_bot"
# confirm it is gone:
pgrep -af "binance_btc_bot" || echo "stopped"
```

Telegram:

| Command | What it does |
|---|---|
| `/pause` | No new entries; process can stay running |
| `/stop` | Stopped mode; existing positions untouched |
| `/emergency` then `/confirm_emergency` | Emergency halt |
| `/restart` | Clears a **safety halt** after checks. This is **not** a process restart after `git pull`. |

---

## 5. Start (or restart) live trading

`.env` on that machine must already have:

```
LIVE_TRADING_ENABLED=true
BINANCE_LIVE3_AUTHORIZED=true
```

plus the Binance API key / Ed25519 PEM path and Telegram token. YAML on disk stays dry; the arm command overlays live in memory.

Keep the session alive when you close Cursor / SSH. **tmux** is the usual way on Linux:

```bash
cd ~/Desktop/BTCC
source .venv/bin/activate

tmux new -s btcc
# inside tmux:
python -m binance_btc_bot --live3-preflight
# only if that report is PASS:
python -m binance_btc_bot --live3-arm --authorize-live
```

Detach from tmux without killing the bot: `Ctrl+B`, then `D`.
Reattach later: `tmux attach -t btcc`.

Without tmux, run the same `python -m ... --live3-arm --authorize-live` in a GNOME Terminal that you leave open.

You should see lines like `LIVE3_ARMED` and `WAITING_GENUINE_CROSSES`. Leave that process running.

The **first** start after a long downtime can sit several minutes while it backfills 1m bars for the 4h score. Later starts only fetch missing bars.

---

## 6. Restart after a pull (short checklist)

```bash
cd ~/Desktop/BTCC
source .venv/bin/activate
tmux attach -t btcc          # or find the old terminal
# Ctrl+C in that session
git pull origin main
python -m binance_btc_bot --check-config
python -m binance_btc_bot --live3-preflight
python -m binance_btc_bot --live3-arm --authorize-live
# Ctrl+B, D  if you are in tmux
```

Do **not** run two `--live3-arm` processes at the same time.

---

## 7. Safe checks (no orders)

```bash
python -m binance_btc_bot --check-config
python -m binance_btc_bot --status
python -m binance_btc_bot --live3-preflight
```

Paper / dry pipeline (does not arm live):

```bash
python -m binance_btc_bot --stage dry
```

---

## 8. Telegram while it is running

| Command | Use |
|---|---|
| `/status` `/positions` `/balance` `/health` | Read-only |
| `/risk` | Safety manager + protection |
| `/pause` `/resume` | New entries off / on |
| `/restart` | After a **SAFETY_HALT** (two hard stops). Existing positions stay. |
| `/close SYMBOL` then `/confirm` | Flatten one symbol |
| `/close_all` then `/confirm` | Flatten all |

`/resume` cannot bypass a safety halt. Use `/restart` after you have checked the book.

---

## 9. What not to do

- Do not set `live.enabled: true` in the YAML on disk. Arm with `--live3-arm --authorize-live`.
- Do not start live without `--authorize-live`.
- Do not run `--live3-arm` and `--first-trade` together, or two live processes.
- Do not flatten leftover dust unless you mean to. Leftovers do not occupy the 6 slots; the bot skips new entries on those symbols.
- Kill switch: set `LIVE_TRADING_ENABLED=false` in `.env` and restart. No orders even if someone tries to arm.

---

## 10. If it will not start

1. `python -m binance_btc_bot --check-config` — version and freeze errors.
2. `python -m binance_btc_bot --live3-preflight` — missing keys, IP, or kill switch.
3. Confirm `.env` has `LIVE_TRADING_ENABLED=true` and `BINANCE_LIVE3_AUTHORIZED=true`.
4. Confirm you are in the venv (`which python` should be `.../BTCC/.venv/bin/python`).
5. Confirm only one bot process (`pgrep -af binance_btc_bot`).
