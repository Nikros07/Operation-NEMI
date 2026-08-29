# Apex Capital — Architecture Audit

**Date:** 2026-08-28
**Subject:** `C:\Users\spide\Desktop\Nick\apex` — GitHub `Nikros07/Apex-Capital`
**Scope:** 23 Python files, 3,840 LOC, HEAD `64945cb`
**Purpose:** Establish what NEMI inherits, what it refactors, and what it must not carry forward.

---

## 1. What Apex Capital actually is

Apex Capital is a **live-trading LLM agent committee** with a FastAPI/WebSocket dashboard.
It is not a quantitative research system. There is no backtester, no historical validation,
no benchmark, and no test suite. It trades a simulated €10,000 book on decisions produced
by free-tier language models.

The pipeline (`agents/cio.py: run_pipeline`):

```
Elena (macro)  →  yfinance 6mo daily OHLCV  →  compute_indicators
                        ↓
        Kai (technical) ‖ Sophie (fundamental) ‖ Alex (research)
                        ↓
                 Jordan (sentiment)
                        ↓
                  Viktor (risk)
                        ↓
     Committee: Leo (bull) → Nina (bear) → Marcus (verdict)
                        ↓
              Dante (devil's advocate, only if INVEST)
                        ↓
                   execute_buy()
```

Eight LLM personas, nine sequential/parallel model calls per ticker analysed.

---

## 2. Critical findings

### 2.1 The system is engineered to trade regardless of signal quality — BLOCKER

This is the single most capital-destructive property in the codebase, and it is not a bug.
It is deliberate, and implemented in four independent places that reinforce each other:

| Location | Mechanism |
|---|---|
| `scheduler.py: run_watchlist_scan` | If a scan produces no trade, calls `run_forced_trade` |
| `scheduler.py: run_deep_scan` | If top-10 all return WAIT/PASS, calls `run_forced_trade` |
| `scheduler.py: _daily_min_trade_job` | 21:30 daily: if no BUY today, calls `run_forced_trade` |
| `portfolio.py: _trigger_reinvest` | After *every* sell, 5s later calls `run_forced_trade` |

And `run_forced_trade` itself has a **Stage 2 hard bypass** that skips the LLM entirely and
buys the highest-scored ticker using a fabricated analysis object:

```python
fake_result = {
    "verdict": "INVEST",
    ...
    "risk_verdict": "ACCEPTABLE",
}
trade = await portfolio_manager.execute_buy(ticker, fake_result)
```

The docstring states the intent plainly: *"Guaranteed to execute a trade as long as there is
any cash and a free slot."*

The bias is reinforced at the prompt layer. Marcus's system prompt (`committee.py`) reads:
*"Apex Capital is a hedge fund that MUST generate returns. Sitting in cash is a missed
opportunity. You are PROACTIVE... default to INVEST."*

**Consequence:** the measured performance of Apex Capital carries almost no information about
signal quality. A system that must trade has an expectancy determined by its forced trades,
not its good ones. NEMI §20 makes NO-TRADE mandatory — this is a direct, irreconcilable
conflict. Every forced-trade path must be deleted, not tuned.

### 2.2 There is no backtester — BLOCKER

Zero historical validation exists. No walk-forward, no out-of-sample split, no Monte Carlo,
no benchmark comparison. The strategy's thresholds (`_score_ticker`, RSI 40/60, volume 1.2x,
`macd_diff` 0.3) are unvalidated guesses hand-tuned against live behaviour.

NEMI's entire premise (§33–§39, §48) is that expectancy is *demonstrated* before capital is
committed. This must be built from nothing, and it is the highest-value component in the project.

### 2.3 The LLM is the decision core — ARCHITECTURAL INVERSION

NEMI §29 is explicit: deterministic Python owns indicators, risk, sizing, scoring; AI is
auxiliary. Apex inverts this. The buy/sell verdict comes from `Marcus`, an LLM, running on a
rotating pool of nine free models (`base.py: FREE_MODELS`) selected by whichever is not
currently rate-limited.

Two consequences:

- **Decisions are not reproducible.** The same ticker, same data, same minute can yield INVEST
  from one model and PASS from another. NEMI §45 requires every decision be reproducible.
  It cannot be, by construction.
- **Quality is unbounded below.** `gemma-4-26b` and `nemotron-nano-9b` make capital allocation
  decisions whenever the larger models are throttled.

The *deterministic* parts of Viktor are genuinely good and are the thing worth keeping — see §3.

### 2.4 Concurrent read-modify-write on the portfolio — DATA-LOSS BUG

`get_portfolio()` → mutate dict → `update_portfolio()` is not atomic, and at least four
coroutines run it concurrently:

- `_monitor_job` — every minute, 08:00–23:00
- `execute_buy` / `execute_sell` — from scan tasks
- `_trigger_reinvest` — spawned as a detached task after every sell
- `_run_analysis` / `_run_scan` — spawned by API endpoints via `asyncio.create_task`

`monitor_positions` is the worst offender: it re-reads the portfolio *inside* its per-ticker
loop and writes back a full positions dict built from a stale snapshot. A BUY landing mid-loop
is silently erased. There is no locking anywhere in the codebase.

### 2.5 Contributions would corrupt all performance metrics — DESIGN BUG

`INITIAL_VALUE = 10_000.0` is a hardcoded class constant used as a permanent denominator:

```python
total_pnl     = total_value - self.INITIAL_VALUE
total_pnl_pct = total_pnl / self.INITIAL_VALUE * 100
```

NEMI §28 requires monthly contributions, and requires that *capital added* be distinguishable
from *investment performance*. Under this formula a €500 deposit reads as +5% return. Correct
handling needs time-weighted return with an explicit cashflow ledger.

### 2.6 Forced churn on top of forced entry

Three mechanisms eject positions on schedule rather than on evidence:

- `DEAD_MONEY_48H` — sells any position held 48h with under 1.5% gain. On daily bars, 48h is
  two candles. That is noise, and it caps every winner's runway.
- `_free_capital_for_new_position` — sells the weakest position to fund a new forced buy.
- Breakeven stop after partial TP — moves the stop to entry immediately, which NEMI §22
  explicitly flags as needing validation rather than assumption.

Combined with §2.1: positions are opened without edge and closed without evidence.

---

## 3. What is worth keeping

| Component | Verdict | Note |
|---|---|---|
| `market.py: compute_indicators` | **Reuse, refactor** | Indicator math (RSI/EMA/MACD/ATR/BB/vol) is correct. NaN guards use the `x != x` idiom — works, but replace with `pd.isna`. Must be vectorised to return full series, not `.iloc[-1]` scalars, for backtesting. |
| `risk.py` deterministic block | **Reuse, promote** | ATR stop distance, 1% risk sizing, VIX regime multipliers, drawdown circuit breaker, consecutive-loss cooling. Real quant logic wrapped in an LLM call that adds nothing. Extract as a pure module. |
| `market.py` async-executor + retry | **Reuse** | Clean `run_in_executor` wrapping of blocking yfinance with exponential backoff. |
| `base.py` OpenRouter → Gemini fallback | **Reuse, refactor** | Matches NEMI §30–31 well. Needs a cost/budget ledger (§32) and complexity-based model tiering, both absent. |
| `main.py` FastAPI + WebSocket manager | **Reuse** | Solid dashboard transport with heartbeat and dead-socket reaping. |
| `utils/db.py` SQLite/Turso dual backend | **Partial** | Connection handling fine. Schema inadequate — no bars table, no EV, no regime, no cashflows, no decision log. |
| `fetch_next_earnings` | **Reuse** | Handles both modern dict and legacy DataFrame yfinance returns. |
| `scheduler.py` APScheduler skeleton | **Structure only** | Job wiring fine; every job body needs replacing. |
| Agent personas / committee theatre | **Discard** | Nine LLM calls per ticker to produce a verdict deterministic code should own. Retain one narrow role: news/context interpretation (§15). |
| All forced-trade paths | **Delete** | See §2.1. |

---

## 4. Gaps against the NEMI brief

| Brief § | Requirement | Apex status |
|---|---|---|
| §5 | Benchmark strategy | Absent |
| §8 | Local archive, incremental updates | Absent — refetches 6mo per ticker per scan |
| §9/§11 | Multi-timeframe (1m…1D) | Absent — daily bars only, despite the claim |
| §13 | Market regime engine | Absent (VIX buckets only) |
| §17 | Expected value | Absent — never computed anywhere |
| §18 | 0–100 score, calibrated bands | `_score_ticker` exists but is arbitrary and unvalidated |
| §19 | Independent double-check | Dante runs *after* the verdict and cannot veto it |
| §25 | Correlation / portfolio risk | Absent — 15 slots of mega-cap tech is one bet, not fifteen |
| §27 | €1,000 portfolio | Hardcoded €10,000; 15 positions at €1,000 = €66 each, uneconomic after costs |
| §33–39 | Backtest, OOS, walk-forward, Monte Carlo | Absent |
| §40/41 | Paper trading, human-in-the-loop | Absent — trades auto-execute |
| §43 | Automated tests | **Zero test files in the repository** |

---

## 5. Conclusion

Apex Capital is a well-built *application* wrapped around an unvalidated *strategy* that is
structurally compelled to trade. The engineering craft is real — the async patterns, the
fallback chains, the deployment setup and the WebSocket dashboard are all competent, and
several bug-fix commits show careful debugging.

The problem is not code quality. It is that the core loop optimises for *activity* rather than
*expectancy*, and has no mechanism capable of telling the difference.

**NEMI inherits Apex's plumbing and rejects its decision architecture.**

Keep: data access, indicator math, deterministic risk formulas, AI routing, dashboard transport.
Rebuild: the decision path, around a deterministic engine that is permitted — and expected — to
return NO TRADE, and proven on historical data before it goes near capital.
