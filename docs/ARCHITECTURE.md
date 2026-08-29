# NEMI — Architecture

NEMI is the evolution of Apex Capital (see [AUDIT.md](AUDIT.md)). It keeps Apex's
plumbing — data access, indicator maths, deterministic risk formulas, AI routing,
dashboard transport — and replaces its decision architecture.

## The one-sentence difference

Apex Capital was built to trade and used evidence to justify it.
NEMI is built to weigh evidence and trades only when the evidence justifies it.

Three properties follow from that, and everything else is downstream:

1. **NO TRADE is the default outcome, not a failure mode.** No forced-trade path
   exists anywhere in the system, and none may be added.
2. **Deterministic Python owns every number that touches capital.** Indicators,
   regime, scoring, expected value, sizing, risk. AI is auxiliary (§29).
3. **Nothing reaches capital that has not survived out-of-sample testing.**

## Target pipeline

```
                    YAHOO FINANCE
                          │
                   DATA INGESTION            ← Phase 1 (built)
                          │
                   VALIDATION GATE           ← Phase 1 (built)
                          │
                   LOCAL BAR ARCHIVE         ← Phase 1 (built)
                          │
                 MULTI-TIMEFRAME ENGINE
              ┌───────────┴───────────┐
       TECHNICAL ENGINE         REGIME ENGINE
              └───────────┬───────────┘
                    ASSET SCANNER  →  RANKING
                          │
                    SIGNAL ENGINE
                          │
                  NEWS / CONTEXT (AI, optional)
                          │
                   EXPECTED VALUE
                          │
                  DECISION ENGINE  ──► NO TRADE (common)
                          │
                     RISK ENGINE
                          │
                  PORTFOLIO ENGINE
              ┌───────────┼───────────┐
       CONSERVATIVE   BALANCED   AGGRESSIVE     + BENCHMARK
                          │
                   TRADE PROPOSAL
                          │
                    HUMAN REVIEW
                          │
                  TRADE LOGGER → PERFORMANCE ENGINE → RESEARCH LOOP
```

One engine, three profiles. `StrategyProfile` in `nemi/config.py` is pure data;
there is no branching on profile name in the decision path (§4).

---

## Phase 1 — the data layer (built)

Three design decisions here are load-bearing, and each prevents a specific class
of bug that would be expensive or impossible to fix later.

### Raw prices, adjusted on read

yfinance defaults to `auto_adjust=True`, which back-adjusts history for splits
*and* dividends. Apex used that default and never noticed the consequence,
because it refetched everything on every scan. An incremental archive cannot:

- every dividend silently rewrites all earlier prices, so a decision logged at
  price X can never be re-derived — §45 reproducibility becomes impossible;
- old rows keep the adjustment factors from whenever they were fetched while new
  rows use today's, producing a step discontinuity at every fetch boundary that
  is indistinguishable from a real gap.

NEMI stores what the market printed, keeps corporate actions in a separate table,
and adjusts on read. The archive is immutable and any historical view can be
reconstructed exactly.

### Splits and dividends are handled differently

- **Splits are adjusted into the price series.** A 4:1 split is a fake −75% bar
  that would trip every stop and every spike filter.
- **Dividends are not.** They are credited to the portfolio as cash. Back-adjusting
  them shifts the historical price levels where support, resistance and moving
  averages live. For a €1,000 book holding `TLT`/`HYG`, dividend income is a real
  part of the return and belongs in the cashflow ledger, not hidden in the prices.

`adjust="total_return"` exists for benchmark comparison only.

### `ts` is bar open time, and reads are gated on bar close

`load_bars(as_of=T)` returns only bars that had *finished* by `T`. Look-ahead bias
(§33) is therefore structurally impossible rather than a convention the backtester
has to remember to honour. Bars written before their interval elapsed are marked
provisional and excluded from decision reads until a later fetch finalises them.

### Data quality policy

`validate_frame` is mechanical and objective: a bar with `high < low` is corrupt,
and that is not a matter of opinion. Bad rows are **dropped, never repaired** — a
gap stays a gap so downstream completeness checks can see it.

`is_tradeable` is policy, and it is the one place in the module where reasonable
people disagree. It decides how much imperfection NEMI tolerates before refusing
to trade a symbol:

- **Strict** → fewer bad-data trades, but NEMI sits out on symbols that were
  probably fine, and a thin universe means fewer opportunities.
- **Lenient** → more coverage, but a stale quote or an unadjusted split can
  produce a confident-looking signal built on a fiction.

The current default is deliberately strict, on the reasoning that a missed trade
costs nothing while a trade on bad data costs real money. It is a starting
hypothesis, and should be revisited once the backtester can measure what
strictness actually costs in opportunities.

Note the gate blocks *trading*, not *research*: a rejected frame is still stored
and still visible to the backtester, which needs to see bad data to model it
honestly.

### Two measures that needed care

Both of these look trivial and are not, because market data has a session
structure that naive maths gets wrong in opposite directions.

**Completeness.** The first three approaches all fail:

| Approach | Failure |
|---|---|
| Nominal interval | Daily equities have ~250 bars/365 days → reads 68% complete |
| Median gap | Business-day gaps are `[1,1,1,1,3]`; median 1d vs true 1.4d → reads 73% |
| Mean gap | One three-month outage inflates the mean until the hole looks normal |
| `quantile(0.99)` | With 59 gaps, interpolates *into* the single outlier it must detect |

What works: gaps cluster at integer multiples of a base step (1× intra-session,
~17× overnight, ~65× weekend). Routine clusters **recur**; an outage happens
**once**. So the largest *recurring* multiple marks the boundary of normal. This
calibrates itself per instrument — crypto (24/7), FX (5.5 days) and equities all
land correctly without an exchange calendar.

**Staleness.** Measured against that same routine gap, not the nominal interval.
An hourly US equity series is ~17 nominal intervals old every night by
construction; gating on that marked every intraday symbol untradeable outside the
session, including at the open when the data is perfectly current. Both measures
are reported — `staleness_intervals` as a raw fact, `staleness_ratio` as the
session-aware one eligibility is judged on.

### Concurrency

Apex lost trades to unsynchronised read-modify-write cycles on its portfolio blob
(AUDIT §2.4). `BarStore` avoids that class of bug structurally: no
read-modify-write happens in Python, every mutation is a single atomic SQL
statement, and writes use `BEGIN IMMEDIATE` so SQLite serialises them.

Ingestion uses a bounded semaphore rather than fixed sleeps. Apex slept 300–400ms
between every symbol, which serialised the entire scan.

### Failure semantics

Per §47, a failed fetch produces `IngestResult(ok=False)` and an `ingest_log` row.
It never returns synthetic bars, never forward-fills, and never lets a caller
mistake "the provider was unreachable" for "there was no market activity".

---

---

## Phase 2 — technical, multi-timeframe, regime (built)

### Causality is verified, not asserted

Every feature returns a full Series (Apex returned `.iloc[-1]` scalars, which is
why it could never be backtested). Causality is checked by recomputing each
feature on a truncated frame and demanding the overlap match exactly —
`test_no_lookahead_full_feature_set`. Swing detection is the one place that is
look-ahead *by construction*: a pivot needs bars on both sides, so it is detected
with a centred window and then shifted forward by the lookback, becoming visible
only at the bar where it could actually have been confirmed.

Warmup periods stay NaN. Apex's `x != x` guards substituted `current_price` for
undefined indicators, turning "unknown" into a confident reading.

### The multi-timeframe leak

Aligning a daily feature onto hourly bars with `reindex().ffill()` leaks the
entire daily bar — including its close — into every hour of that same day. The
backtest looks superb and is fiction. NEMI stamps each higher-timeframe row with
its *close* time and `merge_asof`-es backward, so an hourly bar sees only daily
bars that had finished. The consequence is worth expecting: NEMI's daily context
is always yesterday's completed bar, never today's forming one.

The naive version is pinned in `test_naive_ffill_would_have_leaked` so the
contrast stays visible rather than living in a comment.

### Regime: two dimensions, and one feature that had to be replaced

Regime is `trend ∈ {UP, DOWN, RANGE, UNKNOWN}` × `volatility ∈ {LOW, NORMAL,
HIGH, UNKNOWN}`. Collapsing them loses information — "trending and calm" and
"trending and violent" call for very different sizing.

The first implementation blended EMA stack, slope and price-vs-EMA200 into one
score and gated on it. It classified **77% of a pure sine wave as trending**.
Measuring the components explained why:

| Series (400 bars) | EMA stack fully ordered |
|---|---|
| Clean uptrend | 100% |
| 50-bar sine | 82% |
| Pure noise | 77% |

The EMA stack is reliable about *which way* and nearly useless about *whether* —
the averages are almost always ordered some way. That is the indicator-soup
failure §12 warns about.

The replacement separates the two questions. **Magnitude** comes from Kaufman's
efficiency ratio (net displacement ÷ distance travelled), which genuinely
discriminates; **direction** comes from stack and slope, which is all they are
good for. Window choice matters and is a real decision:

| ER window | 10 | 20 | 50 | 100 |
|---|---|---|---|---|
| Clean trend | 1.00 | 1.00 | 1.00 | 1.00 |
| 50-bar sine | 1.00 | 0.87 | 0.01 | 0.01 |
| Random walk | 0.27 | 0.20 | 0.08 | 0.04 |

Only at 50+ do genuine trends separate from noise, so the regime timescale is
anchored there.

### The threshold is measured, not chosen

Synthetic trends score ER 1.0 and would justify almost any threshold. Real daily
equity data has large noise relative to net progress. Measured over 11,780 real
bars (SPY/AAPL/NVDA, 1d and 1h):

    median 0.13    p75 0.24    p90 0.33    p95 0.41    max 0.69

`trend_threshold = 0.35` therefore sits near the 90th percentile — about 10% of
market time reads as trending. That is the honest answer, and it is why NEMI will
decline far more often than it acts.

It is a stable *region* rather than a tuned point (§39): p90 measured per series
lands at 0.30, 0.31, 0.33, 0.34, 0.35, 0.36 — across different symbols *and*
different timeframes. On the live archive this yields SPY 91% RANGE, AAPL 97%,
NVDA 89%.

An unknown regime returns a risk multiplier of **0.0**: failure to classify is a
reason not to trade, not a reason to trade at normal size.

---

## Phase 3 — setups and scanner (built)

### Trade frequency comes from breadth, never from lower standards

Roughly 10% of market time per symbol is trending. A trend-only system on a
narrow universe therefore sits idle, and then feels pressure to loosen its
thresholds — which is precisely the pressure that produced Apex Capital's four
forced-trade paths. Three legitimate levers were used instead:

1. **More setup classes.** RANGE is not "no opportunity", it is ~50% of market
   time. Mean reversion from range edges is a separately testable hypothesis
   with a natural stop (beyond the edge) and target (the middle).
2. **Both directions.** Continuation and breakdown setups for TREND_DOWN.
3. **A wider universe.** 44 → 161 liquid symbols across equities, sectors,
   international, bonds and commodities (§6). Breadth also makes the
   correlation limits in §25 meaningful — every candidate being a mega-cap tech
   name is one bet, not five.

Result: **325 signals/year, 60% of days with at least one candidate**, with
every threshold unchanged.

Crypto is deliberately held out of the default scan (`CRYPTO_UNIVERSE`). The
data layer handles it correctly, but §7 warns against applying identical logic
across asset classes, and 24/7 trading has no session structure.

### Three measurement-driven corrections

Each was invisible until the output distribution was inspected, and each would
have quietly degraded everything downstream.

**A range detector that was fading breakouts.** Keying on "close within 0.5 ATR
of the last confirmed swing" produced 4,649 shorts against 866 longs on real
data. In an up-drifting market price sits at or above its last swing high
constantly, so the condition was not detecting a range top at all. Position is
now measured as a fraction of range width, with price required to be bracketed
by both edges.

**A volatility filter with a hidden directional bias.** Excluding
`vol_regime == HIGH` from reversion looked direction-neutral and was not:
`atr_pct` divides ATR by price, so it reads mechanically higher whenever price
is low. On a perfectly symmetric oscillation this produced **2 longs against 59
shorts** — from a filter containing no directional term. The guard now tests
volatility *expansion* (`atr / rolling_mean(atr)`), which is what "a widening
range is a breakout forming" actually meant.

**Score components that ranked nothing.** `regime_fit` scored trend alignment
even for range setups (median 0 across 94% of signals) and `momentum` penalised
reversion trades for buying oversold RSI — their defining property. Both are now
setup-aware. `structure` saturated at its cap (median 100) and was rescaled.

| component | p10 | median | p90 | std |
|---|---|---|---|---|
| regime_fit | 61 | 72 | 92 | 11.0 |
| momentum | 46 | 55 | 69 | 8.6 |
| volatility | 2 | 36 | 86 | 30.4 |
| volume | 6 | 28 | 71 | 25.7 |
| structure | 0 | 51 | 100 | 35.9 |

### Reproducibility is a configuration property

`ScanConfig.lookback_bars` is not a performance knob. EMAs use `adjust=False`
and are seeded at the first loaded bar, so residual seed influence decays as
`(1 - 2/(span+1))^n` — at 600 bars with span 200 that is still ~2%, enough to
move an indicator across a threshold and make the same date yield different
candidates depending on how much history happened to be loaded. Fixed at 2,000
bars the residual is ~2e-9.

The live scanner and the backtester share `scan_symbol` and the same `as_of`
gate, and the equality is tested directly: scanner scores reproduce a
full-history computation to 1e-6, and a signal is invisible at its own bar-open
time.

### NO TRADE has no bypass

`scan` returning empty is a normal outcome. There is no fallback path, no
minimum-candidate guarantee, and no equivalent of `run_forced_trade` anywhere in
the call graph. On most days the CLI prints `NO TRADE`, and that is the system
working.

## Status

| Component | State |
|---|---|
| Config + three profiles + benchmark | Built |
| Bar archive, corporate actions, no-look-ahead reads | Built |
| Validation gate + trade-eligibility policy | Built |
| Yahoo ingestion, incremental, provider-limit aware | Built |
| CLI (`ingest` / `status` / `bars`) | Built |
| Technical engine, causal, verified no look-ahead | Built |
| Multi-timeframe alignment, leak-proof | Built |
| Regime engine, two-dimensional, empirically calibrated | Built |
| Setup library — 6 setups, both directions, 3 regimes | Built |
| Two-stage scanner, composite score, ranked candidates | Built |
| Universe expanded to 161 symbols (328,064 daily bars) | Built |
| Railway deployment — cron collector, see [DEPLOY.md](DEPLOY.md) | Built |
| Test suite | 109 passing, 4 skipped |
| Expected value, decision engine, double-check | Next |
| Risk, sizing, portfolio, correlation | Pending |
| Backtester, benchmark, walk-forward, Monte Carlo | Pending |
| Paper trading, dashboard | Pending |

## Deferred, deliberately

- **Exchange calendars.** The routine-gap heuristic handles data quality without
  one. Genuine market-hours awareness belongs in the scanner (deciding *when* to
  scan), not in the validator, and is Phase 2.
- **1m data.** Supported by the schema and provider limits, not yet collected.
  Yahoo only serves 30 days, so the archive must accumulate it going forward —
  worth starting early, but not on the critical path.
- **AI layer.** Nothing in the quantitative core depends on it (§31). It plugs in
  at NEWS / CONTEXT once that core is proven.
