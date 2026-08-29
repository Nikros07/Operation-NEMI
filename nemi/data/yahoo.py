"""
Yahoo Finance ingestion (brief §8).

Fetches raw OHLCV and corporate actions, validates them, and writes to the
archive. Incremental by default: only the span missing from the archive is
requested, with a deliberate overlap so the previously-provisional bar is
corrected once it closes.

Failure semantics are strict (brief §47). A failed or empty fetch produces an
`IngestResult` with `ok=False` and writes an audit row. It never returns
synthetic bars, never forward-fills, and never lets a caller mistake "we could
not reach the provider" for "there was no market activity".
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from functools import partial

import pandas as pd

from nemi.config import (
    YAHOO_MAX_LOOKBACK_DAYS,
    YAHOO_MAX_REQUEST_DAYS,
    DataQualityConfig,
    Timeframe,
)
from nemi.data.store import BarStore
from nemi.data.validation import (
    Severity,
    ValidationReport,
    is_tradeable,
    validate_frame,
)

# Yahoo serves no native 4h bar; it is resampled from 1h on ingest.
DERIVED_TIMEFRAMES = {Timeframe.H4: Timeframe.H1}

_COLUMN_MAP = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "dividends": "dividends",
    "stock splits": "splits",
    "splits": "splits",
}


@dataclass
class IngestResult:
    symbol: str
    timeframe: Timeframe
    ok: bool
    rows_written: int
    tradeable: bool
    reason: str
    report: ValidationReport | None = None

    def __str__(self) -> str:
        state = "ok" if self.ok else "FAIL"
        trade = "tradeable" if self.tradeable else "not-tradeable"
        return (
            f"[{state}] {self.symbol}/{self.timeframe.value} "
            f"+{self.rows_written} bars — {trade}: {self.reason}"
        )


# ─── Raw provider access ─────────────────────────────────────────────────────

def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase and rename provider columns to NEMI's canonical names."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out.columns = [_COLUMN_MAP.get(str(c).strip().lower(), str(c).strip().lower())
                   for c in out.columns]
    # Drop provider's pre-adjusted close if present — we adjust on read.
    return out.loc[:, ~out.columns.duplicated()]


def _fetch_sync(
    symbol: str,
    interval: str,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    retries: int = 3,
) -> pd.DataFrame:
    """
    Blocking yfinance call with exponential backoff.

    auto_adjust=False is essential: we store what the market printed and adjust
    on read. See the module docstring in store.py for why.
    """
    import yfinance as yf

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            df = yf.Ticker(symbol).history(
                start=None if start is None else start.tz_convert("UTC").to_pydatetime(),
                end=None if end is None else end.tz_convert("UTC").to_pydatetime(),
                interval=interval,
                auto_adjust=False,
                actions=True,
                raise_errors=False,
            )
            if df is not None and not df.empty:
                return _normalise(df)
            # Empty is a legitimate outcome (market closed, no new bars) as well
            # as a silent failure mode. Retry once to disambiguate, then accept.
            if attempt == retries - 1:
                return pd.DataFrame()
        except Exception as exc:  # noqa: BLE001 — provider raises many types
            last_err = exc
        if attempt < retries - 1:
            time.sleep(2 ** attempt)

    if last_err is not None:
        raise RuntimeError(f"yfinance failed for {symbol} {interval}: {last_err}")
    return pd.DataFrame()


async def fetch_raw(
    symbol: str,
    timeframe: Timeframe,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Async wrapper — yfinance is blocking, so it runs in the default executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, partial(_fetch_sync, symbol, timeframe.value, start, end)
    )


# ─── Fetch-window planning ───────────────────────────────────────────────────

def plan_window(
    coverage_last_ts: pd.Timestamp | None,
    timeframe: Timeframe,
    now: pd.Timestamp,
    backfill_days: int | None = None,
    coverage_first_ts: pd.Timestamp | None = None,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """
    Decide what span to request.

    Returns (start, end), or None when the archive is already current.

    Three constraints combine here:
      * the provider's hard lookback limit for this interval,
      * the provider's per-request span cap (only 1m is tighter than the limit),
      * what the archive already holds.

    On an incremental update the window starts two intervals before the newest
    stored bar. That overlap is not wasted: the newest bar was likely stored
    while still forming, and the overlap is what corrects and finalises it.

    `backfill_days` extends the window BACKWARD as well as forward. Without
    that, an archive first built with a short backfill stays short forever —
    incremental updates only ever move the front edge — and the universe ends
    up with wildly uneven history (2 years for some symbols, 8 for others),
    which quietly biases any backtest run across it.
    """
    max_lookback = YAHOO_MAX_LOOKBACK_DAYS[timeframe]
    per_request = YAHOO_MAX_REQUEST_DAYS[timeframe]

    earliest_available = (
        None if max_lookback is None
        else now - pd.Timedelta(days=max_lookback)
    )

    if coverage_last_ts is None:
        # Cold start.
        if backfill_days is not None:
            start = now - pd.Timedelta(days=backfill_days)
        elif max_lookback is not None:
            start = now - pd.Timedelta(days=max_lookback)
        else:
            start = now - pd.Timedelta(days=365 * 10)
    else:
        start = coverage_last_ts - pd.Timedelta(seconds=2 * timeframe.seconds)

        # Requested history reaches further back than what we hold: widen the
        # window so the gap is actually filled rather than silently kept.
        if backfill_days is not None:
            wanted = now - pd.Timedelta(days=backfill_days)
            if coverage_first_ts is None or wanted < coverage_first_ts:
                start = min(start, wanted)

    if earliest_available is not None and start < earliest_available:
        start = earliest_available

    # Never request a span wider than the provider will serve in one call.
    span_cap = now - pd.Timedelta(days=per_request)
    if start < span_cap:
        start = span_cap

    # `end` is exclusive in yfinance; push it out one interval so the current
    # (forming) bar is included. It is stored as provisional and excluded from
    # decision reads until it closes.
    end = now + pd.Timedelta(seconds=timeframe.seconds)

    if start >= end:
        return None
    return start, end


def _resample(df: pd.DataFrame, target: Timeframe) -> pd.DataFrame:
    """
    Aggregate a finer series into a coarser one (used for H4 from H1).

    label='left'/closed='left' keeps ts as the bar OPEN time, matching the
    archive's convention.
    """
    if df.empty:
        return df
    rule = f"{target.seconds}s"
    out = df.resample(rule, label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    return out.dropna(subset=["open", "high", "low", "close"])


# ─── Ingestion ───────────────────────────────────────────────────────────────

async def ingest_symbol(
    store: BarStore,
    symbol: str,
    timeframe: Timeframe,
    cfg: DataQualityConfig,
    now: pd.Timestamp | None = None,
    backfill_days: int | None = None,
) -> IngestResult:
    """
    Fetch, validate and store one symbol/timeframe. Never raises for data
    problems — it reports them.
    """
    now = now or pd.Timestamp.now(tz="UTC")

    source_tf = DERIVED_TIMEFRAMES.get(timeframe, timeframe)
    cov = store.coverage(symbol, timeframe)
    window = plan_window(
        cov.last_ts, source_tf, now, backfill_days, coverage_first_ts=cov.first_ts
    )

    if window is None:
        return IngestResult(symbol, timeframe, True, 0, True, "already current")

    start, end = window

    try:
        raw = await fetch_raw(symbol, source_tf, start, end)
    except Exception as exc:  # noqa: BLE001
        report = ValidationReport(symbol, timeframe, 0, 0)
        report.add("PROVIDER_ERROR", Severity.FATAL, str(exc))
        store.record_ingest(report, 0, False, f"provider error: {exc}", now)
        return IngestResult(symbol, timeframe, False, 0, False, str(exc), report)

    # Corporate actions ride along with the price request; store them before
    # validating bars so adjustment on read is immediately correct.
    if not raw.empty:
        action_cols = [c for c in ("dividends", "splits") if c in raw.columns]
        if action_cols:
            store.upsert_actions(symbol, raw[action_cols])

    bars = raw[[c for c in ("open", "high", "low", "close", "volume")
                if c in raw.columns]] if not raw.empty else raw

    if timeframe in DERIVED_TIMEFRAMES and not bars.empty:
        bars = _resample(bars, timeframe)

    clean, report = validate_frame(bars, symbol, timeframe, cfg, now=now)

    written = 0
    if not clean.empty:
        written = store.upsert_bars(symbol, timeframe, clean, now=now)

    # The tradeable verdict is judged on the FULL archive, not just this batch:
    # an incremental fetch of three new bars says nothing about whether we hold
    # enough history for indicators.
    full_report = _archive_report(store, symbol, timeframe, cfg, now)
    allowed, reason = is_tradeable(full_report, cfg)

    store.record_ingest(report, written, allowed, reason, now)
    return IngestResult(
        symbol, timeframe,
        ok=not report.fatal,
        rows_written=written,
        tradeable=allowed,
        reason=reason,
        report=report,
    )


def _archive_report(
    store: BarStore,
    symbol: str,
    timeframe: Timeframe,
    cfg: DataQualityConfig,
    now: pd.Timestamp,
) -> ValidationReport:
    """Re-validate what the archive actually holds, to judge trade eligibility."""
    held = store.load_bars(
        symbol, timeframe,
        limit=max(cfg.min_bars_for_indicators * 2, 500),
        adjust="split",
    )
    _, report = validate_frame(held, symbol, timeframe, cfg, now=now)
    return report


async def ingest_universe(
    store: BarStore,
    symbols: tuple[str, ...] | list[str],
    timeframes: tuple[Timeframe, ...] | list[Timeframe],
    cfg: DataQualityConfig,
    concurrency: int = 4,
    now: pd.Timestamp | None = None,
    backfill_days: int | None = None,
) -> list[IngestResult]:
    """
    Ingest a universe across timeframes with bounded concurrency.

    Concurrency is capped rather than throttled by fixed sleeps: Apex used
    300-400ms sleeps between every symbol, which serialised the whole scan.
    A semaphore keeps a few requests in flight without tripping rate limits.
    """
    sem = asyncio.Semaphore(concurrency)

    async def one(sym: str, tf: Timeframe) -> IngestResult:
        async with sem:
            try:
                return await ingest_symbol(
                    store, sym, tf, cfg, now=now, backfill_days=backfill_days
                )
            except Exception as exc:  # noqa: BLE001 — never let one symbol kill the run
                return IngestResult(sym, tf, False, 0, False, f"unhandled: {exc}")

    jobs = [one(s, tf) for tf in timeframes for s in symbols]
    return await asyncio.gather(*jobs)
