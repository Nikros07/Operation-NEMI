"""
Local market-data archive (brief §8).

A durable SQLite store of validated bars, updated incrementally. This exists for
three reasons:

  1. Yahoo will not serve 1m history beyond 30 days. If NEMI does not retain it
     as it goes, that data is gone permanently and can never be backtested.
  2. Re-downloading the universe on every 5-minute scan is slow and rate-limited.
     Apex Capital needed 300-400ms sleeps between every symbol because of this.
  3. Reproducibility (brief §45). A decision can only be re-derived if the exact
     bars it saw are still on disk.

Three design decisions here are load-bearing, and each prevents a specific bug:

  RAW PRICES, ADJUSTED ON READ.
    yfinance defaults to auto_adjust=True, which back-adjusts history for splits
    and dividends. That makes an incremental archive self-corrupting: every
    dividend rewrites all earlier prices, so bars stored last month disagree with
    the same bars fetched today, and old rows keep stale adjustment factors while
    new rows use current ones — a step discontinuity at every fetch boundary.
    We store what the market actually printed and keep corporate actions in a
    separate table, so any historical view can be reconstructed exactly.

  SPLITS AND DIVIDENDS ARE HANDLED DIFFERENTLY.
    Splits are adjusted into the price series: a 4:1 split is a fake -75% bar
    that would trip every stop and every spike filter. Dividends are not — they
    are credited to the portfolio as cash. Back-adjusting dividends shifts the
    historical price levels where support, resistance and moving averages live.

  ts IS BAR OPEN TIME, AND READS ARE GATED ON BAR CLOSE.
    `load_bars(as_of=T)` returns only bars that had *finished* by T. Look-ahead
    bias (brief §33) therefore becomes structurally impossible rather than a
    convention the backtester has to remember to honour.

Concurrency note: Apex lost trades to unsynchronised read-modify-write cycles on
its portfolio blob. This module avoids that class of bug by never doing
read-modify-write in Python — every mutation is a single atomic SQL statement,
and writes go through IMMEDIATE transactions so SQLite serialises them.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

import pandas as pd

from nemi.config import Timeframe
from nemi.data.validation import ValidationReport

OHLCV = ("open", "high", "low", "close", "volume")

SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- Raw, unadjusted OHLCV exactly as the venue printed it.
-- `ts` is the bar's OPEN time, epoch seconds, UTC.
-- `is_final` is 0 while the bar is still forming; provisional bars are excluded
-- from decision reads so a half-formed candle can never produce a signal.
CREATE TABLE IF NOT EXISTS bars (
    symbol     TEXT    NOT NULL,
    timeframe  TEXT    NOT NULL,
    ts         INTEGER NOT NULL,
    open       REAL    NOT NULL,
    high       REAL    NOT NULL,
    low        REAL    NOT NULL,
    close      REAL    NOT NULL,
    volume     REAL    NOT NULL,
    is_final   INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (symbol, timeframe, ts)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_bars_lookup ON bars (symbol, timeframe, ts DESC);

-- Corporate actions, kept out of the price series so `bars` stays immutable.
-- kind='split' -> ratio is the split factor (4.0 for a 4:1 split).
-- kind='dividend' -> amount is cash per share in the listing currency.
CREATE TABLE IF NOT EXISTS corporate_actions (
    symbol   TEXT    NOT NULL,
    ts       INTEGER NOT NULL,
    kind     TEXT    NOT NULL CHECK (kind IN ('split', 'dividend')),
    ratio    REAL,
    amount   REAL,
    PRIMARY KEY (symbol, ts, kind)
) WITHOUT ROWID;

-- One row per ingestion attempt. This is the audit trail for "why did NEMI not
-- trade X today" (brief §45, §47) and the source of incremental-update state.
CREATE TABLE IF NOT EXISTS ingest_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol        TEXT    NOT NULL,
    timeframe     TEXT    NOT NULL,
    attempted_at  INTEGER NOT NULL,
    ok            INTEGER NOT NULL,
    rows_in       INTEGER NOT NULL DEFAULT 0,
    rows_written  INTEGER NOT NULL DEFAULT 0,
    completeness  REAL,
    staleness     REAL,
    tradeable     INTEGER,
    reason        TEXT,
    findings      TEXT
);

CREATE INDEX IF NOT EXISTS idx_ingest_recent
    ON ingest_log (symbol, timeframe, attempted_at DESC);
"""

Adjustment = Literal["raw", "split", "total_return"]


@dataclass(frozen=True)
class Coverage:
    """What the archive currently holds for one symbol/timeframe."""
    symbol: str
    timeframe: Timeframe
    bar_count: int
    first_ts: pd.Timestamp | None
    last_ts: pd.Timestamp | None

    @property
    def is_empty(self) -> bool:
        return self.bar_count == 0


class BarStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    # ── Connection handling ─────────────────────────────────────────────────

    @contextmanager
    def _connect(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            if write:
                # IMMEDIATE takes the write lock up front rather than on first
                # write, so concurrent writers queue instead of failing partway
                # through with SQLITE_BUSY.
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write:
                conn.execute("COMMIT")
        except Exception:
            if write:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.executescript(SCHEMA)
            conn.commit()
        finally:
            conn.close()

    # ── Writes ──────────────────────────────────────────────────────────────

    def upsert_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        df: pd.DataFrame,
        now: pd.Timestamp | None = None,
    ) -> int:
        """
        Insert or replace raw bars. Returns the number of rows written.

        `is_final` is derived, not trusted from the caller: a bar is final once
        its close time (ts + interval) has passed. Replace-on-conflict means a
        bar first stored while forming is corrected on a later fetch, and flips
        to final at that point.
        """
        if df is None or df.empty:
            return 0

        now = now or pd.Timestamp.now(tz="UTC")
        cutoff = int(now.timestamp()) - timeframe.seconds

        idx = df.index
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")

        rows = []
        for ts, r in zip(idx, df[list(OHLCV)].itertuples(index=False)):
            epoch = int(ts.timestamp())
            rows.append((
                symbol, timeframe.value, epoch,
                float(r.open), float(r.high), float(r.low),
                float(r.close), float(r.volume),
                1 if epoch <= cutoff else 0,
            ))

        with self._connect(write=True) as conn:
            conn.executemany(
                "INSERT INTO bars (symbol, timeframe, ts, open, high, low, close, "
                "volume, is_final) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(symbol, timeframe, ts) DO UPDATE SET "
                "  open=excluded.open, high=excluded.high, low=excluded.low, "
                "  close=excluded.close, volume=excluded.volume, "
                "  is_final=excluded.is_final",
                rows,
            )
        return len(rows)

    def upsert_actions(self, symbol: str, actions: pd.DataFrame) -> int:
        """
        Store splits and dividends.

        Expects a frame indexed by timestamp with optional 'splits' and
        'dividends' columns — the shape yfinance's `.actions` returns. Zero
        entries are skipped; yfinance emits 0.0 rows for non-events.
        """
        if actions is None or actions.empty:
            return 0

        idx = actions.index
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")

        # Normalise to the UTC date. The same corporate action arrives with a
        # different intraday timestamp depending on which interval requested it
        # (midnight ET from the daily feed, 09:30 ET from the hourly one), and
        # without this both land as separate rows — which would make
        # `dividends_between` credit the same payment twice.
        idx = idx.normalize()

        rows = []
        for ts, row in zip(idx, actions.to_dict("records")):
            epoch = int(ts.timestamp())
            split = float(row.get("splits", 0) or 0)
            div = float(row.get("dividends", 0) or 0)
            if split > 0 and split != 1.0:
                rows.append((symbol, epoch, "split", split, None))
            if div > 0:
                rows.append((symbol, epoch, "dividend", None, div))

        if not rows:
            return 0

        with self._connect(write=True) as conn:
            conn.executemany(
                "INSERT INTO corporate_actions (symbol, ts, kind, ratio, amount) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(symbol, ts, kind) DO UPDATE SET "
                "  ratio=excluded.ratio, amount=excluded.amount",
                rows,
            )
        return len(rows)

    def record_ingest(
        self,
        report: ValidationReport,
        rows_written: int,
        tradeable: bool | None,
        reason: str,
        attempted_at: pd.Timestamp | None = None,
    ) -> None:
        """Append the audit-trail row for one ingestion attempt."""
        at = attempted_at or pd.Timestamp.now(tz="UTC")
        findings = "; ".join(
            f"{f.code}:{f.severity.value}x{f.count}" for f in report.findings
        )
        with self._connect(write=True) as conn:
            conn.execute(
                "INSERT INTO ingest_log (symbol, timeframe, attempted_at, ok, rows_in, "
                "rows_written, completeness, staleness, tradeable, reason, findings) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    report.symbol, report.timeframe.value, int(at.timestamp()),
                    0 if report.fatal else 1,
                    report.rows_in, rows_written,
                    report.completeness, report.staleness_intervals,
                    None if tradeable is None else int(tradeable),
                    reason, findings,
                ),
            )

    # ── Reads ───────────────────────────────────────────────────────────────

    def coverage(self, symbol: str, timeframe: Timeframe) -> Coverage:
        """What we hold for this series — drives incremental fetch windows."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n, MIN(ts) AS lo, MAX(ts) AS hi "
                "FROM bars WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe.value),
            ).fetchone()

        n = int(row["n"] or 0)
        if n == 0:
            return Coverage(symbol, timeframe, 0, None, None)
        return Coverage(
            symbol, timeframe, n,
            pd.Timestamp(int(row["lo"]), unit="s", tz="UTC"),
            pd.Timestamp(int(row["hi"]), unit="s", tz="UTC"),
        )

    def load_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        start: pd.Timestamp | None = None,
        as_of: pd.Timestamp | None = None,
        limit: int | None = None,
        adjust: Adjustment = "split",
        include_provisional: bool = False,
    ) -> pd.DataFrame:
        """
        Load bars as a UTC-indexed OHLCV frame, oldest first.

        `as_of` is the no-look-ahead gate: only bars whose CLOSE time is at or
        before `as_of` are returned. Passing the simulated clock here makes it
        impossible for a backtest to see a bar that had not finished yet.

        `limit` returns the most recent N bars in the window, still ordered
        oldest-first, which is what indicator code expects.

        `adjust`:
            "raw"          — exactly as printed; use for execution and audit.
            "split"        — split-adjusted only (default). Correct series for
                             indicators: real price levels, no split artifacts.
            "total_return" — split- and dividend-adjusted. For benchmark
                             comparison only; the backtester credits dividends
                             as cash instead, which is the accurate treatment.
        """
        clauses = ["symbol = ?", "timeframe = ?"]
        params: list = [symbol, timeframe.value]

        if start is not None:
            clauses.append("ts >= ?")
            params.append(int(pd.Timestamp(start).timestamp()))
        if as_of is not None:
            # Gate on bar CLOSE, not open: a bar opening at ts is only knowable
            # at ts + interval.
            clauses.append("ts <= ?")
            params.append(int(pd.Timestamp(as_of).timestamp()) - timeframe.seconds)
        if not include_provisional:
            clauses.append("is_final = 1")

        where = " AND ".join(clauses)
        cols = "ts, open, high, low, close, volume"
        if limit is not None:
            sql = (
                f"SELECT * FROM (SELECT {cols} FROM bars WHERE {where} "
                f"ORDER BY ts DESC LIMIT ?) ORDER BY ts ASC"
            )
            params.append(int(limit))
        else:
            sql = f"SELECT {cols} FROM bars WHERE {where} ORDER BY ts ASC"

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        if not rows:
            return _empty_frame()

        df = pd.DataFrame(rows, columns=["ts", *OHLCV])
        df.index = pd.to_datetime(df.pop("ts"), unit="s", utc=True)
        df.index.name = "ts"

        if adjust != "raw":
            df = self._apply_adjustments(symbol, df, adjust)
        return df

    def _apply_adjustments(
        self, symbol: str, df: pd.DataFrame, adjust: Adjustment
    ) -> pd.DataFrame:
        """
        Back-adjust a raw frame using stored corporate actions.

        Standard convention: a bar is divided by the cumulative factor of every
        action occurring strictly AFTER it, so the most recent bar is unchanged
        and history is restated onto today's share basis. Volume is multiplied
        by the split factor so notional turnover stays consistent.
        """
        actions = self.load_actions(symbol)
        if actions.empty:
            return df

        factor = pd.Series(1.0, index=df.index)

        splits = actions[actions["kind"] == "split"]
        for ts, ratio in zip(splits.index, splits["ratio"]):
            if pd.isna(ratio) or ratio <= 0:
                continue
            factor.loc[df.index < ts] *= float(ratio)

        if adjust == "total_return":
            # Dividend adjustment is proportional to the pre-dividend close, so
            # it must be applied per-event against the price at that moment.
            divs = actions[actions["kind"] == "dividend"]
            for ts, amount in zip(divs.index, divs["amount"]):
                if pd.isna(amount) or amount <= 0:
                    continue
                prior = df.loc[df.index < ts, "close"]
                if prior.empty:
                    continue
                ref = float(prior.iloc[-1])
                if ref <= 0:
                    continue
                factor.loc[df.index < ts] /= max(1e-9, 1.0 - (float(amount) / ref))

        out = df.copy()
        for col in ("open", "high", "low", "close"):
            out[col] = out[col] / factor
        out["volume"] = out["volume"] * factor
        return out

    def load_actions(self, symbol: str) -> pd.DataFrame:
        """Corporate actions for a symbol, UTC-indexed, oldest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT ts, kind, ratio, amount FROM corporate_actions "
                "WHERE symbol = ? ORDER BY ts ASC",
                (symbol,),
            ).fetchall()

        if not rows:
            out = pd.DataFrame({
                "kind": pd.Series(dtype="object"),
                "ratio": pd.Series(dtype="float64"),
                "amount": pd.Series(dtype="float64"),
            })
            out.index = pd.DatetimeIndex([], tz="UTC", name="ts")
            return out

        df = pd.DataFrame(rows, columns=["ts", "kind", "ratio", "amount"])
        df.index = pd.to_datetime(df.pop("ts"), unit="s", utc=True)
        df.index.name = "ts"
        return df

    def dividends_between(
        self, symbol: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> float:
        """
        Total cash dividend per share paid in (start, end].

        The backtester calls this to credit income to the portfolio rather than
        folding it into the price series.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(amount), 0.0) AS total FROM corporate_actions "
                "WHERE symbol = ? AND kind = 'dividend' AND ts > ? AND ts <= ?",
                (
                    symbol,
                    int(pd.Timestamp(start).timestamp()),
                    int(pd.Timestamp(end).timestamp()),
                ),
            ).fetchone()
        return float(row["total"] or 0.0)

    def symbols(self, timeframe: Timeframe | None = None) -> list[str]:
        """Every symbol held in the archive, optionally for one timeframe."""
        with self._connect() as conn:
            if timeframe is None:
                rows = conn.execute(
                    "SELECT DISTINCT symbol FROM bars ORDER BY symbol"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT DISTINCT symbol FROM bars WHERE timeframe = ? ORDER BY symbol",
                    (timeframe.value,),
                ).fetchall()
        return [r["symbol"] for r in rows]

    def last_ingest(self, symbol: str, timeframe: Timeframe) -> sqlite3.Row | None:
        with self._connect() as conn:
            return conn.execute(
                "SELECT * FROM ingest_log WHERE symbol = ? AND timeframe = ? "
                "ORDER BY attempted_at DESC LIMIT 1",
                (symbol, timeframe.value),
            ).fetchone()

    def stats(self) -> dict:
        """Archive-wide summary, for the dashboard and for sanity checks."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS n FROM bars").fetchone()["n"]
            per_tf = conn.execute(
                "SELECT timeframe, COUNT(*) AS n, COUNT(DISTINCT symbol) AS syms "
                "FROM bars GROUP BY timeframe"
            ).fetchall()
            actions = conn.execute(
                "SELECT COUNT(*) AS n FROM corporate_actions"
            ).fetchone()["n"]
        return {
            "total_bars": int(total or 0),
            "corporate_actions": int(actions or 0),
            "by_timeframe": {
                r["timeframe"]: {"bars": int(r["n"]), "symbols": int(r["syms"])}
                for r in per_tf
            },
        }


def _empty_frame() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in OHLCV})
    df.index = pd.DatetimeIndex([], tz="UTC", name="ts")
    return df
