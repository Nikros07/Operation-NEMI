"""
Bar validation — the gate between Yahoo Finance and everything downstream.

Brief §47: on data failure NEMI marks the symbol unavailable, logs, and declines
to trade. It never interpolates a missing bar, never carries a stale price
forward as current, and never lets a corrupt bar reach the indicator engine.

The module separates two concerns deliberately:

  * `validate_frame` — mechanical, objective checks. A bar with high < low is
    broken, and that is not a matter of opinion.
  * `is_tradeable`   — policy. Given the report, may NEMI act on this symbol?
    That is a risk-appetite decision, and it is the one place in this module
    where reasonable people disagree.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd

from nemi.config import DataQualityConfig, Timeframe

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


class Severity(str, Enum):
    """How bad a finding is. FATAL means the frame cannot be used at all."""
    INFO = "info"
    WARNING = "warning"
    FATAL = "fatal"


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Severity
    message: str
    count: int = 1


@dataclass
class ValidationReport:
    """Outcome of validating one symbol/timeframe frame."""
    symbol: str
    timeframe: Timeframe
    rows_in: int
    rows_out: int
    findings: list[Finding] = field(default_factory=list)
    # Bars present divided by bars expected across the frame's span.
    completeness: float = 1.0
    # Age of the newest bar in nominal bar-intervals. A raw fact; do not gate
    # on it directly for intraday series — see `staleness_ratio`.
    staleness_intervals: float | None = None
    # Largest gap the series treats as routine (overnight, weekend), in seconds.
    routine_gap_seconds: float = 0.0
    # Age of the newest bar as a multiple of that routine gap. This is the
    # session-aware measure, and the one trade eligibility is judged on.
    staleness_ratio: float | None = None
    # Bars since the most recent implausible price move. None if there was none.
    last_spike_bars_ago: int | None = None

    @property
    def fatal(self) -> bool:
        return any(f.severity is Severity.FATAL for f in self.findings)

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARNING]

    def add(self, code: str, severity: Severity, message: str, count: int = 1) -> None:
        self.findings.append(Finding(code, severity, message, count))

    def summary(self) -> str:
        if not self.findings:
            return f"{self.symbol}/{self.timeframe.value}: clean ({self.rows_out} bars)"
        parts = [f"{f.code}x{f.count}" for f in self.findings]
        return (
            f"{self.symbol}/{self.timeframe.value}: "
            f"{self.rows_out}/{self.rows_in} bars kept — {', '.join(parts)}"
        )


def validate_frame(
    df: pd.DataFrame,
    symbol: str,
    timeframe: Timeframe,
    cfg: DataQualityConfig,
    now: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """
    Validate and clean a raw OHLCV frame.

    Returns the cleaned frame (bad rows dropped, never repaired) and a report.
    The frame must have a UTC DatetimeIndex and lowercase OHLCV columns.

    Rows are only ever *dropped*, never imputed — a gap stays a gap, so that
    downstream completeness checks can see it.
    """
    report = ValidationReport(
        symbol=symbol,
        timeframe=timeframe,
        rows_in=0 if df is None else len(df),
        rows_out=0,
    )

    if df is None or df.empty:
        report.add("EMPTY", Severity.FATAL, "provider returned no rows")
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), report

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        report.add("SCHEMA", Severity.FATAL, f"missing columns: {missing}")
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), report

    out = df.copy()

    # ── Index must be a unique, sorted, tz-aware UTC DatetimeIndex ───────────
    if not isinstance(out.index, pd.DatetimeIndex):
        report.add("SCHEMA", Severity.FATAL, "index is not a DatetimeIndex")
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), report

    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    dupes = int(out.index.duplicated().sum())
    if dupes:
        # Keep the last observation for a duplicated timestamp: later fetches
        # supersede earlier partial bars.
        out = out[~out.index.duplicated(keep="last")]
        report.add("DUPLICATE_TS", Severity.WARNING, "duplicate timestamps", dupes)

    if not out.index.is_monotonic_increasing:
        out = out.sort_index()
        report.add("UNSORTED", Severity.INFO, "index was not sorted")

    # ── Drop rows with nulls in any required column ──────────────────────────
    null_mask = out[list(REQUIRED_COLUMNS)].isna().any(axis=1)
    if null_mask.any():
        n = int(null_mask.sum())
        out = out[~null_mask]
        report.add("NULL_OHLCV", Severity.WARNING, "rows with null OHLCV", n)

    # ── Structurally impossible bars ─────────────────────────────────────────
    # These are never "unusual market conditions"; they are corrupt records.
    impossible = (
        (out["high"] < out["low"])
        | (out["close"] > out["high"])
        | (out["close"] < out["low"])
        | (out["open"] > out["high"])
        | (out["open"] < out["low"])
        | (out[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (out["volume"] < 0)
    )
    if impossible.any():
        n = int(impossible.sum())
        out = out[~impossible]
        report.add("IMPOSSIBLE_BAR", Severity.WARNING, "structurally invalid bars", n)

    if out.empty:
        report.add("EMPTY_AFTER_CLEAN", Severity.FATAL, "no valid rows remained")
        report.rows_out = 0
        return out, report

    # ── Implausible single-bar moves ────────────────────────────────────────
    # Flagged, not dropped: a genuine limit-move or an unadjusted split both
    # land here, and we cannot tell them apart from price alone. Downstream
    # policy decides what to do about it.
    rets = out["close"].pct_change().abs()
    spikes = rets > cfg.max_bar_return
    if spikes.any():
        n = int(spikes.sum())
        # Recency matters more than existence. Prices are split-adjusted on read,
        # so a spike here means either a corporate action we have not recorded,
        # or a genuine crash. A recent one is likely the former and corrupts
        # current indicator readings; an old one has aged out of the lookback
        # windows and should not disqualify the symbol forever.
        last_spike_pos = int(spikes.to_numpy().nonzero()[0][-1])
        report.last_spike_bars_ago = len(out) - 1 - last_spike_pos
        report.add(
            "PRICE_SPIKE",
            Severity.WARNING,
            f"bars moving >{cfg.max_bar_return:.0%} (split or bad tick?), "
            f"most recent {report.last_spike_bars_ago} bars ago",
            n,
        )

    # ── Zero-volume bars ────────────────────────────────────────────────────
    # Normal for some ETFs/indices; noteworthy for single stocks.
    zero_vol = int((out["volume"] == 0).sum())
    if zero_vol:
        report.add("ZERO_VOLUME", Severity.INFO, "bars with zero volume", zero_vol)

    # ── Completeness ────────────────────────────────────────────────────────
    report.completeness = _completeness(out, timeframe)
    if report.completeness < (1.0 - cfg.max_missing_fraction):
        report.add(
            "SPARSE",
            Severity.WARNING,
            f"only {report.completeness:.1%} of expected bars present",
        )

    # ── Staleness ───────────────────────────────────────────────────────────
    # Measured two ways, because wall-clock age alone is misleading. An hourly
    # US equity series is legitimately ~17 intervals old every night and ~65
    # over a weekend; judging it against the nominal interval would mark every
    # intraday symbol untradeable outside the session, including at the open.
    now = now or pd.Timestamp.now(tz="UTC")
    age_seconds = (now - out.index[-1]).total_seconds()
    report.staleness_intervals = age_seconds / timeframe.seconds
    report.routine_gap_seconds = _routine_gap(out, timeframe)
    report.staleness_ratio = (
        age_seconds / report.routine_gap_seconds
        if report.routine_gap_seconds > 0 else None
    )

    # ── Sufficiency for indicators ──────────────────────────────────────────
    if len(out) < cfg.min_bars_for_indicators:
        report.add(
            "INSUFFICIENT_HISTORY",
            Severity.WARNING,
            f"{len(out)} bars < {cfg.min_bars_for_indicators} required for indicators",
        )

    report.rows_out = len(out)
    return out, report


HOLE_MULTIPLE = 3.0


def _routine_gap(df: pd.DataFrame, timeframe: Timeframe) -> float:
    """
    The largest gap this series treats as normal, in seconds.

    Gaps cluster at integer multiples of the base step: 1x within a session,
    ~17x overnight, ~65x across a weekend. Routine clusters recur; an outage
    happens once. So the largest *recurring* multiple marks the boundary of
    normal, and the estimate calibrates itself per instrument — crypto (24/7),
    FX (5.5 days) and equities all land in the right place without an exchange
    calendar.

    A rank-based cutoff cannot do this job: with 59 gaps, `quantile(0.99)`
    interpolates into the single outlier it is meant to detect and lifts the
    threshold above it.
    """
    if len(df) < 10:
        return float(timeframe.seconds)

    deltas = df.index.to_series().diff().dropna().dt.total_seconds()
    if deltas.empty:
        return float(timeframe.seconds)

    step = float(deltas.median())
    if step <= 0:
        return float(timeframe.seconds)

    multiples = (deltas / step).round().astype(int).clip(lower=1)
    counts = multiples.value_counts()
    min_occurrences = max(2, int(len(deltas) * 0.01))
    recurring = counts[counts >= min_occurrences]
    routine_max = int(recurring.index.max()) if not recurring.empty else 1
    return routine_max * step


def _completeness(df: pd.DataFrame, timeframe: Timeframe) -> float:
    """
    Fraction of expected bars present, judged by holes rather than by span.

    Naive approaches fail on real market data:

      * Nominal interval — a daily equity series has ~250 bars per 365 days and
        reads as 68% complete purely because of weekends.
      * Median gap — business-day gaps are [1d,1d,1d,1d,3d], so the median is 1d
        while true spacing is 1.4d. Every equity series reads ~73% complete.
      * Mean gap — a single three-month outage inflates the mean until the hole
        it is supposed to detect looks normal.

    Instead we take the 99th percentile of observed gaps as "the largest routine
    gap" — which absorbs weekends, holidays and overnight session breaks without
    needing an exchange calendar — and count only gaps well beyond it as holes.
    Crypto (24/7), FX (5.5 days) and equities all calibrate themselves.
    """
    if len(df) < 10:
        return 1.0

    deltas = df.index.to_series().diff().dropna().dt.total_seconds()
    if deltas.empty:
        return 1.0

    step = float(deltas.median())
    if step <= 0:
        return 1.0

    threshold = _routine_gap(df, timeframe) * HOLE_MULTIPLE
    holes = deltas[deltas > threshold]
    if holes.empty:
        return 1.0

    # Bars implied missing inside each hole.
    missing = float(((holes - step) / step).sum())
    return len(df) / (len(df) + missing) if missing > 0 else 1.0


# ─────────────────────────────────────────────────────────────────────────────
#  POLICY — the go/no-go decision
# ─────────────────────────────────────────────────────────────────────────────
#
#  DESIGN DECISION — see docs/ARCHITECTURE.md §"Data quality policy".
#
#  Everything above is objective. This function is not: it decides how much
#  imperfection NEMI tolerates before it refuses to trade a symbol, and that is
#  a genuine risk-appetite trade-off with no correct answer.
#
#      Strict  -> fewer bad-data trades, but NEMI sits out on symbols that were
#                 probably fine, and a thin universe means fewer opportunities.
#      Lenient -> more coverage, but a stale quote or an unadjusted split can
#                 produce a confident-looking signal built on a fiction, which
#                 is exactly the failure mode brief §47 exists to prevent.
#
#  The default below is deliberately strict, on the reasoning that a missed
#  trade costs nothing while a trade on bad data costs real money. It is a
#  starting hypothesis, not a settled answer — it should be revisited once the
#  backtester can measure how many opportunities strictness actually costs.
#
def is_tradeable(report: ValidationReport, cfg: DataQualityConfig) -> tuple[bool, str]:
    """
    Decide whether a validated symbol/timeframe may be used for a trade decision.

    Returns (allowed, reason). `reason` is logged either way, so a refusal is
    always explainable after the fact (brief §45).

    Note this gates *trading*, not *research*: a frame rejected here is still
    stored and still available to the backtester, which needs to see bad data
    in order to model it honestly.
    """
    if report.fatal:
        codes = ", ".join(f.code for f in report.findings if f.severity is Severity.FATAL)
        return False, f"fatal data error: {codes}"

    if report.rows_out < cfg.min_bars_for_indicators:
        return False, (
            f"insufficient history: {report.rows_out} bars < "
            f"{cfg.min_bars_for_indicators} required"
        )

    # Judged against the series' own routine gap, not the nominal interval:
    # an hourly US equity series is ~17 intervals old every night by
    # construction, and gating on that would make intraday untradeable outside
    # the session — including at the open, when the data is perfectly current.
    if report.staleness_ratio is not None:
        if report.staleness_ratio > cfg.max_staleness_ratio:
            age = report.staleness_intervals or 0.0
            return False, (
                f"stale data: newest bar is {age:.1f} intervals old, "
                f"{report.staleness_ratio:.1f}x the routine gap "
                f"(limit {cfg.max_staleness_ratio})"
            )

    if report.completeness < (1.0 - cfg.max_missing_fraction):
        return False, f"sparse data: {report.completeness:.1%} of expected bars present"

    # A *recent* spike is disqualifying: prices are split-adjusted on read, so an
    # unexplained jump most likely means a corporate action we have not recorded,
    # and it is corrupting current indicator readings. An old spike is more
    # likely a genuine market event, and has already aged out of the lookback
    # windows — blocking on it forever would permanently disqualify any symbol
    # that ever had one bad day.
    if report.last_spike_bars_ago is not None:
        if report.last_spike_bars_ago <= cfg.spike_block_window:
            return False, (
                f"unexplained price spike {report.last_spike_bars_ago} bars ago "
                f"— possible unrecorded split (window {cfg.spike_block_window})"
            )

    return True, "ok"
