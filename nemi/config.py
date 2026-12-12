"""
NEMI configuration — one engine, three strategy profiles, one benchmark.

Everything tunable lives here as data, never as a magic number buried in logic.
Backtests sweep these values (brief §39), so they must be introspectable and
comparable across profiles.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Der Archiv-Pfad muss konfigurierbar sein, weil er in Produktion auf einem
# gemounteten Volume liegt, nicht im Repo. Auf Railway: Volume unter /data
# mounten und NEMI_DB_PATH=/data/nemi.db setzen.
#
# Ohne persistentes Volume wird das Archiv bei jedem Redeploy gelöscht. Für
# Tagesdaten wäre das nur ärgerlich — die lassen sich nachladen. Für 1m-Daten
# ist es endgültig: Yahoo liefert davon nur 30 Tage rückwirkend, alles ältere
# ist dann dauerhaft weg.
_DEFAULT_DATA_DIR = Path("/data") if Path("/data").is_dir() else PROJECT_ROOT / "data"
DATA_DIR = Path(os.getenv("NEMI_DATA_DIR", _DEFAULT_DATA_DIR))
DB_PATH = Path(os.getenv("NEMI_DB_PATH", DATA_DIR / "nemi.db"))


# ─── Timeframes ──────────────────────────────────────────────────────────────

class Timeframe(str, Enum):
    """
    Supported bar intervals. Values match yfinance interval strings so they can
    be passed through directly, but the enum keeps them typed at every call site.
    """
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"      # synthesised from H1 — Yahoo does not serve 4h natively
    D1 = "1d"

    @property
    def seconds(self) -> int:
        return {
            "1m": 60, "5m": 300, "15m": 900,
            "1h": 3600, "4h": 14400, "1d": 86400,
        }[self.value]


# How far back Yahoo will serve each interval, in calendar days.
# These are hard provider limits, not preferences — exceeding them returns empty
# frames rather than errors, which is exactly the silent-failure mode NEMI must
# never treat as "no signal". See brief §8, §47.
YAHOO_MAX_LOOKBACK_DAYS: dict[Timeframe, int | None] = {
    Timeframe.M1: 30,      # and only 7 days per single request
    Timeframe.M5: 60,
    Timeframe.M15: 60,
    Timeframe.H1: 730,
    Timeframe.H4: 730,     # derived from H1, so inherits its limit
    Timeframe.D1: None,    # effectively unlimited
}

# Largest span a single request may cover, where the provider caps it below the
# total lookback (1m is the only interval with a per-request window this tight).
YAHOO_MAX_REQUEST_DAYS: dict[Timeframe, int] = {
    Timeframe.M1: 7,
    Timeframe.M5: 60,
    Timeframe.M15: 60,
    Timeframe.H1: 730,
    Timeframe.H4: 730,
    Timeframe.D1: 36500,
}


# ─── Strategy profiles ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class StrategyProfile:
    """
    A profile is pure configuration. All three run through the identical engine
    (brief §4) — no branching on profile name anywhere in the decision path.
    """
    name: str

    # Risk per trade, as a fraction of portfolio value
    risk_per_trade: float
    # Hard ceiling on any single position, as a fraction of portfolio value
    max_position_pct: float
    # Maximum simultaneous open positions
    max_positions: int
    # Minimum cash held back, as a fraction of portfolio value
    min_cash_pct: float

    # Minimum final score (0-100) required to open a position (brief §18)
    min_score: float
    # Minimum expected value, in R multiples, required to open (brief §17)
    min_expected_value_r: float
    # Minimum reward:risk ratio required to open
    min_rr_ratio: float

    # ATR multiple for the initial stop, consumed by `risk.stops.initial_stop`.
    # NOT currently wired into the backtester or the live decision path —
    # both trade on the setup's own fixed stop (`SetupConfig.stop_atr`)
    # instead, so this field has no effect yet regardless of profile.
    atr_stop_mult: float
    # ATR multiple for the trailing stop
    atr_trail_mult: float

    # Portfolio drawdown thresholds -> risk multiplier (brief §24)
    # Ordered worst-first; the first matching threshold wins.
    drawdown_ladder: tuple[tuple[float, float], ...]

    # Max summed weight of positions whose pairwise correlation exceeds
    # correlation_threshold, as a fraction of portfolio value (brief §25)
    correlation_threshold: float
    max_correlated_exposure_pct: float

    def with_overrides(self, **kwargs) -> "StrategyProfile":
        """Return a copy with fields replaced — used by parameter sweeps."""
        return replace(self, **kwargs)


CONSERVATIVE = StrategyProfile(
    name="conservative",
    risk_per_trade=0.005,
    max_position_pct=0.20,
    max_positions=4,
    min_cash_pct=0.20,
    min_score=85.0,
    min_expected_value_r=0.40,
    min_rr_ratio=2.5,
    atr_stop_mult=2.0,
    atr_trail_mult=2.5,
    drawdown_ladder=((0.15, 0.0), (0.10, 0.35), (0.05, 0.70)),
    correlation_threshold=0.70,
    max_correlated_exposure_pct=0.35,
)

BALANCED = StrategyProfile(
    name="balanced",
    risk_per_trade=0.010,
    max_position_pct=0.25,
    max_positions=5,
    min_cash_pct=0.10,
    min_score=75.0,
    min_expected_value_r=0.25,
    min_rr_ratio=2.0,
    atr_stop_mult=1.75,
    atr_trail_mult=2.0,
    drawdown_ladder=((0.20, 0.0), (0.14, 0.40), (0.08, 0.70)),
    correlation_threshold=0.75,
    max_correlated_exposure_pct=0.50,
)

AGGRESSIVE = StrategyProfile(
    name="aggressive",
    risk_per_trade=0.020,
    max_position_pct=0.34,
    max_positions=6,
    min_cash_pct=0.05,
    min_score=65.0,
    min_expected_value_r=0.15,
    min_rr_ratio=1.5,
    atr_stop_mult=1.5,
    atr_trail_mult=1.75,
    drawdown_ladder=((0.28, 0.0), (0.20, 0.45), (0.12, 0.75)),
    correlation_threshold=0.80,
    max_correlated_exposure_pct=0.65,
)

PROFILES: dict[str, StrategyProfile] = {
    p.name: p for p in (CONSERVATIVE, BALANCED, AGGRESSIVE)
}


# ─── Portfolio ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PortfolioConfig:
    """
    Sized for the real starting book (brief §27): ~EUR 1,000, growing through
    contributions. Position counts in the profiles above are deliberately low —
    at EUR 1,000, fifteen positions would be EUR 66 each, which round-trip costs
    would consume.
    """
    starting_capital_eur: float = 1_000.0
    base_currency: str = "EUR"

    # Per-side commission, as a fraction of notional
    commission_pct: float = 0.0
    # Flat per-side commission
    commission_flat_eur: float = 1.0
    # Assumed half-spread cost per side, as a fraction of price
    spread_pct: float = 0.0005
    # Assumed slippage per side, as a fraction of price
    slippage_pct: float = 0.0005

    # Do not open a position whose expected round-trip cost exceeds this
    # fraction of the amount risked. Guards against uneconomic small trades.
    max_cost_to_risk_ratio: float = 0.25

    fractional_shares: bool = True


# ─── Data quality ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class DataQualityConfig:
    """
    Thresholds for the ingestion gate. Brief §47: on bad or stale data NEMI marks
    the symbol unavailable and declines to trade — it never fills gaps with
    guesses or carries a stale price forward as if it were current.
    """
    # A single bar moving more than this fraction is treated as suspect
    # (split/bad-tick candidate) rather than a real move.
    max_bar_return: float = 0.50

    # How recently a spike must have occurred to block trading, in bars.
    # Prices are split-adjusted on read, so a fresh spike most likely means an
    # unrecorded corporate action; an old one is more likely a real crash that
    # has aged out of the indicator lookbacks. 30 covers the short/medium
    # windows (RSI 14, ATR 14, EMA 20) without disqualifying a symbol for life.
    spike_block_window: int = 30

    # Reject a bar whose data is internally impossible (high < low, close
    # outside [low, high], negative volume). Always on — not configurable.

    # Staleness is judged against the series' own largest routine gap (overnight
    # break, weekend), not the nominal bar interval — otherwise every intraday
    # equity series is "stale" outside market hours. A value of 1.5 tolerates a
    # normal session break plus slack, and still catches a genuine feed outage.
    max_staleness_ratio: float = 1.5

    # Minimum bars required before indicators are considered meaningful.
    min_bars_for_indicators: int = 200

    # Fraction of expected bars that may be missing before a window is unusable.
    max_missing_fraction: float = 0.10


# ─── Universe ────────────────────────────────────────────────────────────────

# Stage 1 of the two-stage funnel (brief §6): scan broadly, trade selectively.
#
# Breadth is the honest lever for trade frequency. Roughly 10% of market time
# per symbol is trending and setups fire on ~20% of days, so a narrow universe
# forces a choice between sitting idle and loosening thresholds — and loosening
# thresholds is how Apex Capital ended up with forced trades. Widening the scan
# multiplies opportunity without lowering the bar on any single trade.
#
# Breadth also improves the portfolio layer: correlation limits (§25) are
# meaningless if every candidate is a mega-cap tech name.
#
# Selected for liquidity and Yahoo data availability. Asset-class-specific
# handling comes later (§7) — see CRYPTO_UNIVERSE for why crypto is held apart.
DEFAULT_UNIVERSE: tuple[str, ...] = (
    # ── US mega/large-cap equities, spread across sectors ───────────────────
    # Technology & communications
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "TSLA",
    "ORCL", "CRM", "ADBE", "AMD", "QCOM", "TXN", "INTC", "MU",
    "NFLX", "CSCO", "IBM", "NOW", "INTU", "PANW", "SNPS", "CDNS",
    "ANET", "KLAC", "LRCX", "AMAT", "ADI", "MRVL",
    # Financials
    "JPM", "BAC", "WFC", "GS", "MS", "C", "SCHW", "BLK",
    "V", "MA", "AXP", "SPGI", "CB", "PGR", "USB", "PNC",
    # Healthcare
    "UNH", "LLY", "JNJ", "ABBV", "MRK", "PFE", "TMO", "ABT",
    "DHR", "AMGN", "GILD", "CVS", "ISRG", "VRTX", "BMY", "MDT",
    # Consumer
    "WMT", "COST", "HD", "PG", "KO", "PEP", "MCD", "NKE",
    "SBUX", "TGT", "LOW", "TJX", "CL", "MDLZ", "MO", "KMB",
    # Industrials & energy
    "XOM", "CVX", "COP", "SLB", "EOG", "PSX", "MPC", "OXY",
    "CAT", "DE", "BA", "GE", "HON", "UPS", "UNP", "LMT",
    "RTX", "MMM", "ETN", "EMR",
    # Utilities, real estate, materials
    "NEE", "DUK", "SO", "D", "AEP",
    "AMT", "PLD", "EQIX", "SPG", "O",
    "LIN", "SHW", "APD", "FCX", "NEM",

    # ── Broad market and style ETFs ─────────────────────────────────────────
    "SPY", "QQQ", "IWM", "DIA", "VTI", "RSP",
    "MDY", "IJR", "VTV", "VUG", "MTUM", "QUAL",

    # ── Sector ETFs — also the inputs for sector-exposure limits (§25) ──────
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP",
    "XLI", "XLU", "XLB", "XLRE", "XLC",

    # ── International ──────────────────────────────────────────────────────
    "EFA", "EEM", "VGK", "EWJ", "EWZ", "EWG", "EWU", "FXI", "INDA",

    # ── Fixed income — carries most of the macro-regime signal ─────────────
    "TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "BND", "EMB",

    # ── Commodities and currency ───────────────────────────────────────────
    "GLD", "SLV", "USO", "UNG", "DBC", "PPLT", "UUP", "FXE",
)

# Held apart deliberately (brief §7): crypto trades 24/7, has no session
# structure, and carries very different volatility and gap behaviour. The data
# layer handles it correctly — the routine-gap heuristic self-calibrates — but
# applying the equity setup logic to it unchanged is exactly what §7 warns
# against. Researched separately before it joins the default scan.
CRYPTO_UNIVERSE: tuple[str, ...] = ("BTC-USD", "ETH-USD", "SOL-USD")

# Benchmark for every backtest (brief §5). Buy-and-hold on this is the bar
# NEMI must clear to justify existing.
BENCHMARK_SYMBOL: str = "SPY"

# Volatility/regime reference series, fetched alongside the universe.
CONTEXT_SYMBOLS: tuple[str, ...] = ("^VIX", "^GSPC", "DX-Y.NYB")


@dataclass(frozen=True)
class Settings:
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    data_quality: DataQualityConfig = field(default_factory=DataQualityConfig)
    universe: tuple[str, ...] = DEFAULT_UNIVERSE
    benchmark: str = BENCHMARK_SYMBOL
    db_path: Path = DB_PATH
    scan_interval_seconds: int = 300  # brief §10


SETTINGS = Settings()
