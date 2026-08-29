"""
Two-stage scanner (brief §6, §10, §18).

    universe  ->  data-quality gate  ->  features + regime  ->  setups
              ->  composite score    ->  ranked candidates

Stage 1 is broad and cheap: every symbol with usable data gets features and
regime. Stage 2 is narrow: only bars where a setup actually fired become
candidates, and those are ranked.

NO TRADE is the normal outcome. `scan` returning an empty frame is a valid,
expected result and carries no implication that anything failed. There is no
fallback path, no minimum-candidate guarantee, and none may be added — that
mechanism is what this system exists to not have.

The composite score is a HYPOTHESIS. The weights below are deliberately close to
uniform because there is not yet any evidence about which components matter;
fitting them is the backtester's job (§18, §39). Treating the current numbers as
meaningful would be exactly the overfitting the brief warns against.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from nemi.config import DataQualityConfig, Settings, Timeframe
from nemi.data.store import BarStore
from nemi.data.validation import is_tradeable, validate_frame
from nemi.engine.regime import RegimeConfig, classify
from nemi.engine.setups import SetupConfig, detect_all
from nemi.engine.technical import IndicatorConfig, compute_features, warmup_bars

# Component weights for the 0-100 composite. Near-uniform on purpose: no
# component has yet been shown to carry more information than any other.
DEFAULT_WEIGHTS: dict[str, float] = {
    "regime_fit": 0.25,
    "momentum": 0.20,
    "volatility": 0.15,
    "volume": 0.15,
    "structure": 0.25,
}

# Score bands (§18). Initial hypotheses to be calibrated against realised
# expectancy, not assumptions about what the numbers mean.
BANDS: tuple[tuple[float, str], ...] = (
    (95.0, "EXCEPTIONAL"),
    (85.0, "HIGH_CONVICTION"),
    (75.0, "CANDIDATE"),
    (65.0, "WEAK"),
    (50.0, "WATCH"),
    (0.0, "NO_TRADE"),
)


@dataclass(frozen=True)
class ScanConfig:
    timeframe: Timeframe = Timeframe.D1
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    setups: SetupConfig = field(default_factory=SetupConfig)
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    # Candidates scoring below this are not returned at all.
    min_score: float = 50.0
    # Bars loaded before the evaluated bar. This is NOT merely a performance
    # knob — it changes results, and must therefore be identical between the
    # live scanner and the backtester.
    #
    # EMAs use adjust=False, which is a recursive filter seeded at the first
    # loaded bar. Residual seed influence decays as (1 - 2/(span+1))^n, so with
    # span 200 a 600-bar window still carries ~2% of its seed — enough to move
    # an indicator across a threshold and make the same date produce different
    # candidates depending on how much history happened to be loaded. At 2,000
    # bars the residual is ~2e-9. Reproducibility (§45) requires this be fixed
    # and generous, not incidental.
    lookback_bars: int = 2000


@dataclass
class ScanReport:
    """What the scan looked at and why symbols dropped out (brief §45)."""
    scanned: int = 0
    insufficient_data: list[str] = field(default_factory=list)
    not_tradeable: dict[str, str] = field(default_factory=dict)
    no_setup: int = 0
    candidates: int = 0

    def summary(self) -> str:
        return (
            f"scanned {self.scanned} | "
            f"{len(self.insufficient_data)} insufficient history | "
            f"{len(self.not_tradeable)} failed data gate | "
            f"{self.no_setup} no setup | "
            f"{self.candidates} candidates"
        )


def band_for(score: float) -> str:
    for threshold, name in BANDS:
        if score >= threshold:
            return name
    return "NO_TRADE"


def composite_score(signals: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """
    Weighted blend of the component scores, 0-100.

    NaN in any weighted component yields NaN overall rather than a partial
    score: an incomplete score that still looks like a number is precisely the
    kind of confident-but-baseless reading this system avoids.
    """
    if signals.empty:
        return pd.Series(dtype="float64")

    total = sum(weights.values())
    acc = pd.Series(0.0, index=signals.index)
    valid = pd.Series(True, index=signals.index)

    for component, weight in weights.items():
        col = f"score_{component}"
        if col not in signals.columns:
            continue
        values = signals[col].astype(float)
        acc = acc + values.fillna(0.0) * weight
        valid &= values.notna()

    return (acc / total).where(valid)


def scan_symbol(
    store: BarStore,
    symbol: str,
    cfg: ScanConfig,
    quality: DataQualityConfig,
    as_of: pd.Timestamp | None = None,
    history: bool = False,
) -> tuple[pd.DataFrame, str | None]:
    """
    Scan one symbol. Returns (candidates, skip_reason).

    `as_of` flows through to the archive's no-look-ahead gate, so the same
    function serves the live scanner and the backtester unchanged — the
    backtester replays exactly what the scanner would have seen.

    With `history=False` only the most recent bar is considered, which is the
    live case. With `history=True` every historical occurrence is returned, for
    research and backtesting.
    """
    need = warmup_bars(cfg.indicators)

    bars = store.load_bars(
        symbol, cfg.timeframe, as_of=as_of, adjust="split",
        limit=None if history else max(cfg.lookback_bars, need * 3),
    )
    if len(bars) < need:
        return pd.DataFrame(), f"insufficient history: {len(bars)} < {need}"

    _, report = validate_frame(bars, symbol, cfg.timeframe, quality, now=as_of)
    allowed, reason = is_tradeable(report, quality)
    if not allowed:
        return pd.DataFrame(), reason

    features = compute_features(bars, cfg.timeframe, cfg.indicators)
    regimes = classify(features, cfg.regime)
    signals = detect_all(features, regimes, symbol, cfg.setups)

    if signals.empty:
        return pd.DataFrame(), None

    if not history:
        latest = bars.index[-1]
        signals = signals[signals["ts"] == latest]
        if signals.empty:
            return pd.DataFrame(), None

    signals = signals.copy()
    signals["score"] = composite_score(signals, cfg.weights)
    signals = signals[signals["score"].notna() & (signals["score"] >= cfg.min_score)]
    if signals.empty:
        return pd.DataFrame(), None

    signals["band"] = signals["score"].apply(band_for)
    return signals, None


def scan(
    store: BarStore,
    settings: Settings,
    cfg: ScanConfig | None = None,
    symbols: tuple[str, ...] | None = None,
    as_of: pd.Timestamp | None = None,
    history: bool = False,
) -> tuple[pd.DataFrame, ScanReport]:
    """
    Scan the universe and return candidates ranked by score, best first.

    An empty result is a normal outcome, not an error.
    """
    cfg = cfg or ScanConfig()
    universe = symbols or settings.universe
    report = ScanReport(scanned=len(universe))
    frames = []

    for symbol in universe:
        try:
            found, skip = scan_symbol(
                store, symbol, cfg, settings.data_quality, as_of, history
            )
        except Exception as exc:  # noqa: BLE001 — one bad symbol must not stop the scan
            report.not_tradeable[symbol] = f"error: {exc}"
            continue

        if skip is not None:
            if "insufficient history" in skip:
                report.insufficient_data.append(symbol)
            else:
                report.not_tradeable[symbol] = skip
        elif found.empty:
            report.no_setup += 1
        else:
            frames.append(found)

    if not frames:
        return pd.DataFrame(), report

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["score", "rr_ratio"], ascending=False).reset_index(drop=True)
    report.candidates = len(out)
    return out, report
