"""
Ereignisgesteuerter Backtester (Briefing §33) mit Benchmark (§5).

Das ist der Baustein, an dem sich entscheidet, ob eins der Setups überhaupt Edge
hat. Apex Capital besaß ihn nicht — es handelte einfach, und weil es handelte,
wurde die Frage nie gestellt (AUDIT §2.2).

Vier Entscheidungen prägen den Aufbau, jede gegen eine bekannte Art, sich selbst
zu belügen:

  SIGNALE VORAB, AUSFÜHRUNG CHRONOLOGISCH.
    Die Signale werden je Symbol einmal über die volle Historie berechnet, die
    Ausführung läuft danach streng zeitlich. Das ist erlaubt, weil die
    Feature-Engine nachweislich kausal ist (`test_no_lookahead_full_feature_set`
    rechnet auf abgeschnittenen Daten nach und verlangt exakte Übereinstimmung)
    und der Scanner eine Vollhistorien-Berechnung auf 1e-6 reproduziert. Der
    Wert bei Bar i hängt also nicht davon ab, ob Bar i+1 schon existiert.
    Der Gewinn ist Laufzeit: O(n) statt O(n²), was bei 161 Symbolen × 2000 Bars
    den Unterschied zwischen Sekunden und Stunden macht.

  AUSFÜHRUNG ERST ZUM NÄCHSTEN OPEN.
    Ein Signal auf dem Schlusskurs von Bar i ist frühestens zum Open von Bar i+1
    handelbar. Zum Close von Bar i zu füllen wäre der klassische Selbstbetrug:
    man kauft zu einem Kurs, den man erst kennt, wenn der Bar vorbei ist.

  LÜCKEN WERDEN GEGEN DEN TRADE GEFÜLLT.
    Öffnet ein Bar unterhalb des Stops, wird zum OPEN gefüllt, nicht zum Stop.
    Der Verlust ist dann größer als 1R — genau so, wie es real passiert. Ein
    Backtester, der immer zum Stopkurs füllt, meldet eine Risikokontrolle, die
    es nicht gibt.

  INTRABAR-MEHRDEUTIGKEIT PESSIMISTISCH.
    Trifft ein Bar sowohl Stop als auch Ziel, ist aus Tagesdaten nicht
    feststellbar, was zuerst kam. Angenommen wird der Stop. Die Alternative
    würde die Ergebnisse systematisch schönen.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from nemi.config import (
    BALANCED,
    DataQualityConfig,
    PortfolioConfig,
    StrategyProfile,
    Timeframe,
)
from nemi.data.store import BarStore
from nemi.engine.regime import RegimeConfig, classify, regime_risk_multiplier
from nemi.engine.scanner import DEFAULT_WEIGHTS, composite_score
from nemi.engine.setups import SetupConfig, detect_all
from nemi.engine.technical import IndicatorConfig, compute_features, warmup_bars
from nemi.portfolio.engine import (
    Position,
    PortfolioState,
    correlated_exposure,
    correlation_matrix,
)
from nemi.risk.sizing import drawdown_multiplier_from_ladder, position_size


@dataclass(frozen=True)
class Fill:
    """Eine tatsächliche Ausführung, inklusive der dabei angefallenen Kosten."""
    ts: pd.Timestamp
    symbol: str
    direction: int
    shares: float
    price: float
    cost_eur: float
    kind: str  # "entry" | "exit"
    reason: str = ""


@dataclass(frozen=True)
class Trade:
    """
    Ein abgeschlossener Trade.

    `mae`/`mfe` (maximaler Gegen- und Vorlauf während der Haltedauer, in R)
    kosten fast nichts und beantworten später die Frage, ob ein Stop zu eng saß
    oder ein Ziel zu weit — ohne sie ließe sich das nur raten.
    """
    symbol: str
    setup: str
    direction: int
    entry_ts: pd.Timestamp
    entry: float
    exit_ts: pd.Timestamp
    exit: float
    shares: float
    pnl_eur: float
    r_multiple: float
    exit_reason: str
    mae: float
    mfe: float
    bars_held: int
    costs_eur: float


@dataclass(frozen=True)
class BacktestConfig:
    profile: StrategyProfile = BALANCED
    portfolio_cfg: PortfolioConfig = field(default_factory=PortfolioConfig)
    timeframe: Timeframe = Timeframe.D1
    symbols: tuple[str, ...] = ()
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    benchmark_symbol: str | None = "SPY"
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    regime: RegimeConfig = field(default_factory=RegimeConfig)
    setups: SetupConfig = field(default_factory=SetupConfig)
    quality: DataQualityConfig = field(default_factory=DataQualityConfig)
    min_score: float = 50.0
    # Nur diese Setups handeln. None = alle.
    #
    # Existiert für die Walk-forward-Auswahl (§34): Setups werden auf einem
    # Trainingszeitraum ausgewählt und auf zurückgehaltenen Daten geprüft. Sie
    # auf denselben Daten auszuwählen, auf denen anschließend gemessen wird,
    # wäre genau die Überanpassung, vor der §39 warnt.
    enabled_setups: tuple[str, ...] | None = None
    # Nach so vielen Bars ohne Stop- oder Zieltreffer wird glattgestellt. None =
    # unbegrenzt halten. Bewusst konservativ voreingestellt: Apex' Zwangsausstieg
    # nach 48 Stunden war auf Tagesdaten zwei Kerzen und damit reines Rauschen
    # (AUDIT §2.6) — hier ist es ein Parameter, keine eingebaute Überzeugung.
    max_holding_bars: int | None = None

    # Fenster, über das der Drawdown für die RISIKOSTEUERUNG gemessen wird.
    #
    # Gegen den Allzeithöchststand zu messen erzeugt einen absorbierenden
    # Zustand: Erreicht die Leiter ihre kritische Stufe, während kein Trade
    # offen ist, wird das Depot eingefroren — und ein eingefrorenes Depot kann
    # sich nicht erholen, also bleibt die Sperre für immer. Im ersten Lauf hat
    # sich das aggressive Profil auf diese Weise am 03.11.2022 bei 28,3%
    # ausgesperrt und danach 916 Signale blockiert, drei Jahre und zehn Monate
    # lang.
    #
    # Ein rollierendes Fenster löst das: bleibt die Equity flach, sinkt der
    # Referenzhöchststand nach und nach auf das aktuelle Niveau, der gemessene
    # Drawdown fällt, und das System wird wieder handlungsfähig. Für die
    # BERICHTERSTATTUNG bleibt weiterhin der Allzeit-Drawdown maßgeblich —
    # gesteuert wird rollierend, berichtet wird ehrlich.
    #
    # None = gegen den Allzeithöchststand messen (der ursprüngliche Fehler,
    # nur für Vergleichsläufe).
    drawdown_lookback_bars: int | None = 252


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    benchmark_equity: pd.Series | None
    fills: list[Fill]
    config: BacktestConfig
    rejected: dict[str, int] = field(default_factory=dict)

    @property
    def trade_count(self) -> int:
        return len(self.trades)

    def summary(self) -> str:
        if self.equity.empty:
            return "Backtest ohne Daten."
        total = self.equity.iloc[-1] / self.equity.iloc[0] - 1.0
        line = [
            f"Zeitraum      {self.equity.index[0]:%Y-%m-%d} bis {self.equity.index[-1]:%Y-%m-%d}",
            f"Trades        {self.trade_count}",
            f"Endkapital    {self.equity.iloc[-1]:,.2f} EUR ({total:+.2%})",
        ]
        if self.benchmark_equity is not None and not self.benchmark_equity.empty:
            b = self.benchmark_equity.iloc[-1] / self.benchmark_equity.iloc[0] - 1.0
            line.append(f"Benchmark     {b:+.2%}")
            line.append(f"Differenz     {total - b:+.2%}")
        if self.rejected:
            top = sorted(self.rejected.items(), key=lambda kv: -kv[1])[:4]
            line.append("Abgelehnt     " + ", ".join(f"{k}: {v}" for k, v in top))
        return "\n".join(line)


# ─── Kosten ──────────────────────────────────────────────────────────────────

def entry_price_with_costs(price: float, direction: int, cfg: PortfolioConfig) -> float:
    """
    Ausführungskurs inklusive Spread und Slippage.

    Beides wirkt IMMER gegen den Trade: beim Kauf teurer, beim Verkauf billiger.
    Ein Backtest, der Slippage symmetrisch oder gar zufällig ansetzt, verschenkt
    genau den Anteil der Kosten, der in der Realität sicher anfällt.
    """
    drag = cfg.spread_pct + cfg.slippage_pct
    return float(price * (1.0 + direction * drag))


def exit_price_with_costs(price: float, direction: int, cfg: PortfolioConfig) -> float:
    drag = cfg.spread_pct + cfg.slippage_pct
    return float(price * (1.0 - direction * drag))


def commission(notional_eur: float, cfg: PortfolioConfig) -> float:
    return float(cfg.commission_flat_eur + abs(notional_eur) * cfg.commission_pct)


# ─── Signalvorbereitung ──────────────────────────────────────────────────────

def prepare_signals(
    store: BarStore, symbol: str, cfg: BacktestConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Bars, Features und bewertete Signale für ein Symbol.

    Die Berechnung läuft über die volle Historie, was zulässig ist, weil jedes
    Feature kausal ist (siehe Modul-Docstring). Zurück kommen Signale mit
    Composite Score, gefiltert auf `min_score`.
    """
    bars = store.load_bars(symbol, cfg.timeframe, adjust="split")
    need = warmup_bars(cfg.indicators)
    if len(bars) < need:
        return bars, pd.DataFrame(), pd.DataFrame()

    features = compute_features(bars, cfg.timeframe, cfg.indicators)
    regimes = classify(features, cfg.regime)
    signals = detect_all(features, regimes, symbol, cfg.setups)

    if not signals.empty:
        signals = signals.copy()
        if cfg.enabled_setups is not None:
            signals = signals[signals["setup"].isin(cfg.enabled_setups)]
        signals["score"] = composite_score(signals, DEFAULT_WEIGHTS)
        signals = signals[signals["score"].notna() & (signals["score"] >= cfg.min_score)]
        signals = signals.set_index(pd.DatetimeIndex(signals["ts"]))

    return bars, features, signals


# ─── Positionsführung ────────────────────────────────────────────────────────

@dataclass
class _Open:
    """Laufende Position samt allem, was für die Auswertung nötig ist."""
    symbol: str
    setup: str
    direction: int
    shares: float
    entry: float
    entry_ts: pd.Timestamp
    stop: float
    target: float
    initial_risk: float          # Kursabstand Einstieg -> Stop, definiert 1R
    entry_costs: float
    bars_held: int = 0
    mae: float = 0.0             # schlechtester Stand in R
    mfe: float = 0.0             # bester Stand in R


def _update_excursions(op: _Open, high: float, low: float) -> None:
    if op.initial_risk <= 0:
        return
    if op.direction > 0:
        op.mfe = max(op.mfe, (high - op.entry) / op.initial_risk)
        op.mae = min(op.mae, (low - op.entry) / op.initial_risk)
    else:
        op.mfe = max(op.mfe, (op.entry - low) / op.initial_risk)
        op.mae = min(op.mae, (op.entry - high) / op.initial_risk)


def _exit_for_bar(
    op: _Open, bar: pd.Series
) -> tuple[float, str] | None:
    """
    Prüft, ob dieser Bar die Position beendet, und liefert (Kurs, Grund).

    Die Lückenbehandlung steckt hier: öffnet der Bar bereits jenseits des Stops,
    wird zum Open gefüllt. Das ist regelmäßig schlechter als der Stopkurs und
    genau der Grund, warum reale Verluste 1R überschreiten.

    Bei gleichzeitigem Stop- und Zieltreffer gewinnt der Stop — aus Bar-Daten
    ist die Reihenfolge nicht rekonstruierbar, und die pessimistische Annahme
    ist die einzige, die nicht schönt.
    """
    o, h, l = float(bar["open"]), float(bar["high"]), float(bar["low"])

    if op.direction > 0:
        stop_hit = l <= op.stop
        target_hit = op.target > 0 and h >= op.target
        if stop_hit:
            return (min(o, op.stop) if o <= op.stop else op.stop), "stop"
        if target_hit:
            return (max(o, op.target) if o >= op.target else op.target), "target"
    else:
        stop_hit = h >= op.stop
        target_hit = op.target > 0 and l <= op.target
        if stop_hit:
            return (max(o, op.stop) if o >= op.stop else op.stop), "stop"
        if target_hit:
            return (min(o, op.target) if o <= op.target else op.target), "target"
    return None


def _ratchet_stop(op: _Open, close: float, atr: float, profile: StrategyProfile) -> None:
    """
    Trailing-Stop nachziehen. Er bewegt sich ausschließlich in Trade-Richtung —
    ein zurückweichender Stop wäre kein Stop, sondern eine Hoffnung.
    """
    if not np.isfinite(atr) or atr <= 0:
        return
    distance = profile.atr_trail_mult * atr
    if op.direction > 0:
        op.stop = max(op.stop, close - distance)
    else:
        op.stop = min(op.stop, close + distance)


# ─── Hauptschleife ───────────────────────────────────────────────────────────

def run(store: BarStore, cfg: BacktestConfig) -> BacktestResult:
    """
    Backtest über das konfigurierte Universum.

    Ein leeres Ergebnis ist gültig: findet die Strategie nichts, hat sie nichts
    gefunden. Es gibt keinen Pfad, der Trades erzwingt.
    """
    symbols = tuple(cfg.symbols)
    if not symbols:
        return _empty_result(cfg)

    prepared: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for sym in symbols:
        bars, features, signals = prepare_signals(store, sym, cfg)
        if not bars.empty:
            prepared[sym] = (bars, features, signals)

    if not prepared:
        return _empty_result(cfg)

    timeline = sorted(set().union(*(b.index for b, _f, _s in prepared.values())))
    if cfg.start is not None:
        timeline = [t for t in timeline if t >= pd.Timestamp(cfg.start)]
    if cfg.end is not None:
        timeline = [t for t in timeline if t <= pd.Timestamp(cfg.end)]
    if not timeline:
        return _empty_result(cfg)

    state = PortfolioState(
        cash_eur=cfg.portfolio_cfg.starting_capital_eur, positions={}, marks={}
    )
    open_positions: dict[str, _Open] = {}
    trades: list[Trade] = []
    fills: list[Fill] = []
    rejected: dict[str, int] = {}
    equity_points: list[tuple[pd.Timestamp, float]] = []

    def _note(reason: str) -> None:
        key = reason.split(":")[0].strip()[:48]
        rejected[key] = rejected.get(key, 0) + 1

    for i, ts in enumerate(timeline):
        prev_ts = timeline[i - 1] if i > 0 else None

        # ── 1. Ausstiege prüfen ──────────────────────────────────────────────
        for sym in list(open_positions):
            bars = prepared[sym][0]
            if ts not in bars.index:
                continue
            bar = bars.loc[ts]
            op = open_positions[sym]
            op.bars_held += 1
            _update_excursions(op, float(bar["high"]), float(bar["low"]))

            hit = _exit_for_bar(op, bar)
            reason = ""
            price = None
            if hit is not None:
                price, reason = hit
            elif cfg.max_holding_bars is not None and op.bars_held >= cfg.max_holding_bars:
                price, reason = float(bar["close"]), "time"

            if price is None:
                features = prepared[sym][1]
                atr = float(features["atr"].get(ts, np.nan)) if not features.empty else np.nan
                _ratchet_stop(op, float(bar["close"]), atr, cfg.profile)
                continue

            fill_price = exit_price_with_costs(price, op.direction, cfg.portfolio_cfg)
            notional = fill_price * op.shares
            fee = commission(notional, cfg.portfolio_cfg)
            state = state.close_position(sym, fill_price, fees_eur=fee)

            pnl = (fill_price - op.entry) * op.shares * op.direction - fee - op.entry_costs
            r = pnl / (op.initial_risk * op.shares) if op.initial_risk * op.shares > 0 else 0.0
            trades.append(Trade(
                symbol=sym, setup=op.setup, direction=op.direction,
                entry_ts=op.entry_ts, entry=op.entry, exit_ts=ts, exit=fill_price,
                shares=op.shares, pnl_eur=pnl, r_multiple=r, exit_reason=reason,
                mae=op.mae, mfe=op.mfe, bars_held=op.bars_held,
                costs_eur=fee + op.entry_costs,
            ))
            fills.append(Fill(ts, sym, op.direction, op.shares, fill_price, fee,
                              "exit", reason))
            del open_positions[sym]

        # ── 2. Dividenden verbuchen ───────────────────────────────────────────
        # Ertrag fließt als Kasse zu, nicht als Preiskorrektur — deshalb liegt
        # er hier und nicht in der Kursreihe (siehe store.py). Das gilt in
        # beide Richtungen: ein Long bekommt die Dividende gutgeschrieben, ein
        # Short schuldet sie dem Verleiher der geliehenen Stücke. Sie zu
        # ignorieren würde einen Short auf einen Dividendenzahler günstiger
        # aussehen lassen, als er real ist — ohne jeden ökonomischen Grund.
        if prev_ts is not None:
            for sym, op in open_positions.items():
                per_share = store.dividends_between(sym, prev_ts, ts)
                if per_share > 0:
                    state = state.with_cash(
                        _dividend_cash_delta(op.direction, per_share, op.shares),
                        is_external_flow=False,
                    )

        # ── 3. Neue Positionen aus den Signalen des VORHERIGEN Bars ──────────
        if prev_ts is not None:
            candidates: list[tuple[str, pd.Series]] = []
            for sym, (bars, features, signals) in prepared.items():
                if sym in open_positions or signals.empty:
                    continue
                if prev_ts not in signals.index or ts not in bars.index:
                    continue
                rows = signals.loc[[prev_ts]]
                candidates.append((sym, rows.sort_values("score", ascending=False).iloc[0]))

            # Bestes Signal zuerst: bei knappen Slots soll der höchste Score
            # gewinnen, nicht das zuerst im Universum gelistete Symbol.
            candidates.sort(key=lambda item: float(item[1]["score"]), reverse=True)

            corr: pd.DataFrame | None = None

            for sym, row in candidates:
                bars = prepared[sym][0]

                # Marken zum VORHERIGEN Schluss: der letzte Kurs, der beim
                # Einstieg zum heutigen OPEN bereits bekannt war. Der heutige
                # Schluss steht zu diesem Zeitpunkt noch nicht fest — ihn zur
                # Bemessung der Positionsgröße heranzuziehen wäre ein Blick
                # nach vorn (§33), obwohl die Ausführung selbst zum OPEN bleibt.
                marks = _current_marks(prepared, prev_ts, open_positions)
                state_marked = state.mark_to_market(marks)
                equity = state_marked.equity
                if equity <= 0:
                    continue

                direction = int(row["direction"])
                gating_dd = _rolling_drawdown(
                    equity_points, state_marked.equity, cfg.drawdown_lookback_bars
                )
                dd_mult = drawdown_multiplier_from_ladder(gating_dd, cfg.profile)
                if dd_mult <= 0:
                    _note("drawdown ladder")
                    continue

                regime_mult = regime_risk_multiplier(
                    str(row.get("regime", "")), str(row.get("vol_regime", "")), direction
                )
                if regime_mult <= 0:
                    _note("regime")
                    continue

                # Ausführung zum OPEN des aktuellen Bars — der Kurs, den man
                # nach dem Signal als Erstes handeln konnte.
                raw_open = float(bars.loc[ts, "open"])
                entry = entry_price_with_costs(raw_open, direction, cfg.portfolio_cfg)
                stop = float(row["stop"])
                if (entry - stop) * direction <= 0:
                    _note("stop on wrong side after gap")
                    continue

                sizing = position_size(
                    equity, entry, stop, cfg.profile, cfg.portfolio_cfg,
                    regime_multiplier=regime_mult, drawdown_multiplier=dd_mult,
                )
                if sizing.rejected_reason or sizing.shares <= 0:
                    _note(sizing.rejected_reason or "size zero")
                    continue
                if len(open_positions) >= cfg.profile.max_positions:
                    _note("max positions")
                    continue

                notional = entry * sizing.shares

                # Portfoliorisiko sticht Einzeltrade-Begeisterung (§25): ein
                # Kandidat, der eine bereits gehaltene korrelierte Wette nur
                # vergrößern würde, wird abgelehnt, unabhängig vom Score.
                if corr is None:
                    corr = correlation_matrix(store, symbols, cfg.timeframe, as_of=prev_ts)
                existing_corr = correlated_exposure(state, sym, corr, cfg.profile, direction)
                limit = float(cfg.profile.max_correlated_exposure_pct)
                if existing_corr + notional / equity > limit:
                    _note("correlated exposure")
                    continue

                cash_after = state.cash_eur - notional * (1 if direction > 0 else -1)
                if direction > 0 and cash_after < equity * cfg.profile.min_cash_pct:
                    _note("min cash")
                    continue

                fee = commission(notional, cfg.portfolio_cfg)
                pos = Position(
                    symbol=sym, direction=direction, shares=sizing.shares,
                    entry=entry, entry_ts=ts, stop=stop,
                    target=float(row["target"]),
                )
                state = state.open_position(pos, fees_eur=fee)
                open_positions[sym] = _Open(
                    symbol=sym, setup=str(row["setup"]), direction=direction,
                    shares=sizing.shares, entry=entry, entry_ts=ts, stop=stop,
                    target=float(row["target"]),
                    initial_risk=abs(entry - stop), entry_costs=fee,
                )
                fills.append(Fill(ts, sym, direction, sizing.shares, entry, fee,
                                  "entry", str(row["setup"])))

        # ── 4. Bewerten ──────────────────────────────────────────────────────
        marks = _current_marks(prepared, ts, open_positions)
        state = state.mark_to_market(marks)
        equity_points.append((ts, state.equity))

    equity = pd.Series(
        [v for _t, v in equity_points],
        index=pd.DatetimeIndex([t for t, _v in equity_points], name="ts"),
        name="equity",
    )
    benchmark = None
    if cfg.benchmark_symbol:
        benchmark = run_benchmark(
            store, cfg.benchmark_symbol, timeline[0], timeline[-1],
            cfg.portfolio_cfg.starting_capital_eur, cfg.timeframe,
        )

    return BacktestResult(
        trades=_trades_frame(trades), equity=equity, benchmark_equity=benchmark,
        fills=fills, config=cfg, rejected=rejected,
    )


def _dividend_cash_delta(direction: int, per_share: float, shares: float) -> float:
    """
    Kassenwirkung einer Dividende für eine offene Position.

    Long (``direction=+1``): die Dividende fließt zu, das Depot wird um
    ``per_share * shares`` reicher. Short (``direction=-1``): der Verkäufer
    schuldet sie dem Verleiher der geliehenen Stücke, das Depot wird um
    denselben Betrag ärmer. Beides ist derselbe Ausdruck, nur mit
    ``direction`` als Vorzeichen — kein Sonderfall für die eine oder andere
    Richtung.
    """
    return float(direction) * float(per_share) * float(shares)


def _rolling_drawdown(
    history: list[tuple[pd.Timestamp, float]],
    current_equity: float,
    lookback: int | None,
) -> float:
    """
    Drawdown gegen den Höchststand der letzten `lookback` Bars.

    Bei `lookback=None` wird gegen den Allzeithöchststand gemessen — das ist die
    Variante, die sich aussperren kann, und existiert nur noch für
    Vergleichsläufe. Siehe `BacktestConfig.drawdown_lookback_bars`.
    """
    if not history:
        return 0.0
    window = history if lookback is None else history[-lookback:]
    peak = max(v for _t, v in window)
    peak = max(peak, current_equity)
    if peak <= 0:
        return 0.0
    return max(0.0, (peak - current_equity) / peak)


def _current_marks(
    prepared: dict, ts: pd.Timestamp, open_positions: dict[str, _Open]
) -> dict[str, float]:
    """Letzter bekannter Schlusskurs je offener Position."""
    marks: dict[str, float] = {}
    for sym in open_positions:
        bars = prepared[sym][0]
        if ts in bars.index:
            marks[sym] = float(bars.loc[ts, "close"])
        else:
            earlier = bars.index[bars.index <= ts]
            if len(earlier):
                marks[sym] = float(bars.loc[earlier[-1], "close"])
    return marks


def _trades_frame(trades: list[Trade]) -> pd.DataFrame:
    cols = ["symbol", "setup", "direction", "entry_ts", "entry", "exit_ts", "exit",
            "shares", "pnl_eur", "r_multiple", "exit_reason", "mae", "mfe",
            "bars_held", "costs_eur"]
    if not trades:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
    return pd.DataFrame([t.__dict__ for t in trades])[cols]


def _empty_result(cfg: BacktestConfig) -> BacktestResult:
    return BacktestResult(
        trades=_trades_frame([]),
        equity=pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC")),
        benchmark_equity=None, fills=[], config=cfg,
    )


# ─── Benchmark ───────────────────────────────────────────────────────────────

def run_benchmark(
    store: BarStore,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    capital: float,
    timeframe: Timeframe = Timeframe.D1,
) -> pd.Series:
    """
    Buy-and-hold inklusive Dividenden (§5).

    Das ist die Messlatte, die NEMI überspringen muss. Die Frage ist nicht, ob
    das System Geld verdient, sondern ob es mehr verdient als der Markt, den man
    stattdessen einfach hätte kaufen können — samt der Ausschüttungen, die dabei
    angefallen wären.
    """
    bars = store.load_bars(symbol, timeframe, start=start, adjust="split")
    bars = bars[bars.index <= pd.Timestamp(end)]
    if bars.empty:
        return pd.Series(dtype="float64", index=pd.DatetimeIndex([], tz="UTC"))

    shares = capital / float(bars["close"].iloc[0])
    values = bars["close"] * shares

    # Dividenden als Kasse, konsistent mit der Behandlung im Backtest.
    cash = 0.0
    out = []
    prev = None
    for ts, price in bars["close"].items():
        if prev is not None:
            cash += store.dividends_between(symbol, prev, ts) * shares
        out.append(price * shares + cash)
        prev = ts

    return pd.Series(out, index=bars.index, name="benchmark")
