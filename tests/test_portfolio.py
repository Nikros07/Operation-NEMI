"""
Portfolioebene (§24-§28).

Zwei Eigenschaften tragen alles Weitere, und beide sind direkte Antworten auf
das Apex-Audit:

  Der Depotzustand ist unveränderlich. Ein Zustandsübergang liefert eine neue
  Instanz; die alte bleibt Zeichen für Zeichen dieselbe. Ohne das war ein
  gleichzeitiger Kauf bei Apex spurlos verschwunden (Audit §2.4).

  Eine Einzahlung ist keine Rendite. 500 EUR aufs Konto bei unveränderten
  Kursen sind 0%, nicht +50% (Audit §2.5).

Alles andere in dieser Datei prüft die Grenzen, an denen §25 greift:
Portfoliorisiko überstimmt Einzeltrade-Begeisterung.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from nemi.config import BALANCED, PortfolioConfig, Timeframe
from nemi.portfolio.cashflows import (
    Cashflow,
    CashflowLedger,
    contributions_vs_performance,
    money_weighted_return,
    time_weighted_return,
)
from nemi.portfolio.engine import (
    UNKNOWN_SECTOR,
    Position,
    PortfolioState,
    can_open,
    correlated_exposure,
    correlation_matrix,
    sector_exposure,
)

CFG = PortfolioConfig()
TS = pd.Timestamp("2024-06-03", tz="UTC")


# ─── Hilfsmittel ─────────────────────────────────────────────────────────────

def pos(
    symbol: str,
    shares: float = 10.0,
    entry: float = 100.0,
    direction: int = 1,
    sector: str | None = None,
    stop: float | None = None,
) -> Position:
    return Position(
        symbol=symbol,
        direction=direction,
        shares=shares,
        entry=entry,
        entry_ts=TS,
        stop=entry - 5.0 if stop is None else stop,
        target=entry + 15.0,
        sector=sector,
    )


def book(cash: float, *positions: Position, peak: float | None = None) -> PortfolioState:
    return PortfolioState(
        cash_eur=cash,
        positions={p.symbol: p for p in positions},
        peak_equity=peak,
    )


def flat_corr(symbols: list[str], value: float) -> pd.DataFrame:
    frame = pd.DataFrame(value, index=symbols, columns=symbols, dtype=float)
    np.fill_diagonal(frame.values, 1.0)
    return frame


class RecordingStore:
    """Minimaler Ersatz für den BarStore — hält fest, womit er gerufen wurde."""

    def __init__(self, closes: dict[str, pd.Series]) -> None:
        self.closes = closes
        self.calls: list[dict] = []

    def load_bars(
        self,
        symbol,
        timeframe,
        start=None,
        as_of=None,
        limit=None,
        adjust="split",
        include_provisional=False,
    ) -> pd.DataFrame:
        self.calls.append(
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "start": start,
                "as_of": as_of,
                "limit": limit,
            }
        )
        series = self.closes.get(symbol)
        if series is None:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        return pd.DataFrame(
            {
                "open": series,
                "high": series,
                "low": series,
                "close": series,
                "volume": 1e6,
            }
        )


def price_series(n: int, seed: int, start: str = "2024-01-01") -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1D", tz="UTC")
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n))), index=idx)


# ─── Unveränderlichkeit (Audit §2.4) ─────────────────────────────────────────

def test_state_is_frozen():
    state = book(1_000.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.cash_eur = 5_000.0


def test_positions_mapping_is_read_only():
    # Ein eingefrorenes dataclass allein reicht nicht: ohne Schreibschutz wäre
    # state.positions[...] = ... genau die Mutation, die Apex Trades gekostet hat.
    state = book(1_000.0, pos("AAPL"))
    with pytest.raises(TypeError):
        state.positions["MSFT"] = pos("MSFT")


def test_constructor_copies_the_callers_dict():
    positions = {"AAPL": pos("AAPL")}
    state = PortfolioState(cash_eur=1_000.0, positions=positions)
    positions["MSFT"] = pos("MSFT")  # Aufrufer ändert sein Dict nachträglich
    assert set(state.positions) == {"AAPL"}


def test_open_position_returns_new_instance_and_leaves_the_old_untouched():
    before = book(10_000.0)
    after = before.open_position(pos("AAPL", shares=10, entry=100.0))

    assert after is not before
    assert before.positions == {}
    assert before.cash_eur == 10_000.0
    assert set(after.positions) == {"AAPL"}
    assert after.cash_eur == pytest.approx(9_000.0)


def test_close_position_returns_new_instance_and_leaves_the_old_untouched():
    before = book(9_000.0, pos("AAPL", shares=10, entry=100.0))
    after = before.close_position("AAPL", exit_price=120.0)

    assert after is not before
    assert set(before.positions) == {"AAPL"}
    assert set(after.positions) == set()
    assert after.cash_eur == pytest.approx(10_200.0)
    # Realisierter Gewinn: 10 Stück * 20 EUR = 200 EUR, kein Doppelzählen.
    assert after.equity == pytest.approx(before.equity + 200.0)


def test_two_transitions_from_one_state_do_not_interfere():
    # Das Apex-Muster: zwei Aufrufer lesen denselben Zustand und schreiben
    # zurück. Hier entstehen zwei vollständige Zustände statt eines halb
    # überschriebenen — der Aufrufer muss sichtbar einen davon wählen.
    base = book(10_000.0)
    branch_a = base.open_position(pos("AAPL", shares=10, entry=100.0))
    branch_b = base.open_position(pos("MSFT", shares=5, entry=200.0))

    assert set(branch_a.positions) == {"AAPL"}
    assert set(branch_b.positions) == {"MSFT"}
    assert base.positions == {}


def test_position_is_frozen_and_with_stop_returns_a_new_instance():
    original = pos("AAPL", shares=10, entry=100.0, stop=95.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        original.stop = 98.0

    trailed = original.with_stop(98.0)
    assert trailed is not original
    assert original.stop == 95.0
    assert trailed.stop == 98.0
    # 1R bleibt der Betrag bei Eröffnung, sonst schrumpft die Messlatte mit.
    assert trailed.r_risk_eur == pytest.approx(original.r_risk_eur)


def test_open_position_twice_is_refused():
    state = book(10_000.0, pos("AAPL"))
    with pytest.raises(ValueError):
        state.open_position(pos("AAPL"))


# ─── Bewertung, Drawdown ─────────────────────────────────────────────────────

def test_equity_is_cash_plus_positions():
    state = book(5_000.0, pos("AAPL", shares=10, entry=100.0))
    assert state.equity == pytest.approx(6_000.0)
    assert state.gross_exposure_eur == pytest.approx(1_000.0)


def test_short_position_valuation_is_mirrored():
    opened = book(10_000.0).open_position(pos("TSLA", shares=10, entry=100.0, direction=-1))
    # Der Short-Erlös fließt der Kasse zu, die Verbindlichkeit steht im Marktwert.
    assert opened.cash_eur == pytest.approx(11_000.0)
    assert opened.equity == pytest.approx(10_000.0)

    fallen = opened.mark_to_market({"TSLA": 90.0})
    assert fallen.equity == pytest.approx(10_100.0)


def test_drawdown_is_measured_against_the_high_water_mark():
    state = PortfolioState(cash_eur=8_000.0, peak_equity=10_000.0)
    assert state.drawdown == pytest.approx(0.20)

    at_peak = PortfolioState(cash_eur=10_000.0, peak_equity=10_000.0)
    assert at_peak.drawdown == pytest.approx(0.0)


def test_mark_to_market_changes_equity_and_only_lifts_the_peak():
    state = book(5_000.0, pos("AAPL", shares=10, entry=100.0))
    up = state.mark_to_market({"AAPL": 150.0})
    assert up.equity == pytest.approx(6_500.0)
    assert up.peak_equity == pytest.approx(6_500.0)

    down = up.mark_to_market({"AAPL": 80.0})
    assert down.equity == pytest.approx(5_800.0)
    assert down.peak_equity == pytest.approx(6_500.0)  # Hochstand fällt nicht
    assert down.drawdown == pytest.approx(700 / 6_500)


def test_mark_to_market_refuses_to_guess_a_missing_price():
    state = book(5_000.0, pos("AAPL"), pos("MSFT"))
    with pytest.raises(ValueError, match="MSFT"):
        state.mark_to_market({"AAPL": 110.0})


def test_deposit_does_not_erase_a_drawdown():
    # Sonst wäre Nachschießen ein Heilmittel gegen Drawdown — dieselbe
    # Verwechslung von Kapitalzufluss und Leistung wie in Audit §2.5.
    drawn_down = PortfolioState(cash_eur=8_000.0, peak_equity=10_000.0)
    assert drawn_down.drawdown == pytest.approx(0.20)

    funded = drawn_down.deposit(2_000.0)
    assert funded.equity == pytest.approx(10_000.0)
    assert funded.peak_equity == pytest.approx(12_000.0)
    assert funded.drawdown > 0.15
    assert drawn_down.equity == pytest.approx(8_000.0)  # alte Instanz unberührt


# ─── can_open (§25, §26) ─────────────────────────────────────────────────────

def test_can_open_accepts_a_clean_candidate():
    state = book(5_000.0, pos("AAPL", shares=10, entry=100.0))
    corr = flat_corr(["AAPL", "MSFT"], 0.10)
    ok, reason = can_open(state, pos("MSFT", shares=10, entry=100.0), corr, BALANCED, CFG)
    assert ok is True
    assert reason.strip()


def test_can_open_blocked_by_max_positions():
    held = [pos(s, shares=10, entry=100.0) for s in ("A", "B", "C", "D", "E")]
    state = book(5_000.0, *held)
    assert len(state.positions) == BALANCED.max_positions

    corr = flat_corr(["A", "B", "C", "D", "E", "F"], 0.0)
    ok, reason = can_open(state, pos("F", shares=10, entry=100.0), corr, BALANCED, CFG)
    assert ok is False
    assert "max_positions" in reason


def test_can_open_blocked_by_min_cash_pct():
    """
    Die Kassenschwelle muss ISOLIERT geprüft werden. Ein Kandidat, der fast das
    ganze Depot füllt, scheitert schon vorher am Korrelationslimit — eine
    Einzelposition über 50% ist ein Klumpen, weil sie mit sich selbst perfekt
    korreliert. Deshalb steht hier eine unkorrelierte Altposition, die das
    Kapital bindet, und ein kleiner Kandidat, der nur noch an der Kasse scheitert.
    """
    state = book(200.0, pos("SPY", shares=8.0, entry=100.0))  # Equity 1.000
    corr = flat_corr(["AAPL", "SPY"], 0.0)

    ok, reason = can_open(state, pos("AAPL", shares=1.5, entry=100.0), corr, BALANCED, CFG)
    assert ok is False
    assert "cash" in reason.lower()

    smaller = can_open(state, pos("AAPL", shares=0.5, entry=100.0), corr, BALANCED, CFG)
    assert smaller[0] is True, smaller[1]


def test_can_open_counts_entry_costs_against_the_cash_floor():
    # 1 EUR Flatfee plus Spread/Slippage entscheidet bei einem 1.000-EUR-Depot
    # über eingehalten oder gerissen — deshalb steht sie in der Rechnung.
    state = book(200.0, pos("SPY", shares=8.0, entry=100.0))  # Equity 1.000
    corr = flat_corr(["AAPL", "SPY"], 0.0)
    free_cfg = PortfolioConfig(commission_flat_eur=0.0, spread_pct=0.0, slippage_pct=0.0)
    # 99 EUR Volumen lässt exakt 101 EUR Kasse — über der Schwelle von 100.
    # Erst die knapp 1,10 EUR Eintrittskosten reißen sie.
    candidate = pos("AAPL", shares=0.99, entry=100.0)

    assert can_open(state, candidate, corr, BALANCED, free_cfg)[0] is True
    assert can_open(state, candidate, corr, BALANCED, CFG)[0] is False


def test_can_open_blocked_when_already_held():
    state = book(5_000.0, pos("AAPL", shares=10, entry=100.0))
    corr = flat_corr(["AAPL"], 1.0)
    ok, reason = can_open(state, pos("AAPL", shares=10, entry=100.0), corr, BALANCED, CFG)
    assert ok is False
    assert "already held" in reason


def test_can_open_blocked_by_a_correlated_cluster():
    cluster = [pos(s, shares=20, entry=100.0) for s in ("AAPL", "MSFT", "NVDA")]
    state = book(4_000.0, *cluster)  # Equity 10.000, je 20% Gewicht
    corr = flat_corr(["AAPL", "MSFT", "NVDA", "GOOGL"], 0.92)

    ok, reason = can_open(state, pos("GOOGL", shares=20, entry=100.0), corr, BALANCED, CFG)
    assert ok is False
    assert "correlated exposure" in reason
    assert "portfolio risk outranks" in reason


def test_the_same_cluster_passes_when_the_names_are_uncorrelated():
    cluster = [pos(s, shares=20, entry=100.0) for s in ("XLE", "TLT", "GLD")]
    state = book(4_000.0, *cluster)
    corr = flat_corr(["XLE", "TLT", "GLD", "EEM"], 0.05)

    ok, reason = can_open(state, pos("EEM", shares=20, entry=100.0), corr, BALANCED, CFG)
    assert ok is True, reason


def test_can_open_blocked_by_the_drawdown_ladder():
    # BALANCED: ab 20% Drawdown steht der Risikomultiplikator auf 0.0.
    state = PortfolioState(cash_eur=10_000.0, peak_equity=13_000.0)
    assert state.drawdown > 0.20

    corr = flat_corr(["AAPL"], 0.0)
    ok, reason = can_open(state, pos("AAPL", shares=10, entry=100.0), corr, BALANCED, CFG)
    assert ok is False
    assert "drawdown" in reason
    assert "0.00" in reason


def test_can_open_allows_the_same_candidate_below_the_critical_drawdown():
    state = PortfolioState(cash_eur=10_000.0, peak_equity=10_500.0)
    corr = flat_corr(["AAPL"], 0.0)
    assert can_open(state, pos("AAPL", shares=10, entry=100.0), corr, BALANCED, CFG)[0] is True


def test_can_open_rejects_a_non_positive_equity():
    state = PortfolioState(cash_eur=0.0)
    ok, reason = can_open(state, pos("AAPL"), flat_corr(["AAPL"], 0.0), BALANCED, CFG)
    assert ok is False
    assert reason.strip()


@pytest.mark.parametrize(
    "state_factory, candidate, corr_value",
    [
        # max_positions
        (lambda: book(5_000.0, *[pos(s) for s in "ABCDE"]), pos("F"), 0.0),
        # min_cash_pct
        (lambda: book(1_000.0), pos("AAPL", shares=9.9, entry=100.0), 0.0),
        # bereits gehalten
        (lambda: book(5_000.0, pos("AAPL")), pos("AAPL"), 0.0),
        # Korrelation
        (
            lambda: book(4_000.0, *[pos(s, shares=20, entry=100.0) for s in ("AAPL", "MSFT", "NVDA")]),
            pos("GOOGL", shares=20, entry=100.0),
            0.95,
        ),
        # Drawdown
        (lambda: PortfolioState(cash_eur=10_000.0, peak_equity=13_000.0), pos("AAPL"), 0.0),
        # Equity nicht positiv
        (lambda: PortfolioState(cash_eur=0.0), pos("AAPL"), 0.0),
    ],
)
def test_every_rejection_carries_a_non_empty_reason(state_factory, candidate, corr_value):
    """§45: eine Ablehnung ohne Begründung ist im Nachhinein wertlos."""
    state = state_factory()
    symbols = sorted({*state.positions, candidate.symbol, "A", "B", "C", "D", "E", "F"})
    ok, reason = can_open(state, candidate, flat_corr(symbols, corr_value), BALANCED, CFG)
    assert ok is False
    assert isinstance(reason, str)
    assert reason.strip() != ""


def test_acceptance_also_carries_the_numbers():
    state = book(5_000.0, pos("AAPL", shares=10, entry=100.0))
    corr = flat_corr(["AAPL", "MSFT"], 0.10)
    ok, reason = can_open(state, pos("MSFT", shares=10, entry=100.0), corr, BALANCED, CFG)
    assert ok is True
    for fragment in ("slots", "cash left", "correlated exposure", "drawdown"):
        assert fragment in reason


# ─── correlated_exposure / sector_exposure ───────────────────────────────────

def test_correlated_exposure_ignores_uncorrelated_positions():
    state = book(4_000.0, *[pos(s, shares=20, entry=100.0) for s in ("XLE", "TLT")])
    corr = flat_corr(["XLE", "TLT", "AAPL"], 0.05)
    assert correlated_exposure(state, "AAPL", corr, BALANCED) == pytest.approx(0.0)


def test_correlated_exposure_sums_the_cluster_weights():
    state = book(4_000.0, *[pos(s, shares=20, entry=100.0) for s in ("AAPL", "MSFT", "NVDA")])
    corr = flat_corr(["AAPL", "MSFT", "NVDA", "GOOGL"], 0.90)
    # Drei Positionen zu je 20% Gewicht bei 10.000 EUR Equity.
    assert correlated_exposure(state, "GOOGL", corr, BALANCED) == pytest.approx(0.60)


def test_unknown_correlation_counts_as_correlated():
    # Nicht messen können ist kein Grund, normal zu handeln — dieselbe Regel
    # wie beim unbekannten Regime in risk/sizing.py.
    state = book(8_000.0, pos("AAPL", shares=20, entry=100.0))
    corr = flat_corr(["AAPL", "GOOGL"], 0.0)
    corr.loc["GOOGL", "AAPL"] = float("nan")
    corr.loc["AAPL", "GOOGL"] = float("nan")
    assert correlated_exposure(state, "GOOGL", corr, BALANCED) == pytest.approx(0.20)

    # Ein Symbol, das gar nicht in der Matrix steht, ist genauso unbekannt.
    empty = pd.DataFrame(dtype=float)
    assert correlated_exposure(state, "GOOGL", empty, BALANCED) == pytest.approx(0.20)


def test_a_short_against_a_correlated_long_is_not_a_cluster():
    # Beim Short fließt der Erlös in die Kasse: 10.000 Equity entstehen aus
    # 12.000 Kasse minus 2.000 Verbindlichkeit. Mit 8.000 wäre die Equity 6.000
    # und das Gewicht 33% statt 20% — der Fehler läge dann im Aufbau, nicht im Motor.
    state = book(12_000.0, pos("AAPL", shares=20, entry=100.0, direction=-1))
    corr = flat_corr(["AAPL", "MSFT"], 0.95)
    # Long-Kandidat gegen bestehenden Short: wirksame Korrelation -0.95.
    assert correlated_exposure(state, "MSFT", corr, BALANCED, 1) == pytest.approx(0.0)
    # Short-Kandidat gegen denselben Short: wieder dieselbe Wette.
    assert correlated_exposure(state, "MSFT", corr, BALANCED, -1) == pytest.approx(0.20)


def test_sector_exposure_sums_by_sector():
    state = book(
        4_000.0,
        pos("AAPL", shares=20, entry=100.0, sector="tech"),
        pos("MSFT", shares=20, entry=100.0, sector="tech"),
        pos("XOM", shares=20, entry=100.0, sector="energy"),
    )
    exposure = sector_exposure(state)
    assert exposure["tech"] == pytest.approx(0.40)
    assert exposure["energy"] == pytest.approx(0.20)


def test_sector_exposure_buckets_unassigned_positions_instead_of_dropping_them():
    state = book(8_000.0, pos("AAPL", shares=20, entry=100.0, sector=None))
    exposure = sector_exposure(state)
    assert exposure == {UNKNOWN_SECTOR: pytest.approx(0.20)}


# ─── correlation_matrix (§25, §33) ───────────────────────────────────────────

def test_correlation_matrix_passes_as_of_through_to_load_bars():
    """Ohne diesen Durchgriff sieht ein Backtest Kurse aus der Zukunft."""
    store = RecordingStore({"AAPL": price_series(60, 1), "MSFT": price_series(60, 2)})
    as_of = pd.Timestamp("2024-02-15", tz="UTC")

    correlation_matrix(store, ["AAPL", "MSFT"], Timeframe.D1, lookback=40, as_of=as_of)

    assert store.calls, "load_bars was never called"
    assert all(call["as_of"] == as_of for call in store.calls)
    assert all(call["timeframe"] is Timeframe.D1 for call in store.calls)
    assert all(call["limit"] == 41 for call in store.calls)  # lookback + 1 Bar


def test_correlation_matrix_detects_an_identical_series():
    base = price_series(60, 7)
    store = RecordingStore({"A": base, "B": base.copy(), "C": base * -1 + 300})
    corr = correlation_matrix(store, ["A", "B", "C"], Timeframe.D1, lookback=59)

    assert list(corr.index) == ["A", "B", "C"]
    assert corr.loc["A", "B"] == pytest.approx(1.0)
    assert corr.loc["A", "C"] < -0.9


def test_correlation_matrix_marks_a_symbol_without_data_as_unknown():
    store = RecordingStore({"A": price_series(60, 3)})
    corr = correlation_matrix(store, ["A", "MISSING"], Timeframe.D1, lookback=59)

    assert list(corr.columns) == ["A", "MISSING"]
    assert np.isnan(corr.loc["A", "MISSING"])
    assert corr.loc["A", "A"] == pytest.approx(1.0)


def test_correlation_matrix_refuses_to_measure_on_too_little_overlap():
    long_series = price_series(60, 4)
    short_series = price_series(5, 5)  # nur 4 gemeinsame Renditen
    store = RecordingStore({"A": long_series, "B": short_series})

    corr = correlation_matrix(store, ["A", "B"], Timeframe.D1, lookback=59, min_overlap=20)
    assert np.isnan(corr.loc["A", "B"])

    lenient = correlation_matrix(store, ["A", "B"], Timeframe.D1, lookback=59, min_overlap=3)
    assert not np.isnan(lenient.loc["A", "B"])


# ─── Cashflows (§28, Audit §2.5) ─────────────────────────────────────────────

def equity_curve(values: list[float], start: str = "2024-01-01") -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq="1D", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_a_deposit_of_500_eur_is_not_a_return():
    """
    DER zentrale Test. Apex rechnete (Wert - 10.000) / 10.000 und las eine
    Einzahlung von 500 EUR als +5% Rendite (Audit §2.5). Hier: Kurse
    unverändert, 500 EUR eingezahlt, 1.000 EUR Startkapital — 0%, nicht +50%.
    """
    curve = equity_curve([1_000.0, 1_500.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=500.0, kind="deposit")]

    assert time_weighted_return(curve, flows) == pytest.approx(0.0, abs=1e-12)


def test_the_naive_formula_shows_exactly_the_apex_error():
    curve = equity_curve([1_000.0, 1_500.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=500.0, kind="deposit")]
    report = contributions_vs_performance(curve, flows)

    assert report["naive_return"] == pytest.approx(0.50)  # was Apex gemeldet hätte
    assert report["time_weighted_return"] == pytest.approx(0.0, abs=1e-12)


def test_time_weighted_return_chains_subperiods():
    """
    Handgerechnet: 1.000 -> 1.100 (+10%), dann 400 EUR Einzahlung (Equity
    1.500), dann 1.500 -> 1.650 (+10%).

        Teilperiode 1: (1500 - 400) / 1000 = 1.10
        Teilperiode 2:         1650 / 1500 = 1.10
        verkettet:            1.10 * 1.10 = 1.21  ->  +21%
    """
    curve = equity_curve([1_000.0, 1_100.0, 1_500.0, 1_650.0])
    flows = [Cashflow(ts=curve.index[2], amount_eur=400.0, kind="deposit")]

    assert time_weighted_return(curve, flows) == pytest.approx(0.21)


def test_without_flows_it_is_a_plain_return_calculation():
    curve = equity_curve([1_000.0, 1_050.0, 1_200.0])
    assert time_weighted_return(curve, []) == pytest.approx(0.20)
    assert time_weighted_return(curve) == pytest.approx(0.20)
    assert time_weighted_return(curve, CashflowLedger()) == pytest.approx(0.20)


def test_a_withdrawal_is_just_as_neutral_as_a_deposit():
    curve = equity_curve([1_000.0, 500.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=500.0, kind="withdrawal")]
    assert time_weighted_return(curve, flows) == pytest.approx(0.0, abs=1e-12)


def test_a_flow_before_the_window_belongs_to_the_starting_capital():
    curve = equity_curve([1_000.0, 1_100.0])
    early = [Cashflow(ts=pd.Timestamp("2023-12-01", tz="UTC"), amount_eur=500.0)]
    assert time_weighted_return(curve, early) == pytest.approx(0.10)


def test_a_naive_flow_timestamp_still_lines_up_with_a_tz_aware_curve():
    curve = equity_curve([1_000.0, 1_500.0])
    flows = [Cashflow(ts=pd.Timestamp("2024-01-02"), amount_eur=500.0)]
    assert time_weighted_return(curve, flows) == pytest.approx(0.0, abs=1e-12)


def test_a_single_observation_has_no_return():
    assert np.isnan(time_weighted_return(equity_curve([1_000.0])))
    assert np.isnan(time_weighted_return(pd.Series(dtype=float)))


def test_ledger_and_plain_list_produce_the_same_number():
    curve = equity_curve([1_000.0, 1_100.0, 1_500.0, 1_650.0])
    flow = Cashflow(ts=curve.index[2], amount_eur=400.0, kind="deposit")
    ledger = CashflowLedger().add(flow)
    assert time_weighted_return(curve, ledger) == pytest.approx(
        time_weighted_return(curve, [flow])
    )


# ─── Geldgewichtete Rendite, klar abgegrenzt ─────────────────────────────────

def test_money_weighted_return_is_also_zero_for_a_pure_deposit():
    curve = equity_curve([1_000.0, 1_500.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=500.0)]
    assert money_weighted_return(curve, flows) == pytest.approx(0.0, abs=1e-6)


def test_money_weighted_and_time_weighted_diverge_on_timing():
    """
    Flach, dann 1.000 EUR nachgelegt, dann +50%. Die Strategie hat 0% und dann
    +50% gemacht (TWR = 50%); das GELD hat mehr verdient, weil mehr davon in
    der guten Phase dabei war (MWR ~ 70%). Beides ist richtig — sie beantworten
    verschiedene Fragen.
    """
    curve = equity_curve([1_000.0, 2_000.0, 3_000.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=1_000.0)]

    twr = time_weighted_return(curve, flows)
    mwr = money_weighted_return(curve, flows)

    assert twr == pytest.approx(0.50)
    assert mwr == pytest.approx(0.6972, abs=1e-3)
    assert mwr > twr


def test_money_weighted_return_without_flows_matches_the_simple_return():
    curve = equity_curve([1_000.0, 1_100.0, 1_200.0])
    assert money_weighted_return(curve) == pytest.approx(0.20, abs=1e-6)


# ─── Zerlegung ───────────────────────────────────────────────────────────────

def test_contributions_vs_performance_separates_both_sources():
    curve = equity_curve([1_000.0, 1_500.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=500.0)]
    report = contributions_vs_performance(curve, flows)

    assert report["total_contributed"] == pytest.approx(500.0)
    assert report["gain_from_contributions"] == pytest.approx(500.0)
    assert report["gain_from_performance"] == pytest.approx(0.0)
    assert report["total_change"] == pytest.approx(500.0)


def test_the_decomposition_adds_back_up():
    # 1.000 -> 1.100 (+100 verdient), +500 eingezahlt, dann +5% (+80 verdient).
    curve = equity_curve([1_000.0, 1_100.0, 1_600.0, 1_680.0])
    flows = [Cashflow(ts=curve.index[2], amount_eur=500.0)]
    report = contributions_vs_performance(curve, flows)

    assert report["gain_from_contributions"] == pytest.approx(500.0)
    assert report["gain_from_performance"] == pytest.approx(180.0)
    assert (
        report["gain_from_contributions"] + report["gain_from_performance"]
        == pytest.approx(report["total_change"])
    )
    assert report["time_weighted_return"] == pytest.approx(1.10 * 1.05 - 1.0)


def test_the_decomposition_handles_withdrawals():
    curve = equity_curve([1_000.0, 800.0])
    flows = [Cashflow(ts=curve.index[1], amount_eur=300.0, kind="withdrawal")]
    report = contributions_vs_performance(curve, flows)

    assert report["total_withdrawn"] == pytest.approx(300.0)
    assert report["total_contributed"] == pytest.approx(-300.0)
    assert report["gain_from_performance"] == pytest.approx(100.0)


def test_flows_outside_the_window_are_not_counted():
    curve = equity_curve([1_000.0, 1_100.0])
    flows = [
        Cashflow(ts=pd.Timestamp("2023-06-01", tz="UTC"), amount_eur=5_000.0),
        Cashflow(ts=pd.Timestamp("2025-06-01", tz="UTC"), amount_eur=5_000.0),
    ]
    report = contributions_vs_performance(curve, flows)

    assert report["total_contributed"] == pytest.approx(0.0)
    assert report["gain_from_performance"] == pytest.approx(100.0)


def test_the_decomposition_is_empty_but_honest_without_a_window():
    report = contributions_vs_performance(equity_curve([1_000.0]))
    assert np.isnan(report["time_weighted_return"])
    assert np.isnan(report["gain_from_performance"])


# ─── Ledger und Cashflow-Validierung ─────────────────────────────────────────

def test_ledger_totals_and_ordering():
    ledger = CashflowLedger()
    ledger.deposit(pd.Timestamp("2024-03-01", tz="UTC"), 300.0)
    ledger.deposit(pd.Timestamp("2024-01-01", tz="UTC"), 500.0)
    ledger.withdraw(pd.Timestamp("2024-02-01", tz="UTC"), 200.0)

    assert len(ledger) == 3
    assert [f.ts.month for f in ledger.flows] == [1, 2, 3]
    assert ledger.total_deposited_eur == pytest.approx(800.0)
    assert ledger.total_withdrawn_eur == pytest.approx(200.0)
    assert ledger.net_contributed_eur == pytest.approx(600.0)


def test_ledger_flows_are_a_copy():
    ledger = CashflowLedger().deposit(pd.Timestamp("2024-01-01", tz="UTC"), 100.0)
    flows = ledger.flows
    assert isinstance(flows, tuple)
    assert len(ledger) == 1


def test_ledger_between_uses_a_half_open_window():
    ledger = CashflowLedger()
    for day in (1, 2, 3):
        ledger.deposit(pd.Timestamp(f"2024-01-0{day}", tz="UTC"), 100.0)

    window = ledger.between(
        pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC")
    )
    assert [f.ts.day for f in window] == [2, 3]


def test_cashflow_normalises_the_sign_into_kind():
    withdrawal = Cashflow(ts=TS, amount_eur=-500.0, kind="withdrawal")
    assert withdrawal.amount_eur == pytest.approx(500.0)
    assert withdrawal.signed_amount_eur == pytest.approx(-500.0)

    deposit = Cashflow(ts=TS, amount_eur=500.0, kind="deposit")
    assert deposit.signed_amount_eur == pytest.approx(500.0)


@pytest.mark.parametrize(
    "amount, kind",
    [
        (-500.0, "deposit"),   # widersprüchliches Vorzeichen
        (0.0, "deposit"),      # keine Zahlung
        (float("nan"), "deposit"),
        (500.0, "transfer"),   # unbekannte Art
    ],
)
def test_cashflow_refuses_ambiguous_input(amount, kind):
    with pytest.raises(ValueError):
        Cashflow(ts=TS, amount_eur=amount, kind=kind)


def test_cashflow_is_frozen():
    flow = Cashflow(ts=TS, amount_eur=500.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        flow.amount_eur = 5_000.0
