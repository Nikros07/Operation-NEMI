"""
Performance-Metriken (§36, §37).

Getestet werden Eigenschaften, keine Zeilen: eine Kennzahl muss sich unter
bekannten Bedingungen bekannt verhalten. Drei Themen tragen die Datei —
Annualisierung folgt der Bar-Frequenz, fehlende Stichprobe ergibt None statt
0.0, und kein Nenner ergibt None statt inf.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nemi.backtest.metrics import (
    MIN_RETURNS_FOR_RATIOS,
    MIN_TRADES_FOR_STATISTICS,
    PerformanceReport,
    compute,
    scorecard,
)
from nemi.config import Timeframe
from nemi.engine.technical import BARS_PER_YEAR


# ─── Hilfsmittel ─────────────────────────────────────────────────────────────

def equity(values, start: str = "2024-01-01", freq: str = "D") -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq=freq)
    return pd.Series(np.asarray(values, dtype=float), index=idx)


def equity_from_returns(returns, start_value: float = 1_000.0, **kw) -> pd.Series:
    r = np.asarray(returns, dtype=float)
    values = start_value * np.concatenate(([1.0], np.cumprod(1.0 + r)))
    return equity(values, **kw)


def trades(r_multiples, eur_per_r: float = 10.0, start: str = "2024-01-01",
           spacing_days: int = 5, hold_days: int = 3) -> pd.DataFrame:
    """Journal mit dem vollen Spaltensatz aus §33, nicht überlappend."""
    t0 = pd.Timestamp(start)
    rows = []
    for i, r in enumerate(float(x) for x in r_multiples):
        entry = t0 + pd.Timedelta(days=i * spacing_days)
        rows.append({
            "symbol": "AAPL",
            "entry_ts": entry,
            "exit_ts": entry + pd.Timedelta(days=hold_days),
            "direction": "long",
            "entry": 100.0,
            "exit": 100.0 + r,
            "shares": 1.0,
            "pnl_eur": r * eur_per_r,
            "r_multiple": r,
            "setup": "breakout",
            "exit_reason": "target" if r > 0 else "stop",
        })
    return pd.DataFrame(rows)


def alternating_r(n: int, win: float = 2.0, loss: float = -1.0) -> list[float]:
    """Abwechselnd Gewinn/Verlust — genug Trades für jede Schätzung."""
    return [win if i % 2 == 0 else loss for i in range(n)]


# ─── Rendite ─────────────────────────────────────────────────────────────────

def test_doubling_equity_gives_total_return_of_one():
    rep = compute(None, equity([1_000.0, 2_000.0]))
    assert rep.total_return == pytest.approx(1.0)


def test_halving_equity_gives_total_return_of_minus_half():
    rep = compute(None, equity([1_000.0, 500.0]))
    assert rep.total_return == pytest.approx(-0.5)


def test_total_return_is_independent_of_path():
    """Nur Anfang und Ende zählen — ein Umweg ändert die Gesamtrendite nicht."""
    direct = compute(None, equity([1_000.0, 1_200.0])).total_return
    detour = compute(None, equity([1_000.0, 400.0, 3_000.0, 1_200.0])).total_return
    assert direct == pytest.approx(detour)


# ─── Annualisierung folgt der Bar-Frequenz (Pflicht 1) ───────────────────────

def _wiggly_returns(n: int = 260, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0008, 0.01, n)


def test_volatility_scales_with_square_root_of_bar_frequency():
    """
    Dieselbe Renditereihe als 1h statt 1d gelesen muss um sqrt(6.5) höher
    annualisiert werden — die Reihe umfasst dann schlicht weniger Zeit.
    """
    eq = equity_from_returns(_wiggly_returns())
    d1 = compute(None, eq, timeframe=Timeframe.D1)
    h1 = compute(None, eq, timeframe=Timeframe.H1)

    expected = np.sqrt(BARS_PER_YEAR[Timeframe.H1] / BARS_PER_YEAR[Timeframe.D1])
    assert h1.volatility / d1.volatility == pytest.approx(expected)


def test_cagr_scales_with_bar_frequency():
    """
    Der Zeitraum in Jahren ist um Faktor 6.5 kürzer, also potenziert sich der
    Wachstumsfaktor entsprechend: (1+CAGR_1h) == (1+CAGR_1d)**6.5.
    """
    eq = equity_from_returns(_wiggly_returns())
    d1 = compute(None, eq, timeframe=Timeframe.D1)
    h1 = compute(None, eq, timeframe=Timeframe.H1)

    ratio = BARS_PER_YEAR[Timeframe.H1] / BARS_PER_YEAR[Timeframe.D1]
    assert 1.0 + h1.annualized_return == pytest.approx(
        (1.0 + d1.annualized_return) ** ratio
    )


def test_sharpe_scales_with_square_root_of_bar_frequency():
    eq = equity_from_returns(_wiggly_returns())
    d1 = compute(None, eq, timeframe=Timeframe.D1)
    h1 = compute(None, eq, timeframe=Timeframe.H1)

    expected = np.sqrt(BARS_PER_YEAR[Timeframe.H1] / BARS_PER_YEAR[Timeframe.D1])
    assert h1.sharpe / d1.sharpe == pytest.approx(expected)


def test_years_reflects_bar_count_and_timeframe():
    eq = equity_from_returns(_wiggly_returns(n=252))
    rep = compute(None, eq, timeframe=Timeframe.D1)
    assert rep.years == pytest.approx(1.0)


# ─── Drawdown gegen handgebautes Beispiel ────────────────────────────────────

# Hoch bei 120, Tiefpunkt bei 60 -> Drawdown 50%. Erholt ist die Kurve erst
# bei 150, also nach zwei Bars unter Wasser.
HANDBUILT = [100.0, 120.0, 60.0, 90.0, 150.0]


def test_max_drawdown_matches_handbuilt_example():
    rep = compute(None, equity(HANDBUILT))
    assert rep.max_drawdown == pytest.approx(0.5)


def test_max_drawdown_duration_counts_underwater_bars():
    rep = compute(None, equity(HANDBUILT))
    assert rep.max_drawdown_duration == 2


def test_ulcer_index_matches_handbuilt_example():
    # Drawdowns: 0, 0, -0.5, -0.25, 0 -> sqrt((0.25 + 0.0625)/5) = 0.25
    rep = compute(None, equity(HANDBUILT))
    assert rep.ulcer_index == pytest.approx(0.25)


def test_unrecovered_drawdown_counts_until_series_end():
    """Eine nie erholte Strecke darf nicht kürzer aussehen als eine erholte."""
    rep = compute(None, equity([100.0, 120.0, 90.0, 95.0, 92.0]))
    assert rep.max_drawdown_duration == 3


def test_monotone_equity_has_no_drawdown():
    rep = compute(None, equity([100.0, 110.0, 120.0, 130.0]))
    assert rep.max_drawdown == pytest.approx(0.0)
    assert rep.max_drawdown_duration == 0
    assert rep.ulcer_index == pytest.approx(0.0)


# ─── Konstante Equity ────────────────────────────────────────────────────────

def test_constant_equity_has_no_drawdown_and_no_sharpe():
    """
    Ohne Schwankung gibt es keinen Nenner. Sharpe ist dann None, nicht inf und
    nicht die beste Zahl im Feld.
    """
    rep = compute(None, equity([1_000.0] * 60))
    assert rep.max_drawdown == pytest.approx(0.0)
    assert rep.total_return == pytest.approx(0.0)
    assert rep.volatility == pytest.approx(0.0)
    assert rep.sharpe is None
    assert rep.sortino is None


def test_no_drawdown_leaves_calmar_and_recovery_undefined():
    rep = compute(None, equity(np.linspace(1_000.0, 1_500.0, 60)))
    assert rep.max_drawdown == pytest.approx(0.0)
    assert rep.calmar is None
    assert rep.recovery_factor is None


# ─── Sortino nutzt nur die Abwärtsabweichung (Pflicht 2) ─────────────────────

def test_sortino_exceeds_sharpe_when_downside_is_small():
    """
    Viele kleine Gewinne, wenige noch kleinere Verluste: die Gesamtstreuung
    wird von der Aufwärtsseite dominiert, die Abwärtsabweichung ist winzig.
    Genau dann muss Sortino deutlich über Sharpe liegen.
    """
    r = np.array([0.01] * 25 + [-0.002] * 5)
    rep = compute(None, equity_from_returns(r))
    assert rep.sortino > rep.sharpe


def test_sortino_is_none_without_any_downside():
    """Nur Aufwärtsbewegung heißt kein Nenner — None, nicht inf."""
    rep = compute(None, equity_from_returns([0.01] * 30))
    assert rep.sortino is None
    assert np.isfinite(rep.sharpe)


def test_sortino_ignores_upside_dispersion_while_sharpe_punishes_it():
    """
    Zwei Reihen mit identischem Mittelwert und identischer Abwärtsseite, aber
    unterschiedlich gestreuter Aufwärtsseite. Sortino muss gleich bleiben —
    er sieht die Aufwärtsstreuung gar nicht. Sharpe fällt, weil er sie wie
    Risiko behandelt. Genau darum ist Sortino für Trendfolge die richtige Zahl.
    """
    downside = [-0.01] * 4
    smooth = compute(None, equity_from_returns([0.01] * 16 + downside))
    spiky = compute(None, equity_from_returns([0.005] * 8 + [0.015] * 8 + downside))

    assert spiky.sortino == pytest.approx(smooth.sortino, rel=1e-6)
    assert spiky.sharpe < smooth.sharpe


# ─── Mindeststichprobe (Pflicht 3) ───────────────────────────────────────────

def test_too_few_trades_yield_none_not_zero():
    few = MIN_TRADES_FOR_STATISTICS - 1
    rep = compute(trades(alternating_r(few)), equity([1_000.0, 1_100.0]))

    assert rep.trade_count == few
    for field in ("expectancy_r", "win_rate", "avg_win_r", "avg_loss_r",
                  "payoff_ratio", "profit_factor"):
        assert getattr(rep, field) is None, field


def test_enough_trades_yield_numbers():
    rep = compute(trades(alternating_r(MIN_TRADES_FOR_STATISTICS)),
                  equity([1_000.0, 1_100.0]))
    assert rep.win_rate == pytest.approx(0.5)
    assert rep.expectancy_r == pytest.approx(0.5)
    assert rep.avg_win_r == pytest.approx(2.0)
    assert rep.avg_loss_r == pytest.approx(1.0)
    assert rep.payoff_ratio == pytest.approx(2.0)


def test_counts_are_reported_below_the_minimum():
    """
    Zählungen sind Beobachtung, keine Schätzung — sie bleiben auch bei drei
    Trades sichtbar.
    """
    rep = compute(trades([1.0, -1.0, -1.0]), equity([1_000.0, 900.0]))
    assert rep.trade_count == 3
    assert rep.worst_losing_streak == 2
    assert rep.best_winning_streak == 1
    assert rep.avg_duration == pd.Timedelta(days=3)


def test_too_few_bars_yield_none_for_ratio_metrics():
    short = MIN_RETURNS_FOR_RATIOS - 1
    rep = compute(None, equity_from_returns(_wiggly_returns(n=short)))

    assert rep.total_return is not None          # Beobachtung bleibt
    assert rep.max_drawdown is not None
    assert rep.volatility is None                # Schätzungen nicht
    assert rep.sharpe is None
    assert rep.annualized_return is None


def test_zero_r_trade_counts_as_loss():
    """
    Ein Break-even-Trade ist kein Gewinn. Ihn als solchen zu führen hübschte
    die Trefferquote auf, ohne dass ein Cent verdient wurde.
    """
    half = MIN_TRADES_FOR_STATISTICS // 2
    rep = compute(trades([1.0] * half + [0.0] * half), equity([1_000.0, 1_100.0]))
    assert rep.win_rate == pytest.approx(0.5)


# ─── Kein Unendlich (Pflicht 4) ──────────────────────────────────────────────

def test_profit_factor_without_losses_is_none_not_inf():
    rep = compute(trades([1.0] * MIN_TRADES_FOR_STATISTICS),
                  equity([1_000.0, 1_500.0]))
    assert rep.profit_factor is None


def test_profit_factor_matches_handbuilt_ratio():
    # 10 x +2R und 10 x -1R bei 10 EUR/R -> 200 / 100 = 2.0
    rep = compute(trades(alternating_r(20)), equity([1_000.0, 1_100.0]))
    assert rep.profit_factor == pytest.approx(2.0)


def test_no_metric_is_infinite_on_a_realistic_run():
    rep = compute(trades(alternating_r(40)),
                  equity_from_returns(_wiggly_returns()),
                  benchmark_equity=equity_from_returns(_wiggly_returns(seed=3)))
    for name, value in vars(rep).items():
        if isinstance(value, float):
            assert np.isfinite(value), name


# ─── Verluststrecken ─────────────────────────────────────────────────────────

def test_streaks_are_counted_correctly():
    pattern = [1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0]
    rep = compute(trades(pattern), equity([1_000.0, 1_050.0]))
    assert rep.worst_losing_streak == 3
    assert rep.best_winning_streak == 4


def test_streaks_follow_exit_order_not_journal_order():
    """
    Das Depot erlebt Trades in der Reihenfolge ihres Ausstiegs. Eine
    durchgeschüttelte Journalzeile darf die Serienlänge nicht verändern.
    """
    pattern = [1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, -1.0]
    ordered = trades(pattern)
    shuffled = ordered.sample(frac=1.0, random_state=17)

    a = compute(ordered, equity([1_000.0, 1_050.0]))
    b = compute(shuffled, equity([1_000.0, 1_050.0]))
    assert (a.worst_losing_streak, a.best_winning_streak) == \
           (b.worst_losing_streak, b.best_winning_streak)


def test_streaks_are_zero_when_one_side_never_occurs():
    rep = compute(trades([1.0, 2.0, 3.0]), equity([1_000.0, 1_100.0]))
    assert rep.worst_losing_streak == 0
    assert rep.best_winning_streak == 3


# ─── Exposure ────────────────────────────────────────────────────────────────

def test_exposure_matches_handbuilt_intervals():
    # Spanne 9 Tage, zwei Trades von je 3 Tagen ohne Überlappung -> 6/9.
    eq = equity([1_000.0] * 10)
    df = trades([1.0, -1.0], spacing_days=5, hold_days=3)
    assert compute(df, eq).exposure == pytest.approx(6.0 / 9.0)


def test_overlapping_trades_are_unioned_not_summed():
    """Fünf gleichzeitige Positionen ergeben keine Exposure von 500%."""
    eq = equity([1_000.0] * 10)
    df = trades([1.0] * 5, spacing_days=0, hold_days=3)
    assert compute(df, eq).exposure == pytest.approx(3.0 / 9.0)
    assert compute(df, eq).exposure <= 1.0


# ─── Benchmark ───────────────────────────────────────────────────────────────

def test_beta_against_itself_is_one_and_excess_return_is_zero():
    eq = equity_from_returns(_wiggly_returns())
    rep = compute(None, eq, benchmark_equity=eq)

    assert rep.beta == pytest.approx(1.0)
    assert rep.excess_return == pytest.approx(0.0)
    assert rep.alpha == pytest.approx(0.0, abs=1e-12)
    # Ohne jede Abweichung von der Benchmark gibt es keinen Tracking Error und
    # damit keine Information Ratio.
    assert rep.information_ratio is None


def test_benchmark_return_and_excess_are_consistent():
    eq = equity_from_returns(_wiggly_returns(seed=1))
    bench = equity_from_returns(_wiggly_returns(seed=2))
    rep = compute(None, eq, benchmark_equity=bench)

    assert rep.benchmark_return == pytest.approx(bench.iloc[-1] / bench.iloc[0] - 1.0)
    assert rep.excess_return == pytest.approx(rep.total_return - rep.benchmark_return)


def test_beta_doubles_when_portfolio_moves_twice_as_hard():
    rb = _wiggly_returns()
    bench = equity_from_returns(rb)
    port = equity_from_returns(2.0 * rb)
    assert compute(None, port, benchmark_equity=bench).beta == pytest.approx(2.0)


def test_benchmark_metrics_use_the_common_window_only():
    """Ein Vergleich über verschiedene Zeiträume ist keiner."""
    eq = equity_from_returns(_wiggly_returns(n=100), start="2024-01-01")
    bench = eq.iloc[40:]
    rep = compute(None, eq, benchmark_equity=bench)
    assert rep.benchmark_return == pytest.approx(bench.iloc[-1] / bench.iloc[0] - 1.0)


def test_without_benchmark_all_benchmark_fields_are_none():
    rep = compute(None, equity_from_returns(_wiggly_returns()))
    for field in ("benchmark_return", "excess_return", "information_ratio",
                  "beta", "alpha"):
        assert getattr(rep, field) is None, field


# ─── Leere und kaputte Eingaben ──────────────────────────────────────────────

def test_empty_inputs_do_not_raise():
    rep = compute(pd.DataFrame(), pd.Series(dtype=float))
    assert rep.trade_count == 0
    assert rep.total_return is None
    assert rep.max_drawdown is None
    assert isinstance(rep.summary(), str)


def test_none_inputs_do_not_raise():
    rep = compute(None, None)
    assert rep.trade_count == 0
    assert rep.bars == 0
    assert isinstance(rep.summary(), str)


def test_non_finite_equity_values_are_dropped_not_filled():
    clean = compute(None, equity([1_000.0, 1_100.0, 1_200.0]))
    dirty = compute(None, equity([1_000.0, 1_100.0, np.nan, 1_200.0]))
    assert dirty.total_return == pytest.approx(clean.total_return)


def test_incomplete_trade_journal_raises():
    bad = pd.DataFrame({"pnl_eur": [1.0, -1.0]})
    with pytest.raises(ValueError, match="fehlen Spalten"):
        compute(bad, equity([1_000.0, 1_100.0]))


# ─── Ausgabe ─────────────────────────────────────────────────────────────────

def test_summary_shows_risk_alongside_return():
    rep = compute(trades(alternating_r(30)),
                  equity_from_returns(_wiggly_returns()),
                  benchmark_equity=equity_from_returns(_wiggly_returns(seed=3)))
    text = rep.summary()
    for label in ("Rendite", "Risiko", "Max Drawdown", "Sharpe", "Sortino",
                  "Benchmark"):
        assert label in text


def test_summary_prints_na_instead_of_zero_for_unknown_metrics():
    text = compute(None, None).summary()
    assert "n/a" in text
    assert "0.00" not in text


def test_scorecard_shows_every_profile_and_the_benchmark_row():
    eq = equity_from_returns(_wiggly_returns(seed=1))
    bench = equity_from_returns(_wiggly_returns(seed=9))
    reports = {
        name: compute(trades(alternating_r(24)), eq, benchmark_equity=bench)
        for name in ("conservative", "balanced", "aggressive")
    }
    text = scorecard(reports)

    for name in reports:
        assert name in text
    for label in ("Max Drawdown", "Sharpe", "Calmar", "Benchmark (Buy & Hold)",
                  "Überrendite"):
        assert label in text


def test_scorecard_gives_no_single_ranking_number():
    """
    §37 verlangt sichtbare Kompromisse, keine Gesamtnote — eine Punktzahl würde
    die Gewichtung verstecken, die die eigentliche Entscheidung ist.
    """
    reports = {"balanced": PerformanceReport()}
    text = scorecard(reports)
    assert "Score" not in text.split("\n", 1)[1]
    assert "Rendite allein" in text


def test_scorecard_without_reports_does_not_raise():
    assert isinstance(scorecard({}), str)
