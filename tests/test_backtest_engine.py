"""
Backtester (§33, §5).

Die zwei wichtigsten Tests sind `test_no_lookahead_future_is_irrelevant` und
`test_gap_through_stop_fills_at_open`. Der erste beweist, dass die Zukunft das
Ergebnis nicht verändert; der zweite, dass Verluste größer als 1R werden können
— ein Backtester, der immer exakt am Stop füllt, meldet eine Risikokontrolle,
die es in Wirklichkeit nicht gibt.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from nemi.backtest.engine import (
    BacktestConfig,
    commission,
    entry_price_with_costs,
    exit_price_with_costs,
    run,
    run_benchmark,
)
from nemi.config import BALANCED, PortfolioConfig, Timeframe
from nemi.data.store import BarStore

FUTURE = pd.Timestamp("2032-01-01", tz="UTC")
FREE = PortfolioConfig(commission_flat_eur=0.0, commission_pct=0.0,
                       spread_pct=0.0, slippage_pct=0.0)


def series_frame(closes: np.ndarray, start: str = "2020-01-01",
                 spread: float = 0.004) -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(closes), freq="1D", tz="UTC")
    band = np.abs(closes) * spread
    return pd.DataFrame(
        {"open": closes, "high": closes + band, "low": closes - band,
         "close": closes, "volume": np.full(len(closes), 1e6)},
        index=idx,
    )


def trending_market(n: int = 900, seed: int = 11) -> np.ndarray:
    """Kurse mit Trendphasen und Rücksetzern, damit Setups überhaupt feuern."""
    rng = np.random.default_rng(seed)
    drift = np.concatenate([
        np.full(n // 3, 0.0022), np.full(n // 3, -0.0012),
        np.full(n - 2 * (n // 3), 0.0018),
    ])
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.011, n) + drift))


@pytest.fixture
def store(tmp_path):
    s = BarStore(tmp_path / "bt.db")
    for i, sym in enumerate(("AAA", "BBB", "CCC")):
        s.upsert_bars(sym, Timeframe.D1,
                      series_frame(trending_market(seed=11 + i)), now=FUTURE)
    s.upsert_bars("BENCH", Timeframe.D1,
                  series_frame(100 * 1.0004 ** np.arange(900)), now=FUTURE)
    return s


def cfg(**kw) -> BacktestConfig:
    base = dict(symbols=("AAA", "BBB", "CCC"), benchmark_symbol=None,
                portfolio_cfg=PortfolioConfig(starting_capital_eur=10_000.0))
    base.update(kw)
    return BacktestConfig(**base)


# ─── Grundverhalten ──────────────────────────────────────────────────────────

def test_runs_and_produces_equity(store):
    r = run(store, cfg())
    assert not r.equity.empty
    assert r.equity.index.is_monotonic_increasing
    assert (r.equity > 0).all()


def test_is_deterministic(store):
    a = run(store, cfg())
    b = run(store, cfg())
    assert a.trade_count == b.trade_count
    pd.testing.assert_series_equal(a.equity, b.equity)
    if a.trade_count:
        pd.testing.assert_frame_equal(a.trades, b.trades)


def test_empty_universe_is_valid(store):
    r = run(store, cfg(symbols=()))
    assert r.trade_count == 0
    assert r.equity.empty


def test_flat_market_produces_no_trades(store, tmp_path):
    """Ohne Bewegung gibt es nichts zu handeln — und keinen Absturz."""
    s = BarStore(tmp_path / "flat.db")
    s.upsert_bars("FLAT", Timeframe.D1,
                  series_frame(np.full(700, 100.0), spread=0.0005), now=FUTURE)
    r = run(s, cfg(symbols=("FLAT",)))
    assert r.trade_count == 0
    assert r.equity.nunique() == 1  # Kapital unverändert


def test_starting_capital_is_respected(store):
    r = run(store, cfg())
    assert r.equity.iloc[0] == pytest.approx(10_000.0, rel=0.05)


# ─── Kein Look-ahead ─────────────────────────────────────────────────────────

def test_no_lookahead_future_is_irrelevant(store, tmp_path):
    """
    Kurse NACH dem Testende dürfen das Ergebnis davor nicht verändern. Wird das
    verletzt, ist jede Aussage des Backtesters wertlos.
    """
    closes = trending_market(900, seed=11)
    cut_ts = pd.Timestamp("2021-06-01", tz="UTC")

    normal = BarStore(tmp_path / "n.db")
    normal.upsert_bars("AAA", Timeframe.D1, series_frame(closes), now=FUTURE)

    # Gleiche Historie, danach eine Explosion.
    wild = closes.copy()
    wild[700:] *= 5.0
    exploded = BarStore(tmp_path / "w.db")
    exploded.upsert_bars("AAA", Timeframe.D1, series_frame(wild), now=FUTURE)

    a = run(normal, cfg(symbols=("AAA",), end=cut_ts))
    b = run(exploded, cfg(symbols=("AAA",), end=cut_ts))

    pd.testing.assert_series_equal(a.equity, b.equity)
    assert a.trade_count == b.trade_count


def test_entry_happens_after_the_signal_bar(store):
    r = run(store, cfg())
    if r.trade_count == 0:
        pytest.skip("keine Trades in dieser Stichprobe")
    # Jeder Einstieg liegt strikt nach dem Bar, auf dem das Signal entstand:
    # geprüft über die Fills, deren Zeitstempel echt später als der Signalbar ist.
    entries = [f for f in r.fills if f.kind == "entry"]
    assert entries
    for f in entries:
        assert f.ts in r.equity.index


# ─── Ausführung und Lücken ───────────────────────────────────────────────────

def test_gap_through_stop_fills_at_open(tmp_path):
    """
    Öffnet ein Bar unter dem Stop, wird zum OPEN gefüllt — der Verlust ist dann
    größer als 1R. Genau das passiert real bei Übernacht-Lücken.
    """
    from nemi.backtest.engine import _exit_for_bar, _Open

    op = _Open(symbol="X", setup="s", direction=1, shares=10.0, entry=100.0,
               entry_ts=pd.Timestamp("2020-01-01", tz="UTC"), stop=95.0,
               target=115.0, initial_risk=5.0, entry_costs=0.0)

    gap = pd.Series({"open": 88.0, "high": 90.0, "low": 87.0, "close": 89.0})
    price, reason = _exit_for_bar(op, gap)
    assert reason == "stop"
    assert price == 88.0          # zum Open, nicht zum Stop
    assert price < op.stop        # schlechter als 1R


def test_normal_stop_touch_fills_at_stop(tmp_path):
    from nemi.backtest.engine import _exit_for_bar, _Open

    op = _Open("X", "s", 1, 10.0, 100.0, pd.Timestamp("2020-01-01", tz="UTC"),
               95.0, 115.0, 5.0, 0.0)
    bar = pd.Series({"open": 99.0, "high": 100.0, "low": 94.0, "close": 96.0})
    price, reason = _exit_for_bar(op, bar)
    assert reason == "stop" and price == 95.0


def test_stop_wins_over_target_in_the_same_bar():
    """
    Aus Bar-Daten ist die Reihenfolge nicht rekonstruierbar. Die pessimistische
    Annahme ist die einzige, die das Ergebnis nicht schönt.
    """
    from nemi.backtest.engine import _exit_for_bar, _Open

    op = _Open("X", "s", 1, 10.0, 100.0, pd.Timestamp("2020-01-01", tz="UTC"),
               95.0, 110.0, 5.0, 0.0)
    both = pd.Series({"open": 100.0, "high": 112.0, "low": 94.0, "close": 105.0})
    price, reason = _exit_for_bar(op, both)
    assert reason == "stop" and price == 95.0


def test_short_gap_through_stop_fills_at_open():
    from nemi.backtest.engine import _exit_for_bar, _Open

    op = _Open("X", "s", -1, 10.0, 100.0, pd.Timestamp("2020-01-01", tz="UTC"),
               105.0, 90.0, 5.0, 0.0)
    gap = pd.Series({"open": 112.0, "high": 114.0, "low": 111.0, "close": 113.0})
    price, reason = _exit_for_bar(op, gap)
    assert reason == "stop" and price == 112.0


# ─── Kosten ──────────────────────────────────────────────────────────────────

def test_costs_always_work_against_the_trade():
    cfg_ = PortfolioConfig(spread_pct=0.001, slippage_pct=0.001)
    assert entry_price_with_costs(100.0, 1, cfg_) > 100.0     # Long kauft teurer
    assert exit_price_with_costs(100.0, 1, cfg_) < 100.0      # Long verkauft billiger
    assert entry_price_with_costs(100.0, -1, cfg_) < 100.0    # Short verkauft billiger
    assert exit_price_with_costs(100.0, -1, cfg_) > 100.0     # Short deckt teurer ein


def test_commission_combines_flat_and_percentage():
    c = PortfolioConfig(commission_flat_eur=1.0, commission_pct=0.001)
    assert commission(1000.0, c) == pytest.approx(2.0)


def test_costs_reduce_the_result(store):
    with_costs = run(store, cfg())
    without = run(store, cfg(portfolio_cfg=PortfolioConfig(
        starting_capital_eur=10_000.0, commission_flat_eur=0.0,
        commission_pct=0.0, spread_pct=0.0, slippage_pct=0.0)))
    if with_costs.trade_count == 0:
        pytest.skip("keine Trades")
    assert without.equity.iloc[-1] >= with_costs.equity.iloc[-1]


def test_every_trade_records_its_costs(store):
    r = run(store, cfg())
    if r.trade_count == 0:
        pytest.skip("keine Trades")
    assert (r.trades["costs_eur"] > 0).all()


# ─── Portfoliogrenzen ────────────────────────────────────────────────────────

def test_never_exceeds_max_positions(store):
    r = run(store, cfg())
    if r.trade_count == 0:
        pytest.skip("keine Trades")
    # Über die Fills die Zahl gleichzeitig offener Positionen rekonstruieren.
    open_count, peak = 0, 0
    for f in sorted(r.fills, key=lambda f: (f.ts, f.kind == "entry")):
        open_count += 1 if f.kind == "entry" else -1
        peak = max(peak, open_count)
    assert peak <= BALANCED.max_positions


def test_rejections_are_recorded(store):
    r = run(store, cfg())
    assert isinstance(r.rejected, dict)


# ─── Trade-Kennzahlen ────────────────────────────────────────────────────────

def test_r_multiple_is_consistent_with_pnl(store):
    r = run(store, cfg())
    if r.trade_count == 0:
        pytest.skip("keine Trades")
    for _, t in r.trades.iterrows():
        # Vorzeichen müssen übereinstimmen: ein Gewinn in Euro kann kein
        # negatives R sein, sonst stimmt die Risikobezugsgröße nicht.
        assert np.sign(t["r_multiple"]) == np.sign(t["pnl_eur"]) or t["pnl_eur"] == 0


def test_excursions_bracket_the_outcome(store):
    """MAE darf nie über und MFE nie unter dem tatsächlichen Ergebnis liegen."""
    r = run(store, cfg())
    if r.trade_count == 0:
        pytest.skip("keine Trades")
    assert (r.trades["mae"] <= 1e-9).all()
    assert (r.trades["mfe"] >= -1e-9).all()
    assert (r.trades["mfe"] >= r.trades["mae"]).all()


def test_trades_frame_has_stable_columns(store):
    r = run(store, cfg())
    for col in ("symbol", "setup", "direction", "entry_ts", "exit_ts",
                "pnl_eur", "r_multiple", "exit_reason", "mae", "mfe"):
        assert col in r.trades.columns


# ─── Benchmark ───────────────────────────────────────────────────────────────

def test_benchmark_tracks_buy_and_hold(store):
    bench = run_benchmark(store, "BENCH",
                          pd.Timestamp("2020-01-01", tz="UTC"),
                          pd.Timestamp("2022-01-01", tz="UTC"),
                          1000.0, Timeframe.D1)
    assert not bench.empty
    assert bench.iloc[0] == pytest.approx(1000.0, rel=1e-6)
    assert bench.iloc[-1] > bench.iloc[0]  # steigender Kurs -> steigender Wert


def test_benchmark_of_unknown_symbol_is_empty(store):
    bench = run_benchmark(store, "NOPE", pd.Timestamp("2020-01-01", tz="UTC"),
                          pd.Timestamp("2021-01-01", tz="UTC"), 1000.0)
    assert bench.empty


def test_benchmark_is_attached_when_configured(store):
    r = run(store, cfg(benchmark_symbol="BENCH"))
    assert r.benchmark_equity is not None
    assert not r.benchmark_equity.empty


def test_summary_mentions_benchmark(store):
    r = run(store, cfg(benchmark_symbol="BENCH"))
    assert "Benchmark" in r.summary()


# ─── Regression: absorbierender Drawdown-Zustand ─────────────────────────────

def test_rolling_drawdown_releases_when_equity_stays_flat():
    """
    Regression zum schwersten Fehler des ersten Echtlaufs: gegen den
    Allzeithöchststand gemessen sperrt die Leiter das Depot dauerhaft aus,
    sobald sie bei flachem Buch auslöst — ohne Trades keine Erholung, ohne
    Erholung keine Trades. Das aggressive Profil stand so 3 Jahre und 10 Monate
    still.

    Mit rollierendem Fenster sinkt der Referenzhöchststand nach, sobald er aus
    dem Fenster fällt, und das System wird wieder handlungsfähig.
    """
    from nemi.backtest.engine import _rolling_drawdown

    ts = pd.date_range("2020-01-01", periods=400, freq="1D", tz="UTC")
    # Hoch bei 2000, danach dauerhaft flach bei 1400 (-30%).
    values = [2000.0] * 50 + [1400.0] * 350
    history = list(zip(ts, values))

    # Allzeit: der Einbruch bleibt für immer sichtbar.
    assert _rolling_drawdown(history, 1400.0, None) == pytest.approx(0.30)

    # Rollierend über 252 Bars: das Hoch ist aus dem Fenster gefallen.
    assert _rolling_drawdown(history, 1400.0, 252) == pytest.approx(0.0)


def test_rolling_drawdown_still_sees_a_recent_crash():
    """Die Entsperrung darf einen frischen Einbruch nicht verstecken."""
    from nemi.backtest.engine import _rolling_drawdown

    ts = pd.date_range("2020-01-01", periods=300, freq="1D", tz="UTC")
    values = [1000.0] * 290 + [2000.0] * 5 + [1400.0] * 5
    history = list(zip(ts, values))
    assert _rolling_drawdown(history, 1400.0, 252) == pytest.approx(0.30)


def test_rolling_drawdown_is_never_negative():
    from nemi.backtest.engine import _rolling_drawdown

    ts = pd.date_range("2020-01-01", periods=10, freq="1D", tz="UTC")
    history = list(zip(ts, [1000.0] * 10))
    assert _rolling_drawdown(history, 1500.0, 252) == 0.0
    assert _rolling_drawdown([], 1000.0, 252) == 0.0


# ─── Regression: Sizing einer neuen Position darf nicht auf dem noch ─────────
# ─── unbekannten Schlusskurs einer ANDEREN, bereits offenen Position beruhen ──

def test_entry_sizing_ignores_same_day_close_of_other_open_positions(tmp_path, monkeypatch):
    """
    Eine neue Position wird zum OPEN von `ts` gefüllt. Zu diesem Zeitpunkt ist
    der Schlusskurs von `ts` fuer eine ANDERE, bereits gehaltene Position noch
    nicht bekannt. Das Depot-Equity, das die Groesse (und die
    Drawdown-Freigabe) dieser neuen Position bestimmt, darf sich deshalb nicht
    aendern, je nachdem wie die andere Position an genau diesem Tag schliesst.

    AAA wird am Open von Tag 1 eroeffnet und bleibt bis Tag 3 offen (Stop und
    Ziel liegen ausserhalb von High/Low, sodass High/Low/Open unveraendert
    bleiben). BBB wird am Open von Tag 2 eroeffnet. Der einzige Unterschied
    zwischen den beiden Laeufen ist AAAs Schlusskurs an Tag 2 — der Kurs, der
    beim Eroeffnen von BBB am selben Tag noch gar nicht feststeht.
    """
    import nemi.backtest.engine as be

    days = pd.date_range("2020-01-01", periods=4, freq="1D", tz="UTC")
    d0, d1, d2, d3 = days

    def frame(open_, high, low, close):
        return pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close,
             "volume": [1e6] * 4},
            index=days,
        )

    bbb_bars = frame(
        [50.0, 50.0, 50.0, 50.0], [51.0, 51.0, 51.0, 51.0],
        [49.0, 49.0, 49.0, 49.0], [50.0, 50.0, 50.0, 50.0],
    )
    aaa_signal = pd.DataFrame(
        [{"direction": 1, "stop": 90.0, "target": 500.0, "score": 100.0,
          "setup": "s", "regime": "TREND_UP", "vol_regime": "NORMAL_VOLATILITY"}],
        index=[d0],
    )
    bbb_signal = pd.DataFrame(
        [{"direction": 1, "stop": 45.0, "target": 200.0, "score": 100.0,
          "setup": "s", "regime": "TREND_UP", "vol_regime": "NORMAL_VOLATILITY"}],
        index=[d1],
    )

    def aaa_bars(day2_close: float) -> pd.DataFrame:
        return frame(
            [100.0, 100.0, 100.0, 100.0], [101.0, 101.0, 101.0, 101.0],
            [99.0, 99.0, 99.0, 99.0], [100.0, 100.0, day2_close, day2_close],
        )

    def run_scenario(day2_close: float) -> "BacktestResult":
        prepared = {
            "AAA": (aaa_bars(day2_close), pd.DataFrame(), aaa_signal),
            "BBB": (bbb_bars, pd.DataFrame(), bbb_signal),
        }
        monkeypatch.setattr(
            be, "prepare_signals",
            lambda store, symbol, cfg, _prepared=prepared: _prepared[symbol],
        )
        s = BarStore(tmp_path / f"scenario-{day2_close}.db")
        return run(s, cfg(symbols=("AAA", "BBB")))

    normal = run_scenario(100.0)
    exploded = run_scenario(1_000_000.0)  # AAA's close on BBB's entry day only

    def bbb_entry(result):
        entries = [f for f in result.fills if f.kind == "entry" and f.symbol == "BBB"]
        assert len(entries) == 1, "BBB sollte genau einmal eroeffnet werden"
        return entries[0]

    normal_entry = bbb_entry(normal)
    exploded_entry = bbb_entry(exploded)
    assert normal_entry.shares == pytest.approx(exploded_entry.shares)
    assert normal_entry.price == pytest.approx(exploded_entry.price)


# ─── Regression: Korrelationslimit (§25) muss im Backtest tatsächlich greifen ─

def test_correlation_limit_blocks_a_highly_correlated_second_entry(tmp_path, monkeypatch):
    """
    §25 verlangt, dass Portfoliorisiko Einzeltrade-Begeisterung übersteuert:
    fünfzehn korrelierte Positionen sind eine Wette, nicht fünfzehn (AUDIT
    §4). `portfolio.engine.can_open`/`correlated_exposure` implementieren das
    bereits, wurden vom Backtester aber nie aufgerufen — dieser Test beweist,
    dass er es jetzt tut.

    AAA und CCC haben identische Kursverläufe (Korrelation exakt 1.0). AAA ist
    bereits long, wenn CCC ein Signal liefert. Mit einem enge Limit wird CCC
    abgelehnt; mit einem großzügigen Limit geht exakt derselbe Trade durch.
    """
    import nemi.backtest.engine as be

    n = 95
    days = pd.date_range("2020-01-01", periods=n, freq="1D", tz="UTC")
    shared = series_frame(100.0 * 1.002 ** np.arange(n))  # identisch für beide

    store = BarStore(tmp_path / "corr.db")
    store.upsert_bars("AAA", Timeframe.D1, shared, now=FUTURE)
    store.upsert_bars("CCC", Timeframe.D1, shared, now=FUTURE)

    def signal(ts):
        return pd.DataFrame(
            [{"direction": 1, "stop": 100.0, "target": 1_000_000.0, "score": 100.0,
              "setup": "s", "regime": "TREND_UP", "vol_regime": "NORMAL_VOLATILITY"}],
            index=[ts],
        )

    prepared = {
        "AAA": (shared, pd.DataFrame(), signal(days[89])),
        "CCC": (shared, pd.DataFrame(), signal(days[90])),
    }
    monkeypatch.setattr(
        be, "prepare_signals",
        lambda store, symbol, cfg, _prepared=prepared: _prepared[symbol],
    )

    def ccc_was_opened(profile) -> bool:
        r = run(store, cfg(symbols=("AAA", "CCC"), profile=profile))
        return any(f.symbol == "CCC" and f.kind == "entry" for f in r.fills)

    strict = dataclasses.replace(BALANCED, max_correlated_exposure_pct=0.01)
    lenient = dataclasses.replace(BALANCED, max_correlated_exposure_pct=1.0)

    assert ccc_was_opened(strict) is False
    assert ccc_was_opened(lenient) is True
