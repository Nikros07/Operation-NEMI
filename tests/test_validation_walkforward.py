"""
Walk-forward und Out-of-Sample (§34, §39).

Der tragende Test ist `test_train_and_test_windows_never_overlap`. Überlappen
sie, wählt das Verfahren Komponenten auf denselben Daten aus, auf denen es sie
anschließend misst — und dann misst es nur noch die eigene Auswahl.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from nemi.backtest.engine import BacktestConfig, run as run_backtest
from nemi.backtest.validation import (
    Fold,
    FoldResult,
    MIN_TEST_TRADES,
    SweepResult,
    assess_sweep,
    make_folds,
    select_positive_setups,
    summarise,
    walk_forward,
)
from nemi.config import BALANCED, PortfolioConfig, Timeframe
from nemi.data.store import BarStore

START = pd.Timestamp("2019-01-01", tz="UTC")
END = pd.Timestamp("2025-01-01", tz="UTC")
FUTURE = pd.Timestamp("2032-01-01", tz="UTC")


def frame(closes: np.ndarray, start: str = "2019-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=len(closes), freq="1D", tz="UTC")
    band = np.abs(closes) * 0.004
    return pd.DataFrame(
        {"open": closes, "high": closes + band, "low": closes - band,
         "close": closes, "volume": np.full(len(closes), 1e6)},
        index=idx,
    )


def market(n: int = 2200, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    drift = np.tile(np.concatenate([np.full(200, 0.002), np.full(200, -0.001)]),
                    n // 400 + 1)[:n]
    return 100 * np.exp(np.cumsum(rng.normal(0, 0.011, n) + drift))


@pytest.fixture
def store(tmp_path):
    s = BarStore(tmp_path / "wf.db")
    for i, sym in enumerate(("AAA", "BBB")):
        s.upsert_bars(sym, Timeframe.D1, frame(market(seed=5 + i)), now=FUTURE)
    return s


def trades_frame(pairs: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame({"setup": [p[0] for p in pairs],
                         "r_multiple": [p[1] for p in pairs]})


# ─── Fensterbildung ──────────────────────────────────────────────────────────

def test_train_and_test_windows_never_overlap():
    """Die zentrale Eigenschaft des ganzen Verfahrens."""
    for anchored in (True, False):
        for folds in (make_folds(START, END, n_folds=n, anchored=anchored)
                      for n in (1, 3, 5)):
            for f in folds:
                assert f.train_end <= f.test_start
                assert f.train_start < f.train_end
                assert f.test_start < f.test_end


def test_folds_advance_through_time():
    folds = make_folds(START, END, n_folds=4)
    for a, b in zip(folds, folds[1:]):
        assert b.test_start > a.test_start
        assert b.train_end > a.train_end


def test_folds_stay_inside_the_period():
    folds = make_folds(START, END, n_folds=4)
    assert folds[0].train_start >= START
    assert folds[-1].test_end <= END


def test_anchored_training_grows_sliding_does_not():
    anchored = make_folds(START, END, n_folds=4, anchored=True)
    sliding = make_folds(START, END, n_folds=4, anchored=False)

    a_len = [f.train_end - f.train_start for f in anchored]
    s_len = [f.train_end - f.train_start for f in sliding]

    assert a_len[-1] > a_len[0]                       # wächst mit
    assert s_len[-1] == pytest.approx(s_len[0], rel=1e-6)  # feste Länge


def test_fold_count_is_respected():
    assert len(make_folds(START, END, n_folds=6)) == 6


@pytest.mark.parametrize("bad", [0, -1])
def test_invalid_fold_count_raises(bad):
    with pytest.raises(ValueError):
        make_folds(START, END, n_folds=bad)


def test_invalid_ratio_raises():
    with pytest.raises(ValueError):
        make_folds(START, END, train_ratio=1.5)


def test_reversed_period_raises():
    with pytest.raises(ValueError):
        make_folds(END, START)


# ─── Auswahlregel ────────────────────────────────────────────────────────────

def test_selection_keeps_only_positive_setups():
    df = trades_frame([("gut", 1.0)] * 20 + [("schlecht", -1.0)] * 20)
    assert select_positive_setups(df) == ("gut",)


def test_selection_ignores_thin_evidence():
    """Ein positives Vorzeichen aus vier Trades trägt keine Entscheidung."""
    df = trades_frame([("duenn", 3.0)] * 4 + [("dick", 0.5)] * 20)
    assert select_positive_setups(df) == ("dick",)


def test_selection_on_empty_input():
    assert select_positive_setups(pd.DataFrame()) == ()


def test_selection_is_deterministic_and_sorted():
    df = trades_frame([("b", 1.0)] * 20 + [("a", 1.0)] * 20)
    assert select_positive_setups(df) == ("a", "b")


# ─── Walk-forward ────────────────────────────────────────────────────────────

def base_cfg(**kw) -> BacktestConfig:
    d = dict(profile=BALANCED, symbols=("AAA", "BBB"), benchmark_symbol=None,
             portfolio_cfg=PortfolioConfig(starting_capital_eur=10_000.0),
             start=START, end=END)
    d.update(kw)
    return BacktestConfig(**d)


def test_walk_forward_produces_one_result_per_fold(store):
    res = walk_forward(store, base_cfg(), n_folds=3)
    assert len(res) == 3
    assert all(isinstance(r, FoldResult) for r in res)


def test_walk_forward_requires_a_period(store):
    with pytest.raises(ValueError):
        walk_forward(store, base_cfg(start=None))


def test_no_selection_does_not_fall_back_to_everything(store):
    """
    Wählt das Training nichts aus, darf das Fold NICHT mit allen Setups
    aufgefüllt werden — das würde die Trennung von Auswahl und Messung aufheben.
    """
    res = walk_forward(store, base_cfg(), n_folds=3,
                       select=lambda _t: ())          # wählt nie etwas
    assert all(r.selected == () for r in res)
    assert all(r.test_trades == 0 for r in res)
    assert all(r.test_expectancy is None for r in res)


def test_test_window_only_trades_the_selected_setups(store):
    res = walk_forward(store, base_cfg(), n_folds=3, keep_results=True,
                       select=lambda _t: ("trend_breakout_long",))
    for r in res:
        if r.test_result is not None and r.test_result.trade_count:
            assert set(r.test_result.trades["setup"]) <= {"trend_breakout_long"}


def test_train_expectancy_matches_only_the_selected_setups(store):
    """
    Regression: `train_expectancy` mittelte bislang über ALLE
    Trainings-Trades (jedes Setup), während `test_expectancy` nur die
    AUSGEWÄHLTEN Setups sieht — ein Vergleich, der die tatsächliche
    Überanpassung verdünnt statt sie zu zeigen (siehe Moduldocstring: „Die
    Differenz zwischen beiden ist die eigentlich interessante Zahl"). Beide
    Werte müssen über dieselbe Teilmenge gebildet werden.
    """
    fold = Fold(0, START, pd.Timestamp("2022-01-01", tz="UTC"),
               pd.Timestamp("2022-01-01", tz="UTC"), END)

    def select_first_seen(trades: pd.DataFrame) -> tuple[str, ...]:
        if trades.empty:
            return ()
        return (str(trades["setup"].iloc[0]),)

    res = walk_forward(store, base_cfg(), folds=[fold], select=select_first_seen)
    assert len(res) == 1
    result = res[0]
    if not result.selected:
        pytest.skip("keine Auswahl in dieser Stichprobe")

    train_cfg = replace(base_cfg(), start=fold.train_start, end=fold.train_end,
                        enabled_setups=None, benchmark_symbol=None)
    train = run_backtest(store, train_cfg)
    expected = train.trades[train.trades["setup"].isin(result.selected)]

    assert result.train_trades == len(expected)
    if len(expected):
        assert result.train_expectancy == pytest.approx(
            float(expected["r_multiple"].astype(float).mean())
        )
    # Und ausdrücklich NICHT der ungefilterte Mittelwert über alle Setups —
    # sonst wäre der Bug unbemerkt geblieben.
    if 0 < len(expected) < train.trade_count:
        unfiltered = float(train.trades["r_multiple"].astype(float).mean())
        assert result.train_expectancy != pytest.approx(unfiltered)


def test_held_up_is_none_when_evidence_is_thin():
    fold = Fold(0, START, START, START, END)
    thin = FoldResult(fold, ("x",), 0.5, 0.4, 40, MIN_TEST_TRADES - 1, 0.1)
    assert thin.held_up is None

    solid = FoldResult(fold, ("x",), 0.5, 0.4, 40, MIN_TEST_TRADES + 5, 0.1)
    assert solid.held_up is True

    negative = FoldResult(fold, ("x",), 0.5, -0.2, 40, MIN_TEST_TRADES + 5, -0.1)
    assert negative.held_up is False


def test_summary_reports_degradation():
    fold = Fold(0, START, START, START, END)
    res = [FoldResult(fold, ("x",), 0.60, 0.10, 40, 30, 0.05)]
    text = summarise(res)
    assert "Abfall" in text
    assert "+0.500" in text or "0.500" in text


def test_summary_handles_no_folds():
    assert "Keine Folds" in summarise([])


# ─── Parameter-Sweep ─────────────────────────────────────────────────────────

def test_sweep_detects_a_plateau():
    """Benachbarte Werte alle gut -> stabile Region."""
    sweep = SweepResult("atr_mult", (1.4, 1.5, 1.6, 1.7, 1.8),
                        (0.30, 0.32, 0.33, 0.31, 0.29), (50,) * 5)
    verdict = assess_sweep(sweep)
    assert verdict.get("ok", True) is not False


def test_sweep_flags_a_lonely_spike():
    """Ein Wert grandios, die Nachbarn katastrophal -> Zufallsspitze."""
    plateau = SweepResult("p", (1.0, 1.1, 1.2, 1.3, 1.4),
                          (0.30, 0.31, 0.32, 0.30, 0.29), (50,) * 5)
    spike = SweepResult("p", (1.0, 1.1, 1.2, 1.3, 1.4),
                        (-0.20, -0.18, 0.95, -0.22, -0.19), (50,) * 5)

    a, b = assess_sweep(plateau), assess_sweep(spike)
    # Die Bewertung muss die beiden Fälle unterscheiden.
    assert a != b


def test_sweep_needs_enough_points():
    sweep = SweepResult("p", (1.0, 1.1), (0.3, 0.31), (50, 50))
    assert assess_sweep(sweep)["ok"] is False


def test_sweep_mapping_drops_undefined_scores():
    sweep = SweepResult("p", (1.0, 1.1, 1.2), (0.3, None, 0.2), (50, 0, 40))
    assert sweep.as_mapping() == {1.0: 0.3, 1.2: 0.2}
