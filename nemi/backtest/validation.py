"""
Out-of-Sample- und Walk-forward-Validierung (Briefing §34, §38, §39).

Der erste Echtlauf hat gezeigt, warum dieses Modul nötig ist: zwei der sechs
Setups waren über den vollen Zeitraum klar positiv, vier klar negativ. Die
naheliegende Reaktion — die guten behalten, die schlechten streichen — ist
genau die Falle. Wer Komponenten auf denselben Daten auswählt, auf denen er sie
anschließend misst, misst nur noch die eigene Auswahl.

Deshalb trennt dieses Modul strikt:

    AUSWAHL findet auf dem Trainingsfenster statt.
    MESSUNG findet auf Daten statt, die bei der Auswahl nicht sichtbar waren.

Die Differenz zwischen beiden ist die eigentlich interessante Zahl. Bricht die
Leistung aus dem Training im Test zusammen, war der Vorteil eingebildet — und
das zu erfahren ist billiger, als es mit Kapital herauszufinden.

Für Parameter gilt dasselbe in anderer Form (§39): gesucht wird kein einzelner
bester Wert, sondern eine STABILE REGION. Ein Optimum, das zwischen zwei
Nachbarwerten einbricht, ist eine Zufallsspitze im Rauschen.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from nemi.backtest.engine import BacktestConfig, BacktestResult, run
from nemi.data.store import BarStore


@dataclass(frozen=True)
class Fold:
    """Ein Trainings-/Testfenster-Paar."""
    index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def __str__(self) -> str:
        return (f"Fold {self.index}: Training {self.train_start:%Y-%m} bis "
                f"{self.train_end:%Y-%m}, Test {self.test_start:%Y-%m} bis "
                f"{self.test_end:%Y-%m}")


@dataclass
class FoldResult:
    fold: Fold
    selected: tuple[str, ...]
    train_expectancy: float | None
    test_expectancy: float | None
    train_trades: int
    test_trades: int
    test_return: float | None
    test_result: BacktestResult | None = None

    @property
    def held_up(self) -> bool | None:
        """
        Hat die Auswahl im Test gehalten?

        None, wenn zu wenige Testtrades vorliegen — eine Antwort aus drei
        Trades wäre keine Antwort.
        """
        if self.test_expectancy is None or self.test_trades < MIN_TEST_TRADES:
            return None
        return self.test_expectancy > 0


MIN_TRAIN_TRADES = 15
MIN_TEST_TRADES = 10


# ─── Fenster ─────────────────────────────────────────────────────────────────

def make_folds(
    start: pd.Timestamp,
    end: pd.Timestamp,
    n_folds: int = 4,
    train_ratio: float = 0.6,
    anchored: bool = True,
) -> list[Fold]:
    """
    Zeitraum in aufeinanderfolgende Trainings-/Testfenster schneiden.

    `anchored=True` lässt das Trainingsfenster mitwachsen (jedes Fold sieht die
    gesamte Vergangenheit) — das entspricht dem realen Betrieb, in dem man
    Historie ja nicht wegwirft. `anchored=False` verwendet ein gleitendes
    Fenster fester Länge und prüft damit zusätzlich, ob alte Daten überhaupt
    noch etwas beitragen.

    Die Fenster überlappen nie zwischen Training und Test desselben Folds. Das
    ist die ganze Aussage dieses Moduls.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if n_folds < 1:
        raise ValueError("n_folds muss mindestens 1 sein")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio muss zwischen 0 und 1 liegen")
    if end <= start:
        raise ValueError("end muss nach start liegen")

    total = end - start
    # Erstes Training belegt train_ratio; der Rest wird auf die Folds verteilt.
    first_train = total * train_ratio
    test_span = (total - first_train) / n_folds

    folds: list[Fold] = []
    for i in range(n_folds):
        train_end = start + first_train + test_span * i
        test_end = min(train_end + test_span, end)
        train_start = start if anchored else train_end - first_train
        folds.append(Fold(
            index=i,
            train_start=max(start, train_start),
            train_end=train_end,
            test_start=train_end,
            test_end=test_end,
        ))
    return folds


# ─── Auswahlregeln ───────────────────────────────────────────────────────────

def select_positive_setups(
    trades: pd.DataFrame, min_trades: int = MIN_TRAIN_TRADES
) -> tuple[str, ...]:
    """
    Setups mit positiver Erwartung im Trainingsfenster auswählen.

    Bewusst simpel: keine Optimierung, keine Schwellenanpassung, nur das
    Vorzeichen. Je komplizierter die Auswahlregel, desto mehr Freiheitsgrade
    verbraucht sie — und jeder davon macht das Testergebnis optimistischer, als
    es sein sollte.

    Setups mit zu wenigen Trainingstrades fallen heraus: ein positives
    Vorzeichen aus vier Trades trägt keine Entscheidung.
    """
    if trades is None or trades.empty:
        return ()
    out = []
    for setup, g in trades.groupby("setup"):
        if len(g) < min_trades:
            continue
        if g["r_multiple"].astype(float).mean() > 0:
            out.append(str(setup))
    return tuple(sorted(out))


# ─── Walk-forward ────────────────────────────────────────────────────────────

def walk_forward(
    store: BarStore,
    base_cfg: BacktestConfig,
    folds: Sequence[Fold] | None = None,
    n_folds: int = 4,
    select: Callable[[pd.DataFrame], tuple[str, ...]] = select_positive_setups,
    keep_results: bool = False,
) -> list[FoldResult]:
    """
    Auf jedem Trainingsfenster auswählen, auf dem folgenden Testfenster messen.

    Wählt das Trainingsfenster keine Setups aus, wird das Fold NICHT
    übersprungen und auch nicht mit allen Setups gefüllt — es wird als „keine
    Auswahl" verbucht. Ein Fallback auf „dann eben alle" würde die Trennung
    zwischen Auswahl und Messung aufheben.
    """
    if base_cfg.start is None or base_cfg.end is None:
        raise ValueError("walk_forward braucht start und end in der Konfiguration")

    folds = list(folds) if folds is not None else make_folds(
        base_cfg.start, base_cfg.end, n_folds
    )

    results: list[FoldResult] = []
    for fold in folds:
        train_cfg = replace(base_cfg, start=fold.train_start, end=fold.train_end,
                            enabled_setups=None, benchmark_symbol=None)
        train = run(store, train_cfg)
        selected = select(train.trades) if train.trade_count else ()

        if not selected:
            train_exp = (float(train.trades["r_multiple"].astype(float).mean())
                         if train.trade_count else None)
            results.append(FoldResult(
                fold=fold, selected=(), train_expectancy=train_exp,
                test_expectancy=None, train_trades=train.trade_count,
                test_trades=0, test_return=None,
            ))
            continue

        # Erwartung nur über die AUSGEWÄHLTEN Setups, sonst vergleicht der
        # Abfall Training -> Test Äpfel mit Birnen: das Testfenster handelt
        # ausschließlich `selected`, während `train.trades` ungefiltert jedes
        # Setup enthält — die schwachen, aussortierten mischen sich in den
        # Trainingswert und verdünnen die tatsächliche Überanpassung.
        selected_train_trades = train.trades[train.trades["setup"].isin(selected)]
        train_exp = (float(selected_train_trades["r_multiple"].astype(float).mean())
                     if len(selected_train_trades) else None)

        test_cfg = replace(base_cfg, start=fold.test_start, end=fold.test_end,
                           enabled_setups=selected, benchmark_symbol=None)
        test = run(store, test_cfg)

        test_exp = (float(test.trades["r_multiple"].astype(float).mean())
                    if test.trade_count else None)
        test_ret = (float(test.equity.iloc[-1] / test.equity.iloc[0] - 1.0)
                    if not test.equity.empty else None)

        results.append(FoldResult(
            fold=fold, selected=selected, train_expectancy=train_exp,
            test_expectancy=test_exp, train_trades=len(selected_train_trades),
            test_trades=test.trade_count, test_return=test_ret,
            test_result=test if keep_results else None,
        ))
    return results


def summarise(results: Sequence[FoldResult]) -> str:
    """Lesbare Gegenüberstellung von Training und Test."""
    if not results:
        return "Keine Folds ausgewertet."

    lines = [
        f"{'Fold':<6}{'Training':<20}{'Test':<20}{'Trades':>8}{'Erw. Train':>12}"
        f"{'Erw. Test':>11}{'Halt':>7}",
        "-" * 84,
    ]
    for r in results:
        f = r.fold
        tr = f"{f.train_start:%Y-%m}-{f.train_end:%Y-%m}"
        te = f"{f.test_start:%Y-%m}-{f.test_end:%Y-%m}"
        held = {True: "ja", False: "nein", None: "n/a"}[r.held_up]
        fmt = lambda v: "  n/a" if v is None else f"{v:+.3f}"
        lines.append(
            f"{f.index:<6}{tr:<20}{te:<20}{r.test_trades:>8}"
            f"{fmt(r.train_expectancy):>12}{fmt(r.test_expectancy):>11}{held:>7}"
        )

    judged = [r for r in results if r.held_up is not None]
    if judged:
        rate = sum(1 for r in judged if r.held_up) / len(judged)
        lines.append("-" * 84)
        lines.append(f"Folds mit positivem Testergebnis: {rate:.0%} "
                     f"({sum(1 for r in judged if r.held_up)}/{len(judged)})")
        degradation = [
            r.train_expectancy - r.test_expectancy for r in judged
            if r.train_expectancy is not None and r.test_expectancy is not None
        ]
        if degradation:
            lines.append(
                f"Mittlerer Abfall Training -> Test: {np.mean(degradation):+.3f} R"
            )
            lines.append(
                "Ein deutlicher Abfall bedeutet, dass die Auswahl das Training "
                "beschrieben hat, nicht den Markt."
            )
    return "\n".join(lines)


# ─── Parameter-Sweep ─────────────────────────────────────────────────────────

@dataclass
class SweepResult:
    parameter: str
    values: tuple[float, ...]
    scores: tuple[float | None, ...]
    trades: tuple[int, ...]

    def as_mapping(self) -> dict[float, float]:
        return {v: s for v, s in zip(self.values, self.scores) if s is not None}


def sweep_parameter(
    store: BarStore,
    base_cfg: BacktestConfig,
    apply: Callable[[BacktestConfig, float], BacktestConfig],
    values: Sequence[float],
    name: str = "parameter",
    score: Callable[[BacktestResult], float | None] | None = None,
) -> SweepResult:
    """
    Einen Parameter über eine Wertereihe fahren.

    `apply` baut aus Basiskonfiguration und Wert die konkrete Konfiguration —
    dadurch bleibt dieses Modul unabhängig davon, WO der Parameter sitzt
    (Profil, Setup-Konfiguration, Kosten).

    Ausgewertet wird bewusst über `montecarlo.parameter_sensitivity`, das ein
    Plateau von einer Zufallsspitze unterscheidet. Der beste Einzelwert
    interessiert hier nicht.
    """
    def default_score(r: BacktestResult) -> float | None:
        if r.trade_count == 0:
            return None
        return float(r.trades["r_multiple"].astype(float).mean())

    scorer = score or default_score
    scores: list[float | None] = []
    counts: list[int] = []

    for value in values:
        result = run(store, apply(base_cfg, value))
        scores.append(scorer(result))
        counts.append(result.trade_count)

    return SweepResult(name, tuple(values), tuple(scores), tuple(counts))


def assess_sweep(sweep: SweepResult) -> dict:
    """
    Plateau oder Ausreißer? Delegiert an die Monte-Carlo-Bewertung.

    Briefing §39: „1.4/1.5/1.6/1.7 alle gut" ist überzeugender als „1.637
    grandios, 1.638 katastrophal".
    """
    from nemi.backtest import montecarlo

    mapping = sweep.as_mapping()
    if len(mapping) < 3:
        return {"ok": False, "reason": "zu wenige auswertbare Werte"}
    return montecarlo.parameter_sensitivity(mapping, higher_is_better=True)
