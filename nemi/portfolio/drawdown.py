"""
Portfolio-Drawdown aus realisierter Trade-Historie (Briefing §24).

`nemi.risk.sizing.drawdown_multiplier_from_ladder` braucht den aktuellen
Depot-Drawdown als Eingabe, aber nichts im Projekt hat ihn bisher geliefert:
`nemi.backtest.montecarlo` misst Drawdown nur auf simulierten, gebatchten
Pfaden. Dieses Modul schließt die Lücke für den einzelnen, tatsächlich
gehandelten Pfad — aus einem chronologisch sortierten Trade-Journal wird eine
Equity-Kurve gebaut und daraus der Drawdown gemessen, mit derselben
Peak-to-Trough-Definition wie `montecarlo.max_drawdowns`.

Reine Funktionen, kein I/O.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_TRADE_COLUMNS: tuple[str, ...] = ("r_multiple",)


def equity_curve_from_trades(
    trades: pd.DataFrame,
    starting_capital: float,
    risk_per_trade: float,
) -> pd.Series:
    """
    Equity-Kurve aus realisierten R-Vielfachen — multiplikativ, exakt dieselbe
    Formel wie `nemi.backtest.montecarlo.simulate_equity`:

        equity_t+1 = equity_t * (1 + risk_per_trade * R_t)

    aber für einen einzelnen, tatsächlich gehandelten statt simulierten Pfad.
    Der Faktor wird bei 0 abgeschnitten, aus demselben Grund wie dort: ein R
    schlechter als -1/risk_per_trade darf das Kapital nicht negativ machen.

    `trades` muss bereits chronologisch sortiert sein — die Reihenfolge der
    Zeilen ist die Reihenfolge der Zeit, diese Funktion sortiert nicht selbst
    um. Nicht-numerische oder fehlende R-Multiples werden verworfen, nicht als
    0 gezählt: ein Trade ohne bekanntes Ergebnis ist eine Journal-Lücke, keine
    Nullrunde für das Depot.

    Index 0 der Rückgabe ist das Startkapital vor dem ersten Trade, damit ein
    Drawdown ab dem allerersten Trade sichtbar ist. Ein leeres oder vollständig
    unverwertbares Journal ergibt folgerichtig eine Ein-Punkt-Kurve genau beim
    Startkapital.
    """
    if trades is None:
        raise ValueError("trades ist None — erwartet wird ein DataFrame")
    missing = [c for c in REQUIRED_TRADE_COLUMNS if c not in trades.columns]
    if missing:
        raise ValueError(f"trades fehlen Spalten: {missing}")
    if not np.isfinite(starting_capital) or starting_capital <= 0:
        raise ValueError("starting_capital muss > 0 sein")
    if not 0 < risk_per_trade <= 1.0:
        raise ValueError("risk_per_trade muss in (0, 1] liegen")

    r = pd.to_numeric(trades["r_multiple"], errors="coerce")
    usable = r[np.isfinite(r)]

    factors = (1.0 + risk_per_trade * usable).clip(lower=0.0)
    equity = float(starting_capital) * factors.cumprod()

    return pd.concat(
        [pd.Series([float(starting_capital)]), equity], ignore_index=True
    )


def current_drawdown(equity: pd.Series) -> float:
    """
    Drawdown des letzten Punkts gegen das bisherige Hoch, als positiver Anteil
    (0.12 = 12% unter Hochwasser) — genau der Wert, den
    `nemi.risk.sizing.drawdown_multiplier_from_ladder` als `current_drawdown`
    erwartet.

    Eine leere oder vollständig nicht-numerische Kurve ergibt 0.0. Das ist
    kein "Nichtwissen" wie bei der EV-Engine: eine Kurve ohne Punkte ist flach
    bei Null, es gibt hier keine dritte Antwort zwischen "kein Drawdown" und
    "unbekannter Drawdown" zu treffen.
    """
    values = pd.to_numeric(equity, errors="coerce").dropna()
    if values.empty:
        return 0.0

    peak = float(values.cummax().iloc[-1])
    last = float(values.iloc[-1])
    if peak <= 0:
        return 0.0

    # max(0.0, ...) faengt Gleitkomma-Rauschen ab, wenn der letzte Punkt exakt
    # das Hoch selbst ist.
    return float(max(0.0, 1.0 - last / peak))


def max_drawdown_realized(equity: pd.Series) -> float:
    """
    Größter Peak-to-Trough-Drawdown über die gesamte Kurve, nicht nur am
    letzten Punkt — "wie schlimm war es je" statt "wie schlimm ist es jetzt".
    `current_drawdown` ist daher niemals größer als dieser Wert.
    """
    values = pd.to_numeric(equity, errors="coerce").dropna()
    if values.empty:
        return 0.0

    peaks = values.cummax()
    dd = 1.0 - values / peaks
    return float(max(0.0, dd.max()))
