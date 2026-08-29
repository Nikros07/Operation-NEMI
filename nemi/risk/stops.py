"""
Stop-Logik (Briefing §21, §22).

Zwei Regeln bestimmen dieses Modul.

  KEINE WILLKÜRLICHEN PROZENTSÄTZE. §21 verbietet den festen "-5%"-Stop, und
  zwar nicht aus Geschmack: ein fester Prozentsatz behauptet, ein Wert mit 1%
  Tagesschwankung und einer mit 6% brauchten denselben Abstand. Der eine wird
  vom Rauschen ausgestoppt, der andere trägt ein Vielfaches des gedachten
  Risikos. Abstand kommt hier deshalb aus ATR (wie weit sich der Markt
  gewöhnlich bewegt) und aus Marktstruktur (wo die These tatsächlich falsch
  wäre).

  KAUSALITÄT. Wie im Feature-Engine-Modul gilt: der Stop zum Bar i darf
  ausschließlich Bars <= i verwenden. Kein shift(-n), kein center=True, kein
  Blick nach vorn. Der Kausalitätstest in tests/test_risk.py rechnet die Serie
  auf abgeschnittenen Daten neu und verlangt exakte Übereinstimmung der
  Überlappung — dieselbe Beweisführung wie in test_technical.py, weil der
  Backtest sonst nichts wert ist (§33).

Fehlende Werte bleiben NaN. Ein erfundener Stop ist genau der stille Fehlerfall,
den §47 verhindern soll: er sieht aus wie eine Entscheidung, ist aber eine
Vermutung. Aufrufer müssen NaN prüfen, statt einen Wert anzunehmen.
"""
from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd

from nemi.config import StrategyProfile
from nemi.engine.technical import confirmed_swings


# ─── Initialer Stop ──────────────────────────────────────────────────────────

def initial_stop(
    entry: float,
    atr: float,
    swing_level: float,
    direction: int,
    profile: StrategyProfile,
    *,
    swing_buffer_atr: float = 0.0,
) -> float:
    """
    Initialer Stop aus Volatilität UND Struktur — der WEITERE von beiden gewinnt.

    Zwei unabhängige Kandidaten:

      * volatilitätsbasiert: ``entry -/+ profile.atr_stop_mult * atr``. Sagt,
        wie weit der Markt sich üblicherweise bewegt, ohne dass die These
        widerlegt wäre.
      * strukturell: der letzte bestätigte Swing (bei Long das Swing-Tief, bei
        Short das Swing-Hoch). Sagt, wo die These tatsächlich falsch ist.

    Warum der weitere gewinnt: der engere der beiden liegt definitionsgemäß
    innerhalb der Reichweite des jeweils anderen Maßstabs — also mitten im
    Rauschen. Ein Stop dort wird von einer Bewegung ausgelöst, die weder
    volatilitäts- noch strukturseitig etwas bedeutet. Man zahlt dann Kosten für
    Zufall. Der weitere Stop kostet mehr pro Trade, aber die Positionsgröße in
    ``sizing.py`` rechnet diesen Abstand ohnehin auf dasselbe Risikobudget
    zurück: ein weiterer Stop wird zur kleineren Position, nicht zu mehr Risiko.

    ``swing_buffer_atr`` schiebt den strukturellen Punkt zusätzlich um ein
    ATR-Vielfaches nach außen (Docht-Puffer). Voreinstellung 0.0 — also exakt
    das oben beschriebene Verhalten, solange niemand ausdrücklich etwas anderes
    verlangt.

    Rückgabe NaN, wenn KEINER der beiden Kandidaten definiert ist (ATR noch im
    Warmup und kein bestätigter Swing vorhanden). Das ist die ehrliche Antwort;
    ein Ersatzwert wäre eine Erfindung.

    Ein Swing auf der falschen Seite des Einstiegs (bei Long oberhalb) wird
    verworfen, nicht "genutzt": er wäre kein Stop, sondern ein Ziel.
    """
    d = 1 if int(direction) > 0 else -1

    entry_v = _as_float(entry)
    atr_v = _as_float(atr)
    if not np.isfinite(entry_v):
        return float("nan")

    # Kandidat 1 — Volatilität. Nur gültig bei positivem, endlichem ATR;
    # ATR == 0 (völlig bewegungsloser Bar) ergäbe einen Stop auf dem Einstieg.
    vol_distance = profile.atr_stop_mult * atr_v
    if np.isfinite(vol_distance) and vol_distance > 0:
        vol_stop = entry_v - d * vol_distance
    else:
        vol_stop = float("nan")

    # Kandidat 2 — Struktur. Der Puffer braucht ein gültiges ATR; ohne ATR wird
    # der Swing unverändert verwendet statt mit einem geratenen Abstand.
    struct_stop = _as_float(swing_level)
    if np.isfinite(struct_stop) and swing_buffer_atr and np.isfinite(atr_v):
        struct_stop = struct_stop - d * swing_buffer_atr * atr_v
    # Falsche Seite des Einstiegs -> kein Stop.
    if np.isfinite(struct_stop) and (struct_stop - entry_v) * d >= 0:
        struct_stop = float("nan")

    # fmin/fmax ignorieren NaN, d.h. ein fehlender Kandidat lässt den anderen
    # gewinnen, statt das Ergebnis zu vergiften.
    if d > 0:
        return float(np.fmin(vol_stop, struct_stop))
    return float(np.fmax(vol_stop, struct_stop))


# ─── Trailing ────────────────────────────────────────────────────────────────

class TrailingMode(str, Enum):
    """
    Nachzieh-Verfahren. Welches davon die Erwartung verbessert, ist eine offene
    Frage — der Backtester entscheidet, nicht dieses Modul (§22, §39).
    """
    ATR = "atr"
    SWING = "swing"
    BREAKEVEN_THEN_ATR = "breakeven_then_atr"
    CHANDELIER = "chandelier"


def trailing_stop(
    bars: pd.DataFrame,
    entry_idx: int | pd.Timestamp,
    entry: float,
    direction: int,
    atr_series: pd.Series,
    profile: StrategyProfile,
    mode: TrailingMode = TrailingMode.ATR,
    *,
    breakeven_at_r: float = 1.0,
    swing_lookback: int = 5,
    swing_series: pd.Series | None = None,
) -> pd.Series:
    """
    Stop-Verlauf über die Haltedauer, vektorisiert und kausal.

    Rückgabe: eine Serie auf ``bars.index[entry_pos:]`` — ein Stop-Level je Bar
    ab dem Einstiegsbar. Der Wert zum Bar i ist der Stop, der NACH Schluss von
    Bar i im Buch liegt, und er hängt ausschließlich von Bars <= i ab.

    Monotonie ist strukturell garantiert, nicht angenommen: der Kandidat je Bar
    wird durch ein laufendes ``np.fmax.accumulate`` (Long) bzw.
    ``np.fmin.accumulate`` (Short) geschoben. Ein Stop, der zurückweichen darf,
    ist kein Stop, sondern eine Hoffnung — genau der Mechanismus, mit dem ein
    definiertes Risiko im Nachhinein vergrößert wird.

    Warum ``fmax.accumulate`` und nicht ``cummax``: fmax ignoriert NaN. Ist der
    Kandidat an einem Bar unbekannt (ATR noch im Warmup, noch kein bestätigter
    Swing), bewegt sich der Stop schlicht nicht — er bleibt, wo er lag. Das ist
    keine Fortschreibung eines veralteten Messwerts, sondern die Definition
    einer Order, die im Buch liegt, bis sie geändert wird. NaN bleibt nur dort,
    wo noch NIE etwas bekannt war, also am Anfang.

    Startwert ist ``initial_stop`` am Einstiegsbar. Der Trailing-Stop kann sich
    dadurch nie unter den initialen Stop verschlechtern.

    Modi:

      ATR                 ``close -/+ profile.atr_trail_mult * atr``
      CHANDELIER          gemessen vom Hoch-/Tiefpunkt SEIT Einstieg statt vom
                          Schluss — hält den Abstand zur besten erreichten
                          Stelle konstant, gibt also nach einem Ausreißer nach
                          oben weniger zurück als ATR.
      SWING               der letzte bestätigte Swing (kausal verschoben, siehe
                          ``confirmed_swings``). Rein strukturell.
      BREAKEVEN_THEN_ATR  siehe unten.

    ``swing_series`` erlaubt es, eine bereits berechnete Swing-Serie zu
    übergeben (bei Long das Swing-Tief, bei Short das Swing-Hoch); ohne Angabe
    wird sie aus ``bars`` berechnet. ``atr_series`` und ``swing_series`` werden
    über den vollen ``bars``-Index gelesen, damit der Vorlauf vor dem Einstieg
    genutzt wird — beide sind kausal, das verletzt nichts.

    HYPOTHESE, NICHT ERGEBNIS: keiner dieser Modi ist validiert. Sie stehen hier,
    damit der Backtester sie gegeneinander messen kann.
    """
    d = 1 if int(direction) > 0 else -1

    if bars is None or len(bars) == 0:
        return pd.Series(dtype="float64", name="trailing_stop")

    start = _entry_position(bars.index, entry_idx)
    if start >= len(bars):
        return pd.Series(dtype="float64", index=bars.index[:0], name="trailing_stop")

    window = bars.iloc[start:]
    high = window["high"].astype(float)
    low = window["low"].astype(float)
    close = window["close"].astype(float)

    # Auf den bars-Index ausrichten, damit ein abweichend indizierter Aufruf
    # nicht stillschweigend versetzte Werte benutzt.
    atr_full = atr_series.reindex(bars.index).astype(float)
    atr_w = atr_full.iloc[start:]

    if swing_series is None:
        swing_high, swing_low = confirmed_swings(
            bars["high"], bars["low"], swing_lookback
        )
        swing_full = swing_low if d > 0 else swing_high
    else:
        swing_full = swing_series.reindex(bars.index)
    swing_full = swing_full.astype(float)
    swing_w = swing_full.iloc[start:]

    entry_v = _as_float(entry)
    seed = initial_stop(
        entry_v, atr_full.iloc[start], swing_full.iloc[start], d, profile
    )

    k = profile.atr_trail_mult

    if mode is TrailingMode.SWING:
        candidate = swing_w.copy()
    elif mode is TrailingMode.CHANDELIER:
        # Hoch-/Tiefpunkt seit Einstieg — cummax/cummin sind reine
        # Präfix-Operationen und damit kausal.
        extreme = high.cummax() if d > 0 else low.cummin()
        candidate = extreme - d * k * atr_w
    else:
        # ATR und BREAKEVEN_THEN_ATR teilen sich denselben Basiskandidaten.
        candidate = close - d * k * atr_w

    if mode is TrailingMode.BREAKEVEN_THEN_ATR:
        candidate = _apply_breakeven(
            candidate, high, low, entry_v, seed, d, breakeven_at_r
        )

    values = candidate.to_numpy(dtype=float, copy=True)

    # Startwert einweben: als Element 0 wirkt er über die laufende Akkumulation
    # als Untergrenze (Long) bzw. Obergrenze (Short) für die gesamte Serie.
    if np.isfinite(seed):
        values[0] = np.fmax(values[0], seed) if d > 0 else np.fmin(values[0], seed)

    running = np.fmax.accumulate(values) if d > 0 else np.fmin.accumulate(values)
    return pd.Series(running, index=window.index, name="trailing_stop")


def _apply_breakeven(
    candidate: pd.Series,
    high: pd.Series,
    low: pd.Series,
    entry: float,
    seed_stop: float,
    d: int,
    breakeven_at_r: float,
) -> pd.Series:
    """
    Hebt den Stop auf den Einstieg, sobald der Trade ``breakeven_at_r`` R im
    Plus war.

    OFFENE HYPOTHESE (Briefing §22). Das Briefing sagt ausdrücklich, ein zu
    frühes Nachziehen auf Break-even könne die Erwartung SCHÄDIGEN, und das sei
    zu TESTEN statt anzunehmen. Der Audit (§2.6) fand genau diesen Fehler bei
    Apex Capital: dort wanderte der Stop nach einem Teilverkauf sofort auf den
    Einstieg. Der Mechanismus dahinter ist unangenehm plausibel — Trendfolge
    lebt von wenigen großen Gewinnern, und ein Stop auf dem Einstieg wandelt
    genau die Trades, die noch durch eine normale Gegenbewegung müssen, in
    Nullergebnisse um. Die Trefferquote steigt, die Erwartung kann trotzdem
    fallen.

    Deshalb ist die Schwelle ein PARAMETER und keine Konstante: 0.5 R, 1 R, 2 R
    und "nie" (anderer Modus) sind vier Hypothesen, die der Backtester
    gegeneinander messen muss. Der Vorgabewert 1.0 ist eine Konvention, kein
    Messergebnis.

    Gemessen wird gegen die maximale bisher erreichte Bewegung zu Gunsten des
    Trades (MFE) auf Basis der Bar-Extreme; ``cummax``/``cummin`` benutzen nur
    Bars <= i. 1 R ist der Abstand des INITIALEN Stops — bei unbekanntem
    Startstop bleibt R unbekannt, die Schwelle greift dann nie (NaN-Vergleiche
    sind False), statt einen Abstand zu erfinden.

    Break-even heißt hier exakt der Einstiegskurs. Die Kosten des Round-Trips
    stecken bewusst nicht darin — sie gehören in die Positionsgröße (§27,
    ``sizing.py``) und würden hier doppelt zählen.
    """
    risk = abs(entry - seed_stop)
    mfe = (high.cummax() - entry) if d > 0 else (entry - low.cummin())
    reached = mfe >= breakeven_at_r * risk

    breakeven_level = pd.Series(
        np.where(reached.to_numpy(), entry, np.nan), index=candidate.index
    )
    combined = (
        np.fmax(candidate.to_numpy(dtype=float), breakeven_level.to_numpy(dtype=float))
        if d > 0
        else np.fmin(candidate.to_numpy(dtype=float), breakeven_level.to_numpy(dtype=float))
    )
    return pd.Series(combined, index=candidate.index)


# ─── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _as_float(value) -> float:
    """None und nicht konvertierbare Werte werden zu NaN, nicht zu 0.0."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _entry_position(index: pd.Index, entry_idx: int | pd.Timestamp) -> int:
    """
    Position des Einstiegsbars. Ganze Zahlen sind POSITIONEN, alles andere wird
    als Index-Label gelesen — bei einem DatetimeIndex also der Zeitstempel.
    """
    if isinstance(entry_idx, (int, np.integer)) and not isinstance(entry_idx, bool):
        pos = int(entry_idx)
        return pos + len(index) if pos < 0 else pos

    loc = index.get_loc(entry_idx)
    if not isinstance(loc, (int, np.integer)):
        raise ValueError(f"entry_idx {entry_idx!r} ist nicht eindeutig im Index")
    return int(loc)
