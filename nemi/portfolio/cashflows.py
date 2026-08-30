"""
Cashflows und Renditemessung (Briefing §28).

Dieses Modul verhindert genau einen Fehler, und der ist teuer genug, um ein
eigenes Modul zu rechtfertigen.

DER APEX-FEHLER (Audit §2.5). Apex hielt den Startwert als Klassenkonstante und
benutzte ihn als dauerhaften Nenner:

    INITIAL_VALUE = 10_000.0
    total_pnl     = total_value - INITIAL_VALUE
    total_pnl_pct = total_pnl / INITIAL_VALUE * 100

Solange nie Geld nachfließt, stimmt das. NEMI sieht monatliche Einzahlungen
(§28) vor — und unter dieser Formel liest sich eine Einzahlung von 500 EUR bei
absolut unveränderten Kursen als +5% Rendite. Nicht als kleiner Messfehler:
als Gewinn, den es nicht gibt. Ein System, das seine eigenen Einzahlungen für
Anlageerfolg hält, kann nicht erkennen, ob es funktioniert — und würde einen
Drawdown durch Nachschießen scheinbar heilen.

Die Trennung braucht zwei Größen, die verschiedene Fragen beantworten:

  ZEITGEWICHTETE RENDITE (TWR) — "Wie gut war die Strategie?"
    Die Reihe wird an jedem Cashflow geschnitten, die Teilrenditen werden
    verkettet. Weil jede Teilperiode auf ihrer eigenen Kapitalbasis rechnet,
    fällt der Betrag der Ein- und Auszahlungen vollständig heraus. Das ist die
    Zahl, an der eine Strategie gemessen und mit dem Benchmark (§5) verglichen
    wird — sie belohnt und bestraft nur, was der Markt und die Entscheidungen
    getan haben, nicht wann Nick Geld überwiesen hat.

  GELDGEWICHTETE RENDITE (MWR / interner Zinsfuß) — "Wie gut ging es DEM GELD?"
    Der Zinssatz, der alle Zahlungsströme auf null abzinst. Hier zählt die
    Höhe jeder Einzahlung mit: wer kurz vor einer guten Phase viel nachlegt,
    hat mehr verdient, auch wenn die Strategie dieselbe war. Das ist die
    ehrliche Antwort auf "wie viel hat mein Depot gebracht", aber die falsche
    Antwort auf "taugt die Strategie".

Beide werden gemeldet, sauber getrennt und nie vermischt. Wo sie auseinander
laufen, liegt es am Timing der Einzahlungen — und das ist eine Information,
keine Ungenauigkeit.

Reine Funktionen auf pandas-Reihen, kein I/O. Unbekannt bleibt NaN: eine Reihe
mit einem einzigen Punkt hat keine Rendite, und 0.0 wäre dafür eine Behauptung.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import pandas as pd

CashflowKind = Literal["deposit", "withdrawal"]

# Grenzen für die Nullstellensuche des internen Zinsfußes. Unter -100% ist eine
# Rendite nicht definiert (mehr als alles kann man nicht verlieren), nach oben
# ist die Grenze großzügig genug für jedes reale Depot.
_IRR_LOW = -0.999_999
_IRR_HIGH = 1_000.0
_IRR_TOLERANCE = 1e-10
_IRR_MAX_ITERATIONS = 200


# ─── Cashflow ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Cashflow:
    """
    Eine externe Ein- oder Auszahlung.

    ``amount_eur`` wird immer als BETRAG geführt, die Richtung steckt
    ausschließlich in ``kind``. Zwei Wahrheiten über dasselbe Vorzeichen sind
    eine Fehlerquelle: irgendwann übergibt jemand -500 mit kind="withdrawal"
    und meint damit dasselbe wie 500, und irgendwo anders wird beides addiert.
    Deshalb wird beim Anlegen normalisiert und ein widersprüchliches Vorzeichen
    abgelehnt statt still umgedeutet.

    ``signed_amount_eur`` ist die einzige Stelle, an der ein Vorzeichen
    entsteht: Einzahlung positiv, Entnahme negativ.

    Unveränderlich: ein nachträglich geänderter Cashflow würde jede früher
    berechnete Rendite ungültig machen, ohne dass es jemand merkt.
    """
    ts: pd.Timestamp
    amount_eur: float
    kind: CashflowKind = "deposit"

    def __post_init__(self) -> None:
        if self.kind not in ("deposit", "withdrawal"):
            raise ValueError(
                f"kind must be 'deposit' or 'withdrawal', got {self.kind!r}"
            )
        amount = float(self.amount_eur)
        if not math.isfinite(amount):
            raise ValueError(f"amount_eur must be a finite number, got {self.amount_eur!r}")
        if amount < 0 and self.kind == "deposit":
            raise ValueError(
                "a negative amount with kind='deposit' is ambiguous — "
                "use kind='withdrawal' with a positive amount"
            )
        if amount == 0:
            raise ValueError("a cashflow of 0 EUR is not a cashflow")

        object.__setattr__(self, "amount_eur", abs(amount))
        object.__setattr__(self, "ts", pd.Timestamp(self.ts))

    @property
    def signed_amount_eur(self) -> float:
        """Einzahlung positiv, Entnahme negativ — aus Sicht des Depots."""
        return self.amount_eur if self.kind == "deposit" else -self.amount_eur


# ─── Ledger ──────────────────────────────────────────────────────────────────

class CashflowLedger:
    """
    Verzeichnis aller externen Zahlungen, nur anhängbar.

    Nur anhängbar, weil ein Cashflow ein Ereignis ist, kein Zustand: er ist
    passiert. Wer ihn nachträglich ändern könnte, könnte auch jede Rendite
    nachträglich ändern, und zwar unbemerkt. Korrekturen sind deshalb neue
    Gegenbuchungen, keine Überschreibungen — dieselbe Logik wie in einer
    Buchhaltung.

    ``flows`` gibt ein nach Zeit sortiertes Tupel zurück, also eine Kopie: der
    Aufrufer kann die interne Liste nicht über den Rückgabewert verändern.
    """

    def __init__(self, flows: Iterable[Cashflow] = ()) -> None:
        self._flows: list[Cashflow] = list(flows)

    # ── Führen ───────────────────────────────────────────────────────────────

    def add(self, flow: Cashflow) -> "CashflowLedger":
        """Zahlung anhängen. Gibt das Ledger zurück, damit Aufrufe kettbar sind."""
        if not isinstance(flow, Cashflow):
            raise TypeError(f"expected a Cashflow, got {type(flow).__name__}")
        self._flows.append(flow)
        return self

    def deposit(self, ts: pd.Timestamp, amount_eur: float) -> "CashflowLedger":
        """Einzahlung verbuchen (§28: monatlicher Sparbeitrag)."""
        return self.add(Cashflow(ts=ts, amount_eur=amount_eur, kind="deposit"))

    def withdraw(self, ts: pd.Timestamp, amount_eur: float) -> "CashflowLedger":
        """Entnahme verbuchen."""
        return self.add(Cashflow(ts=ts, amount_eur=amount_eur, kind="withdrawal"))

    # ── Lesen ────────────────────────────────────────────────────────────────

    @property
    def flows(self) -> tuple[Cashflow, ...]:
        """Alle Zahlungen, nach Zeit sortiert. Kopie, nicht die interne Liste."""
        return tuple(sorted(self._flows, key=lambda f: f.ts))

    def between(
        self, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None
    ) -> tuple[Cashflow, ...]:
        """Zahlungen im halboffenen Fenster (start, end] — Grenzen optional."""
        lo = pd.Timestamp(start) if start is not None else None
        hi = pd.Timestamp(end) if end is not None else None
        return tuple(
            f
            for f in self.flows
            if (lo is None or f.ts > lo) and (hi is None or f.ts <= hi)
        )

    @property
    def total_deposited_eur(self) -> float:
        return float(sum(f.amount_eur for f in self._flows if f.kind == "deposit"))

    @property
    def total_withdrawn_eur(self) -> float:
        return float(sum(f.amount_eur for f in self._flows if f.kind == "withdrawal"))

    @property
    def net_contributed_eur(self) -> float:
        """Einzahlungen minus Entnahmen — das zugeführte Kapital, netto."""
        return float(sum(f.signed_amount_eur for f in self._flows))

    def __len__(self) -> int:
        return len(self._flows)

    def __iter__(self):
        return iter(self.flows)

    def __repr__(self) -> str:
        return (
            f"CashflowLedger({len(self._flows)} flows, "
            f"net {self.net_contributed_eur:+.2f} EUR)"
        )


# ─── Zeitgewichtete Rendite ──────────────────────────────────────────────────

def time_weighted_return(
    equity: pd.Series, flows: Sequence[Cashflow] | CashflowLedger = ()
) -> float:
    """
    Zeitgewichtete Rendite über die gesamte Reihe (§28).

    VERFAHREN. Die Equity-Reihe wird an jedem Cashflow-Zeitpunkt geschnitten.
    Für jede Teilperiode gilt

        r_j = (E_ende - C_ende) / E_start - 1

    wobei ``C_ende`` die Zahlung ist, die am Ende dieser Teilperiode in die
    Equity eingegangen ist. Die Teilrenditen werden verkettet:

        TWR = prod(1 + r_j) - 1

    KONVENTION, und sie ist wichtig: der Wert der Equity-Reihe AM
    Cashflow-Zeitpunkt ENTHÄLT die Zahlung bereits. So sieht eine echte
    Depotkurve aus — am Tag der Einzahlung springt sie um den Betrag nach oben.
    Deshalb wird die Zahlung am Periodenende wieder abgezogen, bevor durch die
    Kapitalbasis am Periodenanfang geteilt wird, und deshalb ist der Wert am
    Schnittpunkt die volle (bereits erhöhte) Basis der nächsten Teilperiode.

    Genau daran hängt der zentrale Fall aus Audit §2.5: Depot 1.000 EUR,
    Einzahlung 500 EUR, Kurse unverändert, Equity danach 1.500 EUR.

        (1500 - 500) / 1000 - 1 = 0.0

    Null Prozent, nicht +50%. Das eingezahlte Kapital ist keine Leistung.

    RANDFÄLLE. Zahlungen am oder vor dem ersten Punkt der Reihe gehören zum
    Startkapital und sind keine Teilperiodengrenze — sonst gäbe es eine Periode
    ohne Anfangswert. Zahlungen nach dem letzten Punkt liegen außerhalb des
    Messfensters. Beides wird übergangen, nicht heimlich mitgerechnet.

    Weniger als zwei Punkte ergeben NaN, nicht 0.0: ohne zweiten Wert gibt es
    keine Periode und damit keine Rendite. Eine Kapitalbasis von null oder
    weniger ergibt ebenfalls NaN — nach einem Totalverlust ist die Folgerendite
    nicht definiert, und jede Zahl dafür wäre erfunden.
    """
    series = _clean_equity(equity)
    if len(series) < 2:
        return float("nan")

    index = series.index
    values = series.to_numpy(dtype=float)

    # Cashflows auf Positionen der Reihe abbilden: eine Zahlung zum Zeitpunkt t
    # wirkt auf den ersten Reihenpunkt bei oder nach t.
    flow_at_position: dict[int, float] = {}
    for flow in _as_flow_sequence(flows):
        position = _position_of(flow.ts, index)
        if position is None:
            continue
        flow_at_position[position] = (
            flow_at_position.get(position, 0.0) + flow.signed_amount_eur
        )

    boundaries = sorted(flow_at_position)
    # Teilperiodengrenzen: Start, jeder Cashflow-Punkt, Ende.
    cuts = [0, *boundaries, len(values) - 1]

    growth = 1.0
    for start, end in zip(cuts, cuts[1:]):
        if end == start:
            continue  # Cashflow direkt am Periodenrand — keine eigene Periode
        base = values[start]
        if not math.isfinite(base) or base <= 0:
            return float("nan")
        end_value = values[end] - flow_at_position.get(end, 0.0)
        growth *= end_value / base

    return float(growth - 1.0)


# ─── Geldgewichtete Rendite ──────────────────────────────────────────────────

def money_weighted_return(
    equity: pd.Series,
    flows: Sequence[Cashflow] | CashflowLedger = (),
    annualised: bool = False,
) -> float:
    """
    Geldgewichtete Rendite (interner Zinsfuß) — bewusst NICHT dasselbe wie
    `time_weighted_return`.

    Gesucht ist das r, für das der Barwert aller Zahlungsströme null ist:

        -E_start + sum(-C_i * (1+r)^-t_i) + E_ende * (1+r)^-1 = 0

    aus Sicht des Anlegers: Startkapital und Einzahlungen sind Abflüsse (er gibt
    Geld hin), Entnahmen und der Schlusswert sind Zuflüsse.

    WOFÜR. Die TWR sagt, wie gut die STRATEGIE war; die MWR sagt, wie gut es DEM
    GELD ergangen ist. Wer im Tief nachlegt, hat eine höhere MWR bei
    unveränderter TWR. Beide Zahlen sind richtig und beantworten verschiedene
    Fragen — sie gegeneinander zu prüfen ist sinnvoll, sie zu vermischen nicht.
    Für den Benchmarkvergleich (§5) gilt ausschließlich die TWR.

    ``annualised=False`` (Standard) liefert die Rendite über den GESAMTEN
    Messzeitraum und ist damit direkt mit der TWR vergleichbar; die Zeitachse
    wird dafür auf [0, 1] normiert. ``annualised=True`` liefert den
    Jahreszinssatz (act/365).

    Gibt es keinen Vorzeichenwechsel in den Zahlungsströmen, existiert kein
    interner Zinsfuß; die Funktion gibt dann NaN zurück, statt eine Nullstelle
    zu erfinden.
    """
    series = _clean_equity(equity)
    if len(series) < 2:
        return float("nan")

    index = series.index
    start_ts, end_ts = index[0], index[-1]
    start_value = float(series.iloc[0])
    end_value = float(series.iloc[-1])
    if not math.isfinite(start_value) or start_value <= 0:
        return float("nan")

    span_seconds = (end_ts - start_ts).total_seconds()
    if span_seconds <= 0:
        return float("nan")
    denominator = 365.0 * 24 * 3600 if annualised else span_seconds

    # (Zeitversatz in Perioden, Zahlung aus Anlegersicht)
    payments: list[tuple[float, float]] = [(0.0, -start_value)]
    for flow in _as_flow_sequence(flows):
        ts = _align_ts(flow.ts, index)
        if ts <= start_ts or ts > end_ts:
            # Vor dem Start gehört die Zahlung zum Startkapital, nach dem Ende
            # liegt sie außerhalb des Messfensters.
            continue
        offset = (ts - start_ts).total_seconds() / denominator
        payments.append((offset, -flow.signed_amount_eur))
    payments.append((span_seconds / denominator, end_value))

    return _irr(payments)


def _irr(payments: Sequence[tuple[float, float]]) -> float:
    """
    Interner Zinsfuß per Bisektion.

    Bisektion statt Newton: sie braucht keine Ableitung, konvergiert garantiert,
    sobald ein Vorzeichenwechsel eingeschlossen ist, und kann nicht in einen
    entfernten Nebenast springen. Bei Zahlungsströmen mit mehreren
    Vorzeichenwechseln ist der interne Zinsfuß ohnehin nicht eindeutig — dann
    ist NaN die ehrlichere Antwort als irgendeine der Lösungen.
    """
    def npv(rate: float) -> float:
        total = 0.0
        for offset, amount in payments:
            total += amount / ((1.0 + rate) ** offset)
        return total

    low, high = _IRR_LOW, _IRR_HIGH
    f_low, f_high = npv(low), npv(high)
    if not (math.isfinite(f_low) and math.isfinite(f_high)):
        return float("nan")
    if f_low == 0.0:
        return low
    if f_high == 0.0:
        return high
    if f_low * f_high > 0:
        return float("nan")

    for _ in range(_IRR_MAX_ITERATIONS):
        mid = (low + high) / 2.0
        f_mid = npv(mid)
        if abs(f_mid) < _IRR_TOLERANCE or (high - low) < _IRR_TOLERANCE:
            return float(mid)
        if f_low * f_mid <= 0:
            high, f_high = mid, f_mid
        else:
            low, f_low = mid, f_mid
    return float((low + high) / 2.0)


# ─── Zerlegung ───────────────────────────────────────────────────────────────

def contributions_vs_performance(
    equity: pd.Series, flows: Sequence[Cashflow] | CashflowLedger = ()
) -> dict[str, float]:
    """
    Zerlegt die Veränderung des Depotwerts in zugeführtes Kapital und
    Anlageleistung (§28).

    Die Identität dahinter ist schlicht und genau deshalb belastbar:

        E_ende - E_start = zugeführtes Kapital + Anlageleistung

    Was nicht eingezahlt wurde, ist verdient; was nicht verdient wurde, ist
    eingezahlt. ``gain_from_contributions`` ist die Nettozuführung im
    Messfenster, ``gain_from_performance`` der Rest — inklusive Gebühren und
    realisierter wie unrealisierter Ergebnisse.

    Rückgabe:
      ``total_contributed``   Nettozuführung (Einzahlungen minus Entnahmen).
      ``total_deposited``     Bruttoeinzahlungen.
      ``total_withdrawn``     Bruttoentnahmen.
      ``gain_from_contributions``  = ``total_contributed``; eigener Name, weil
            genau diese Größe bei Apex als Rendite durchgerutscht ist.
      ``gain_from_performance``    Wertänderung abzüglich Zuführung.
      ``start_equity`` / ``end_equity`` / ``total_change``
      ``time_weighted_return``     Die Zahl, an der die Strategie gemessen wird.
      ``money_weighted_return``    Die Zahl, an der das Geld gemessen wird.
      ``naive_return``             (E_ende - E_start) / E_start — die
            Apex-Formel aus Audit §2.5. Wird ausschließlich zum Vergleich
            mitgeführt: sie zeigt, wie weit eine Einzahlung die Rendite
            verfälscht, und darf nirgends als Ergebnis berichtet werden.

    Zahlungen außerhalb des Messfensters zählen nicht mit — sie haben die
    gemessene Wertänderung nicht verursacht.
    """
    series = _clean_equity(equity)
    if len(series) < 2:
        return {
            "total_contributed": 0.0,
            "total_deposited": 0.0,
            "total_withdrawn": 0.0,
            "gain_from_contributions": 0.0,
            "gain_from_performance": float("nan"),
            "start_equity": float(series.iloc[0]) if len(series) else float("nan"),
            "end_equity": float(series.iloc[-1]) if len(series) else float("nan"),
            "total_change": float("nan"),
            "time_weighted_return": float("nan"),
            "money_weighted_return": float("nan"),
            "naive_return": float("nan"),
        }

    index = series.index
    start_ts, end_ts = index[0], index[-1]
    start_equity = float(series.iloc[0])
    end_equity = float(series.iloc[-1])

    inside = [
        f
        for f in _as_flow_sequence(flows)
        if start_ts < _align_ts(f.ts, index) <= end_ts
    ]
    deposited = float(sum(f.amount_eur for f in inside if f.kind == "deposit"))
    withdrawn = float(sum(f.amount_eur for f in inside if f.kind == "withdrawal"))
    contributed = deposited - withdrawn

    total_change = end_equity - start_equity
    performance = total_change - contributed

    naive = total_change / start_equity if start_equity > 0 else float("nan")

    return {
        "total_contributed": contributed,
        "total_deposited": deposited,
        "total_withdrawn": withdrawn,
        "gain_from_contributions": contributed,
        "gain_from_performance": performance,
        "start_equity": start_equity,
        "end_equity": end_equity,
        "total_change": total_change,
        "time_weighted_return": time_weighted_return(series, inside),
        "money_weighted_return": money_weighted_return(series, inside),
        "naive_return": naive,
    }


# ─── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _as_flow_sequence(
    flows: Sequence[Cashflow] | CashflowLedger | None,
) -> tuple[Cashflow, ...]:
    """Ledger oder Sequenz — hier wird beides zur selben sortierten Folge."""
    if flows is None:
        return ()
    if isinstance(flows, CashflowLedger):
        return flows.flows
    return tuple(sorted(flows, key=lambda f: f.ts))


def _clean_equity(equity: pd.Series) -> pd.Series:
    """
    Reihe nach Zeit sortieren und fehlende Werte entfernen.

    NaN-Werte werden entfernt, nicht interpoliert. Ein interpolierter Depotwert
    ist eine erfundene Beobachtung, und die Rendite über sie hinweg ist damit
    ebenfalls erfunden.
    """
    if not isinstance(equity, pd.Series):
        equity = pd.Series(equity)
    return equity.astype(float).sort_index().dropna()


def _align_ts(ts: pd.Timestamp, index: pd.Index) -> pd.Timestamp:
    """
    Zeitstempel an die Zeitzone der Reihe angleichen.

    Ohne das wirft jeder Vergleich zwischen einem zeitzonenbehafteten Index und
    einem naiven Cashflow-Zeitstempel eine TypeError — und zwar erst tief in der
    Renditerechnung, wo die Ursache am schlechtesten zu sehen ist.
    """
    stamp = pd.Timestamp(ts)
    index_tz = getattr(index, "tz", None)
    if index_tz is not None and stamp.tz is None:
        return stamp.tz_localize(index_tz)
    if index_tz is None and stamp.tz is not None:
        return stamp.tz_localize(None)
    return stamp


def _position_of(ts: pd.Timestamp, index: pd.Index) -> int | None:
    """
    Position des ersten Reihenpunkts bei oder nach ``ts``.

    ``None`` bedeutet: außerhalb des Messfensters. Position 0 ebenfalls — eine
    Zahlung am oder vor dem ersten Punkt gehört zum Startkapital und ist keine
    Teilperiodengrenze, weil es davor keinen Anfangswert gibt.
    """
    stamp = _align_ts(ts, index)
    position = int(index.searchsorted(stamp, side="left"))
    if position <= 0 or position >= len(index):
        return None
    return position
