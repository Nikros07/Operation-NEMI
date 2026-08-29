"""
Mehrschichtige Entscheidungs-Engine (Briefing §16, §18, §19, §20).

    Signal  ->  MARKET_ELIGIBILITY  ->  TECHNICAL_SIGNAL  ->  MULTI_TIMEFRAME
            ->  REGIME  ->  EXPECTED_VALUE  ->  PORTFOLIO_RISK  ->  FINAL
                                                                     |
                                                          Zweitprüfung (§19)

NO TRADE IST DAS STANDARDERGEBNIS
---------------------------------
Nicht der Fehlerfall, nicht die Ausnahme, nicht das Ergebnis eines Problems:
das Normale. Der Audit des Vorgängersystems (docs/AUDIT.md §2.1) beschreibt
vier Pfade, die am Ende eines Scans einen Trade erzwangen — und einen
Stage-2-Bypass, der die gesamte Prüfung übersprang und ein Ergebnis mit
`verdict="INVEST"` fabrizierte. Die gemessene Performance eines Systems, das
handeln MUSS, sagt nichts über die Qualität seiner Signale aus; sie wird von
den erzwungenen Trades bestimmt, nicht von den guten.

Deshalb gibt es in diesem Modul bewusst nicht:

  * keine Funktion, die "den besten verfügbaren Kandidaten" zurückgibt,
  * keine Mindestanzahl an Trades pro Scan, Tag oder Zeitraum,
  * keinen Pfad, der eine Ablehnung nachträglich in eine Annahme umwandelt,
  * keinen Default-Wert, der fehlende Evidenz ersetzt.

`decide_batch` über 200 Kandidaten darf null handelbare Trades liefern. Das
ist kein Zustand, der repariert werden müsste — es ist die Antwort.

WARUM SCHICHTEN STATT EINER FORMEL
----------------------------------
Ein einzelner Gesamtscore lässt sich immer irgendwo kompensieren: ein
hervorragender Momentum-Wert kann einen unmöglichen Erwartungswert
überstimmen, wenn beide in dieselbe Summe fallen. Schichten sind
Vetorechte statt Stimmen. Jede Schicht prüft eine eigenständige Frage, jede
darf allein ablehnen, und keine kann von einer anderen überstimmt werden.

Beim ersten Fehlschlag wird abgebrochen. Die bis dahin geprüften Schichten
bleiben vollständig im Ergebnis erhalten (§45): eine Ablehnung, die nicht
sagt, woran es lag, ist so wenig nachvollziehbar wie ein LLM-Verdikt.

REPRODUZIERBARKEIT
------------------
Alles hier ist deterministisch und rein: gleiche Eingaben, gleiche
Entscheidung — beliebig oft. Schwellen kommen aus dem `StrategyProfile`,
nicht aus dem Code. `Decision` und `LayerResult` sind eingefroren, damit
kein späterer Codepfad ein NO_TRADE in ein TRADE umschreiben kann.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from nemi.config import StrategyProfile
from nemi.engine.regime import TrendRegime, VolRegime, regime_risk_multiplier
from nemi.engine.scanner import band_for
from nemi.engine.timeframes import confluence_score

# ─── Konstanten ──────────────────────────────────────────────────────────────
#
# Alles hier ist Hypothese, nicht Messung. Die drei Schwellen, die eine
# Entscheidung tatsächlich tragen — min_score, min_expected_value_r,
# min_rr_ratio — stehen bewusst NICHT hier, sondern im Profil, damit ein
# Parameter-Sweep sie verändern kann, ohne Code anzufassen.

# Felder, ohne die ein Signal kein Signal ist.
REQUIRED_SIGNAL_FIELDS: tuple[str, ...] = (
    "symbol", "setup", "direction", "entry", "stop", "target",
)

# Zeitebenen-Konfluenz gegen die Handelsrichtung: ab diesem Betrag gilt der
# Widerspruch als echt und nicht als Rauschen. `confluence_score` liefert einen
# Mittelwert in [-1, 1]; 0.5 verlangt, dass die Mehrheit der verfügbaren Ebenen
# klar dagegen steht.
MTF_CONFLICT_THRESHOLD: float = 0.5

# Zweitprüfung: relative Toleranz zwischen gemeldetem und aus Entry/Stop/Target
# nachgerechnetem R:R. Darüber hinaus widersprechen sich die Zahlen im Signal
# selbst, und dann stimmt eine von beiden nicht.
RR_TOLERANCE: float = 0.05

# Zweitprüfung: plausible Stopweite, gemessen in ATR. Ein Stop unter 0.25 ATR
# liegt im normalen Bar-Rauschen und wird ausgestoppt, bevor die These
# überhaupt getestet wurde. Über 6 ATR ist der Stop kein Stop mehr, sondern
# eine Hoffnung — und das R, auf dem die gesamte EV-Rechnung beruht, wird
# bedeutungslos.
MIN_STOP_ATR: float = 0.25
WIDE_STOP_ATR: float = 4.0
MAX_STOP_ATR: float = 6.0

# Zweitprüfung: Stopweite relativ zum Einstiegspreis. Ein Stop 50 % unter
# Entry ist bei liquiden Aktien kein Risikomanagement.
MAX_STOP_FRACTION: float = 0.50

# Vertrauensabschlag je Schicht, die mangels Daten nicht geprüft werden konnte.
# "Nicht geprüft" ist nicht "bestanden": eine Schicht ohne Datengrundlage darf
# nicht dieselbe Konfidenz erzeugen wie eine bestandene Prüfung.
UNCHECKED_LAYER_PENALTY: float = 0.15

# Vertrauensabschlag je Vorbehalt der Zweitprüfung, mit Untergrenze.
CONCERN_PENALTY: float = 0.25
MIN_CONCERN_FACTOR: float = 0.25


# ─── Schichten ───────────────────────────────────────────────────────────────

class Layer(str, Enum):
    """
    Die Prüfschichten in Auswertungsreihenfolge.

    Die Reihenfolge ist nicht kosmetisch. Billige, strukturelle Prüfungen
    kommen zuerst, damit ein kaputtes Signal gar nicht erst bewertet wird, und
    die teuerste Frage — passt der Trade ins Portfolio — zuletzt.
    """
    MARKET_ELIGIBILITY = "MARKET_ELIGIBILITY"
    TECHNICAL_SIGNAL = "TECHNICAL_SIGNAL"
    MULTI_TIMEFRAME = "MULTI_TIMEFRAME"
    REGIME = "REGIME"
    EXPECTED_VALUE = "EXPECTED_VALUE"
    PORTFOLIO_RISK = "PORTFOLIO_RISK"
    FINAL = "FINAL"


@dataclass(frozen=True)
class LayerResult:
    """
    Ergebnis einer einzelnen Schicht.

    `reason` ist bei einer Ablehnung nie leer — eine Ablehnung ohne Begründung
    ist für den Menschen, der sie später liest, dasselbe wie gar keine
    Entscheidung (§45). `detail` trägt die Zahlen, gegen die geprüft wurde,
    damit die Prüfung ohne erneuten Lauf nachvollziehbar bleibt.

    Der Schlüssel `evaluated: False` in `detail` bedeutet: diese Schicht hatte
    keine Datengrundlage und hat deshalb nichts geprüft. Sie blockiert nicht,
    senkt aber die Konfidenz — siehe `UNCHECKED_LAYER_PENALTY`.
    """
    layer: Layer
    passed: bool
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Decision:
    """
    Vollständig nachvollziehbare Entscheidung zu genau einem Signal (§45).

    Eingefroren, und zwar aus einem inhaltlichen Grund: das Vorgängersystem
    konnte ein Ergebnis nach der Prüfung noch verändern. Ein `Decision`-Objekt
    lässt sich nach seiner Erzeugung nicht mehr umschreiben; wer ein anderes
    Urteil will, muss `evaluate` mit anderen Eingaben erneut aufrufen.

    verdict
        "TRADE"     — handelbar. Nur dieser Wert ist handelbar.
        "NO_TRADE"  — abgelehnt.
        "WATCH"     — abgelehnt, aber beobachtenswert: der Kandidat war
                      strukturell in Ordnung und ist ausschließlich an der
                      Score-Schwelle des Profils gescheitert, ohne in das
                      NO_TRADE-Band zu fallen. WATCH ist eine
                      Protokollkategorie, KEINE Vorstufe zu einem Trade. Es
                      gibt keinen Mechanismus, der WATCH in TRADE überführt.

    `layers` enthält alle bis zum Abbruch geprüften Schichten, in
    Auswertungsreihenfolge — auch bei früher Ablehnung. `rejected_at` nennt die
    Schicht, an der abgebrochen wurde, und ist bei einem TRADE None.

    `confidence` ist die Konviktion in den Trade, in [0, 1]. Bei allem, was
    kein TRADE ist, ist sie 0.0: es gibt keinen Trade, in den man Vertrauen
    haben könnte, und eine Zahl über null wäre eine Einladung, die Ablehnung
    doch noch zu überstimmen.
    """
    verdict: str
    symbol: str | None
    setup: str | None
    direction: int | None
    score: float | None
    band: str | None
    expected_value_r: float | None
    layers: list[LayerResult]
    rejected_at: Layer | None
    reasoning: str
    confidence: float

    @property
    def is_tradeable(self) -> bool:
        """Nur "TRADE" ist handelbar. WATCH und NO_TRADE sind es nicht."""
        return self.verdict == "TRADE"

    def layer_result(self, layer: Layer) -> LayerResult | None:
        """Ergebnis einer bestimmten Schicht, oder None wenn nicht geprüft."""
        for result in self.layers:
            if result.layer is layer:
                return result
        return None

    def __str__(self) -> str:
        return _headline(self)


# ─── Schichtprüfungen ────────────────────────────────────────────────────────
#
# Jede gibt ein LayerResult zurück und wirft nicht. Eine Exception mitten in
# der Kette würde eine Entscheidung ohne Protokoll hinterlassen.

def _check_market_eligibility(row: Any) -> LayerResult:
    """
    Schicht 1: Darf in diesem Instrument überhaupt gehandelt werden, und ist
    das Signal in sich schlüssig?

    Geprüft wird die Struktur, nicht die Qualität: sind alle Felder da, ist die
    Richtung definiert, sind die Preise endlich und positiv, liegt der Stop auf
    der richtigen Seite, ist das Risiko je Stück überhaupt größer als null.

    Ein Signal, dessen eigene Zahlen sich widersprechen, ist kein schwaches
    Signal — es ist keins. Die Bewertung darf gar nicht erst beginnen, denn
    jede Kennzahl danach (R:R, EV, Positionsgröße) teilt durch dieses Risiko.

    Führt das Signal eine Spalte `tradeable` aus dem Datenqualitäts-Gate
    (§47), wird sie respektiert. Fehlt sie, wird sie nicht erfunden.
    """
    missing = [f for f in REQUIRED_SIGNAL_FIELDS if _field(row, f) is None]
    if missing:
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            f"Signal unvollständig, fehlende Felder: {', '.join(missing)}",
            {"missing": missing},
        )

    flag = _field(row, "tradeable")
    if flag is not None and not bool(flag):
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            "Datenqualitäts-Gate hat das Symbol als nicht handelbar markiert",
            {"tradeable": False},
        )

    direction = _as_float(_field(row, "direction"))
    if direction not in (1.0, -1.0):
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            f"Richtung ist weder long noch short: {_field(row, 'direction')!r}",
            {"direction": _field(row, "direction")},
        )

    entry = _as_float(_field(row, "entry"))
    stop = _as_float(_field(row, "stop"))
    target = _as_float(_field(row, "target"))
    if entry is None or stop is None or target is None:
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            "Entry, Stop oder Target ist kein endlicher Preis",
            {"entry": entry, "stop": stop, "target": target},
        )
    if entry <= 0.0:
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            f"Einstiegspreis ist nicht positiv: {entry}",
            {"entry": entry},
        )

    risk = abs(entry - stop)
    detail = {
        "entry": entry, "stop": stop, "target": target,
        "direction": int(direction), "risk_per_share": risk,
    }
    if risk <= 0.0:
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            "Stop liegt auf dem Einstiegspreis — das Risiko je Stück ist null, "
            "R ist damit undefiniert",
            detail,
        )
    if (entry - stop) * direction <= 0.0:
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            "Stop liegt auf der falschen Seite des Einstiegs",
            detail,
        )
    if (target - entry) * direction <= 0.0:
        return LayerResult(
            Layer.MARKET_ELIGIBILITY, False,
            "Target liegt entgegen der Handelsrichtung",
            detail,
        )

    return LayerResult(
        Layer.MARKET_ELIGIBILITY, True,
        "Signal strukturell vollständig und handelbar", detail,
    )


def _check_technical_signal(row: Any, profile: StrategyProfile) -> LayerResult:
    """
    Schicht 2: Trägt das Setup selbst — Score und Chance-Risiko-Verhältnis?

    Beide Schwellen kommen aus dem Profil. Dieselbe Zeile ist für das
    aggressive Profil ein Kandidat und für das konservative keiner, ohne dass
    hier irgendetwas verzweigt (§4).

    Ein fehlender Score wird abgelehnt und nicht durch 0 oder einen Mittelwert
    ersetzt. `composite_score` liefert bewusst NaN, wenn eine Komponente fehlt;
    diese Vorsicht hier zu unterlaufen wäre der teuerste Fehler des Moduls.

    Das R:R sitzt in dieser Schicht, weil es eine Eigenschaft des Setups ist —
    reine Geometrie aus Entry, Stop und Target, ohne jede Annahme über
    Trefferquoten. Was daraus an Erwartungswert folgt, entscheidet Schicht 5.
    """
    score = _as_float(_field(row, "score"))
    if score is None:
        return LayerResult(
            Layer.TECHNICAL_SIGNAL, False,
            "Kein Score vorhanden — ein fehlender Score ist kein Score von 0",
            {"score": None, "failed": "score"},
        )

    band = _field(row, "band") or band_for(score)
    detail = {
        "score": score, "band": band,
        "min_score": profile.min_score, "profile": profile.name,
    }

    if score < profile.min_score:
        return LayerResult(
            Layer.TECHNICAL_SIGNAL, False,
            f"Score {score:.1f} unter der Profilschwelle {profile.min_score:.1f} "
            f"({profile.name}), Band {band}",
            {**detail, "failed": "score"},
        )

    rr = _as_float(_field(row, "rr_ratio"))
    if rr is None:
        return LayerResult(
            Layer.TECHNICAL_SIGNAL, False,
            "Kein Chance-Risiko-Verhältnis im Signal",
            {**detail, "rr_ratio": None, "failed": "rr_ratio"},
        )

    detail = {**detail, "rr_ratio": rr, "min_rr_ratio": profile.min_rr_ratio}
    if rr < profile.min_rr_ratio:
        return LayerResult(
            Layer.TECHNICAL_SIGNAL, False,
            f"Chance-Risiko-Verhältnis {rr:.2f} unter der Profilschwelle "
            f"{profile.min_rr_ratio:.2f} ({profile.name})",
            {**detail, "failed": "rr_ratio"},
        )

    return LayerResult(
        Layer.TECHNICAL_SIGNAL, True,
        f"Score {score:.1f} ({band}) und R:R {rr:.2f} erfüllen das Profil "
        f"{profile.name}",
        detail,
    )


def _check_multi_timeframe(row: Any, direction: float) -> LayerResult:
    """
    Schicht 3: Widersprechen höhere Zeitebenen der Handelsrichtung?

    Geprüft wird ausschließlich der WIDERSPRUCH, nicht die Zustimmung. Eine
    Konfluenz zu verlangen würde die Zeitebenen zu einem zweiten Score machen,
    den man gegen die anderen aufrechnen kann; ein Veto bei klarem Widerspruch
    kann dagegen nichts kompensieren.

    Liegen keine höheren Zeitebenen vor — der Regelfall bei einem
    Ein-Zeitebenen-Scan —, wird nichts erfunden. Die Schicht meldet
    `evaluated: False`, blockiert nicht und senkt die Konfidenz. Ungeprüft ist
    nicht bestanden, aber es ist auch kein Widerspruch.
    """
    confluence = confluence_score(row) if isinstance(row, (pd.Series, dict)) else None

    if confluence is None:
        return LayerResult(
            Layer.MULTI_TIMEFRAME, True,
            "Keine höheren Zeitebenen verfügbar — nicht geprüft, nicht bestätigt",
            {"evaluated": False, "confluence": None},
        )

    aligned = confluence * direction
    detail = {
        "evaluated": True, "confluence": round(float(confluence), 4),
        "aligned": round(float(aligned), 4), "threshold": MTF_CONFLICT_THRESHOLD,
    }

    if aligned <= -MTF_CONFLICT_THRESHOLD:
        return LayerResult(
            Layer.MULTI_TIMEFRAME, False,
            f"Höhere Zeitebenen stehen klar gegen die Handelsrichtung "
            f"(Konfluenz {confluence:+.2f})",
            detail,
        )

    return LayerResult(
        Layer.MULTI_TIMEFRAME, True,
        f"Kein Widerspruch der höheren Zeitebenen (Konfluenz {confluence:+.2f})",
        detail,
    )


def _check_regime(row: Any, multiplier: float | None) -> LayerResult:
    """
    Schicht 4: Erlaubt das Marktregime diesen Trade überhaupt?

    Zwei unabhängige Gründe für ein Veto:

      * der Multiplikator ist null oder kleiner. `regime_risk_multiplier` gibt
        genau dann 0.0 zurück, wenn das Regime unklassifizierbar ist oder der
        Drawdown-Zustand jedes Risiko verbietet. Ein Multiplikator von 0
        bedeutet "kein Risiko erlaubt", und keine Positionsgröße von null zu
        eröffnen ist kein Trade;
      * das Signal selbst trägt ein UNCERTAIN-Regime. Diese Prüfung ist
        absichtlich redundant zum Multiplikator: der Multiplikator kommt vom
        Aufrufer und kann optimistisch gesetzt sein, das Label kommt aus den
        Daten. Wenn beide sich widersprechen, gewinnt das Label.
    """
    trend = _field(row, "regime")
    vol = _field(row, "vol_regime")
    detail: dict[str, Any] = {"regime": trend, "vol_regime": vol}

    if trend == TrendRegime.UNKNOWN.value or vol == VolRegime.UNKNOWN.value:
        return LayerResult(
            Layer.REGIME, False,
            "Regime ist nicht klassifizierbar — ein unbekannter Markt ist ein "
            "Grund, nicht zu handeln, kein Grund, normal zu handeln",
            detail,
        )

    value = _as_float(multiplier)
    detail["multiplier"] = value
    if value is None:
        return LayerResult(
            Layer.REGIME, False,
            "Kein Regime-Risikomultiplikator vorhanden",
            detail,
        )
    if value <= 0.0:
        return LayerResult(
            Layer.REGIME, False,
            f"Regime erlaubt kein Risiko (Multiplikator {value:.2f})",
            detail,
        )

    return LayerResult(
        Layer.REGIME, True,
        f"Regime {trend} / {vol} erlaubt {value:.2f}× des Profilrisikos",
        detail,
    )


def _check_expected_value(
    ev_estimate: float | None, profile: StrategyProfile
) -> LayerResult:
    """
    Schicht 5: Ist ein positiver Erwartungswert belegt — nicht vermutet?

    Das ist die Schicht, die dem Vorgängersystem vollständig fehlte (AUDIT §4,
    Briefing §17). Sie hat drei Ausgänge, und der wichtigste ist der mittlere:

      * kein Erwartungswert vorhanden (None) -> ABLEHNUNG. Nicht 0.0, nicht der
        Prior, nicht "vorläufig annehmen". `expected_value_r` gibt unterhalb
        einer Mindeststichprobe bewusst None zurück; diese Vorsicht hier in
        eine Zahl umzudeuten würde ihren gesamten Zweck aufheben;
      * Erwartungswert unter der Profilschwelle -> Ablehnung;
      * darüber -> bestanden.

    Ein hoher Score rettet einen negativen Erwartungswert nicht. Genau dafür
    sind es getrennte Schichten und keine gemeinsame Summe: der Score misst,
    wie gut das Setup aussieht, der Erwartungswert, ob es sich rechnet.
    """
    detail: dict[str, Any] = {
        "expected_value_r": None,
        "min_expected_value_r": profile.min_expected_value_r,
        "profile": profile.name,
    }

    if ev_estimate is None:
        return LayerResult(
            Layer.EXPECTED_VALUE, False,
            "Kein Erwartungswert vorhanden — ohne belegte Erwartung wird nicht "
            "gehandelt, und ein Ersatzwert wäre eine Erfindung",
            detail,
        )

    ev = _as_float(ev_estimate)
    if ev is None:
        return LayerResult(
            Layer.EXPECTED_VALUE, False,
            f"Erwartungswert ist keine endliche Zahl: {ev_estimate!r}",
            detail,
        )

    detail["expected_value_r"] = ev
    if ev < profile.min_expected_value_r:
        qualifier = "negativ" if ev < 0.0 else "zu niedrig"
        return LayerResult(
            Layer.EXPECTED_VALUE, False,
            f"Erwartungswert {ev:+.3f}R ist {qualifier} — verlangt sind "
            f"{profile.min_expected_value_r:+.3f}R ({profile.name})",
            detail,
        )

    return LayerResult(
        Layer.EXPECTED_VALUE, True,
        f"Erwartungswert {ev:+.3f}R erfüllt die Profilschwelle "
        f"{profile.min_expected_value_r:+.3f}R",
        detail,
    )


def _check_portfolio_risk(row: Any, portfolio_check: Callable[[Any], Any] | None) -> LayerResult:
    """
    Schicht 6: Passt der Trade in das bestehende Portfolio (§25)?

    Korrelation, Sektorkonzentration, freie Slots und Cash-Quote gehören in die
    Portfolio-Schicht und nicht hierher — diese Engine kennt den Depotzustand
    nicht und erfindet ihn auch nicht. Übergibt der Aufrufer keine Prüfung,
    meldet die Schicht `evaluated: False`: sie blockiert nicht, bestätigt aber
    auch nichts, und die Konfidenz sinkt entsprechend.

    Die Rückgabe der Prüffunktion darf ein `LayerResult`, ein `bool` oder ein
    `(bool, reason)`-Tupel sein. Wirft sie, ist das eine Ablehnung und kein
    stiller Durchgang: eine fehlgeschlagene Portfolio-Prüfung als "bestanden"
    zu behandeln wäre exakt die Bypass-Mechanik aus AUDIT §2.1.
    """
    if portfolio_check is None:
        return LayerResult(
            Layer.PORTFOLIO_RISK, True,
            "Keine Portfolio-Prüfung übergeben — nicht geprüft, nicht bestätigt",
            {"evaluated": False},
        )

    try:
        outcome = portfolio_check(row)
    except Exception as exc:  # noqa: BLE001 — Fehler ist Ablehnung, nie Durchgang
        return LayerResult(
            Layer.PORTFOLIO_RISK, False,
            f"Portfolio-Prüfung fehlgeschlagen: {exc}",
            {"evaluated": True, "error": str(exc)},
        )

    if isinstance(outcome, LayerResult):
        return LayerResult(
            Layer.PORTFOLIO_RISK, outcome.passed,
            outcome.reason or _portfolio_default_reason(outcome.passed),
            {"evaluated": True, **outcome.detail},
        )

    if isinstance(outcome, tuple) and len(outcome) == 2:
        passed, reason = bool(outcome[0]), str(outcome[1])
        return LayerResult(
            Layer.PORTFOLIO_RISK, passed,
            reason or _portfolio_default_reason(passed),
            {"evaluated": True},
        )

    passed = bool(outcome)
    return LayerResult(
        Layer.PORTFOLIO_RISK, passed, _portfolio_default_reason(passed),
        {"evaluated": True},
    )


def _portfolio_default_reason(passed: bool) -> str:
    return (
        "Portfolio-Prüfung bestanden" if passed
        else "Portfolio-Prüfung abgelehnt (kein Grund angegeben)"
    )


# ─── Unabhängige Zweitprüfung (§19) ──────────────────────────────────────────

# Die einzigen Felder, die die Zweitprüfung lesen darf. Score, Band und alle
# `score_*`-Komponenten fehlen hier absichtlich: sie sind das Ergebnis der
# Erstprüfung, und eine Zweitprüfung, die sie verwendet, prüft nichts.
#
# `rr_ratio` steht drin, aber in einer anderen Rolle als überall sonst — es ist
# hier die BEHAUPTUNG, die gegen die Geometrie aus Entry, Stop und Target
# geprüft wird, nicht eine Eingabe, auf die man sich stützt.
INDEPENDENT_INPUTS: frozenset[str] = frozenset({
    "symbol", "setup", "direction", "entry", "stop", "target",
    "rr_ratio", "atr", "regime", "vol_regime",
})


def _raw(row: Any, name: str) -> Any:
    """
    Rohzugriff für die Zweitprüfung, hart begrenzt auf `INDEPENDENT_INPUTS`.

    Die Grenze ist ausführbar und nicht bloß dokumentiert: wer hier später den
    Score liest, bekommt keinen stillen Rückschritt zur Scheinprüfung, sondern
    einen ValueError und einen roten Test.
    """
    if name not in INDEPENDENT_INPUTS:
        raise ValueError(
            f"'{name}' ist für die Zweitprüfung gesperrt. Sie darf nur Rohdaten "
            f"lesen — Score, Band und Score-Komponenten stammen aus der "
            f"Erstprüfung, und eine Zweitprüfung, die sie verwendet, ist keine."
        )
    return _field(row, name)


def independent_validation(signal_row: Any, primary: Decision) -> LayerResult:
    """
    Zweite, UNABHÄNGIGE Prüfung der Primärentscheidung (Briefing §19).

    Warum Unabhängigkeit hier der ganze Punkt ist
    ---------------------------------------------
    Das Vorgängersystem hatte formal eine Zweitprüfung: "Dante", ein
    Advocatus Diaboli, der nach dem Verdikt lief und es nicht kippen konnte
    (AUDIT §4, §19). Eine Prüfung ohne Vetorecht ist Theater. Ebenso wertlos
    ist eine Prüfung MIT Vetorecht, die dieselbe Rechnung noch einmal anstellt:
    wer den Composite Score erneut mit dem Schwellwert vergleicht, bekommt
    garantiert dasselbe Ergebnis und hat trotzdem nichts erfahren. Zwei
    Messungen desselben Instruments sind keine zwei Messungen.

    Deshalb zwei Eigenschaften, die diese Funktion tragen:

      1. SIE HAT EIN VETO. `evaluate` ruft sie IN der Schicht FINAL auf, nicht
         danach. Ein Widerspruch führt zu NO_TRADE mit `rejected_at=FINAL`.
      2. SIE SIEHT DEN SCORE NICHT. Der Zugriff läuft über `_raw`, das nur
         `INDEPENDENT_INPUTS` durchlässt. Score, Band und alle
         Score-Komponenten sind gesperrt — nicht per Konvention, sondern per
         ValueError.

    Was sie stattdessen prüft, sind rohe, direkt nachrechenbare Tatsachen:

      * das gemeldete R:R gegen das aus Entry, Stop und Target nachgerechnete.
        Weichen sie ab, widerspricht sich das Signal in sich selbst;
      * Stop und Target auf der richtigen Seite des Einstiegs;
      * die Stopweite gegen ATR und gegen den Einstiegspreis — zu eng heißt
        Ausstoppen durch Rauschen, zu weit heißt, das R der gesamten
        EV-Rechnung ist bedeutungslos;
      * der Setup-Name gegen die Richtung. `..._long` mit direction -1 ist eine
        vertauschte Zeile, und die fällt sonst niemandem auf;
      * die Richtung gegen die Regime-Richtung;
      * Symbol, Setup und Richtung gegen die Primärentscheidung — eine
        Entscheidung, die von einer anderen Zeile spricht als das Signal, ist
        ein Buchhaltungsfehler mit Kapitalfolgen.

    Harte Widersprüche führen zu `passed=False` und damit zu NO_TRADE.
    Weichere Bedenken landen in `detail["concerns"]`, lassen den Trade zu und
    senken die Konfidenz deutlich (siehe `CONCERN_PENALTY`).
    """
    failures: list[str] = []
    concerns: list[str] = []

    symbol = _raw(signal_row, "symbol")
    setup = _raw(signal_row, "setup")
    direction = _as_float(_raw(signal_row, "direction"))
    entry = _as_float(_raw(signal_row, "entry"))
    stop = _as_float(_raw(signal_row, "stop"))
    target = _as_float(_raw(signal_row, "target"))
    atr = _as_float(_raw(signal_row, "atr"))
    claimed_rr = _as_float(_raw(signal_row, "rr_ratio"))
    trend = _raw(signal_row, "regime")
    vol = _raw(signal_row, "vol_regime")

    detail: dict[str, Any] = {
        "claimed_rr": claimed_rr,
        "recomputed_rr": None,
        "stop_atr": None,
        "stop_fraction": None,
        "failures": failures,
        "concerns": concerns,
    }

    if direction not in (1.0, -1.0) or entry is None or stop is None or target is None:
        failures.append(
            "Rohwerte unvollständig oder Richtung ungültig — nicht nachrechenbar"
        )
        return _validation_result(detail, failures, concerns)

    # ── Geometrie, komplett neu berechnet ────────────────────────────────────
    risk = abs(entry - stop)
    reward = abs(target - entry)

    if risk <= 0.0:
        failures.append("Risiko je Stück ist null — R undefiniert")
        return _validation_result(detail, failures, concerns)

    recomputed_rr = reward / risk
    detail["recomputed_rr"] = round(recomputed_rr, 6)

    if (entry - stop) * direction <= 0.0:
        failures.append("Stop liegt auf der falschen Seite des Einstiegs")
    if (target - entry) * direction <= 0.0:
        failures.append("Target liegt entgegen der Handelsrichtung")

    if claimed_rr is None:
        concerns.append("kein gemeldetes R:R zum Abgleich")
    elif abs(claimed_rr - recomputed_rr) > RR_TOLERANCE * max(recomputed_rr, 1e-9):
        failures.append(
            f"gemeldetes R:R {claimed_rr:.2f} widerspricht der Geometrie "
            f"({recomputed_rr:.2f} aus Entry/Stop/Target)"
        )

    # ── Stopweite ────────────────────────────────────────────────────────────
    if atr is not None and atr > 0.0:
        stop_atr = risk / atr
        detail["stop_atr"] = round(stop_atr, 6)
        if stop_atr < MIN_STOP_ATR:
            failures.append(
                f"Stop unplausibel eng ({stop_atr:.2f} ATR) — er liegt im "
                f"normalen Bar-Rauschen"
            )
        elif stop_atr > MAX_STOP_ATR:
            failures.append(
                f"Stop unplausibel weit ({stop_atr:.2f} ATR) — das R der "
                f"EV-Rechnung wäre bedeutungslos"
            )
        elif stop_atr > WIDE_STOP_ATR:
            concerns.append(f"weiter Stop ({stop_atr:.2f} ATR)")
    else:
        concerns.append("keine ATR im Signal — Stopweite nicht prüfbar")

    stop_fraction = risk / entry if entry > 0.0 else None
    if stop_fraction is not None:
        detail["stop_fraction"] = round(stop_fraction, 6)
        if stop_fraction > MAX_STOP_FRACTION:
            failures.append(
                f"Stop {stop_fraction:.0%} vom Einstiegspreis entfernt — das ist "
                f"kein Risikomanagement"
            )

    # ── Benennung gegen Richtung ─────────────────────────────────────────────
    name = str(setup).lower() if setup is not None else ""
    if name.endswith("long") and direction < 0:
        failures.append(f"Setup '{setup}' ist long benannt, Richtung ist short")
    if (name.endswith("short") or name.endswith("down")) and direction > 0:
        failures.append(f"Setup '{setup}' ist short benannt, Richtung ist long")

    # ── Regime ───────────────────────────────────────────────────────────────
    if trend == TrendRegime.UNKNOWN.value or vol == VolRegime.UNKNOWN.value:
        failures.append("Regime ist nicht klassifizierbar")
    elif trend == TrendRegime.UP.value and direction < 0:
        concerns.append("Short gegen ein Aufwärtsregime")
    elif trend == TrendRegime.DOWN.value and direction > 0:
        concerns.append("Long gegen ein Abwärtsregime")
    if vol == VolRegime.HIGH.value:
        concerns.append("hohe Volatilität — Ausführung und Stop sind unsicherer")

    # ── Abgleich mit der Primärentscheidung ──────────────────────────────────
    if primary.symbol != symbol:
        failures.append(
            f"Entscheidung spricht von '{primary.symbol}', Signal von '{symbol}'"
        )
    if primary.setup != setup:
        failures.append(
            f"Entscheidung spricht von Setup '{primary.setup}', Signal von '{setup}'"
        )
    if primary.direction is not None and float(primary.direction) != direction:
        failures.append(
            f"Entscheidung ist {_direction_word(primary.direction)}, Signal ist "
            f"{_direction_word(direction)}"
        )

    return _validation_result(detail, failures, concerns)


def _validation_result(
    detail: dict[str, Any], failures: list[str], concerns: list[str]
) -> LayerResult:
    if failures:
        return LayerResult(
            Layer.FINAL, False,
            "Zweitprüfung widerspricht: " + "; ".join(failures),
            detail,
        )
    if concerns:
        return LayerResult(
            Layer.FINAL, True,
            "Zweitprüfung bestätigt mit Vorbehalt: " + "; ".join(concerns),
            detail,
        )
    return LayerResult(
        Layer.FINAL, True,
        "Zweitprüfung bestätigt die Primärentscheidung aus Rohdaten",
        detail,
    )


# ─── Hauptpfad ───────────────────────────────────────────────────────────────

def evaluate(
    signal_row: Any,
    profile: StrategyProfile,
    ev_estimate: float | None = None,
    regime_multiplier: float = 1.0,
    portfolio_check: Callable[[Any], Any] | None = None,
) -> Decision:
    """
    Bewertet genau ein Signal Schicht für Schicht.

    Beim ersten Fehlschlag wird abgebrochen; die bereits geprüften Schichten
    bleiben vollständig erhalten, `rejected_at` nennt die Schicht, und das
    Ergebnis ist NO_TRADE (oder WATCH, siehe `Decision`). Es gibt keinen Zweig,
    der eine gescheiterte Schicht überspringt, kompensiert oder nachträglich
    überstimmt.

    `ev_estimate` ist bewusst ein Parameter und wird hier nicht geschätzt: der
    Erwartungswert hängt am Trade-Journal, das diese Engine nicht kennt. Wird
    er nicht übergeben, ist er unbekannt, und unbekannt heißt Ablehnung — nicht
    "vorläufig 0.0". Woher er stammt (`expected_value_r` aus gemessener
    Historie oder `prior_ev_from_signal` als offen deklarierte Annahme),
    entscheidet der Aufrufer.

    `regime_multiplier` ist ebenfalls Aufrufersache. Der Default 1.0 ist
    neutral und nicht optimistisch: er beeinflusst kein Veto, denn ein
    UNCERTAIN-Regime im Signal blockiert unabhängig davon.

    Ein NO_TRADE ist der erwartete Normalfall.
    """
    layers: list[LayerResult] = []
    symbol, setup, direction, score, band = _snapshot(signal_row)

    # ── Schicht 1: Marktzugang und strukturelle Integrität ───────────────────
    eligibility = _check_market_eligibility(signal_row)
    layers.append(eligibility)
    if not eligibility.passed:
        return _rejected(layers, eligibility, symbol, setup, direction, score, band)

    direction = int(eligibility.detail["direction"])

    # ── Schicht 2: technisches Signal ────────────────────────────────────────
    technical = _check_technical_signal(signal_row, profile)
    layers.append(technical)
    score = technical.detail.get("score", score)
    band = technical.detail.get("band", band)
    if not technical.passed:
        return _rejected(layers, technical, symbol, setup, direction, score, band)

    # ── Schicht 3: höhere Zeitebenen ─────────────────────────────────────────
    mtf = _check_multi_timeframe(signal_row, float(direction))
    layers.append(mtf)
    if not mtf.passed:
        return _rejected(layers, mtf, symbol, setup, direction, score, band)

    # ── Schicht 4: Regime ────────────────────────────────────────────────────
    regime = _check_regime(signal_row, regime_multiplier)
    layers.append(regime)
    if not regime.passed:
        return _rejected(layers, regime, symbol, setup, direction, score, band)

    # ── Schicht 5: Erwartungswert ────────────────────────────────────────────
    expectancy = _check_expected_value(ev_estimate, profile)
    layers.append(expectancy)
    ev = expectancy.detail.get("expected_value_r")
    if not expectancy.passed:
        return _rejected(layers, expectancy, symbol, setup, direction, score, band, ev)

    # ── Schicht 6: Portfoliorisiko ───────────────────────────────────────────
    portfolio = _check_portfolio_risk(signal_row, portfolio_check)
    layers.append(portfolio)
    if not portfolio.passed:
        return _rejected(layers, portfolio, symbol, setup, direction, score, band, ev)

    # ── Schicht 7: Zweitprüfung mit Vetorecht ────────────────────────────────
    #
    # Die vorläufige Entscheidung existiert nur, damit die Zweitprüfung etwas
    # zum Widersprechen hat. Sie wird nirgends zurückgegeben und kann deshalb
    # auch nicht versehentlich als Ergebnis durchrutschen.
    provisional = Decision(
        verdict="TRADE", symbol=symbol, setup=setup, direction=direction,
        score=score, band=band, expected_value_r=ev, layers=list(layers),
        rejected_at=None, reasoning="vorläufig — Zweitprüfung ausstehend",
        confidence=0.0,
    )
    final = independent_validation(signal_row, provisional)
    layers.append(final)
    if not final.passed:
        return _rejected(layers, final, symbol, setup, direction, score, band, ev)

    concerns = final.detail.get("concerns", [])
    confidence = _confidence(
        score, ev, profile, _as_float(regime_multiplier), layers, concerns
    )
    reasoning = (
        f"TRADE {symbol} {_direction_word(direction)} über {setup}: "
        f"Score {score:.1f} ({band}), R:R "
        f"{technical.detail.get('rr_ratio', float('nan')):.2f}, "
        f"Erwartungswert {ev:+.3f}R, Regime-Multiplikator "
        f"{_as_float(regime_multiplier):.2f}. "
        f"{final.reason}. Konfidenz {confidence:.2f}."
    )

    return Decision(
        verdict="TRADE", symbol=symbol, setup=setup, direction=direction,
        score=score, band=band, expected_value_r=ev, layers=layers,
        rejected_at=None, reasoning=reasoning, confidence=confidence,
    )


def _rejected(
    layers: list[LayerResult],
    failed: LayerResult,
    symbol: str | None,
    setup: str | None,
    direction: int | None,
    score: float | None,
    band: str | None,
    ev: float | None = None,
) -> Decision:
    """
    Baut die Ablehnung. Der einzige Ausgang neben einem bestandenen TRADE.

    Die Unterscheidung zwischen NO_TRADE und WATCH ist rein protokollarisch:
    WATCH markiert einen strukturell intakten Kandidaten, der ausschließlich an
    der Score-Schwelle des Profils gescheitert ist und dabei nicht ins
    NO_TRADE-Band der Skala fällt. Beide sind Ablehnungen, beide sind nicht
    handelbar, und es existiert kein Weg von WATCH nach TRADE.
    """
    verdict = "NO_TRADE"
    if (
        failed.layer is Layer.TECHNICAL_SIGNAL
        and failed.detail.get("failed") == "score"
        and score is not None
        and band_for(score) != "NO_TRADE"
    ):
        verdict = "WATCH"

    reasoning = f"{verdict}: abgelehnt in Schicht {failed.layer.value} — {failed.reason}"

    return Decision(
        verdict=verdict, symbol=symbol, setup=setup, direction=direction,
        score=score, band=band, expected_value_r=ev, layers=layers,
        rejected_at=failed.layer, reasoning=reasoning,
        # Kein Trade, also keine Konviktion in einen Trade. Eine Zahl über null
        # wäre eine Einladung, die Ablehnung doch noch aufzuwiegen.
        confidence=0.0,
    )


def _confidence(
    score: float | None,
    ev: float | None,
    profile: StrategyProfile,
    regime_multiplier: float | None,
    layers: list[LayerResult],
    concerns: list[str],
) -> float:
    """
    Konviktion in [0, 1], multiplikativ aus voneinander unabhängigen Gründen.

    Multiplikativ und nicht additiv, aus demselben Grund, aus dem die Prüfung
    geschichtet ist: bei einer Summe hebt ein exzellenter Score einen
    grenzwertigen Erwartungswert auf. Beim Produkt zieht jeder schwache Faktor
    das Ergebnis herunter, und genau das soll er.

    Der EV-Faktor erreicht bei genau der Profilschwelle 0.5 und bei ihrem
    Doppelten 1.0 — ein Trade, der die Hürde eben so nimmt, ist eben so
    überzeugend.

    Nicht geprüfte Schichten und Vorbehalte der Zweitprüfung senken die
    Konfidenz, statt ignoriert zu werden.
    """
    score_factor = _clamp((score or 0.0) / 100.0)

    threshold = profile.min_expected_value_r
    ev_value = ev if ev is not None else 0.0
    if threshold > 0.0:
        ev_factor = _clamp(ev_value / (2.0 * threshold))
    else:
        ev_factor = 1.0 if ev_value > 0.0 else 0.0

    regime_factor = _clamp(regime_multiplier if regime_multiplier is not None else 0.0)

    unchecked = sum(1 for r in layers if r.detail.get("evaluated") is False)
    unchecked_factor = (1.0 - UNCHECKED_LAYER_PENALTY) ** unchecked

    concern_factor = max(MIN_CONCERN_FACTOR, 1.0 - CONCERN_PENALTY * len(concerns))

    product = (
        score_factor * ev_factor * regime_factor * unchecked_factor * concern_factor
    )
    return round(float(product), 4)


# ─── Stapelverarbeitung ──────────────────────────────────────────────────────

def decide_batch(
    candidates: pd.DataFrame,
    profile: StrategyProfile,
    ev_estimates: Mapping[str, float | None] | Callable[[Any], float | None] | None = None,
    regime_multipliers: Callable[[Any], float] | float | None = None,
    portfolio_check: Callable[[Any], Any] | None = None,
) -> list[Decision]:
    """
    Bewertet jede Kandidatenzeile einzeln und gibt ALLE Entscheidungen zurück.

    Zurückgegeben wird das vollständige Protokoll, nicht die Auswahl: auch jede
    Ablehnung mit ihren Schichten (§45). Handelbar ist ausschließlich, was
    `verdict == "TRADE"` trägt — dafür gibt es `tradeable`. Eine leere Liste
    handelbarer Trades ist ein normales Ergebnis und ausdrücklich kein Anlass,
    irgendetwas zu lockern oder auf einen "besten Verfügbaren" auszuweichen.

    `ev_estimates`
        None      -> der Erwartungswert ist für jede Zeile unbekannt, und jede
                     Zeile wird an Schicht EXPECTED_VALUE abgelehnt. Das ist
                     der ehrliche Zustand eines Systems ohne Trade-Historie:
                     ohne belegte Erwartung wird nicht gehandelt.
        Mapping   -> Setup-Name -> EV in R. Ein fehlender Schlüssel bedeutet
                     unbekannt, nicht null.
        Callable  -> bekommt die Zeile und gibt EV oder None zurück.

    `regime_multipliers`
        None      -> wird je Zeile aus ihren eigenen Regime-Labels über
                     `regime_risk_multiplier` abgeleitet, inklusive
                     Handelsrichtung. Fehlen die Labels, ist das Regime
                     unbekannt und der Multiplikator 0 — die Zeile wird
                     abgelehnt.
        Zahl      -> für alle Zeilen identisch.
        Callable  -> bekommt die Zeile und gibt den Multiplikator zurück.
    """
    if candidates is None or len(candidates) == 0:
        return []

    decisions: list[Decision] = []
    for _, row in candidates.iterrows():
        decisions.append(
            evaluate(
                row,
                profile,
                ev_estimate=_resolve_ev(ev_estimates, row),
                regime_multiplier=_resolve_multiplier(regime_multipliers, row),
                portfolio_check=portfolio_check,
            )
        )
    return decisions


def tradeable(decisions: list[Decision]) -> list[Decision]:
    """
    Filtert auf die tatsächlich handelbaren Entscheidungen.

    Bewusst ein reiner Filter ohne Sortierung, ohne Kappung und ohne
    Mindestanzahl. Eine leere Rückgabe ist ein gültiges Ergebnis; es gibt keine
    Variante dieser Funktion, die "wenigstens einen" liefert.
    """
    return [d for d in decisions if d.verdict == "TRADE"]


def _resolve_ev(source: Any, row: Any) -> float | None:
    """Unbekannt bleibt unbekannt — nirgends wird auf 0.0 ausgewichen."""
    if source is None:
        return None
    if callable(source):
        return source(row)
    if isinstance(source, Mapping):
        setup = _field(row, "setup")
        return source.get(setup) if setup is not None else None
    return _as_float(source)


def _resolve_multiplier(source: Any, row: Any) -> float:
    """Ohne verwertbare Regime-Labels ist der Multiplikator 0, nicht 1."""
    if source is None:
        trend = _field(row, "regime") or TrendRegime.UNKNOWN.value
        vol = _field(row, "vol_regime") or VolRegime.UNKNOWN.value
        direction = _as_float(_field(row, "direction")) or 1.0
        return regime_risk_multiplier(str(trend), str(vol), int(direction))
    if callable(source):
        return source(row)
    return _as_float(source) or 0.0


# ─── Darstellung ─────────────────────────────────────────────────────────────

def explain(decision: Decision) -> str:
    """
    Lesbare Begründung, Schicht für Schicht.

    Für den Menschen, der später fragt, warum an einem bestimmten Tag nicht
    gehandelt wurde (§41, §45). Deshalb erscheinen auch bestandene Schichten:
    "abgelehnt in Schicht 5" ist nur dann eine Information, wenn sichtbar ist,
    dass die Schichten 1 bis 4 bestanden wurden.
    """
    lines = [_headline(decision)]

    for result in decision.layers:
        mark = "PASS" if result.passed else "FAIL"
        if result.detail.get("evaluated") is False:
            mark = "SKIP"
        lines.append(f"  [{mark}] {result.layer.value}: {result.reason}")

    if decision.rejected_at is not None:
        lines.append(f"  -> Abbruch in Schicht {decision.rejected_at.value}")
        remaining = [
            layer.value for layer in Layer
            if decision.layer_result(layer) is None
        ]
        if remaining:
            lines.append(f"  -> Nicht mehr geprüft: {', '.join(remaining)}")

    lines.append(f"  -> {decision.reasoning}")
    return "\n".join(lines)


def _headline(decision: Decision) -> str:
    score = "n/a" if decision.score is None else f"{decision.score:.1f}"
    ev = (
        "n/a" if decision.expected_value_r is None
        else f"{decision.expected_value_r:+.3f}R"
    )
    return (
        f"{decision.verdict:<8} {decision.symbol or '?':<6} "
        f"{_direction_word(decision.direction):<5} {decision.setup or '?':<22} "
        f"Score={score} Band={decision.band or 'n/a'} EV={ev} "
        f"Konfidenz={decision.confidence:.2f}"
    )


# ─── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _snapshot(row: Any) -> tuple[str | None, str | None, int | None, float | None, str | None]:
    """
    Beschreibende Felder für das Entscheidungsobjekt, defensiv gelesen.

    Wird VOR der ersten Schicht aufgerufen, damit auch eine Entscheidung, die
    an Schicht 1 scheitert, benennt, worüber sie spricht.
    """
    symbol = _field(row, "symbol")
    setup = _field(row, "setup")
    direction = _as_float(_field(row, "direction"))
    score = _as_float(_field(row, "score"))
    band = _field(row, "band")
    if band is None and score is not None:
        band = band_for(score)
    return (
        str(symbol) if symbol is not None else None,
        str(setup) if setup is not None else None,
        int(direction) if direction in (1.0, -1.0) else None,
        score,
        str(band) if band is not None else None,
    )


def _field(row: Any, name: str) -> Any:
    """
    Spaltenzugriff für pandas-Series und Mappings. Fehlend ergibt None.

    NaN wird ebenfalls zu None: ein NaN, das als Wert weitergereicht wird,
    überlebt Vergleiche stillschweigend als False und erzeugt genau die Art von
    lautlosem Durchrutschen, die dieses Modul verhindern soll.
    """
    if row is None:
        return None
    try:
        value = row.get(name)
    except AttributeError:
        raise ValueError(
            "signal_row muss ein Mapping oder eine pandas.Series sein"
        ) from None
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _as_float(value: Any) -> float | None:
    """NaN, None und alles Nicht-Numerische werden zu None — nie zu 0.0."""
    if value is None or isinstance(value, str):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _direction_word(direction: Any) -> str:
    value = _as_float(direction)
    if value is None:
        return "?"
    return "LONG" if value > 0 else "SHORT"
