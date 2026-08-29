"""
Positionsgröße (Briefing §23, §27).

Die Größe folgt aus dem Risiko, nicht umgekehrt. Nicht "ich kaufe für 200 EUR",
sondern "ich riskiere X EUR, der Stop liegt Y weit weg, also sind es X/Y Stück".
Der Unterschied ist nicht kosmetisch: bei fester Eurogröße trägt jede Position
ein anderes Risiko, je nachdem wie weit ihr Stop zufällig liegt, und die Summe
der Risiken ist unbekannt.

Zwei Dinge, die dieses Modul dem Apex-Audit voraus hat:

  KOSTEN SIND EIN ABLEHNUNGSGRUND (§27, Audit §4). Das echte Startdepot sind
  ~1.000 EUR. Bei 1 EUR Flat je Seite kostet ein Round-Trip mindestens 2 EUR
  plus Spread und Slippage. Wer 5 EUR riskiert, um 2,20 EUR Kosten zu zahlen,
  hat keinen Trade, sondern eine Spende an den Broker — die Kosten fressen die
  Erwartung, bevor die Strategie überhaupt zu Wort kommt. Apex hat 15
  Positionen à 66 EUR vorgesehen und diese Rechnung nie aufgemacht. Hier ist sie
  eine harte Ablehnung, kein Warnhinweis.

  ABLEHNUNG IST EIN ERGEBNIS. Jede Ablehnung trägt ihren Grund als Text und die
  Zahlen, die dazu geführt haben. "Kein Trade" ist der häufige Normalfall, und
  er muss im Nachhinein prüfbar sein.

Reine Funktionen, kein I/O, keine erfundenen Ersatzwerte: unbekannte Eingaben
führen zur Ablehnung, nicht zu einer geschätzten Größe.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from nemi.config import PortfolioConfig, StrategyProfile


@dataclass(frozen=True)
class PositionSize:
    """
    Ergebnis einer Größenberechnung — angenommen oder abgelehnt.

    Bei Ablehnung sind ``shares``, ``notional_eur``, ``risk_eur`` und
    ``risk_pct`` null, ``cost_estimate_eur`` und ``cost_to_risk_ratio``
    beschreiben aber weiterhin den GEPRÜFTEN (hypothetischen) Trade. Sonst wäre
    die Ablehnung nicht nachvollziehbar, und genau diese Nachvollziehbarkeit ist
    der Zweck des Feldes.
    """
    shares: float
    notional_eur: float
    risk_eur: float
    risk_pct: float
    cost_estimate_eur: float
    cost_to_risk_ratio: float
    rejected_reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.rejected_reason is None and self.shares > 0


def round_trip_cost(notional_eur: float, portfolio_cfg: PortfolioConfig) -> float:
    """
    Geschätzte Kosten für Ein- und Ausstieg zusammen.

    Je Seite: Flat-Kommission + anteilige Kommission + halber Spread +
    Slippage. Beide Seiten werden auf dem EINSTIEGS-Volumen gerechnet, weil der
    Ausstiegskurs zum Entscheidungszeitpunkt nicht bekannt ist. Das
    unterschätzt die Kosten eines Gewinners leicht und überschätzt die eines
    Verlierers leicht; eine Schätzung mit erfundenem Ausstiegskurs wäre nicht
    genauer, nur selbstbewusster.
    """
    variable = (
        portfolio_cfg.commission_pct
        + portfolio_cfg.spread_pct
        + portfolio_cfg.slippage_pct
    )
    per_side = portfolio_cfg.commission_flat_eur + notional_eur * variable
    return 2.0 * per_side


def position_size(
    portfolio_value: float,
    entry: float,
    stop: float,
    profile: StrategyProfile,
    portfolio_cfg: PortfolioConfig,
    confidence: float = 1.0,
    regime_multiplier: float = 1.0,
    drawdown_multiplier: float = 1.0,
) -> PositionSize:
    """
    Stückzahl aus Risikobudget und Stopdistanz (§23), gedeckelt und
    kostengeprüft (§27).

    Kette:

        budget  = portfolio_value * risk_per_trade
                  * confidence * regime_multiplier * drawdown_multiplier
        shares  = budget / |entry - stop|
        shares  = min(shares, portfolio_value * max_position_pct / entry)

    Die drei Multiplikatoren sind absichtlich getrennt und multiplikativ. Jeder
    beantwortet eine andere Frage — wie gut ist DIESES Signal (``confidence``,
    §18), wie gut ist der MARKT gerade (``regime_multiplier``, siehe
    ``regime_risk_multiplier``, §13), wie steht das DEPOT da
    (``drawdown_multiplier``, §24) — und jeder darf für sich 0.0 sein und damit
    allein den Trade verhindern. Ein additives Schema oder ein Durchschnitt
    würde ein K.-o.-Kriterium in einen Abschlag verwandeln.

    Die Richtung spielt keine Rolle: gerechnet wird mit ``|entry - stop|``, ein
    Short mit Stop oberhalb ergibt spiegelbildlich dasselbe.

    Deckelung NACH der Risikorechnung: ``max_position_pct`` ist eine
    Konzentrationsgrenze, keine Zielgröße. Greift sie, ist das riskierte
    Kapital KLEINER als das Budget — nie größer.

    Reihenfolge Deckel vor Rundung: erst begrenzen, dann abrunden. Umgekehrt
    könnte die Rundung den Deckel überschreiten.
    """
    portfolio_value = _as_float(portfolio_value)
    entry = _as_float(entry)
    stop = _as_float(stop)

    if not math.isfinite(portfolio_value) or portfolio_value <= 0:
        return _rejected("portfolio value is not a positive number")
    if not math.isfinite(entry) or entry <= 0:
        return _rejected("entry price is not a positive number")
    if not math.isfinite(stop):
        return _rejected("stop is undefined")

    stop_distance = abs(entry - stop)
    if stop_distance <= 0:
        return _rejected("stop distance is zero — no defined risk")

    multipliers = (
        _as_float(confidence),
        _as_float(regime_multiplier),
        _as_float(drawdown_multiplier),
    )
    if any(not math.isfinite(m) for m in multipliers):
        # Unbekannter Multiplikator heißt unbekanntes Risiko. Wie beim
        # UNKNOWN-Regime ist das ein Grund, nicht zu handeln — kein Grund, in
        # normaler Größe zu handeln.
        return _rejected("risk multiplier is undefined")
    if any(m < 0 for m in multipliers):
        return _rejected("risk multiplier is negative")

    risk_budget = portfolio_value * profile.risk_per_trade
    for m in multipliers:
        risk_budget *= m

    if risk_budget <= 0:
        return _rejected("risk budget is zero — a multiplier closed the door")

    shares = risk_budget / stop_distance

    # Konzentrationsdeckel (§23).
    max_shares_by_notional = (portfolio_value * profile.max_position_pct) / entry
    shares = min(shares, max_shares_by_notional)

    if not portfolio_cfg.fractional_shares:
        # Abrunden, niemals auf. Aufrunden würde das Risikobudget still
        # überschreiten, und bei kleinen Depots und teuren Aktien ist genau das
        # der Fall, in dem man es am wenigsten merkt.
        shares = math.floor(shares)
        if shares < 1:
            hypothetical = _cost_view(1.0, entry, stop_distance, portfolio_cfg)
            return _rejected(
                "position rounds down to zero whole shares — "
                "no fractional trading available",
                *hypothetical,
            )

    if shares <= 0:
        return _rejected("computed size is zero")

    notional = shares * entry
    risk_eur = shares * stop_distance
    cost = round_trip_cost(notional, portfolio_cfg)
    cost_ratio = cost / risk_eur

    if cost_ratio > portfolio_cfg.max_cost_to_risk_ratio:
        # §27: Ein Trade, dessen Kosten die Erwartung auffressen, ist kein
        # Trade. Das ist der Grund, warum das 1.000-EUR-Depot wenige,
        # nennenswerte Positionen hält statt vieler kleiner.
        return _rejected(
            f"round-trip cost {cost:.2f} EUR is "
            f"{cost_ratio:.1%} of the {risk_eur:.2f} EUR risked "
            f"(limit {portfolio_cfg.max_cost_to_risk_ratio:.0%})",
            cost,
            cost_ratio,
        )

    return PositionSize(
        shares=float(shares),
        notional_eur=float(notional),
        risk_eur=float(risk_eur),
        risk_pct=float(risk_eur / portfolio_value),
        cost_estimate_eur=float(cost),
        cost_to_risk_ratio=float(cost_ratio),
        rejected_reason=None,
    )


def drawdown_multiplier_from_ladder(
    current_drawdown: float, profile: StrategyProfile
) -> float:
    """
    Risiko-Multiplikator aus dem aktuellen Depot-Drawdown (§24).

    ``profile.drawdown_ladder`` ist eine Folge von (Schwelle, Multiplikator),
    schlechteste Schwelle zuerst; die erste passende gewinnt. Unterhalb der
    flachsten Schwelle bleibt es bei 1.0.

    Auf der kritischen Stufe ist das Ergebnis 0.0: KEINE neuen Positionen. Das
    ist die eigentliche Aufgabe der Leiter. Ein Depot, das 15-28% verloren hat,
    hat entweder Pech gehabt oder die Strategie funktioniert nicht mehr — und
    diese beiden Fälle sind im Moment des Drawdowns nicht unterscheidbar. Klein
    weitermachen kostet wenig, wenn es Pech war; groß weitermachen ist teuer,
    wenn es das andere war.

    ``current_drawdown`` ist ein positiver Anteil (0.12 = 12% unter Hochwasser).
    Das Vorzeichen wird toleriert, damit -0.12 nicht stillschweigend als "kein
    Drawdown" durchrutscht.

    Unbekannter Drawdown (NaN) ergibt 0.0, aus demselben Grund wie ein
    unbekanntes Regime: nicht messen können ist kein Grund, normal zu handeln.

    Eine falsch sortierte Leiter ist ein Konfigurationsfehler und wird laut
    gemeldet — still das falsche Ergebnis zu liefern wäre schlimmer.
    """
    ladder = profile.drawdown_ladder
    thresholds = [t for t, _ in ladder]
    if any(a <= b for a, b in zip(thresholds, thresholds[1:])):
        raise ValueError(
            f"drawdown_ladder of profile {profile.name!r} must be ordered "
            f"worst-first with strictly decreasing thresholds, got {thresholds}"
        )

    dd = abs(_as_float(current_drawdown))
    if math.isnan(dd):
        return 0.0

    for threshold, multiplier in ladder:
        if dd >= threshold:
            return float(multiplier)
    return 1.0


# ─── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _as_float(value) -> float:
    """None und nicht konvertierbare Werte werden zu NaN, nicht zu 0.0."""
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _cost_view(
    shares: float, entry: float, stop_distance: float, cfg: PortfolioConfig
) -> tuple[float, float]:
    """Kosten und Kosten/Risiko für eine hypothetische Größe — nur zur Diagnose."""
    cost = round_trip_cost(shares * entry, cfg)
    risk = shares * stop_distance
    return cost, (cost / risk if risk > 0 else float("inf"))


def _rejected(
    reason: str, cost: float = 0.0, cost_ratio: float = 0.0
) -> PositionSize:
    return PositionSize(
        shares=0.0,
        notional_eur=0.0,
        risk_eur=0.0,
        risk_pct=0.0,
        cost_estimate_eur=cost,
        cost_to_risk_ratio=cost_ratio,
        rejected_reason=reason,
    )
