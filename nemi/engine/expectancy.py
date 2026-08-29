"""
Expected-Value-Engine (Briefing §17).

Die zentrale Größe ist der Erwartungswert, nicht die Trefferquote:

    EV = p_win * avg_win_R - (1 - p_win) * avg_loss_R

Eine Trefferquote von 80% ist wertlos, wenn die 20% Verlierer viermal so groß
sind wie die Gewinner — das ist derselbe Trade wie 20% Trefferquote bei 1:4,
nur mit angenehmerem Kontoauszug zwischendurch. Deshalb liefert dieses Modul
nirgends eine Trefferquote ohne die zugehörigen Ergebnisgrößen zurück.

Drei Regeln, die den gesamten Rest erklären:

  NICHTWISSEN IST EINE ANTWORT. Unterhalb einer Mindeststichprobe gibt
  `expected_value_r` None zurück. Nicht 0.0, nicht den Prior, nicht den
  gemessenen Rohwert — None. Eine Zahl signalisiert Messung, und drei Trades
  sind keine Messung. Genau hier entsteht sonst die selbstbewusste Zahl ohne
  Evidenz, gegen die das ganze System gebaut ist.

  SCHRUMPFUNG STATT ROHWERT. Über der Mindestgrenze wird nicht der naive
  Stichprobenwert gemeldet, sondern ein gegen einen skeptischen Prior
  geschrumpfter. Der Prior sitzt exakt auf der Break-even-Trefferquote des
  beobachteten Auszahlungsverhältnisses, also auf "kein Edge". Wie das genau
  wirkt, steht bei `expected_value_r`.

  KOSTEN SIND TEIL DES ERWARTUNGSWERTS. Bei einem Depot von 1.000 EUR und
  1 EUR Flatfee pro Seite kostet eine 60-EUR-Position rund 0,7R Round-Trip.
  Ein Setup mit +0,5R Roh-EV ist damit ein Verlustgeschäft. `cost_adjusted_ev`
  macht das sichtbar, statt es in die Ausführung zu verschieben.

Reine Funktionen, kein I/O. Alles hier ist gegen historische Trades oder
Konfiguration berechenbar und damit reproduzierbar (§45).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from nemi.config import PortfolioConfig, StrategyProfile

# Spalten, die `estimate_from_trades` im Trade-Journal erwartet.
REQUIRED_TRADE_COLUMNS: tuple[str, ...] = ("setup", "r_multiple")

# Anteil des vom Profil geforderten Edges, den ein reiner Prior annehmen darf.
# Ein Setup ohne jede Historie bekommt die Hälfte dessen zugetraut, was das
# Profil von einem *gemessenen* Setup verlangt. Der Wert ist eine bewusste
# Setzung, keine Messung — deshalb steht er hier sichtbar und nicht im Code.
PRIOR_CONFIDENCE: float = 0.5


# ─── Statistik pro Setup ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class SetupStatistics:
    """
    Realisierte Historie eines Setups. Nur Beobachtung, keine Bewertung.

    `trades` zählt alle Journal-Zeilen des Setups, `sample_size` nur die mit
    einem verwertbaren R-Multiple. Die Differenz ist keine Kleinigkeit: sie
    sagt, wie viele Trades zwar stattfanden, aber nichts zur Schätzung
    beitragen. Diese beiden Zahlen zusammenzufassen würde eine Lücke im
    Journal in Stichprobengröße umdeuten.

    Ein Trade mit exakt 0.0R zählt als Nicht-Gewinner (`losses`) mit
    Verlusthöhe 0. Ihn als Gewinn zu führen hübschte die Trefferquote auf,
    ohne dass ein Cent verdient wurde; ihn ganz herauszurechnen verkleinerte
    den Nenner und täte dasselbe.

    `avg_loss_r` ist ein Betrag, also positiv. `expectancy_r` ist der rohe,
    ungeschrumpfte Mittelwert der R-Multiples — identisch zur EV-Formel, aber
    ausdrücklich die *Messung*, nicht die Schätzung für die Zukunft. Dafür ist
    `expected_value_r` zuständig.
    """
    setup: str
    trades: int
    wins: int
    losses: int
    avg_win_r: float | None
    avg_loss_r: float | None
    expectancy_r: float | None
    sample_size: int

    @property
    def win_rate(self) -> float | None:
        """Beobachtete Trefferquote, oder None wenn nichts Verwertbares vorliegt."""
        if self.sample_size == 0:
            return None
        return self.wins / self.sample_size


def estimate_from_trades(trades: pd.DataFrame) -> dict[str, SetupStatistics]:
    """
    Gruppiert ein Trade-Journal nach Setup und misst je Setup die Historie.

    Erwartet die Spalten `setup` und `r_multiple` (realisiertes R). Fehlen sie,
    ist das ein Fehler im Aufrufer und keine leere Statistik — ein stilles {}
    an dieser Stelle sähe aus wie "noch keine Trades" und wäre die gefährlichere
    Antwort.

    Nicht-numerische oder fehlende R-Multiples werden zu NaN und fallen aus der
    Schätzung heraus, bleiben aber in `trades` sichtbar. Sie durch 0 zu ersetzen
    wäre die Behauptung, der Trade sei glatt aufgegangen.

    Ein leeres Journal ergibt {} — ein legitimes Ergebnis, keine Störung.
    """
    if trades is None:
        raise ValueError("trades ist None — erwartet wird ein DataFrame")

    missing = [c for c in REQUIRED_TRADE_COLUMNS if c not in trades.columns]
    if missing:
        raise ValueError(f"trades fehlen Spalten: {missing}")

    if trades.empty:
        return {}

    out: dict[str, SetupStatistics] = {}
    # sort=True: die Reihenfolge darf nicht davon abhängen, welcher Trade
    # zufällig zuerst im Journal steht (§45).
    for name, group in trades.groupby("setup", sort=True, dropna=True):
        r = pd.to_numeric(group["r_multiple"], errors="coerce")
        usable = r[np.isfinite(r)]

        setup = str(name)
        n_trades = int(len(group))
        n = int(len(usable))

        if n == 0:
            out[setup] = SetupStatistics(
                setup=setup, trades=n_trades, wins=0, losses=0,
                avg_win_r=None, avg_loss_r=None, expectancy_r=None, sample_size=0,
            )
            continue

        is_win = usable > 0.0
        n_wins = int(is_win.sum())
        n_losses = n - n_wins

        out[setup] = SetupStatistics(
            setup=setup,
            trades=n_trades,
            wins=n_wins,
            losses=n_losses,
            avg_win_r=float(usable[is_win].mean()) if n_wins else None,
            # Betrag: die Formel subtrahiert die Verlusthöhe, sie addiert kein
            # negatives Vorzeichen.
            avg_loss_r=float(usable[~is_win].abs().mean()) if n_losses else None,
            expectancy_r=float(usable.mean()),
            sample_size=n,
        )

    return out


# ─── Prior und Schrumpfung ───────────────────────────────────────────────────

@dataclass(frozen=True)
class ExpectancyPrior:
    """
    Der skeptische Prior, gegen den gemessene Historie geschrumpft wird.

    `strength` ist in Pseudo-Trades angegeben: bei strength=20 wiegt der Prior
    genauso schwer wie 20 tatsächlich beobachtete Trades. Bei 20 echten Trades
    zählt die Messung damit zur Hälfte, bei 200 zu rund 91%.

    `neutral_loss_r` ist 1.0, und das ist kein erfundener Wert: R *ist* das
    anfängliche Risiko, ein am Stop geschlossener Trade verliert per Definition
    genau 1R. `neutral_win_r` ist ebenfalls 1.0 und bedeutet 1:1-Auszahlung,
    also kein Vorteil aus der Ergebnisgröße.

    `min_sample_size` ist die Grenze, unterhalb derer gar keine Zahl gemeldet
    wird. 20 ist keine statistisch abgeleitete Schwelle — bei einer
    Trefferquote um 40% liegt das 95%-Intervall auch dort noch bei etwa ±22
    Prozentpunkten. Sie markiert die Grenze, unterhalb derer der Prior das
    Ergebnis vollständig dominieren würde: bei strength=20 käme aus 3 Trades
    eine Zahl heraus, die zu 87% aus der Annahme besteht. Solche Zahlen sollen
    nicht existieren, statt hübsch geschrumpft zu werden.
    """
    strength: float = 20.0
    min_sample_size: int = 20
    neutral_win_r: float = 1.0
    neutral_loss_r: float = 1.0


DEFAULT_PRIOR = ExpectancyPrior()


def breakeven_win_rate(rr_ratio: float) -> float | None:
    """
    Trefferquote, ab der ein Setup mit diesem R:R gerade nichts verliert.

        p * RR - (1 - p) * 1 = 0   ->   p = 1 / (1 + RR)

    Bei R:R = 2 also 1/3. Diese Größe ist der Nullpunkt jeder EV-Betrachtung:
    alles darunter ist ein Verlustgeschäft, egal wie gut sich die Trefferquote
    anfühlt.

    NaN, None oder ein nicht-positives R:R ergeben None — für ein undefiniertes
    Chance-Risiko-Verhältnis existiert keine Break-even-Quote.
    """
    rr = _as_float(rr_ratio)
    if rr is None or rr <= 0.0:
        return None
    return 1.0 / (1.0 + rr)


def _shrink_optimism(
    observed: float, neutral: float, weight: float, higher_is_better: bool
) -> float:
    """
    Schrumpft nur die *günstige* Abweichung vom neutralen Wert.

    Asymmetrisch, und zwar mit Absicht. Ein gemessener Durchschnittsgewinn von
    3R aus wenigen Trades ist vermutlich Glück und wird Richtung 1R gezogen.
    Ein gemessener Durchschnittsverlust von 2R ist dagegen eine schlechte
    Nachricht, und schlechte Nachrichten werden nicht wegdiskutiert: der Wert
    bleibt stehen. Symmetrische Schrumpfung hätte hier einen Trade, der
    regelmäßig durch seinen Stop rutscht, auf dem Papier repariert.
    """
    is_optimistic = observed > neutral if higher_is_better else observed < neutral
    if not is_optimistic:
        return observed
    return neutral + weight * (observed - neutral)


def expected_value_r(
    stats: SetupStatistics, prior: ExpectancyPrior = DEFAULT_PRIOR
) -> float | None:
    """
    Geschätzter Erwartungswert in R — oder None, wenn die Datenlage keine
    Schätzung trägt.

    Warum überhaupt Schrumpfung
    ---------------------------
    Der naive Weg wäre `stats.expectancy_r`. Der meldet nach fünf Gewinnern in
    Folge +2.0R und ist damit exakt das Instrument, mit dem man sich eine
    Strategie schönrechnet. Die Trefferquote ist die volatilste Größe der
    Formel, und sie ist es genau dann am meisten, wenn die Stichprobe klein ist.

    Wie hier geschrumpft wird
    -------------------------
    Beta-Prior auf die Trefferquote, zentriert auf die Break-even-Quote des
    *beobachteten* Auszahlungsverhältnisses:

        p0 = 1 / (1 + avg_win_R / avg_loss_R)
        p  = (wins + p0 * strength) / (sample_size + strength)

    Die Wahl von p0 ist der eigentliche Punkt. Ein Prior auf "50% Trefferquote"
    wäre für ein 1:3-Setup extrem optimistisch, ein Prior auf einen festen Wert
    wie 40% wäre je nach Setup mal zu großzügig, mal zu hart. Break-even
    bedeutet dagegen für jedes Setup dasselbe: "kein Edge, bis das Gegenteil
    gezeigt ist".

    Das hat eine Eigenschaft, die diese Wahl trägt. Weil EV affin in p ist und
    EV(p0) per Konstruktion exakt 0 ergibt, gilt

        EV(p_geschätzt) = lambda * EV(p_beobachtet),  lambda = n / (n + strength)

    Der Prior kann das Ergebnis also nur zur Null hin zusammenziehen — nie das
    Vorzeichen drehen. Aus einem verlierenden Setup wird durch Schrumpfung
    niemals ein gewinnendes, und ein gewinnendes wird nur vorsichtiger
    dargestellt. Ein Prior, der Verluste in Gewinne verwandeln kann, wäre
    schlimmer als gar keiner.

    Zusätzlich werden die Ergebnisgrößen selbst gedämpft, aber nur in die
    optimistische Richtung — siehe `_shrink_optimism`.

    Fehlende Seiten der Historie
    ----------------------------
    Ein Setup ohne beobachtete Verlierer hat keine messbare Verlusthöhe. Dann
    gilt `prior.neutral_loss_r` = 1.0R, was der Definition von R entspricht und
    keine Erfindung ist. Umgekehrt bei einem Setup ohne Gewinner: dort steht
    `prior.neutral_win_r` = 1.0R, also die neutralste denkbare Annahme.

    Unterhalb von `prior.min_sample_size` wird None zurückgegeben.
    """
    if stats.sample_size < prior.min_sample_size:
        return None

    weight = stats.sample_size / (stats.sample_size + prior.strength)

    # Nicht beobachtete Seiten kommen aus dem Prior — und werden dann nicht noch
    # einmal geschrumpft, sie sind ja bereits die neutrale Annahme.
    if stats.wins > 0 and stats.avg_win_r is not None:
        avg_win = _shrink_optimism(
            stats.avg_win_r, prior.neutral_win_r, weight, higher_is_better=True
        )
    else:
        avg_win = prior.neutral_win_r

    if stats.losses > 0 and stats.avg_loss_r is not None:
        avg_loss = _shrink_optimism(
            stats.avg_loss_r, prior.neutral_loss_r, weight, higher_is_better=False
        )
    else:
        avg_loss = prior.neutral_loss_r

    # Ohne positive Verlusthöhe existiert kein Auszahlungsverhältnis und damit
    # keine Break-even-Quote, gegen die geschrumpft werden könnte.
    if not np.isfinite(avg_win) or not np.isfinite(avg_loss) or avg_loss <= 0.0:
        return None

    p0 = 1.0 / (1.0 + avg_win / avg_loss)
    p = (stats.wins + p0 * prior.strength) / (stats.sample_size + prior.strength)

    return float(p * avg_win - (1.0 - p) * avg_loss)


# ─── Kosten ──────────────────────────────────────────────────────────────────

def round_trip_cost_eur(
    entry: float, position_eur: float, portfolio_cfg: PortfolioConfig
) -> float | None:
    """
    Erwartete Round-Trip-Kosten einer Position in EUR.

    Beide Seiten zählen: Kommission, Spread und Slippage fallen beim Öffnen und
    beim Schließen an. Die prozentualen Anteile werden auf das Einstiegsnotional
    gerechnet, weil das Ausstiegsnotional zum Entscheidungszeitpunkt unbekannt
    ist. Für einen Gewinner unterschätzt das die Kosten leicht — die Flatfee,
    die kleine Positionen tatsächlich umbringt, ist davon nicht betroffen.
    """
    px = _as_float(entry)
    notional = _as_float(position_eur)
    if px is None or notional is None or px <= 0.0 or notional <= 0.0:
        return None

    per_side_pct = (
        portfolio_cfg.commission_pct
        + portfolio_cfg.spread_pct
        + portfolio_cfg.slippage_pct
    )
    return float(2.0 * portfolio_cfg.commission_flat_eur + 2.0 * per_side_pct * notional)


def cost_in_r(
    entry: float,
    stop: float,
    portfolio_cfg: PortfolioConfig,
    position_eur: float | None = None,
) -> float | None:
    """
    Round-Trip-Kosten, ausgedrückt in R — also relativ zum riskierten Betrag.

    Das ist die einzige Einheit, in der Kosten mit einem Erwartungswert
    verrechenbar sind. Sie hängt an zwei Größen: der Stopweite (enge Stops
    machen Kosten teuer, weil R klein wird) und der Positionsgröße (kleine
    Positionen machen die Flatfee teuer).

    Ohne `position_eur` wird das gesamte Depot als Notional angenommen. Das ist
    ausdrücklich der *günstigste* denkbare Fall — jede reale Teilposition hat
    eine höhere Kostenquote. Der Default beschönigt also nach oben und ist
    deshalb hier benannt statt versteckt.
    """
    px = _as_float(entry)
    sl = _as_float(stop)
    if px is None or sl is None or px <= 0.0:
        return None

    risk_per_share = abs(px - sl)
    if risk_per_share <= 0.0:
        # Entry gleich Stop: R ist 0, Kosten in R wären eine Division durch
        # Null. Kein Ergebnis ist hier die richtige Antwort.
        return None

    notional = portfolio_cfg.starting_capital_eur if position_eur is None else position_eur
    cost = round_trip_cost_eur(px, notional, portfolio_cfg)
    if cost is None:
        return None

    # risk_eur = shares * risk_per_share, mit shares = notional / entry
    risk_eur = (_as_float(notional) or 0.0) / px * risk_per_share
    if risk_eur <= 0.0:
        return None

    return float(cost / risk_eur)


def cost_adjusted_ev(
    ev_r: float | None,
    entry: float,
    stop: float,
    portfolio_cfg: PortfolioConfig,
    position_eur: float | None = None,
) -> float | None:
    """
    Erwartungswert nach Kosten, in R.

    Bei 1.000 EUR Depot ist das keine Feinkorrektur. Eine 60-EUR-Position mit
    5% Stopweite riskiert 3 EUR; 2 EUR Flatfee plus Spread und Slippage kosten
    rund 2,12 EUR und damit etwa 0,7R. Ein Setup mit +0,5R Roh-EV ist damit ein
    sicheres Verlustgeschäft — und zwar bevor irgendetwas am Markt passiert.
    Genau das soll diese Funktion sichtbar machen, statt es der Ausführung zu
    überlassen.

    Ein unbekannter Erwartungswert (None) bleibt unbekannt. Kosten von einem
    Nichtwissen abzuziehen ergäbe eine Zahl, die so tut, als wüsste sie etwas.
    """
    if ev_r is None:
        return None
    ev = _as_float(ev_r)
    if ev is None:
        return None

    cost = cost_in_r(entry, stop, portfolio_cfg, position_eur)
    if cost is None:
        return None

    return float(ev - cost)


# ─── Prior für Setups ohne Historie ──────────────────────────────────────────

def prior_win_rate(rr_ratio: float, profile: StrategyProfile) -> float | None:
    """
    Angenommene — nicht gemessene — Trefferquote für ein Setup ohne Historie.

    Break-even-Quote plus ein Sicherheitsaufschlag, der aus dem Profil selbst
    folgt statt frei gewählt zu sein:

        margin = PRIOR_CONFIDENCE * min_expected_value_r / (1 + min_rr_ratio)

    Der Bruch ist der Trefferquoten-Vorsprung, den das Profil bei seinem
    schlechtesten noch akzeptierten R:R verlangt — also exakt das, was das
    Profil "Edge" nennt. Der Prior traut einem Setup ohne jede Historie die
    Hälfte davon zu.

    Die Folge ist beabsichtigt: bei R:R am Profilminimum liefert der Prior genau
    das halbe geforderte EV und fällt damit durch die eigene Schwelle des
    Profils. Ein Setup muss sein R:R deutlich über das Minimum heben, um allein
    aus einer Prior-Rechnung handelbar zu werden. Eine reine Chance-Risiko-
    Betrachtung soll keine Handelsfreigabe erzeugen.
    """
    breakeven = breakeven_win_rate(rr_ratio)
    if breakeven is None:
        return None

    margin = _profile_edge_margin(profile)
    return min(1.0, breakeven + margin)


def prior_ev_from_signal(
    row: Any, profile: StrategyProfile
) -> float | None:
    """
    EV-SCHÄTZUNG AUS ANNAHME, NICHT AUS MESSUNG.

    Für ein Setup, das noch keine Historie hat, gibt es nichts zu messen. Was
    bleibt, ist das Chance-Risiko-Verhältnis des Signals und eine bewusst
    konservative Annahme über die Trefferquote (siehe `prior_win_rate`). Das
    Ergebnis darf nie wie eine gemessene Expectancy behandelt werden — dafür
    ist `expected_value_r` da, und die gibt bei dünner Datenlage None zurück.

    Einsetzen der angenommenen Quote in die EV-Formel kürzt sich zu

        EV_prior = margin * (1 + R:R)

    weil der Break-even-Anteil per Definition genau 0 beiträgt. Die gesamte
    Prior-EV besteht also aus dem angenommenen Vorsprung — sichtbar dünn, und
    das ist der ehrliche Zustand.

    Erwartet ein Signal-Row aus `detect_all` (Spalte `rr_ratio`). Fehlt oder
    ist das R:R NaN, kommt None zurück statt einer Ersatzzahl.
    """
    if "rr_ratio" not in _keys(row):
        raise ValueError("row hat keine Spalte 'rr_ratio'")

    rr = _as_float(row["rr_ratio"])
    if rr is None or rr <= 0.0:
        return None

    return float(_profile_edge_margin(profile) * (1.0 + rr))


def _profile_edge_margin(profile: StrategyProfile) -> float:
    """
    Trefferquoten-Vorsprung über Break-even, den ein Prior annehmen darf.

    Abgeleitet aus dem Profil: `min_expected_value_r` ist das EV, das bei
    `min_rr_ratio` erreicht werden muss, und EV = margin * (1 + R:R). Der
    Vorsprung ist damit keine freie Zahl, sondern die Übersetzung der Schwellen,
    die das Profil ohnehin schon setzt.
    """
    return PRIOR_CONFIDENCE * profile.min_expected_value_r / (1.0 + profile.min_rr_ratio)


# ─── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _as_float(value: Any) -> float | None:
    """NaN, None und alles Nicht-Numerische werden zu None — nie zu 0.0."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _keys(row: Any) -> Any:
    """Spaltennamen eines Mappings oder einer pandas-Series."""
    if isinstance(row, pd.Series):
        return row.index
    try:
        return row.keys()
    except AttributeError:
        raise ValueError("row muss ein Mapping oder eine pandas.Series sein") from None
