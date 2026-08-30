"""
Portfolioebene: Zustand, Korrelation, Eröffnungsentscheidung (Briefing §24-§26).

Dieses Modul beantwortet eine einzige Frage: *Darf diese Position überhaupt ins
Depot?* Nicht "ist das ein guter Trade" — das haben Setup-Erkennung, Score und
Erwartungswert vorher entschieden. Hier zählt nur noch, was der Trade mit dem
GESAMTEN Depot macht.

Briefing §25 ist an dieser Stelle unmissverständlich: Portfoliorisiko überstimmt
Einzeltrade-Begeisterung. Ein Setup mit Score 95 wird abgelehnt, wenn das Depot
danach fünfmal dieselbe Wette wäre. Genau das war der Apex-Fehler (Audit §4,
Zeile §25): fünfzehn Slots mit Mega-Cap-Tech sind eine Wette, nicht fünfzehn.

Drei Entwurfsentscheidungen tragen alles Weitere:

  DER ZUSTAND IST UNVERÄNDERLICH (Audit §2.4).
    Apex verlor Trades durch nicht-atomares Lesen-Ändern-Schreiben auf einem
    gemeinsamen Portfolio-Dict: `get_portfolio()` -> Dict mutieren ->
    `update_portfolio()`, gleichzeitig aus vier Coroutinen. Ein Kauf, der mitten
    im Monitor-Loop landete, wurde beim Zurückschreiben stillschweigend
    gelöscht — ohne Fehlermeldung, ohne Spur.

    Die Ursache ist nicht "es fehlt ein Lock", sondern "es gibt einen Zustand,
    den man ändern kann". `PortfolioState` ist deshalb ein frozen dataclass:
    jede Zustandsänderung liefert eine NEUE Instanz, die alte bleibt exakt wie
    sie war. Ein verlorener Trade wird damit vom stillen Datenverlust zu einer
    sichtbaren Entscheidung — wer eine veraltete Instanz weiterreicht, bekommt
    einen veralteten, aber in sich stimmigen Zustand, keinen halb
    überschriebenen. Das Zusammenführen zweier Übergänge passiert dann bewusst
    an einer Stelle (beim Aufrufer), statt zufällig an vier Stellen.

    Auch das Positions-Mapping ist schreibgeschützt (`MappingProxyType` über
    einer defensiven Kopie). Sonst wäre `state.positions["AAPL"] = ...` eine
    Mutation, die das eingefrorene dataclass klaglos zulässt.

  EQUITY UND DRAWDOWN WERDEN ABGELEITET, NICHT GESPEICHERT.
    Ein gespeicherter Drawdown ist ein Wert, der gegenüber Kasse und Positionen
    driften kann — dieselbe Klasse von Inkonsistenz wie oben, nur langsamer.
    `equity` folgt aus Kasse plus bewerteten Positionen, `drawdown` aus
    `equity` und `peak_equity`. Beide sind damit per Konstruktion stimmig.

  UNBEKANNT IST NICHT NULL.
    Fehlt der Kurs einer gehaltenen Position, verweigert `mark_to_market` die
    Bewertung, statt den alten Kurs fortzuschreiben. Ist eine Korrelation
    unbekannt (zu wenig Überlappung, keine Daten im Archiv), gilt der Kandidat
    als korreliert. Beides folgt derselben Regel wie in `risk/sizing.py`: nicht
    messen können ist kein Grund, normal zu handeln.

Reine Funktionen und reine Zustandsübergänge, kein I/O — mit einer Ausnahme:
`correlation_matrix` liest Bars. Der `as_of`-Parameter wird dort ungefiltert an
`load_bars` durchgereicht; ohne ihn würde die Korrelationsprüfung eines
Backtests Kurse aus der Zukunft sehen (§33).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Iterable, Mapping

import pandas as pd

from nemi.config import PortfolioConfig, StrategyProfile, Timeframe
from nemi.risk.sizing import drawdown_multiplier_from_ladder, round_trip_cost

if TYPE_CHECKING:  # pragma: no cover - nur für Typprüfer
    from nemi.data.store import BarStore

# Positionen ohne hinterlegte Branche landen hier, statt aus der
# Sektorauswertung zu verschwinden. Wegzulassen, was man nicht zuordnen kann,
# würde die Konzentration systematisch zu niedrig ausweisen.
UNKNOWN_SECTOR = "unknown"

# Mindestzahl gemeinsamer Renditebeobachtungen, ab der eine Korrelation als
# gemessen gilt; darunter ist sie NaN. Drei gemeinsame Tage ergeben rechnerisch
# eine Korrelation von 0.98 — das ist keine Messung, das ist Zufall mit
# Nachkommastellen.
MIN_CORRELATION_OVERLAP = 20


# ─── Position ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Position:
    """
    Eine offene Position, wie sie tatsächlich eröffnet wurde.

    Unveränderlich aus demselben Grund wie `PortfolioState`: ein nachträglich
    veränderter Einstandskurs macht jede spätere Auswertung unbrauchbar und
    hinterlässt keine Spur. Ein nachgezogener Stop ist deshalb kein
    Feld-Update, sondern eine neue Instanz (`with_stop`).

    ``direction``  +1 long, -1 short.
    ``shares``     Stückzahl, immer positiv; die Richtung steckt in ``direction``.
    ``r_risk_eur`` Der bei Eröffnung riskierte Betrag (1R). Wird aus Stückzahl
                   und Stopdistanz abgeleitet, wenn nicht angegeben — das ist
                   die Definition von R, kein Schätzwert.
    """
    symbol: str
    direction: int
    shares: float
    entry: float
    entry_ts: pd.Timestamp
    stop: float
    target: float | None = None
    sector: str | None = None
    r_risk_eur: float | None = None

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError(
                f"direction must be +1 (long) or -1 (short), got {self.direction!r}"
            )
        if not math.isfinite(self.shares) or self.shares <= 0:
            raise ValueError(f"shares must be a positive number, got {self.shares!r}")
        if not math.isfinite(self.entry) or self.entry <= 0:
            raise ValueError(f"entry must be a positive price, got {self.entry!r}")

        object.__setattr__(self, "entry_ts", pd.Timestamp(self.entry_ts))

        if self.r_risk_eur is None:
            object.__setattr__(
                self, "r_risk_eur", float(self.shares * abs(self.entry - self.stop))
            )

    @property
    def notional_eur(self) -> float:
        """Einstandsvolumen, immer positiv — auch beim Short."""
        return float(self.shares * self.entry)

    def value_at(self, price: float) -> float:
        """
        Vorzeichenbehafteter Depotwertbeitrag zum Kurs ``price``.

        Long: +Stück*Kurs. Short: -Stück*Kurs — die Verbindlichkeit wächst,
        wenn der Kurs steigt. Zusammen mit der Kassenbuchung bei Eröffnung
        (beim Short fließt der Erlös zu) ergibt das dieselbe Gewinnrechnung wie
        beim Long, nur gespiegelt.
        """
        return float(self.direction * self.shares * price)

    def exposure_at(self, price: float) -> float:
        """Bruttoexposure — Betrag, ohne Richtung."""
        return abs(float(self.shares * price))

    def with_stop(self, stop: float) -> "Position":
        """Neue Instanz mit nachgezogenem Stop; 1R bleibt der Wert bei Eröffnung."""
        return replace(self, stop=float(stop), r_risk_eur=self.r_risk_eur)


# ─── Zustand ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PortfolioState:
    """
    Der vollständige Depotzustand zu einem Zeitpunkt — unveränderlich.

    WARUM UNVERÄNDERLICH (Audit §2.4): Apex hielt das Depot als veränderbares
    Dict und schrieb es aus vier nebenläufigen Coroutinen im Muster
    Lesen-Ändern-Schreiben zurück. `monitor_positions` las den Zustand INNERHALB
    seiner Schleife erneut und schrieb am Ende ein aus einem veralteten
    Schnappschuss gebautes Positions-Dict — ein zwischenzeitlicher Kauf war
    danach spurlos verschwunden. Kein Fehler, kein Log, nur eine Position
    weniger.

    Ein Lock hätte dieses eine Symptom behandelt. Unveränderlichkeit entfernt
    die Ursache: es gibt keinen Zustand, den zwei Aufrufer gemeinsam verändern
    könnten. Jeder Übergang (`open_position`, `close_position`, `with_cash`,
    `mark_to_market`) gibt eine NEUE Instanz zurück; die alte bleibt exakt wie
    sie war und kann gefahrlos weitergereicht, geloggt oder verglichen werden.
    Zwei gleichzeitige Übergänge auf derselben Ausgangsinstanz führen nicht zu
    einem halb überschriebenen Depot, sondern zu zwei vollständigen Zuständen,
    von denen der Aufrufer genau einen behält — eine sichtbare Entscheidung
    statt eines stillen Datenverlusts.

    Felder:
      ``cash_eur``     Barbestand.
      ``positions``    Symbol -> Position, schreibgeschützt.
      ``marks``        Symbol -> zuletzt bekannter Kurs. Fehlt ein Eintrag,
                       gilt der Einstandskurs als letzte bekannte Bewertung —
                       das sind Anschaffungskosten, kein erfundener Kurs.
      ``peak_equity``  Höchststand der Equity (Hochwassermarke). ``None`` beim
                       Anlegen heißt "noch kein Hochstand", nicht "null".

    Abgeleitet, damit es nicht driften kann:
      ``equity``       Kasse + bewertete Positionen.
      ``drawdown``     Abstand zur Hochwassermarke, als positiver Anteil.
    """
    cash_eur: float
    positions: Mapping[str, Position] = field(default_factory=dict)
    marks: Mapping[str, float] = field(default_factory=dict)
    peak_equity: float | None = None

    def __post_init__(self) -> None:
        # Defensive Kopie UND Schreibschutz. Die Kopie trennt uns vom Dict des
        # Aufrufers (der es sonst nachträglich noch ändern könnte), der
        # Schreibschutz verhindert, dass jemand am eingefrorenen dataclass
        # vorbei in das Mapping schreibt.
        object.__setattr__(self, "positions", MappingProxyType(dict(self.positions)))
        object.__setattr__(self, "marks", MappingProxyType(dict(self.marks)))
        object.__setattr__(self, "cash_eur", float(self.cash_eur))

        peak = self.peak_equity
        equity = self.equity
        object.__setattr__(
            self,
            "peak_equity",
            float(equity if peak is None else max(float(peak), equity)),
        )

    # ── Bewertung ────────────────────────────────────────────────────────────

    def mark_of(self, symbol: str) -> float:
        """
        Letzter bekannter Kurs. Ohne Eintrag in ``marks`` der Einstandskurs: die
        Position wird dann zu Anschaffungskosten geführt. Das ist eine bekannte,
        konservative Bewertung — nicht dieselbe Sorte Annahme wie ein
        fortgeschriebener Fremdkurs.
        """
        if symbol in self.marks:
            return float(self.marks[symbol])
        position = self.positions.get(symbol)
        if position is None:
            raise KeyError(f"unknown symbol {symbol!r} — neither held nor marked")
        return float(position.entry)

    @property
    def market_value_eur(self) -> float:
        """Vorzeichenbehafteter Wert aller Positionen (Shorts negativ)."""
        return float(
            sum(p.value_at(self.mark_of(s)) for s, p in self.positions.items())
        )

    @property
    def gross_exposure_eur(self) -> float:
        """Summe der Beträge — die Größe, an der Konzentration gemessen wird."""
        return float(
            sum(p.exposure_at(self.mark_of(s)) for s, p in self.positions.items())
        )

    @property
    def equity(self) -> float:
        """Depotwert = Kasse + bewertete Positionen."""
        return float(self.cash_eur + self.market_value_eur)

    @property
    def drawdown(self) -> float:
        """
        Abstand zur Hochwassermarke als positiver Anteil (0.12 = 12% darunter).

        Bei nicht positiver Hochwassermarke ist der Drawdown nicht definiert;
        gemeldet wird 0.0 statt einer Division durch null. Ein Depot ohne je
        positiven Wert hat kein Kapital verloren — es hatte keines.
        """
        peak = float(self.peak_equity or 0.0)
        if peak <= 0:
            return 0.0
        return max(0.0, (peak - self.equity) / peak)

    def weight_of(self, symbol: str) -> float:
        """Bruttogewicht einer Position am Depotwert."""
        equity = self.equity
        if equity <= 0 or not math.isfinite(equity):
            return float("nan")
        position = self.positions.get(symbol)
        if position is None:
            return 0.0
        return position.exposure_at(self.mark_of(symbol)) / equity

    # ── Zustandsübergänge — jeder gibt eine NEUE Instanz zurück ──────────────

    def open_position(
        self, position: Position, fees_eur: float = 0.0
    ) -> "PortfolioState":
        """
        Position aufnehmen. Die alte Instanz bleibt unberührt.

        Kassenbuchung: ``-direction * shares * entry``. Beim Long fließt Geld ab,
        beim Short fließt der Erlös zu — die Gegenposition steckt dann im
        negativen Marktwert. Die Equity ändert sich dadurch nur um die Gebühren,
        was korrekt ist: eine Eröffnung tauscht Kasse gegen Positionswert.
        """
        if position.symbol in self.positions:
            raise ValueError(
                f"{position.symbol} is already held — close it before reopening"
            )
        cash_delta = -position.direction * position.shares * position.entry - fees_eur
        return replace(
            self,
            cash_eur=self.cash_eur + cash_delta,
            positions={**dict(self.positions), position.symbol: position},
            marks={**dict(self.marks), position.symbol: float(position.entry)},
            peak_equity=self.peak_equity,
        )

    def close_position(
        self, symbol: str, exit_price: float, fees_eur: float = 0.0
    ) -> "PortfolioState":
        """
        Position schließen. Die alte Instanz bleibt unberührt.

        Der realisierte Gewinn entsteht hier nicht durch eine eigene Rechnung,
        sondern von selbst: vorher stand die Position mit ``mark`` in der Equity,
        nachher der Erlös in der Kasse. Doppelt zählen kann sich das nicht, weil
        es keine zweite Buchung gibt.
        """
        position = self.positions.get(symbol)
        if position is None:
            raise KeyError(f"{symbol} is not held")

        cash_delta = position.direction * position.shares * float(exit_price) - fees_eur
        positions = dict(self.positions)
        positions.pop(symbol)
        marks = dict(self.marks)
        marks.pop(symbol, None)
        return replace(
            self,
            cash_eur=self.cash_eur + cash_delta,
            positions=positions,
            marks=marks,
            peak_equity=self.peak_equity,
        )

    def mark_to_market(self, prices: Mapping[str, float]) -> "PortfolioState":
        """
        Neue Bewertung aller Positionen. Die alte Instanz bleibt unberührt.

        Fehlt der Kurs einer gehaltenen Position, wird die Bewertung abgelehnt
        statt mit dem alten Kurs fortgeschrieben. Ein stehengebliebener Kurs
        sieht aus wie ein ruhiger Markt und ist in Wahrheit ein Datenausfall —
        Briefing §47 verlangt genau hier die Verweigerung, nicht die Schätzung.

        Die Hochwassermarke kann dabei nur steigen; das erledigt
        ``__post_init__``.
        """
        missing = [s for s in self.positions if s not in prices]
        if missing:
            raise ValueError(
                "cannot mark to market — no price for held position(s): "
                + ", ".join(sorted(missing))
            )
        marks = {**dict(self.marks), **{s: float(prices[s]) for s in self.positions}}
        return replace(self, marks=marks, peak_equity=self.peak_equity)

    def with_cash(
        self, delta_eur: float, is_external_flow: bool = True
    ) -> "PortfolioState":
        """
        Ein- oder Auszahlung. Die alte Instanz bleibt unberührt.

        ``is_external_flow=True`` verschiebt die Hochwassermarke um denselben
        Betrag. Sonst löscht eine Einzahlung einen laufenden Drawdown weg:
        Hochstand 10.000, Equity 8.000 (20% Drawdown), Einzahlung 2.000 — ohne
        Anpassung stünde die Equity wieder auf 10.000 und der Drawdown auf null,
        obwohl kein Euro verdient wurde. Das ist derselbe Denkfehler wie in
        Audit §2.5, nur an der Risikoseite statt an der Renditeseite.

        Für eine interne Buchung (Dividende, Gebühr) ist
        ``is_external_flow=False`` richtig — die gehört zur Anlageleistung und
        darf die Messlatte nicht verschieben.
        """
        delta = float(delta_eur)
        peak = float(self.peak_equity or 0.0)
        if is_external_flow:
            peak = max(0.0, peak + delta)
        return replace(self, cash_eur=self.cash_eur + delta, peak_equity=peak)

    def deposit(self, amount_eur: float) -> "PortfolioState":
        """Einzahlung (§28). Positiver Betrag."""
        if amount_eur < 0:
            raise ValueError("deposit amount must not be negative")
        return self.with_cash(float(amount_eur))

    def withdraw(self, amount_eur: float) -> "PortfolioState":
        """Entnahme (§28). Positiver Betrag, wird abgezogen."""
        if amount_eur < 0:
            raise ValueError("withdrawal amount must not be negative")
        return self.with_cash(-float(amount_eur))


# ─── Korrelation (§25) ───────────────────────────────────────────────────────

def correlation_matrix(
    store: "BarStore",
    symbols: Iterable[str],
    timeframe: Timeframe = Timeframe.D1,
    lookback: int = 90,
    as_of: pd.Timestamp | None = None,
    min_overlap: int = MIN_CORRELATION_OVERLAP,
) -> pd.DataFrame:
    """
    Paarweise Korrelation der Tagesrenditen über die letzten ``lookback`` Bars.

    ``as_of`` wird unverändert an ``load_bars`` durchgereicht. Das ist die
    No-Look-ahead-Sperre (§33): der Store liefert dann nur Bars, die zu diesem
    Zeitpunkt bereits ABGESCHLOSSEN waren. Ohne diesen Durchgriff berechnete ein
    Backtest die Korrelation aus Kursen, die es zum Entscheidungszeitpunkt noch
    nicht gab — und Korrelation ist genau die Größe, bei der das besonders teuer
    ist: sie steigt in Stressphasen, der Backtest würde im Crash also eine
    Streuung unterstellen, die es zu dem Zeitpunkt nicht gab.

    Gerechnet wird auf RENDITEN, nicht auf Kursen. Zwei steigende Kursreihen
    korrelieren fast immer hoch, auch wenn ihre Tagesbewegungen nichts
    miteinander zu tun haben; das misst den gemeinsamen Trend, nicht das
    gemeinsame Risiko.

    Ein Paar mit weniger als ``min_overlap`` gemeinsamen Beobachtungen ergibt
    NaN statt einer Zahl. NaN heißt hier "unbekannt", und `correlated_exposure`
    behandelt unbekannt bewusst als korreliert.

    Rückgabe: quadratische DataFrame über GENAU die angefragten Symbole, in
    derselben Reihenfolge. Symbole ohne Daten erscheinen als NaN-Zeile — sie
    verschwinden nicht stillschweigend aus der Prüfung.
    """
    wanted = list(dict.fromkeys(symbols))  # Reihenfolge erhalten, Duplikate raus
    if not wanted:
        empty = pd.Index([], dtype=object)
        return pd.DataFrame(index=empty, columns=empty, dtype=float)

    series: dict[str, pd.Series] = {}
    for symbol in wanted:
        # lookback + 1 Bars, weil die erste Rendite eine Vorgängerbar braucht.
        bars = store.load_bars(
            symbol,
            timeframe,
            as_of=as_of,
            limit=int(lookback) + 1,
        )
        if bars is None or len(bars) < 2 or "close" not in bars:
            continue
        returns = bars["close"].astype(float).pct_change().dropna()
        if returns.empty:
            continue
        series[symbol] = returns

    if not series:
        return pd.DataFrame(float("nan"), index=wanted, columns=wanted, dtype=float)

    frame = pd.concat(series, axis=1)
    corr = frame.corr(min_periods=int(min_overlap))
    # Auf die angefragte Menge aufziehen: fehlende Symbole werden zu NaN.
    return corr.reindex(index=wanted, columns=wanted)


def correlated_exposure(
    state: PortfolioState,
    candidate_symbol: str,
    corr: pd.DataFrame,
    profile: StrategyProfile,
    candidate_direction: int = 1,
) -> float:
    """
    Summiertes Bruttogewicht der Positionen, die mit dem Kandidaten über
    ``profile.correlation_threshold`` korrelieren.

    Die RICHTUNG wird berücksichtigt: wirksam ist
    ``corr * sign(dir_position) * sign(dir_candidate)``. Ein Long-Kandidat und
    eine bestehende Short-Position auf ein Papier mit +0.9 Korrelation sind
    keine doppelte Wette, sondern eine teilweise Gegenposition. Beides über
    einen Kamm zu scheren würde ausgerechnet den risikomindernden Fall
    bestrafen.

    UNBEKANNTE KORRELATION ZÄHLT ALS KORRELIERT. Fehlt das Paar in ``corr``
    oder ist der Wert NaN (zu wenig gemeinsame Beobachtungen, nichts im
    Archiv), lässt sich Konzentration nicht ausschließen. Dieselbe Regel wie
    beim unbekannten Regime in `risk/sizing.py`: nicht messen können ist kein
    Grund, normal zu handeln.

    Das Gewicht des Kandidaten selbst ist NICHT enthalten — er ist noch keine
    Position. `can_open` addiert es hinzu, bevor es gegen das Limit prüft.
    """
    threshold = float(profile.correlation_threshold)
    sign_candidate = 1.0 if candidate_direction >= 0 else -1.0

    total = 0.0
    for symbol, position in state.positions.items():
        if symbol == candidate_symbol:
            # Dasselbe Symbol noch einmal ist kein Korrelationsproblem, sondern
            # ein Doppeleintrag — den fängt `can_open` als eigenen Grund ab.
            continue

        raw = _corr_lookup(corr, candidate_symbol, symbol)
        if raw is None or math.isnan(raw):
            effective = float("nan")
        else:
            sign_position = 1.0 if position.direction >= 0 else -1.0
            effective = raw * sign_candidate * sign_position

        if math.isnan(effective) or effective > threshold:
            total += state.weight_of(symbol)

    return float(total)


def _corr_lookup(corr: pd.DataFrame, a: str, b: str) -> float | None:
    """Korrelationswert oder None, wenn das Paar nicht in der Matrix steht."""
    if corr is None or len(corr) == 0:
        return None
    if a not in corr.index or b not in corr.columns:
        return None
    try:
        return float(corr.loc[a, b])
    except (TypeError, ValueError):
        return None


def sector_exposure(state: PortfolioState) -> dict[str, float]:
    """
    Bruttogewicht je Branche, als Anteil am Depotwert.

    Positionen ohne hinterlegte Branche landen unter ``UNKNOWN_SECTOR``, statt
    aus der Auswertung zu fallen. Wer die nicht zuordenbaren Positionen
    weglässt, misst eine niedrigere Konzentration als die tatsächliche — und
    zwar genau dann, wenn die Datenlage schlecht ist.
    """
    exposure: dict[str, float] = {}
    for symbol, position in state.positions.items():
        key = position.sector or UNKNOWN_SECTOR
        exposure[key] = exposure.get(key, 0.0) + state.weight_of(symbol)
    return exposure


# ─── Eröffnungsentscheidung (§25, §26) ───────────────────────────────────────

def can_open(
    state: PortfolioState,
    candidate: Position,
    corr: pd.DataFrame,
    profile: StrategyProfile,
    portfolio_cfg: PortfolioConfig,
) -> tuple[bool, str]:
    """
    Darf ``candidate`` ins Depot? Antwort plus Begründung — immer beides.

    Geprüft wird in dieser Reihenfolge:

      1. ``max_positions``      — mehr Slots gibt es nicht.
      2. ``min_cash_pct``       — was danach an Barbestand bliebe.
      3. bereits gehalten       — nachkaufen ist keine neue Position.
      4. Korrelationslimit      — bestehende korrelierte Gewichte plus das
                                  Gewicht des Kandidaten gegen
                                  ``max_correlated_exposure_pct``.
      5. Drawdown-Leiter (§24)  — Multiplikator 0.0 heißt: gar nichts.

    Die Reihenfolge ist bewusst so: erst die billigen, strukturellen Gründe,
    dann die datenabhängigen. Wer keinen freien Slot hat, muss keine
    Korrelationsmatrix befragen.

    DIE BEGRÜNDUNG IST TEIL DES ERGEBNISSES (§45). Auch bei ``True`` steht dort,
    welche Grenzen wie stark ausgelastet waren. Eine Zusage ohne Zahlen ist im
    Nachhinein nicht überprüfbar, und "kein Trade" ist der Normalfall, der am
    häufigsten erklärt werden muss.

    Was hier NICHT geprüft wird: Signalqualität, Score und Erwartungswert
    (Sache der Engine) sowie Einzelpositionsdeckel und Kostenprüfung (Sache von
    `risk.sizing.position_size`). Dieses Modul entscheidet ausschließlich über
    das Portfolio — und es überstimmt dabei jede Einzeltrade-Begeisterung (§25).
    """
    equity = state.equity
    if not math.isfinite(equity) or equity <= 0:
        return False, (
            f"portfolio equity is not a positive number ({equity!r}) — "
            "no basis for a portfolio-level decision"
        )

    # 1. Slots
    held = len(state.positions)
    if held >= profile.max_positions:
        return False, (
            f"max_positions reached: {held}/{profile.max_positions} slots in use "
            f"(profile {profile.name!r})"
        )

    # 2. Barbestand nach Eröffnung
    #
    # Beide Richtungen belasten die Kasse mit dem vollen Volumen: der Long zahlt
    # es, der Short muss es als Sicherheit stellen. Den Short-Erlös hier als
    # freie Liquidität zu zählen wäre bei einem 1.000-EUR-Depot die gefährlichere
    # Annahme.
    #
    # Die Einstiegskosten gehen mit ab. Bei 1 EUR Flatfee und einem Depot von
    # 1.000 EUR ist das kein Rundungsfehler, sondern der Unterschied zwischen
    # "Mindestkasse gerade eingehalten" und "um zwei Euro gerissen". Genommen
    # wird die halbe Round-Trip-Schätzung aus `risk.sizing`, damit hier keine
    # zweite Kostenformel entsteht, die auseinanderlaufen kann.
    notional = candidate.notional_eur
    entry_cost = round_trip_cost(notional, portfolio_cfg) / 2.0
    cash_after = state.cash_eur - notional - entry_cost
    required_cash = equity * profile.min_cash_pct
    if cash_after < required_cash:
        return False, (
            f"min_cash_pct would be breached: {cash_after:.2f} EUR left after a "
            f"{notional:.2f} EUR entry plus {entry_cost:.2f} EUR entry cost, below "
            f"the required {required_cash:.2f} EUR "
            f"({profile.min_cash_pct:.0%} of {equity:.2f} EUR equity)"
        )

    # 3. Bereits gehalten
    if candidate.symbol in state.positions:
        existing = state.positions[candidate.symbol]
        return False, (
            f"{candidate.symbol} is already held ({existing.shares:g} shares "
            f"from {existing.entry_ts}) — adding to a position is not a "
            "new-position decision"
        )

    # 4. Korrelation
    existing_corr = correlated_exposure(
        state, candidate.symbol, corr, profile, candidate.direction
    )
    candidate_weight = notional / equity
    combined = existing_corr + candidate_weight
    limit = float(profile.max_correlated_exposure_pct)
    if combined > limit:
        return False, (
            f"correlated exposure would reach {combined:.1%} "
            f"({existing_corr:.1%} already held above r>"
            f"{profile.correlation_threshold:.2f}, plus {candidate_weight:.1%} for "
            f"{candidate.symbol}), over the {limit:.1%} limit — portfolio risk "
            "outranks the individual setup"
        )

    # 5. Drawdown-Leiter
    drawdown = state.drawdown
    multiplier = drawdown_multiplier_from_ladder(drawdown, profile)
    if multiplier <= 0.0:
        return False, (
            f"drawdown {drawdown:.1%} puts the risk multiplier at 0.00 on the "
            f"{profile.name!r} ladder — no new positions until the book recovers"
        )

    return True, (
        f"ok: {held + 1}/{profile.max_positions} slots, "
        f"{cash_after:.2f} EUR cash left (min {required_cash:.2f} EUR), "
        f"correlated exposure {combined:.1%} of {limit:.1%}, "
        f"drawdown {drawdown:.1%} -> risk multiplier {multiplier:.2f}"
    )
