"""
Performance-Metriken für Backtest und Profilvergleich (Briefing §36, §37).

Ein Backtest, der nur "Endkapital 1.340 EUR" meldet, ist kein Ergebnis, sondern
eine Anekdote. Dieses Modul übersetzt die beiden Rohdaten eines Laufs — das
Trade-Journal und die Equity-Kurve — in die Kennzahlen, an denen sich ein
System messen lassen muss.

Vier Regeln erklären den gesamten Rest:

  ANNUALISIERUNG FOLGT DER BAR-FREQUENZ. Volatilität, Sharpe, Sortino und CAGR
  skalieren über BARS_PER_YEAR (nemi.engine.technical), nicht über eine fest
  verdrahtete 252. Eine Stundenreihe mit 252 zu annualisieren unterschätzt die
  Volatilität um den Faktor sqrt(6.5) und bläst den Sharpe im selben Maß auf —
  aus einem mittelmäßigen System würde auf dem Papier ein exzellentes.

  KEINE ZAHL OHNE STICHPROBE. Unterhalb von MIN_TRADES_FOR_STATISTICS bzw.
  MIN_RETURNS_FOR_RATIOS ist die betroffene Kennzahl None. Nicht 0.0: eine Null
  behauptet "gemessen, Ergebnis null", None sagt "nicht gemessen". Derselbe
  Grundsatz wie in `nemi.engine.expectancy`.

  KEIN UNENDLICH. Ein Profit Factor ohne einen einzigen Verlust ist nicht
  unendlich gut, sondern unbestimmt — der Nenner fehlt. Dasselbe gilt für
  Sortino ohne Abwärtsabweichung und Calmar ohne Drawdown. Alle drei liefern
  None. Ein inf würde jede Sortierung anführen und jeden Profilvergleich (§37)
  still zerstören.

  BEOBACHTUNG IST NICHT SCHÄTZUNG. Was tatsächlich passiert ist — Trade-Anzahl,
  längste Verluststrecke, maximaler Drawdown, Exposure — wird immer gemeldet,
  auch bei drei Trades. Das ist eine Zählung, keine Hochrechnung. Was auf die
  Zukunft zeigt — Erwartungswert, Trefferquote, Sharpe, Beta — braucht eine
  Stichprobe.

Reine Funktionen, kein I/O. Der Aufrufer entscheidet, wohin der Text geht.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from nemi.config import Timeframe
from nemi.engine.technical import BARS_PER_YEAR

# Spalten, die ein nicht-leeres Trade-Journal mitbringen muss. Ein leeres
# Journal (keine Zeilen) ist dagegen ein zulässiger Zustand — "noch nicht
# gehandelt" ist keine Störung, sondern bei NEMI der Normalfall.
REQUIRED_TRADE_COLUMNS: tuple[str, ...] = (
    "entry_ts", "exit_ts", "pnl_eur", "r_multiple",
)

# Mindestanzahl verwertbarer Trades für alles, was eine Verteilung schätzt:
# Trefferquote, Erwartungswert, Ergebnisgrößen, Profit Factor, Payoff.
#
# 20 ist bewusst identisch mit ExpectancyPrior.min_sample_size — dieselbe Größe
# darf im Report nicht mit einer anderen Schwelle erscheinen als im Live-Pfad,
# sonst zeigt der Backtest eine Zahl, auf die die Engine nie gehandelt hätte.
# Statistisch ist 20 keine Rechtfertigung, sondern eine Untergrenze: bei einer
# Trefferquote um 45% liegt das 95%-Intervall dort noch bei rund ±22
# Prozentpunkten. Sie markiert die Grenze, unterhalb derer eine Zahl mehr
# Zufall als Messung wäre.
MIN_TRADES_FOR_STATISTICS: int = 20

# Mindestanzahl Bar-Renditen für alles, was Streuung schätzt: Volatilität,
# Sharpe, Sortino, Information Ratio, Beta, Alpha — und für den CAGR, der eine
# Hochrechnung auf ein volles Jahr ist.
#
# Der relative Standardfehler einer Standardabweichung liegt bei rund
# 1/sqrt(2(n-1)); bei n=20 sind das ±16%, und damit schwankt ein Sharpe von 1.0
# allein aus Schätzrauschen zwischen etwa 0.84 und 1.16. Unter 20 Bars wären
# die Nachkommastellen dieser Kennzahlen reine Dekoration.
MIN_RETURNS_FOR_RATIOS: int = 20


# ─── Report ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PerformanceReport:
    """
    Vollständiges Kennzahlenbild eines Backtest-Laufs.

    Jedes Feld ist entweder eine Messung oder None. None heißt ausnahmslos
    "aus dieser Datenlage nicht bestimmbar" und wird nirgends durch einen
    Ersatzwert überschrieben.

    Vorzeichen- und Einheitenkonventionen, damit Vergleiche eindeutig sind:

      * Renditen und Drawdowns sind Bruchteile, nicht Prozent: 0.12 = 12%.
      * `max_drawdown` und `ulcer_index` sind BETRÄGE, also positiv. Ein
        Drawdown von 0.12 bedeutet 12% unter dem bisherigen Hoch.
      * `avg_loss_r` ist ebenfalls ein Betrag — die Payoff-Formel dividiert
        durch die Verlusthöhe, sie rechnet nicht mit einem Minuszeichen.
      * `max_drawdown_duration` zählt BARS, nicht Kalendertage. Nur so bleibt
        die Zahl über Timeframes hinweg vergleichbar; die Umrechnung in Zeit
        hängt am Handelskalender und wird hier nicht erfunden.
      * `exposure` ist der Anteil der Backtest-Zeitspanne, in dem mindestens
        eine Position offen war. Überlappende Trades zählen einmal.

    Die Benchmark-Felder werden ausschließlich auf dem GEMEINSAMEN Zeitfenster
    von Portfolio und Benchmark berechnet. Ein Vergleich über verschiedene
    Zeiträume ist keiner. Deshalb kann `excess_return` von
    `total_return - benchmark_return` abweichen, wenn die Reihen unterschiedlich
    weit reichen — dann bezieht sich `excess_return` auf das Schnittfenster.
    """
    # ── Kontext ─────────────────────────────────────────────────────────────
    timeframe: Timeframe = Timeframe.D1
    bars: int = 0
    years: float | None = None
    risk_free_rate: float = 0.0

    # ── Rendite ─────────────────────────────────────────────────────────────
    total_return: float | None = None
    annualized_return: float | None = None
    volatility: float | None = None

    # ── Risiko ──────────────────────────────────────────────────────────────
    max_drawdown: float | None = None
    max_drawdown_duration: int | None = None
    ulcer_index: float | None = None

    # ── Verhältnisse ────────────────────────────────────────────────────────
    sharpe: float | None = None
    sortino: float | None = None
    calmar: float | None = None
    recovery_factor: float | None = None

    # ── Handel ──────────────────────────────────────────────────────────────
    profit_factor: float | None = None
    expectancy_r: float | None = None
    win_rate: float | None = None
    avg_win_r: float | None = None
    avg_loss_r: float | None = None
    payoff_ratio: float | None = None
    trade_count: int = 0
    avg_duration: pd.Timedelta | None = None
    worst_losing_streak: int | None = None
    best_winning_streak: int | None = None
    exposure: float | None = None

    # ── Benchmark ───────────────────────────────────────────────────────────
    benchmark_return: float | None = None
    excess_return: float | None = None
    information_ratio: float | None = None
    beta: float | None = None
    alpha: float | None = None

    def summary(self) -> str:
        """
        Lesbare Tabelle des gesamten Reports.

        Die Reihenfolge ist Absicht: Rendite steht oben, aber Risiko und
        risikoadjustierte Maße stehen unmittelbar darunter und im selben
        Format. Eine Zusammenfassung, die mit "+31%" endet, lädt genau zu der
        Entscheidung ein, die Briefing §37 verbietet.
        """
        lines: list[str] = []

        span = "n/a" if self.years is None else f"{self.years:.2f} Jahre"
        lines.append(
            f"Performance — {self.timeframe.value}, {self.bars} Bars ({span}), "
            f"{self.trade_count} Trades"
        )
        lines.append("-" * 68)

        lines.append("Rendite")
        lines.append(
            f"  Gesamt {_pct(self.total_return, sign=True):>9} | "
            f"p.a. {_pct(self.annualized_return, sign=True):>9} | "
            f"Volatilität {_pct(self.volatility):>8}"
        )

        lines.append("Risiko")
        lines.append(
            f"  Max Drawdown {_pct(self.max_drawdown):>8} | "
            f"Dauer {_int(self.max_drawdown_duration):>6} Bars | "
            f"Ulcer {_pct(self.ulcer_index):>8}"
        )

        lines.append("Risikoadjustiert")
        lines.append(
            f"  Sharpe {_num(self.sharpe):>7} | Sortino {_num(self.sortino):>7} | "
            f"Calmar {_num(self.calmar):>7} | Recovery {_num(self.recovery_factor):>7}"
        )

        lines.append("Handel")
        lines.append(
            f"  Trefferquote {_pct(self.win_rate):>7} | "
            f"Erwartung {_num(self.expectancy_r, sign=True):>7}R | "
            f"Profit Factor {_num(self.profit_factor):>7}"
        )
        lines.append(
            f"  Ø Gewinn {_num(self.avg_win_r, sign=True):>7}R | "
            f"Ø Verlust {_num(self.avg_loss_r):>7}R | "
            f"Payoff {_num(self.payoff_ratio):>7}"
        )
        lines.append(
            f"  Beste Serie {_int(self.best_winning_streak):>4} | "
            f"Schlimmste Verluststrecke {_int(self.worst_losing_streak):>4} | "
            f"Ø Dauer {_duration(self.avg_duration):>8} | "
            f"Exposure {_pct(self.exposure):>7}"
        )

        lines.append("Benchmark")
        lines.append(
            f"  Benchmark {_pct(self.benchmark_return, sign=True):>9} | "
            f"Überrendite {_pct(self.excess_return, sign=True):>9} | "
            f"Beta {_num(self.beta):>7}"
        )
        lines.append(
            f"  Alpha p.a. {_pct(self.alpha, sign=True):>9} | "
            f"Information Ratio {_num(self.information_ratio):>7}"
        )

        return "\n".join(lines)


# ─── Hauptfunktion ───────────────────────────────────────────────────────────

def compute(
    trades: pd.DataFrame | None,
    equity: pd.Series | None,
    benchmark_equity: pd.Series | None = None,
    timeframe: Timeframe = Timeframe.D1,
    *,
    risk_free_rate: float = 0.0,
) -> PerformanceReport:
    """
    Berechnet den vollständigen Report aus Trade-Journal und Equity-Kurve.

    `trades` erwartet die Journal-Spalten aus §33 (mindestens
    REQUIRED_TRADE_COLUMNS), `equity` eine Reihe Zeitstempel -> Portfoliowert.
    Beide dürfen leer oder None sein — dann sind die betroffenen Kennzahlen
    None und der Report bleibt konstruierbar. Ein Report, der bei leerer
    Eingabe wirft, verwandelte einen Backtest ohne Trades in einen Absturz,
    obwohl "keine Trades" bei NEMI ein zulässiges Ergebnis ist.

    Ein NICHT-leeres Journal ohne die nötigen Spalten wirft dagegen: das ist
    ein Fehler im Aufrufer, und eine Wand aus None wäre die gefährlichere
    Antwort, weil sie wie "zu wenig Daten" aussieht.

    `risk_free_rate` ist ein ANNUALISIERTER Zinssatz und steht hier sichtbar,
    statt als versteckte Null in den Sharpe-Formeln zu sitzen. Der Default 0.0
    ist eine Annahme, keine Messung — für EUR-Cash auf dem Verrechnungskonto
    meist die realistischere, aber eben eine Annahme.

    Die eigentliche Messlatte ist ohnehin nicht der Zins, sondern die Benchmark
    (§5): Buy-and-hold auf SPY. Deshalb ist `benchmark_equity` der Parameter,
    der über "hat sich das gelohnt?" entscheidet.
    """
    eq = _clean_series(equity)
    df = _clean_trades(trades)

    bpy = _bars_per_year(timeframe)
    returns = _returns(eq)
    n_ret = int(len(returns))
    years = (n_ret / bpy) if n_ret > 0 else None

    # Pro Bar entzinster risikofreier Satz. Geometrisch, nicht linear: ein
    # linear geteilter Jahreszins ergäbe über 252 Bars nicht wieder den
    # Jahreszins.
    rf_bar = (1.0 + risk_free_rate) ** (1.0 / bpy) - 1.0 if bpy > 0 else 0.0

    total_return = _total_return(eq)
    annualized = _cagr(eq, years) if n_ret >= MIN_RETURNS_FOR_RATIOS else None
    volatility = _volatility(returns, bpy)

    dd = _drawdown_series(eq)
    max_dd = _max_drawdown(dd)
    dd_duration = _max_drawdown_duration(dd)
    ulcer = _ulcer_index(dd)

    sharpe = _sharpe(returns, rf_bar, bpy)
    sortino = _sortino(returns, rf_bar, bpy)
    calmar = _ratio(annualized, max_dd)
    recovery = _ratio(total_return, max_dd)

    trade_stats = _trade_statistics(df)
    exposure = _exposure(df, eq)
    bench = _benchmark_metrics(eq, benchmark_equity, bpy, risk_free_rate)

    return PerformanceReport(
        timeframe=timeframe,
        bars=int(len(eq)),
        years=years,
        risk_free_rate=float(risk_free_rate),
        total_return=total_return,
        annualized_return=annualized,
        volatility=volatility,
        max_drawdown=max_dd,
        max_drawdown_duration=dd_duration,
        ulcer_index=ulcer,
        sharpe=sharpe,
        sortino=sortino,
        calmar=calmar,
        recovery_factor=recovery,
        exposure=exposure,
        **trade_stats,
        **bench,
    )


# ─── Rendite ─────────────────────────────────────────────────────────────────

def _total_return(eq: pd.Series) -> float | None:
    """
    Gesamtrendite über die ganze Kurve.

    Braucht einen positiven Startwert: ein Depot, das bei 0 beginnt, hat keine
    definierte Rendite, und eine Division durch Null als "unendlich gut" zu
    melden wäre genau der Fehler, den dieses Modul vermeidet.
    """
    if len(eq) < 2:
        return None
    start, end = float(eq.iloc[0]), float(eq.iloc[-1])
    if start <= 0.0 or not np.isfinite(start) or not np.isfinite(end):
        return None
    return end / start - 1.0


def _cagr(eq: pd.Series, years: float | None) -> float | None:
    """
    Geometrische Jahresrendite.

    `years` kommt aus der Bar-Anzahl geteilt durch BARS_PER_YEAR — hier steckt
    die Timeframe-Abhängigkeit. Dieselbe Renditereihe als 1h statt 1d gelesen
    umfasst nur ein Sechseinhalbstel der Zeit und ergibt daher eine deutlich
    höhere Jahresrendite. Das ist kein Fehler, sondern der Punkt: eine
    Verdopplung in einem Monat ist etwas anderes als eine Verdopplung in einem
    Jahr.

    Ein Endwert von 0 oder darunter (Totalverlust) hat keine reelle Wurzel —
    dort gibt es keine Jahresrendite, sondern nur Ruin.
    """
    if years is None or years <= 0.0 or len(eq) < 2:
        return None
    start, end = float(eq.iloc[0]), float(eq.iloc[-1])
    if start <= 0.0 or end <= 0.0:
        return None
    return float((end / start) ** (1.0 / years) - 1.0)


def _volatility(returns: pd.Series, bpy: float) -> float | None:
    """
    Annualisierte Standardabweichung der Bar-Renditen.

    ddof=1, weil die Renditen eine Stichprobe sind und keine Grundgesamtheit.
    Der Faktor sqrt(BARS_PER_YEAR) ist die Stelle, an der die Bar-Frequenz
    eingeht — mit einer festen 252 wäre eine Stundenreihe um sqrt(6.5) zu
    niedrig angesetzt.
    """
    if len(returns) < MIN_RETURNS_FOR_RATIOS:
        return None
    sd = float(returns.std(ddof=1))
    if not np.isfinite(sd):
        return None
    return sd * float(np.sqrt(bpy))


# ─── Risiko ──────────────────────────────────────────────────────────────────

def _drawdown_series(eq: pd.Series) -> pd.Series:
    """
    Relativer Abstand zum bisherigen Hoch, je Bar. Werte <= 0.

    Laufendes Maximum statt Endmaximum: ein Drawdown ist definiert gegen das,
    was zu diesem Zeitpunkt bereits erreicht war. Gegen ein späteres Hoch zu
    messen wäre Look-ahead.
    """
    if len(eq) == 0:
        return pd.Series(dtype=float)
    peak = eq.cummax()
    return eq / peak.where(peak > 0.0) - 1.0


def _max_drawdown(dd: pd.Series) -> float | None:
    """
    Größter Rückgang vom Hoch, als positiver Betrag.

    Keine Mindeststichprobe: ein Drawdown ist beobachtete Tatsache, keine
    Schätzung. Auch aus zwei Bars ist "das Depot fiel um 8%" wahr.
    """
    usable = dd[np.isfinite(dd)]
    if usable.empty:
        return None
    return float(-usable.min())


def _max_drawdown_duration(dd: pd.Series) -> int | None:
    """
    Längste zusammenhängende Strecke unter Wasser, in BARS.

    Gezählt wird von der ersten Bar unterhalb eines Hochs bis zu der Bar, die
    ein neues Hoch macht. Eine am Reihenende noch offene Strecke zählt bis zum
    Ende mit — sie abzuschneiden ließe einen nie erholten Drawdown kürzer
    aussehen als einen erholten, würde also ausgerechnet den schlimmeren Fall
    beschönigen.

    Diese Kennzahl ist die psychologisch entscheidende: der maximale Drawdown
    sagt, wie tief es ging, die Dauer sagt, wie lange man es aushalten musste.
    """
    usable = dd[np.isfinite(dd)]
    if usable.empty:
        return None

    under = (usable.to_numpy() < 0.0).astype(np.int8)
    if under.sum() == 0:
        return 0

    # Kantenerkennung auf der 0/1-Maske: die Differenzen markieren Anfang und
    # Ende jeder Unterwasser-Strecke, die Paardifferenz ist deren Länge.
    edges = np.flatnonzero(np.diff(np.concatenate(([0], under, [0]))))
    return int((edges[1::2] - edges[0::2]).max())


def _ulcer_index(dd: pd.Series) -> float | None:
    """
    Quadratisches Mittel aller Drawdowns, als Bruchteil (0.05 = 5%).

    Der Ulcer Index ergänzt den maximalen Drawdown um das, was dieser nicht
    sieht: ein einzelner tiefer Einbruch mit schneller Erholung und ein Jahr
    zähes Dahindümpeln 10% unter Wasser können denselben Max-Drawdown haben.
    Durch die Quadrierung wiegen tiefe Phasen schwerer, durch die Mittelung
    über ALLE Bars wiegt die Dauer mit.

    Bewusst als Bruchteil und nicht in Prozentpunkten wie in der
    Originaldefinition — sonst stünde er als einzige Kennzahl hier in einer
    anderen Einheit als `max_drawdown` und wäre mit ihm nicht vergleichbar.
    """
    usable = dd[np.isfinite(dd)]
    if usable.empty:
        return None
    return float(np.sqrt(np.mean(np.square(usable.to_numpy()))))


# ─── Verhältnisse ────────────────────────────────────────────────────────────

def _sharpe(returns: pd.Series, rf_bar: float, bpy: float) -> float | None:
    """
    Annualisierter Sharpe: Überrendite je Einheit Gesamtvolatilität.

    Eine Streuung von exakt 0 (konstante Equity) ergibt None, nicht inf: ohne
    Schwankung existiert kein Nenner, und ein System, das nie gehandelt hat,
    wäre sonst das bestbewertete im Profilvergleich.
    """
    if len(returns) < MIN_RETURNS_FOR_RATIOS:
        return None
    excess = returns - rf_bar
    sd = float(excess.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0.0:
        return None
    return float(excess.mean() / sd * np.sqrt(bpy))


def _sortino(returns: pd.Series, rf_bar: float, bpy: float) -> float | None:
    """
    Annualisierter Sortino: Überrendite je Einheit ABWÄRTSabweichung.

    Der Unterschied zum Sharpe ist inhaltlich, nicht kosmetisch. Der Sharpe
    bestraft Aufwärtsausschläge genauso hart wie Abwärtsausschläge — für ein
    Trendfolgesystem, dessen ganzer Ertrag aus wenigen großen Gewinnern kommt,
    ist das die falsche Frage. Ein Trade, der +8R läuft, erhöht die
    Standardabweichung und senkt damit den Sharpe. Bestraft werden soll aber
    nur, was dem Depot schadet.

    Deshalb zählen hier ausschließlich Renditen unterhalb der Zielrendite (dem
    risikofreien Satz pro Bar); alles darüber geht mit 0 in die Summe ein.

    Der Nenner nutzt denselben Freiheitsgrad (n-1) wie die Volatilität im
    Sharpe. Das ist gegenüber der Lehrbuchvariante mit n eine bewusste
    Abweichung: nur so sind die beiden Kennzahlen direkt vergleichbar, und
    genau dieser Vergleich — Sortino deutlich über Sharpe — ist die Aussage
    "die Schwankung liegt überwiegend auf der richtigen Seite".

    Ohne jede Abwärtsabweichung gibt es keinen Nenner und damit None statt inf.
    """
    if len(returns) < MIN_RETURNS_FOR_RATIOS:
        return None
    excess = (returns - rf_bar).to_numpy(dtype=float)
    downside = np.minimum(excess, 0.0)
    dd_dev = float(np.sqrt(np.sum(np.square(downside)) / (len(excess) - 1)))
    if not np.isfinite(dd_dev) or dd_dev <= 0.0:
        return None
    return float(np.mean(excess) / dd_dev * np.sqrt(bpy))


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    """
    Gemeinsamer Nenner für Calmar (CAGR/MaxDD) und Recovery Factor
    (Gesamtrendite/MaxDD).

    Beide Male steht der Drawdown unten, und beide Male gilt: ohne Drawdown
    kein Verhältnis. Eine Kurve, die nie unter ihr Hoch gefallen ist, hat kein
    unendlich gutes Calmar — sie hat schlicht zu wenig Historie, um eines zu
    haben.

    Der Recovery Factor bezieht bewusst Rendite auf Drawdown, beide relativ.
    Die klassische Variante (Gewinn in EUR durch Drawdown in EUR) hinge an der
    Depotgröße und wäre über Profile mit unterschiedlichem Startkapital nicht
    vergleichbar — und Vergleichbarkeit ist der ganze Zweck von §37.
    """
    if numerator is None or denominator is None:
        return None
    if not np.isfinite(denominator) or denominator <= 0.0:
        return None
    return float(numerator / denominator)


# ─── Handel ──────────────────────────────────────────────────────────────────

def _trade_statistics(df: pd.DataFrame) -> dict[str, object]:
    """
    Kennzahlen aus dem Trade-Journal.

    Zwei Klassen von Ergebnissen, streng getrennt:

      ZÄHLUNGEN werden immer gemeldet — `trade_count`, die Serienlängen und die
      durchschnittliche Haltedauer. Sie beschreiben, was passiert ist. Bei drei
      Trades ist "die längste Verluststrecke war 3" wahr, nicht unsicher.

      SCHÄTZUNGEN — Trefferquote, Erwartungswert, Ergebnisgrößen, Profit Factor,
      Payoff — brauchen MIN_TRADES_FOR_STATISTICS verwertbare Trades und sind
      darunter None. Sie behaupten etwas über die nächsten Trades, und dafür
      reichen fünf nicht.

    Ein Trade mit exakt 0.0R zählt als Nicht-Gewinner, gleiche Regel wie in
    `nemi.engine.expectancy`: ihn als Gewinn zu führen hübschte die
    Trefferquote auf, ohne dass ein Cent verdient wurde.
    """
    out: dict[str, object] = {
        "trade_count": int(len(df)),
        "profit_factor": None,
        "expectancy_r": None,
        "win_rate": None,
        "avg_win_r": None,
        "avg_loss_r": None,
        "payoff_ratio": None,
        "avg_duration": None,
        "worst_losing_streak": None,
        "best_winning_streak": None,
    }
    if df.empty:
        return out

    r = pd.to_numeric(df["r_multiple"], errors="coerce")
    usable_r = r[np.isfinite(r)]
    n = int(len(usable_r))

    # ── Zählungen ───────────────────────────────────────────────────────────
    if n > 0:
        # Serien werden in der Reihenfolge des Ausstiegs gezählt — das ist die
        # Reihenfolge, in der das Depot sie erlebt hat. Die Journalreihenfolge
        # wäre willkürlich, sobald Positionen überlappen.
        order = _exit_order(df.loc[usable_r.index])
        wins_seq = (usable_r.loc[order] > 0.0).to_numpy()
        out["best_winning_streak"] = _longest_run(wins_seq, True)
        out["worst_losing_streak"] = _longest_run(wins_seq, False)

    out["avg_duration"] = _avg_duration(df)

    # ── Schätzungen ─────────────────────────────────────────────────────────
    if n < MIN_TRADES_FOR_STATISTICS:
        return out

    is_win = usable_r > 0.0
    n_wins = int(is_win.sum())
    n_losses = n - n_wins

    out["expectancy_r"] = float(usable_r.mean())
    out["win_rate"] = n_wins / n
    # Betrag, damit Payoff eine Division ist und keine Vorzeichenfalle.
    avg_win = float(usable_r[is_win].mean()) if n_wins else None
    avg_loss = float(usable_r[~is_win].abs().mean()) if n_losses else None
    out["avg_win_r"] = avg_win
    out["avg_loss_r"] = avg_loss
    if avg_win is not None and avg_loss is not None and avg_loss > 0.0:
        out["payoff_ratio"] = avg_win / avg_loss

    out["profit_factor"] = _profit_factor(df)
    return out


def _profit_factor(df: pd.DataFrame) -> float | None:
    """
    Summe der Gewinne geteilt durch Summe der Verluste, in EUR.

    In EUR und nicht in R, weil der Profit Factor die Frage "hat das Depot
    verdient?" beantwortet und nicht "war der Edge gut?". Bei fixem Risiko pro
    Trade sind beide fast identisch; sobald die Drawdown-Leiter (§24) das
    Risiko unterwegs halbiert, sind sie es nicht mehr — und dann ist die
    EUR-Sicht die ehrliche.

    OHNE VERLUSTE GIBT ES KEINEN PROFIT FACTOR. Der Nenner ist 0, das Ergebnis
    unbestimmt — nicht "unendlich gut". Ein Backtest ohne einen einzigen
    Verlierer ist ein Warnsignal (zu kurz, zu wenige Trades, Look-ahead), und
    ein inf würde ihn in jeder Sortierung nach ganz oben spülen.
    """
    pnl = pd.to_numeric(df["pnl_eur"], errors="coerce")
    usable = pnl[np.isfinite(pnl)]
    if len(usable) < MIN_TRADES_FOR_STATISTICS:
        return None

    gains = float(usable[usable > 0.0].sum())
    losses = float(-usable[usable < 0.0].sum())
    if losses <= 0.0:
        return None
    return gains / losses


def _longest_run(flags: np.ndarray, value: bool) -> int:
    """Längste ununterbrochene Folge von `value` in einer Boolean-Folge."""
    if flags.size == 0:
        return 0
    mask = (flags == value).astype(np.int8)
    if mask.sum() == 0:
        return 0
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask, [0]))))
    return int((edges[1::2] - edges[0::2]).max())


def _avg_duration(df: pd.DataFrame) -> pd.Timedelta | None:
    """
    Mittlere Haltedauer als Timedelta.

    Bewusst eine Zeitspanne und keine Bar-Zahl: die Haltedauer wird gegen die
    Timeframe-Wahl geprüft ("halte ich Tagestrades über Wochen?"), und dafür
    braucht es echte Zeit. Trades ohne verwertbare Zeitstempel oder mit
    Ausstieg vor Einstieg fallen heraus, statt als 0 mitzurechnen.
    """
    start = _to_utc(df["entry_ts"])
    end = _to_utc(df["exit_ts"])
    delta = end - start
    usable = delta[delta.notna() & (delta >= pd.Timedelta(0))]
    if usable.empty:
        return None
    return usable.mean()


def _exit_order(df: pd.DataFrame) -> pd.Index:
    """Index in Ausstiegsreihenfolge; ohne verwertbare Zeitstempel Journalordnung."""
    exits = _to_utc(df["exit_ts"])
    if exits.isna().all():
        return df.index
    return exits.sort_values(kind="stable").index


def _exposure(df: pd.DataFrame, eq: pd.Series) -> float | None:
    """
    Anteil der Backtest-Zeitspanne mit mindestens einer offenen Position.

    Überlappende Trades werden vereinigt, nicht addiert — sonst käme bei fünf
    gleichzeitigen Positionen eine Exposure von 500% heraus und die Kennzahl
    wäre bedeutungslos. Gemessen wird "war das Depot im Markt?", nicht "wie
    viele Positionen liefen?".

    Diese Zahl ist die stille Voraussetzung jedes Benchmark-Vergleichs: ein
    System, das 20% der Zeit investiert ist und dabei die Benchmark-Rendite
    erreicht, ist ihr weit überlegen. Ohne Exposure sieht es nur gleich gut aus.

    Braucht einen Zeitindex auf der Equity-Kurve; ohne ihn existiert keine
    Zeitspanne, gegen die gemessen werden könnte, und das Ergebnis ist None.
    """
    if df.empty or len(eq) < 2:
        return None
    if not isinstance(eq.index, pd.DatetimeIndex):
        return None

    idx = pd.to_datetime(eq.index, utc=True)
    lo, hi = idx[0], idx[-1]
    span = (hi - lo).total_seconds()
    if span <= 0:
        return None

    start = _to_utc(df["entry_ts"])
    end = _to_utc(df["exit_ts"])
    valid = start.notna() & end.notna()
    if not valid.any():
        return None

    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for s, e in zip(start[valid], end[valid]):
        s_clip, e_clip = max(s, lo), min(e, hi)
        if e_clip > s_clip:
            intervals.append((s_clip, e_clip))
    if not intervals:
        return 0.0

    intervals.sort()
    covered = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            covered += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
    covered += (cur_e - cur_s).total_seconds()

    return float(covered / span)


# ─── Benchmark ───────────────────────────────────────────────────────────────

def _benchmark_metrics(
    eq: pd.Series, benchmark: pd.Series | None, bpy: float, rf_annual: float
) -> dict[str, float | None]:
    """
    Vergleich gegen die Benchmark auf dem gemeinsamen Zeitfenster (§5, §36).

    Ohne Benchmark ist NEMI unbeweisbar: eine Jahresrendite von 14% ist ein
    Erfolg oder ein Misserfolg, je nachdem, was SPY im selben Jahr getan hat.
    Diese fünf Felder sind deshalb kein Anhang, sondern die eigentliche Frage.

    ALLES HIER LÄUFT AUF DEM SCHNITTFENSTER. Portfolio- und Benchmark-Reihe
    werden auf ihren gemeinsamen Index reduziert, bevor irgendetwas gerechnet
    wird. Zwei Renditen über verschiedene Zeiträume zu subtrahieren ergäbe eine
    bedeutungslose Zahl, die trotzdem wie eine Überrendite aussähe.

    `beta` und die Benchmark-Varianz stammen aus DERSELBEN Kovarianzmatrix. Das
    ist kein Detail: eine Reihe gegen sich selbst muss exakt 1.0 ergeben, und
    zwei getrennt gerechnete Schätzer liefern dort ein Beta von 0.9999999998.

    `alpha` ist Jensen-Alpha, annualisiert: die Rendite, die nach Abzug der
    Vergütung für das eingegangene Marktrisiko übrig bleibt. Ein Beta von 1.4
    soll in einem steigenden Markt nicht als Leistung durchgehen.
    """
    empty: dict[str, float | None] = {
        "benchmark_return": None, "excess_return": None,
        "information_ratio": None, "beta": None, "alpha": None,
    }
    beq = _clean_series(benchmark)
    if len(eq) < 2 or len(beq) < 2:
        return empty

    joined = pd.concat({"p": eq, "b": beq}, axis=1, join="inner").dropna()
    if len(joined) < 2:
        return empty

    port, bench = joined["p"], joined["b"]
    out = dict(empty)

    bench_return = _total_return(bench)
    port_return = _total_return(port)
    out["benchmark_return"] = bench_return
    if bench_return is not None and port_return is not None:
        out["excess_return"] = port_return - bench_return

    rp, rb = _returns(port), _returns(bench)
    common = rp.index.intersection(rb.index)
    rp, rb = rp.loc[common], rb.loc[common]
    if len(common) < MIN_RETURNS_FOR_RATIOS:
        return out

    # Information Ratio: aktive Rendite je Einheit Tracking Error. Ohne
    # Abweichung von der Benchmark (Tracking Error 0) ist sie unbestimmt und
    # nicht etwa unendlich — eine Kopie der Benchmark hat keinen
    # Informationsvorsprung, sie hat gar keine Information.
    active = rp - rb
    te = float(active.std(ddof=1))
    if np.isfinite(te) and te > 0.0:
        out["information_ratio"] = float(active.mean() / te * np.sqrt(bpy))

    cov = np.cov(rp.to_numpy(dtype=float), rb.to_numpy(dtype=float), ddof=1)
    var_b = float(cov[1, 1])
    if not np.isfinite(var_b) or var_b <= 0.0:
        return out
    beta = float(cov[0, 1] / var_b)
    out["beta"] = beta

    years = len(common) / bpy
    cagr_p, cagr_b = _cagr(port, years), _cagr(bench, years)
    if cagr_p is not None and cagr_b is not None:
        out["alpha"] = float(cagr_p - (rf_annual + beta * (cagr_b - rf_annual)))

    return out


# ─── Scorecard (§37) ─────────────────────────────────────────────────────────

# Zeilen der Scorecard: (Beschriftung, Feldname, Formatierer).
# Die Reihenfolge ist die Aussage. Rendite steht zuerst, aber Risiko und
# risikoadjustierte Maße folgen unmittelbar, im selben Format und in derselben
# Spaltenbreite — sie sind nicht Fußnote, sondern gleichrangig.
_SCORECARD_BLOCKS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    ("Rendite", (
        ("Rendite gesamt", "total_return", "pct+"),
        ("Rendite p.a. (CAGR)", "annualized_return", "pct+"),
        ("Volatilität p.a.", "volatility", "pct"),
    )),
    ("Risiko", (
        ("Max Drawdown", "max_drawdown", "pct"),
        ("Drawdown-Dauer (Bars)", "max_drawdown_duration", "int"),
        ("Ulcer Index", "ulcer_index", "pct"),
    )),
    ("Risikoadjustiert", (
        ("Sharpe", "sharpe", "num"),
        ("Sortino", "sortino", "num"),
        ("Calmar", "calmar", "num"),
        ("Recovery Factor", "recovery_factor", "num"),
    )),
    ("Handel", (
        ("Trades", "trade_count", "int"),
        ("Trefferquote", "win_rate", "pct"),
        ("Erwartungswert (R)", "expectancy_r", "num+"),
        ("Profit Factor", "profit_factor", "num"),
        ("Payoff Ratio", "payoff_ratio", "num"),
        ("Verluststrecke", "worst_losing_streak", "int"),
        ("Exposure", "exposure", "pct"),
    )),
    ("Benchmark", (
        ("Benchmark (Buy & Hold)", "benchmark_return", "pct+"),
        ("Überrendite", "excess_return", "pct+"),
        ("Beta", "beta", "num"),
        ("Alpha p.a.", "alpha", "pct+"),
        ("Information Ratio", "information_ratio", "num"),
    )),
)

_LABEL_WIDTH: int = 27
_COLUMN_WIDTH: int = 14


def scorecard(reports: dict[str, PerformanceReport]) -> str:
    """
    Profile nebeneinander, mit Benchmark-Zeile (Briefing §37).

    Der Zweck dieser Tabelle ist ausdrücklich, die Entscheidung NICHT allein an
    der Rendite festzumachen. Das aggressive Profil wird in einem steigenden
    Markt fast immer die höchste Gesamtrendite zeigen — und dabei einen
    Drawdown produzieren, den ein Depot von 1.000 EUR realistisch nicht
    durchhält, weil vorher abgeschaltet wird. Genau diesen Kompromiss soll die
    Scorecard sichtbar machen, statt ihn in eine Rangliste zu pressen.

    Deshalb gibt es hier bewusst KEINE Gesamtnote und keine Sortierung. Eine
    gewichtete Punktzahl würde die Gewichtung verstecken, die die eigentliche
    Entscheidung ist, und der Leser hätte am Ende wieder nur eine Zahl —
    dieselbe Falle, nur eine Ebene höher.

    Die Benchmark steht als eigene Zeile am Ende: die Frage ist nicht nur
    "welches Profil ist das beste?", sondern zuerst "schlägt überhaupt eines
    von ihnen Buy-and-hold?". Ist die Überrendite über alle Profile negativ,
    lautet die richtige Antwort keines von dreien.
    """
    if not reports:
        return "Scorecard: keine Reports übergeben"

    names = list(reports.keys())
    header = " " * _LABEL_WIDTH + "".join(
        f"{n[:_COLUMN_WIDTH]:>{_COLUMN_WIDTH}}" for n in names
    )
    width = _LABEL_WIDTH + _COLUMN_WIDTH * len(names)

    lines: list[str] = [
        f"Scorecard — {len(names)} Profile (§37)",
        "=" * width,
        header,
    ]

    for block_name, rows in _SCORECARD_BLOCKS:
        lines.append("-" * width)
        lines.append(block_name)
        for label, field, kind in rows:
            cells = "".join(
                f"{_format_field(getattr(reports[n], field, None), kind):>{_COLUMN_WIDTH}}"
                for n in names
            )
            lines.append(f"  {label:<{_LABEL_WIDTH - 2}}{cells}")

    lines.append("=" * width)
    lines.append(
        "Nicht nach Rendite allein entscheiden: Max Drawdown, Drawdown-Dauer "
        "und die risikoadjustierten"
    )
    lines.append(
        "Maße stehen gleichrangig. Ein Profil mit negativer Überrendite "
        "schlägt Buy-and-hold nicht."
    )
    return "\n".join(lines)


# ─── Hilfsfunktionen ─────────────────────────────────────────────────────────

def _bars_per_year(timeframe: Timeframe) -> float:
    """
    Bars pro Jahr für den gegebenen Timeframe.

    Einzige Quelle ist BARS_PER_YEAR aus dem Feature-Engine-Modul — dieselbe
    Tabelle, mit der die realisierte Volatilität der Indikatoren annualisiert
    wird. Zwei Tabellen mit denselben Zahlen wären zwei Tabellen, die
    auseinanderlaufen können.
    """
    return float(BARS_PER_YEAR.get(timeframe, 252.0))


def _clean_series(values: pd.Series | None) -> pd.Series:
    """
    Equity-Reihe als saubere float-Series: nicht-numerische und nicht-endliche
    Werte fallen heraus, der Index wird sortiert.

    Entfernen statt Füllen: eine per ffill aufgefüllte Lücke sähe wie eine Bar
    ohne Bewegung aus und drückte die gemessene Volatilität nach unten — genau
    die Art stiller Fälschung, gegen die §47 steht.
    """
    if values is None:
        return pd.Series(dtype=float)
    s = pd.Series(values)
    if s.empty:
        return pd.Series(dtype=float, index=s.index)
    s = pd.to_numeric(s, errors="coerce").astype(float)
    s = s[np.isfinite(s)]
    try:
        if not s.index.is_monotonic_increasing:
            s = s.sort_index()
    except TypeError:
        # Nicht sortierbarer Index (gemischte Typen) — dann bleibt die
        # Reihenfolge wie geliefert, statt hier zu werfen.
        pass
    return s


def _returns(eq: pd.Series) -> pd.Series:
    """
    Einfache Bar-Renditen.

    Einfach statt logarithmisch, weil Drawdown, Endkapital und Rendite dieselbe
    Kette bilden müssen: das Depot erlebt geometrische Renditen, keine
    additiven Logs. Bars mit nicht-positivem Vorgängerwert ergeben keine
    Rendite und fallen heraus.
    """
    if len(eq) < 2:
        return pd.Series(dtype=float)
    prev = eq.shift(1)
    r = eq / prev.where(prev > 0.0) - 1.0
    return r[np.isfinite(r)]


def _clean_trades(trades: pd.DataFrame | None) -> pd.DataFrame:
    """
    Trade-Journal prüfen. Leer ist erlaubt, unvollständig nicht.

    Ein leeres Journal heißt "keine Trades" — bei einem System, dessen Default
    NO TRADE ist, der erwartete Normalfall und kein Fehler. Fehlende Spalten in
    einem nicht-leeren Journal heißen dagegen "der Aufrufer hat das falsche
    Objekt übergeben", und dafür ist eine Ausnahme die richtige Antwort: eine
    Wand aus None sähe aus wie "zu wenig Daten" und wäre von einem echten
    Ergebnis nicht zu unterscheiden.
    """
    if trades is None:
        return pd.DataFrame(columns=list(REQUIRED_TRADE_COLUMNS))
    if not isinstance(trades, pd.DataFrame):
        raise ValueError("trades muss ein DataFrame sein")
    if trades.empty:
        return trades

    missing = [c for c in REQUIRED_TRADE_COLUMNS if c not in trades.columns]
    if missing:
        raise ValueError(f"trades fehlen Spalten: {missing}")
    return trades


def _to_utc(values: pd.Series) -> pd.Series:
    """
    Zeitstempel als UTC-bewusste Series.

    Naive und zonenbehaftete Zeitstempel im selben Journal sind sonst nicht
    vergleichbar und werfen beim ersten Vergleich. utc=True vereinheitlicht
    beides; unparsbare Werte werden NaT und fallen später heraus, statt auf
    einen erfundenen Ersatzzeitpunkt gesetzt zu werden.
    """
    return pd.to_datetime(pd.Series(values), errors="coerce", utc=True)


def _format_field(value: object, kind: str) -> str:
    """Eine Scorecard-Zelle nach Typkürzel formatieren."""
    if kind == "int":
        return _int(value)
    if kind == "pct":
        return _pct(value)
    if kind == "pct+":
        return _pct(value, sign=True)
    if kind == "num+":
        return _num(value, sign=True)
    return _num(value)


def _pct(value: object, digits: int = 1, sign: bool = False) -> str:
    """Bruchteil als Prozent; None und nicht-endliche Werte werden 'n/a'."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "n/a"
    if not np.isfinite(value):
        return "n/a"
    return format(float(value), f"{'+' if sign else ''}.{digits}%")


def _num(value: object, digits: int = 2, sign: bool = False) -> str:
    """Zahl mit fester Nachkommastelle; None wird 'n/a', nie 0.00."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "n/a"
    if not np.isfinite(value):
        return "n/a"
    return format(float(value), f"{'+' if sign else ''}.{digits}f")


def _int(value: object) -> str:
    """Ganzzahl; None wird 'n/a'."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return "n/a"
    if not np.isfinite(value):
        return "n/a"
    return f"{int(value):d}"


def _duration(value: pd.Timedelta | None) -> str:
    """Haltedauer kompakt; None wird 'n/a'."""
    if not isinstance(value, pd.Timedelta) or pd.isna(value):
        return "n/a"
    hours = value.total_seconds() / 3600.0
    return f"{hours / 24.0:.1f}d" if hours >= 48.0 else f"{hours:.1f}h"
