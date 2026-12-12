> Technischer Stand des Projekts. Die Projektbeschreibung steht in der
> [README](../README.md).

<div align="center">

# NEMI

**Quantitatives Research- und Portfolio-System**

[![Python](https://img.shields.io/badge/PYTHON-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](#stack)
[![FastAPI](https://img.shields.io/badge/FASTAPI-ASYNC-009688?style=for-the-badge&logo=fastapi&logoColor=white)](#stack)
[![Docker](https://img.shields.io/badge/DEPLOY-RAILWAY-8b5cf6?style=for-the-badge&logo=railway&logoColor=white)](#deployment)
[![Tests](https://img.shields.io/badge/TESTS-422-22c55e?style=for-the-badge)](#tests)

[![Modus](https://img.shields.io/badge/MODUS-BEOBACHTUNG-f59e0b?style=for-the-badge)](#status)
[![Kapital](https://img.shields.io/badge/KAPITAL-KEINS-ef4444?style=for-the-badge)](#status)
[![Backtest](https://img.shields.io/badge/BACKTEST-KEIN%20EDGE-ef4444?style=for-the-badge)](#status)
[![Universum](https://img.shields.io/badge/UNIVERSUM-161%20SYMBOLE-4d9fff?style=for-the-badge)](#universum)

</div>

---

## Status — bitte zuerst lesen

**NEMI handelt nicht.** Der Backtester existiert und ist gelaufen: über 7,7
Jahre und 161 Symbole zeigt keines der sechs Setups einen belegten Vorteil,
und das beste fällt im Walk-forward in allen vier Testfenstern durch (siehe
[docs/RESULTS.md](RESULTS.md)). Was läuft, sammelt Marktdaten und zeigt an,
welche Kandidaten der Scanner sähe. Kein Endpunkt eröffnet, schließt oder
verwaltet eine Position.

Die Score-Gewichte sind gleichverteilte Platzhalter, weil es bisher keinen Beleg
gibt, welche Komponenten überhaupt Information tragen. Die Zahlen im Dashboard
sind Beobachtung, kein Signal.

Echtes Kapital erst, wenn Out-of-Sample-Tests positive Erwartung belegen. Nach
dem aktuellen Stand ist das nicht der Fall.

---

## Wozu

NEMI ist die zweite Fassung von [Apex Capital](https://github.com/Nikros07/Apex-Capital)
und übernimmt dessen Infrastruktur — Datenzugriff, Indikator-Mathematik,
deterministische Risikoformeln, Dashboard-Transport, Railway-Setup. Ersetzt wird
die Entscheidungsarchitektur.

Der Unterschied in einem Satz:

> Apex Capital war gebaut, um zu handeln, und suchte Belege zur Rechtfertigung.
> NEMI wägt Belege ab und handelt nur, wenn sie es tragen.

Apex hatte vier unabhängige Pfade, die am Ende jedes Scans einen Trade
erzwangen — inklusive eines Bypasses, der das LLM übersprang und ein
`fake_result` mit `verdict: INVEST` direkt an `execute_buy` gab. Der Prompt des
entscheidenden Agenten lautete: *„Sitting in cash is a missed opportunity …
default to INVEST."*

In NEMI ist **NO TRADE das Standardergebnis**, kein Fehlerfall. Es existiert
kein Fallback-Pfad, und es darf keiner hinzukommen.

Die vollständige Analyse steht in [docs/AUDIT.md](docs/AUDIT.md), die
ursprüngliche Projektvision in [docs/VISION.md](docs/VISION.md).

---

## Architektur

```mermaid
flowchart TD
    Y[Yahoo Finance] --> I[Ingestion]
    I --> V{Datenqualitäts-Gate}
    V -->|verworfen| X[nicht handelbar<br/>protokolliert]
    V --> A[(Lokales Archiv<br/>SQLite)]
    A --> F[Technik-Engine<br/>kausal, verifiziert]
    F --> M[Multi-Timeframe<br/>leckfrei ausgerichtet]
    M --> R[Regime-Engine<br/>Trend x Volatilität]
    R --> S[Setup-Bibliothek<br/>6 Setups, 3 Regimes]
    S --> C[Composite Score<br/>0-100]
    C --> D{Entscheidung}
    D -->|Normalfall| N[NO TRADE]
    D --> P[Kandidat]
    P --> H[Mensch prüft]
```

Ein Motor, drei Profile (`conservative` / `balanced` / `aggressive`) plus
Benchmark. Die Profile sind reine Konfiguration — im Entscheidungspfad wird
nirgends auf den Profilnamen verzweigt.

### Was gebaut ist

| Komponente | Stand |
|---|---|
| Datenschicht: Ingestion, Validierung, lokales Archiv | fertig |
| Corporate Actions, Split-Adjustierung beim Lesen | fertig |
| Technik-Engine, kausal, gegen Look-ahead verifiziert | fertig |
| Multi-Timeframe-Ausrichtung | fertig |
| Regime-Engine, empirisch kalibriert | fertig |
| Setup-Bibliothek, 6 Setups, beide Richtungen | fertig |
| Scanner, Composite Score, Ranking | fertig |
| Web-Service + Dashboard + Scheduler | fertig |
| Expected Value, Decision Engine | fertig |
| Risiko, Sizing, Portfolio, Korrelation | fertig |
| Backtester, Walk-forward, Monte Carlo | fertig — erster Lauf negativ, siehe [docs/RESULTS.md](RESULTS.md) |
| **Paper Trading, Human-in-the-Loop** | offen |

Die ersten drei sind als Bibliothek fertig und über `python -m nemi.cli
backtest` erreichbar, aber noch nicht an den Web-Service angebunden — das
Ergebnis in RESULTS.md ist negativ, und §41 verbietet den Schritt zu Paper
Trading, solange keine Konfiguration positive Out-of-Sample-Erwartung zeigt.

---

## Drei Eigenschaften, die das System tragen

**Rohpreise, Adjustierung beim Lesen.** yfinance adjustiert per Default
rückwirkend für Splits *und* Dividenden. In einem inkrementellen Archiv macht
das die Historie veränderlich: jede Dividende schreibt alle früheren Preise um,
und alte Zeilen behalten die Adjustierungsfaktoren von damals, während neue die
aktuellen nutzen — eine Sprungstelle an jeder Fetch-Grenze. NEMI speichert, was
der Markt gedruckt hat, und hält Corporate Actions in einer eigenen Tabelle.
Splits werden beim Lesen eingerechnet, Dividenden nicht: die sind Cashflow ans
Portfolio, keine Preiskorrektur.

**`ts` ist die Bar-Öffnung, gelesen wird auf Bar-Schluss.**
`load_bars(as_of=T)` liefert nur Bars, die bis `T` fertig waren. Look-ahead-Bias
ist damit strukturell ausgeschlossen statt bloß per Konvention vermieden.
Dieselbe Funktion bedient Scanner und Backtester — was der Backtester sieht, ist
exakt das, was der Scanner gesehen hätte.

**Bei schlechten Daten wird nicht gehandelt.** Kaputte Bars werden verworfen,
nie repariert. Eine Lücke bleibt eine Lücke. Fällt der Anbieter aus, entsteht
kein Signal, sondern ein Log-Eintrag.

---

## Was Messungen korrigiert haben

Jeder dieser Fehler war unsichtbar, bis die Verteilung der Ausgabe angeschaut
wurde — und jeder hätte alles Nachgelagerte still verschlechtert.

**Der EMA-Stack unterscheidet fast nichts.** Über 400 Bars ist er zu 82 % bei
einer reinen Sinuswelle geordnet und zu 77 % bei Rauschen. Als Trend-Kriterium
klassifizierte er 77 % einer Oszillation als Trend. Ersetzt durch Kaufmans
Efficiency Ratio für die *Stärke*; Stack und Steigung liefern nur noch die
*Richtung*.

**Ein Range-Detektor, der Ausbrüche fadete.** „Kurs nahe am letzten Swing-High"
trifft in einem driftenden Markt fast permanent zu — 4.649 Shorts gegen 866
Longs. Position wird jetzt als Anteil der Range-Breite gemessen, mit Kurs
zwischen beiden Rändern.

**Ein Volatilitätsfilter mit versteckter Richtungsschlagseite.** `atr_pct`
teilt durch den Kurs, liest sich also mechanisch höher, wenn der Kurs tief
steht. Auf einer perfekt symmetrischen Schwingung ergab das **2 Longs gegen 59
Shorts** — aus einem Filter ohne jeden Richtungsterm. Geprüft wird jetzt
Volatilitäts-*Ausweitung*, was ohnehin gemeint war.

**Ein Archiv, das kurz blieb.** Inkrementelle Läufe verschieben nur die
Vorderkante. Ein mit kurzem Backfill angelegtes Symbol behielt 550 Bars neben
2.066 der anderen — eine stille Verzerrung für jeden Backtest darüber.

---

## Universum

161 liquide Symbole (§6: breit scannen, selektiv handeln): US-Large-Caps über
alle Sektoren, Broad- und Sektor-ETFs, international, Anleihen, Rohstoffe.
Breite ist der ehrliche Hebel für Handelsfrequenz — rund 10 % der Marktzeit ist
trendend, ein enges Universum erzwingt sonst die Wahl zwischen Stillstand und
gelockerten Schwellen.

Krypto liegt bewusst außerhalb des Standard-Scans (`CRYPTO_UNIVERSE`): 24/7
ohne Session-Struktur, und §7 warnt davor, alle Anlageklassen mit identischer
Logik zu behandeln.

---

## Bedienung

```bash
pip install -r requirements-dev.txt

python -m nemi.cli ingest --timeframes 1d --backfill 3000   # Archiv aufbauen
python -m nemi.cli status                                    # Abdeckung
python -m nemi.cli scan                                      # Kandidaten
python -m nemi.cli bars SPY --limit 20 --as-of 2026-06-01    # Bars ansehen
python -m nemi.cli backtest --start 2019-01-01                # Profile + Scorecard

uvicorn nemi.service.app:app --port 8000                     # Dashboard
pytest                                                        # Tests
```

Der `--as-of`-Schalter ist überall dieselbe No-Look-ahead-Sperre wie im
Backtester.

---

## Deployment

Railway, Docker, persistentes Volume auf `/data`. Vollständige Anleitung in
[docs/DEPLOY.md](docs/DEPLOY.md).

Ein Punkt ist nicht optional: **ohne gemountetes Volume ist das Archiv nach
jedem Redeploy leer.**

---

## Stack

Python 3.11 · pandas · yfinance · SQLite · FastAPI · APScheduler · Docker

Bewusst ohne: Microservices, Cloud-Datenbank, bezahlte Marktdaten-APIs. Ein
Nutzer, ein Portfolio, geringe laufende Kosten (§43).

Keine AI im quantitativen Kern (§29). Deterministisches Python besitzt jede
Zahl, die Kapital berührt. Eine AI-Schicht für Nachrichten und Kontext kommt
erst, wenn der Kern belegt ist — und NEMI läuft ohne sie vollständig weiter.

---

## Tests

422 Tests. Die tragenden prüfen Eigenschaften, nicht Zeilen:

- Jedes Feature wird auf abgeschnittenen Daten neu berechnet; die Überlappung
  muss exakt übereinstimmen — so wird Kausalität bewiesen statt behauptet.
- Der naive Multi-Timeframe-Fehler (`reindex().ffill()`) ist als Gegenbeispiel
  festgehalten, damit der Kontrast sichtbar bleibt.
- Scanner-Scores müssen eine Vollhistorien-Berechnung auf 1e-6 reproduzieren.
- Ein Signal darf zu seiner eigenen Bar-Öffnung nicht sichtbar sein.

```bash
pytest -q
```

---

<div align="center">
<sub>Erst Forschung, dann Kapital.</sub>
</div>
