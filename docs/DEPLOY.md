# NEMI auf Railway

## Was hier deployt wird — und was nicht

Deployt wird ein **Datensammler**, kein Trading-System.

Es gibt bisher keinen Backtester, und keins der sechs Setups ist validiert. Der
Job holt Marktdaten, schreibt sie ins Archiv und protokolliert, was der Scanner
gerade sehen *würde*. Er führt nichts aus, verwaltet kein Kapital und trifft
keine Entscheidungen.

Der Grund, trotzdem schon jetzt zu deployen, ist die Datenlage: das Archiv muss
wachsen, und je früher es anfängt, desto mehr Historie steht dem Backtester
später zur Verfügung.

## Betriebsform: Dauerdienst nach Apex-Muster

Aufbau bewusst wie bei Apex Capital, weil dieses Muster auf Railway
nachweislich läuft: FastAPI mit `lifespan`, `/health` als Healthcheck,
WebSocket mit Heartbeat, APScheduler im selben Prozess, träge Importe für einen
schnellen Start.

Zwei Jobs:

| Job | Zeitplan (UTC) | Inhalt |
|---|---|---|
| `intraday` | `*/30` zwischen 13–21 Uhr, Mo–Fr | 1h/15m/5m nachziehen, dann scannen |
| `daily` | 22:30, Mo–Fr | alle Timeframes inkl. 1d, dann scannen |

22:30 UTC liegt sicher nach US-Schluss — 20:00 UTC in der Sommerzeit, 21:00 UTC
im Winter.

**Der Datenverlust-Aspekt.** Yahoo liefert je Intervall unterschiedlich weit
zurück:

| Timeframe | Rückwirkend verfügbar | Verlustrisiko |
|---|---|---|
| 1d | unbegrenzt | keins |
| 1h | 730 Tage | keins |
| 15m / 5m | 60 Tage | keins bei regelmäßigem Lauf |
| **1m** | **30 Tage** | **hoch** — wird deshalb nicht gesammelt |

Ohne 1m ist nichts zeitkritisch: selbst nach zwei Wochen Ausfall holt der
nächste Lauf alles nach. Wer die Kosten weiter drücken will, kann den Dienst
deshalb auch als reinen Cron-Job fahren — `python -m nemi.jobs` erledigt genau
einen Zyklus und beendet sich. Der Dauerdienst existiert für Dashboard und
Sichtbarkeit, nicht aus Datennot.

## Einrichtung

### 1. Service anlegen

Neues Railway-Projekt, Repo verbinden. `railway.json` konfiguriert Build
(Dockerfile) und Healthcheck (`/health`) bereits.

### 2. Volume mounten — der kritische Schritt

**Mount-Pfad: `/data`**

Ohne Volume liegt die Datenbank im Container-Dateisystem und ist nach **jedem
Redeploy weg**. Bei Tagesdaten wäre das nur lästig, bei 5m/15m kostet es je nach
Ausfalldauer echte Historie.

Größenordnung, gemessen an ~94,5 Bytes pro Bar:

| Timeframe | Bars/Jahr (161 Symbole) | Speicher/Jahr |
|---|---|---|
| 1d | 40.572 | ~4 MB |
| 1h | 263.754 | ~25 MB |
| 15m | 1.055.016 | ~100 MB |
| 5m | 3.165.048 | ~300 MB |
| **Summe** | | **~430 MB/Jahr** |

1 GB Volume reicht damit gut zwei Jahre.

### 3. Umgebungsvariablen

| Variable | Wert | Zweck |
|---|---|---|
| `NEMI_DB_PATH` | `/data/nemi.db` | Im Dockerfile bereits gesetzt |
| `NEMI_TIMEFRAMES` | `1d,1h,15m,5m` | Was gesammelt wird |
| `NEMI_INTRADAY_TIMEFRAMES` | `1h,15m,5m` | Was der Intraday-Job nachzieht |
| `NEMI_INTRADAY_CRON` | `*/30` | Minutenfeld des Intraday-Jobs |
| `NEMI_CONCURRENCY` | `4` | Höher = mehr RAM. Auf dem Starter-Plan nicht erhöhen |
| `NEMI_SCAN_ON_BOOT` | `1` | Nach dem Start einmal scannen, damit das Dashboard nicht leer ist |
| `NEMI_LOG_LEVEL` | `INFO` | |
| `NEMI_BOOTSTRAP` | `1` | Leeres Archiv beim Start automatisch befüllen |
| `NEMI_BACKFILL_DAYS` | `1500` | Historie der Erstbefüllung, in Tagen |

`PORT` setzt Railway selbst — nicht manuell setzen.

Keine API-Keys nötig. NEMI nutzt bisher ausschließlich Yahoo Finance und
braucht weder OpenRouter noch Tavily — die AI-Schicht kommt erst, wenn der
quantitative Kern belegt ist (§31).

### 4. Erster Lauf — passiert von selbst

**Nichts zu tun.** Findet der Dienst beim Start ein leeres Archiv, stößt er die
Erstbefüllung automatisch an. Ohne das stünde das Dashboard bis zum ersten
geplanten Lauf leer da, und das sähe nach einem Defekt aus, obwohl nur noch
keine Daten da sind.

Der Ablauf beim ersten Start:

1. Healthcheck antwortet sofort (Railway wertet den Deploy als erfolgreich)
2. Fünf Sekunden später beginnt der Ingest im Hintergrund
3. Nach 10–25 Minuten ist das Archiv gefüllt, ein Scan läuft, das Dashboard steht
4. Ab dann übernimmt der Scheduler; Folgeläufe brauchen ein bis zwei Minuten

Steuerbar über `NEMI_BACKFILL_DAYS` (Standard 1500 Tage ≈ 6 Jahre) und
abschaltbar über `NEMI_BOOTSTRAP=0`.

Manuell nachziehen lässt sich das jederzeit über die Railway-Shell:

```bash
NEMI_BACKFILL_DAYS=3000 python -m nemi.jobs
```

`NEMI_BACKFILL_DAYS` wirkt auch **rückwärts** über ein bestehendes Archiv. Das
ist wichtig: inkrementelle Läufe verschieben nur die Vorderkante, und ein mit zu
kurzem Backfill angelegtes Symbol behielte sonst dauerhaft weniger Historie als
der Rest des Universums — eine stille Verzerrung für jeden Backtest darüber.

`NEMI_BACKFILL_DAYS` wirkt seit dem Fix auch **rückwärts** über ein bereits
bestehendes Archiv. Das ist wichtig: inkrementelle Läufe verschieben nur die
Vorderkante, und ein mit zu kurzem Backfill angelegtes Symbol behielte sonst
dauerhaft weniger Historie als der Rest des Universums — eine stille Verzerrung
für jeden Backtest darüber. Wer die Historie später verlängern will, setzt die
Variable erneut und stößt `nemi.jobs` noch einmal an.

## Kosten

Auf dem 5-€-Plan mit großem Abstand im Rahmen:

- **Compute**: ~2 Minuten pro Werktag, also rund 45 Minuten im Monat. Bei
  Railways Abrechnung nach tatsächlicher Laufzeit sind das Cent-Beträge — ein
  Always-on-Service würde dagegen dauerhaft RAM belegen.
- **Volume**: unter 0,5 GB im ersten Jahr.
- **Egress**: der Ingest lädt, sendet aber praktisch nichts.

Der Löwenanteil der 5 € bleibt ungenutzt und steht später für den
Trading-Dienst bereit.

## Betrieb

**Läuft es?** Railway zeigt fehlgeschlagene Cron-Läufe an. Der Job liefert
bewusst aussagekräftige Exit-Codes: `0` wenn alle Symbole geholt wurden, `1`
sobald mindestens eines fehlschlägt. Ein stiller Teilausfall wäre genau die Art
von Fehler, die §47 verhindern soll.

**Was steht im Log?**

```
Ingest fertig in 74.3s: 648/648 ok, 12931 Bars geschrieben,
  Archiv 351275 Bars / 5049 Corporate Actions
Scan-Vorschau: scanned 161 | 0 failed data gate | 160 no setup | 1 candidates
  KO     SHORT range_reversion_short  entry=60.90 stop=62.31 ... score=75.4
```

Meistens steht dort `NO TRADE`. Das ist der Normalfall und kein Fehler — rund
10 % der Marktzeit ist überhaupt trendend, und die Setups sind selektiv.

**Archiv sichern.** Das Volume ist die einzige Kopie. Vor größeren Umbauten
lohnt ein `railway run` mit `sqlite3 /data/nemi.db ".backup /data/backup.db"`
oder ein Download über die Railway-Shell.

## Fallstricke

**`.dockerignore` und das `data/`-Muster.** Die Einträge sind mit führendem
Slash verankert: `/data` trifft nur das lokale Archivverzeichnis. Ein
unverankertes `data/` würde zusätzlich das Python-Paket `nemi/data/`
ausschließen, und der Build liefe durch, um erst zur Laufzeit mit `ImportError`
zu scheitern. Genau das ist Apex Capital passiert (Commit `15a244c`).

**Zeitzone.** Container laufen UTC. Der Cron-Ausdruck ist entsprechend in UTC zu
lesen, nicht in CET.

**Speicher.** `NEMI_CONCURRENCY` bestimmt, wie viele DataFrames gleichzeitig im
RAM liegen. Der Standard von 4 ist für den Starter-Plan gewählt; eine Erhöhung
beschleunigt den Lauf, kann den Container aber ins OOM-Limit treiben.

## Nächster Schritt

Sobald der Backtester belegt, dass ein Setup positive Erwartung hat, kommt ein
zweiter Service dazu: der eigentliche Scanner im Dauerbetrieb mit der
5-Minuten-Kadenz aus §10, Trade-Vorschlägen und Human-in-the-Loop-Freigabe
(§41). Bis dahin sammelt dieser Job nur Daten.
