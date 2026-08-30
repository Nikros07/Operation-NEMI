# Erster Backtest — Ergebnis

**Datum:** 2026-08-29
**Zeitraum:** 2019-01-02 bis 2026-08-27 (7,7 Jahre)
**Universum:** 161 Symbole, Tagesdaten
**Startkapital:** 1.000 EUR
**Benchmark:** SPY, Buy-and-hold inklusive Dividenden

---

## Das Ergebnis

| Profil | Trades | Endkapital | Rendite | Benchmark | Differenz |
|---|---|---|---|---|---|
| Conservative | **0** | 1.000,00 € | +0,00 % | +227,41 % | **−227,41 %** |
| Balanced | 77 | 1.171,23 € | +17,12 % | +227,41 % | **−210,29 %** |
| Aggressive | 195 | 1.352,65 € | +35,26 % | +227,41 % | **−192,15 %** |

| Profil | Trefferquote | Erwartung | Max. Drawdown | Sharpe | Profit Factor |
|---|---|---|---|---|---|
| Balanced | 22 % | +0,24 R | 13 % | 0,21 | 1,56 |
| Aggressive | 33 % | +0,08 R | 28 % | 0,24 | 1,22 |

**Keins der sechs Setups rechtfertigt in dieser Form den Einsatz von Kapital.**

Die Erwartung ist zwar positiv, aber so klein, dass sie über 7,7 Jahre nicht
gegen simples Halten des Marktes ankommt. Ein Sharpe von 0,21 ist auch absolut
schwach, nicht nur im Vergleich.

---

## Drei Befunde, die zählen

### 1. Conservative kann bei 1.000 EUR strukturell nicht handeln

Null Trades in 7,7 Jahren, und zwar nicht aus Mangel an Signalen, sondern weil
jede einzelne Position am Kostengate scheiterte:

```
round-trip cost 2.15 EUR is 71.6% of the 3.00 EUR risked
```

Die Rechnung dahinter ist simpel und vernichtend. Conservative riskiert 0,5 %
je Trade, also **5 EUR** bei 1.000 EUR Depot. Nach Deckelung bleiben real oft
nur 3 EUR Risiko übrig. Round-Trip-Kosten liegen bei rund **2,15 EUR** — also
bei 43 bis 72 % des riskierten Betrags.

Das Profil ist bei diesem Kapital nicht konservativ, sondern **unbenutzbar**.
Briefing §27 hat genau davor gewarnt; jetzt ist es beziffert. Conservative
braucht ungefähr **5.000 bis 10.000 EUR**, bevor es überhaupt handlungsfähig
wird.

### 2. Der Vergleichszeitraum war außergewöhnlich

SPY hat in diesen 7,7 Jahren **+227 %** gemacht. Eine long-lastige
Buy-and-hold-Position in einem der stärksten Bullenmärkte der Geschichte zu
schlagen, ist schwer — und ein System, das nur 10 bis 25 Trades pro Jahr macht
und dazwischen in Kasse sitzt, hat strukturell kaum eine Chance.

Das entschuldigt das Ergebnis nicht, aber es ordnet es ein: die Frage ist nicht
nur „schlägt NEMI den Markt", sondern auch „in welchem Marktregime". Ein
Walk-forward über Teilperioden (§34) muss zeigen, ob es Phasen gibt, in denen
das Bild kippt — etwa 2022, als der Benchmark selbst zweistellig verlor.

### 3. Die Risikokontrolle funktioniert

Bei Aggressive wurden **916 Signale von der Drawdown-Leiter blockiert**, 48
weitere von der Positionsgrenze. Der maximale Drawdown blieb bei 28 % und damit
innerhalb der für das Profil definierten Grenze.

Das ist der Teil, der hält: das System verliert nicht die Kontrolle, es findet
nur keinen Vorteil.

---

## Was das Ergebnis nicht ist

Es ist **kein** Beweis, dass die Setups wertlos sind. Es fehlen noch:

- **Walk-forward und Out-of-Sample (§34).** Der Lauf nutzt eine einzige
  Parametrisierung über den gesamten Zeitraum. Ob die Schwellen in Teilperioden
  stabil sind, ist ungeprüft.
- **Angepasste Score-Gewichte (§18).** Die Gewichte sind gleichverteilte
  Platzhalter. Kein Backtest hat je gemessen, welche Komponente überhaupt
  Information trägt.
- **Monte-Carlo-Einordnung (§35).** Bei 77 Trades ist unklar, wie viel des
  Ergebnisses Zufall ist. Ein Bootstrap über die R-Verteilung würde zeigen, wie
  breit die Streuung wirklich ist.

Es ist aber auch **keine** Grundlage, um Kapital einzusetzen. Und es ist genau
die Antwort, die Apex Capital nie geben konnte: dort hätte dieselbe Strategie
gehandelt, weil sie handeln musste, und das Ergebnis wäre als Betriebsrauschen
durchgegangen.

---

## Nächste Schritte, nach Priorität

1. **Walk-forward über Teilperioden.** Gibt es Regime, in denen die Setups
   funktionieren? Wenn ja, welche — und lässt sich das Regime vorab erkennen?
2. **Kostenmodell gegen die Realität halten.** 2,15 EUR Round-Trip sind eine
   Annahme. Bei einem Broker mit 1 EUR Pauschale und engen Spreads sieht die
   Rechnung anders aus, und Conservative würde handlungsfähig.
3. **Score-Gewichte an realisierten Trades fitten** — mit strikter Trennung von
   Trainings- und Testzeitraum, sonst misst man sich selbst.
4. **Setups einzeln auswerten.** 77 Trades über sechs Setups sind rund 13 je
   Setup. Möglicherweise trägt eins das Ergebnis und fünf verwässern es.
5. **Benchmark ehrlich erweitern.** Ein reines Aktien-Long-System gegen SPY zu
   messen ist fair; ein System, das auch shortet, sollte zusätzlich gegen ein
   60/40-Portfolio antreten.

Bis eine dieser Antworten vorliegt, bleibt NEMI im Beobachtungsmodus.
