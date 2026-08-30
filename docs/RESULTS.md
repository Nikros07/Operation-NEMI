# Backtest-Bericht — Profitabilität

**Stand:** 2026-08-29
**Zeitraum:** 2019-01-02 bis 2026-08-27 (7,7 Jahre)
**Universum:** 161 Symbole, Tagesdaten · **Startkapital:** 1.000 EUR
**Benchmark:** SPY, Buy-and-hold inklusive Dividenden (**+227,4 %**)

---

## Kurzfassung

**NEMI ist in der jetzigen Form nicht profitabel.** Die Erwartung ist negativ,
und zwar mit belastbarer statistischer Sicherheit. Zwei der sechs Setups sind
eindeutig verlustbringend, zwei sind vielversprechend, aber unbewiesen, und
jedes Jahr seit 2020 ist negativ.

| Profil | Trades | Rendite | Max. DD | Sharpe | Erwartung |
|---|---|---|---|---|---|
| Conservative | 0 | — | — | — | bei 1.000 € nicht handelbar |
| Balanced | 128 | **−5,7 %** | 30,3 % | −0,00 | −0,01 R |
| Aggressive | 353 | **−28,7 %** | 63,1 % | −0,06 | −0,10 R |

---

## 1. Ein Bug ließ Verluste wie Gewinne aussehen

Der erste Lauf meldete für Aggressive **+35,3 %**. Diese Zahl war korrekt
berechnet, die Trades waren echt, der Drawdown war real — und das Ergebnis
trotzdem wertlos.

Ursache: Die Drawdown-Leiter maß gegen den **Allzeithöchststand**. Am 03.11.2022
erreichte der Drawdown exakt 28,3 %, die aggressive Leiter setzte den
Risikomultiplikator auf 0,0, und damit wurden neue Positionen gesperrt. Ohne
offene Positionen bewegt sich die Equity nicht; ohne Bewegung sinkt der
Drawdown nicht. Das Depot war **drei Jahre und zehn Monate eingefroren**, 916
Signale wurden blockiert.

Das System hatte sich direkt nach seiner besten Phase ausgesperrt und den Stand
konserviert. Die Jahre 2023 bis 2026, in denen die Strategie verliert, hat es
nie erlebt.

| | mit Sperre | ohne Sperre |
|---|---|---|
| Aggressive | +35,3 % | **−28,7 %** |
| Balanced | +17,1 % | **−5,7 %** |

**Behebung:** Für die Risikosteuerung wird der Drawdown jetzt über ein
rollierendes Fenster (252 Bars) gemessen — bleibt die Equity flach, verfällt der
Referenzhöchststand und das System wird wieder handlungsfähig. Berichtet wird
weiter der Allzeit-Drawdown. Gesteuert wird erholbar, berichtet wird ehrlich.
Drei Regressionstests halten das fest.

---

## 2. Die einzelnen Setups

353 Trades, voller Zeitraum. Konfidenzintervalle aus 4.000 Bootstrap-Pfaden.

| Setup | N | Quote | Erw. R | Summe R | 95-%-KI | Pfade negativ |
|---|---|---|---|---|---|---|
| trend_breakout_long | 86 | 30,2 % | **+0,28** | +23,9 | [−0,22, +1,00] | 17 % |
| range_reversion_long | 54 | 50,0 % | **+0,24** | +12,8 | [−0,09, +0,59] | **7 %** |
| trend_breakdown_short | 10 | 10,0 % | −0,39 | −3,9 | zu wenige Trades | — |
| trend_pullback_short | 11 | 0,0 % | −0,52 | −5,7 | zu wenige Trades | — |
| trend_pullback_long | 41 | 12,2 % | **−0,44** | −18,2 | [−0,65, −0,21] | **100 %** |
| range_reversion_short | 151 | 25,8 % | **−0,29** | −43,1 | [−0,46, −0,10] | **100 %** |

Drei Lesarten:

**Zwei Setups sind eindeutig verlustbringend.** Bei `range_reversion_short` und
`trend_pullback_long` liegt das gesamte Konfidenzintervall unter null — kein
einziger von 4.000 Bootstrap-Pfaden ist positiv. Zusammen kosten sie **−61,3 R**.

**`range_reversion_short` ist das häufigste Setup.** 151 von 353 Trades, also
43 % der gesamten Aktivität, entfallen auf das schlechteste Setup. Das System
handelt am meisten dort, wo es am schwächsten ist.

**Zwei Setups sind positiv, aber unbewiesen.** `trend_breakout_long` und
`range_reversion_long` liefern zusammen +36,7 R. Beide Konfidenzintervalle
berühren jedoch die Null. `range_reversion_long` ist mit nur 7 % negativen
Pfaden der überzeugendste Kandidat — trotz der kleineren Stichprobe.

Anmerkung zur Ehrlichkeit: Im ersten Lauf hatte `trend_breakout_long` eine
Erwartung von +1,04 R über 34 Trades. Über den vollen Zeitraum sind es +0,28 R
über 86 Trades. Der Wert hat sich fast geviertelt, sobald mehr Daten dazukamen —
ein Musterbeispiel dafür, warum kleine Stichproben trügen.

---

## 3. Richtung

| Richtung | N | Erwartung | Summe |
|---|---|---|---|
| LONG | 181 | **+0,10 R** | +18,5 R |
| SHORT | 172 | **−0,31 R** | −52,7 R |

Shorts machen die Hälfte der Trades aus und verlieren durchgehend. In einem
Markt mit +227 % Aufwärtsdrift ist das strukturell und nicht überraschend — es
bedeutet aber, dass die Short-Setups in dieser Form keine Existenzberechtigung
haben.

---

## 4. Der Befund, der am meisten wiegt: alles hing an 2020

| Jahr | Trades | Erwartung | Summe R |
|---|---|---|---|
| 2019 | 45 | +0,01 | +0,3 |
| **2020** | 65 | **+0,53** | **+34,3** |
| 2021 | 78 | −0,14 | −10,9 |
| 2022 | 42 | −0,36 | −15,1 |
| 2023 | 43 | −0,41 | −17,6 |
| 2024 | 38 | −0,33 | −12,7 |
| 2025 | 28 | −0,33 | −9,2 |
| 2026 | 14 | −0,24 | −3,4 |

**Jedes Jahr nach 2020 ist negativ.** Die gesamte positive Leistung stammt aus
einem einzigen Jahr — dem Corona-Crash samt Erholung, also einer Phase extremer
Volatilität mit ausgeprägten Trends in beide Richtungen.

Das ist die schärfste Aussage des ganzen Berichts. Eine Strategie, die in genau
einem außergewöhnlichen Jahr funktioniert und in sieben normalen verliert, hat
keinen Vorteil — sie hat eine Regimeabhängigkeit.

---

## 5. Nebenbefunde

**Kosten wirkten als Qualitätsfilter.** Niedrigere Gebühren ließen mehr Trades
das Kostengate passieren (195 → 368), und die zusätzlichen waren schlechter
(Erwartung 0,08 → 0,02 R). Kein Argument für hohe Gebühren, aber ein deutlicher
Hinweis, dass die Signalschwelle zu locker steht.

**Conservative braucht mehr Kapital.** Bei 1.000 EUR null Trades — jede Position
scheiterte am Kostengate, weil 2,15 EUR Round-Trip-Kosten 43 bis 72 % des
riskierten Betrags ausmachten. Ab 2.500 EUR wird das Profil handlungsfähig.

**Die Risikokontrolle funktioniert.** Positionsgrenzen, Kassenschwelle und
Korrelationslimits greifen wie vorgesehen. Das System verliert nicht die
Kontrolle — es findet nur keinen Vorteil.

---

## 6. Empfehlung

**Kein Kapital.** Weder real noch als Paper-Trading mit Erwartungshaltung.

Konkrete nächste Schritte, nach Priorität:

1. **`range_reversion_short` und `trend_pullback_long` streichen.** Beide
   Konfidenzintervalle liegen vollständig unter null, und für beide gibt es eine
   strukturelle Erklärung. Das ist keine Kurvenanpassung, sondern das Entfernen
   von Komponenten, die nachweislich schaden.

2. **Walk-forward statt In-Sample-Auswahl.** Die verbleibenden zwei Setups auf
   einem Trainingszeitraum auswählen und auf zurückgehaltenen Daten testen.
   Würde man sie auf denselben Daten auswählen, auf denen sie gemessen wurden,
   wäre das genau die Überanpassung, vor der §39 warnt.

3. **Regimeabhängigkeit untersuchen.** Wenn die Strategie nur bei hoher
   Volatilität funktioniert, ist die entscheidende Frage, ob sich dieses Regime
   *vorab* erkennen lässt. Die Regime-Engine existiert bereits — bislang steuert
   sie nur die Positionsgröße, nicht die Teilnahme.

4. **Short-Setups grundsätzlich überdenken.** −0,31 R über 172 Trades ist kein
   Feinschliff-Problem.

---

## Was dieser Bericht wert ist

Apex Capital hätte die +35,3 % ausgeliefert. Die Zahl war korrekt berechnet, die
Trades waren echt, und ein System, das handeln muss, hätte die Frage nie
gestellt, warum nach 2022 nichts mehr passierte.

Aufgefallen ist der Fehler durch eine leere Zeile in der Jahrestabelle. Das ist
der eigentliche Ertrag dieses Projektstands: nicht eine funktionierende
Strategie, sondern ein Apparat, der zuverlässig sagen kann, dass eine Strategie
nicht funktioniert.
