<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Regressionsmodell weiß nichts von Zeit. Es sieht eine Tabelle aus Zeilen und Spalten und ist egal, welche Zeile
zuerst kam. Damit du trotzdem prognostizieren kannst, machst du aus der Vergangenheit Spalten: den Wert von gestern
(ein **Lag**, hier _Lag 1_), den Wert von vor einer Woche (_Lag 7_), das Mittel der letzten 7 Tage (ein **gleitendes
Mittel**) und Kalenderspalten wie den Wochentag. Jeder Tag wird zu einer Zeile, und das Ziel ist der Wert dieses Tages.

Das ergibt eine Prognose für einen Tag. Für die nächsten 28 Tage brauchst du einen Kniff, die **rekursive Prognose**:
Sag morgen voraus, hänge die Vorhersage an die Reihe an, nutze sie als „gestern“ für den Tag danach und mach so weiter.
Dabei können sich Fehler aufschaukeln.

Die Reihe sind die täglichen Zoobesucher (in Hundertern) mit Trend, Jahreszeit, Wochenend-Effekt und Feiertagen. Das
Modell sieht alles vor den letzten 56 Tagen. Die 28 Tage davor sind das Validierungsfenster, die letzten 28 Tage das
Testfenster.

Im Modus **Du** wählst du die Spalten. Die durchgezogene Linie ist deine ehrliche, rekursive Prognose. Die gestrichelte
Linie ist der **Einschritt-Check auf bekannten Daten**: Jede Vorhersage darf dort die echten Vortage sehen, so wie es
ein unvorsichtiger Backtest tut. Achte auf den Abstand zwischen beiden. Probiere dann die Falle aus, das Mittel aus heute und
gestern, das den heutigen Wert enthält.

<Simulation />

Im Modus **Algorithmus** wählt eine **gierige Vorwärtsauswahl** die Spalten. Sie beginnt mit nichts (die Prognose ist
das Trainingsmittel) und nimmt in jedem Schritt das ehrliche Feature hinzu, das den Validierungsfehler der rekursiven
Prognose am stärksten senkt. Sie hört auf, wenn nichts mehr hilft. Den Testfehler liefert danach ein neues Anpassen auf
Training und Validierung. Das Scoreboard vergleicht ihn mit der saisonal naiven Prognose, die einfach die letzte Woche
wiederholt.

Ein lineares Modell kann einen Trend fortsetzen, denn ein Gewicht mal ein wachsender Lag wächst weiter. Ein
Regressionsbaum kann das nicht: Jedes Blatt sagt den Mittelwert von Trainingstagen voraus, die Prognose bleibt also
innerhalb des Bereichs, den er gesehen hat.

---

## Ein Modell pro Tag im Voraus: die direkte Prognose

Die rekursive Prognose nutzt ein Modell 28-mal, ein kleiner Fehler im Einschritt-Modell wird also immer wieder
angewendet. Die **direkte Prognose** dreht das um: Sie passt 28 getrennte Modelle an, eins für jeden Tag im Voraus. Das
Modell für _h_ Tage im Voraus ist eine gewöhnliche Regression, deren Ziel ein Tag ist und deren Features das sind, was
_h_ Tage vorher bekannt war: Lags und gleitende Mittel am Prognoseursprung, Kalenderspalten des Zieltags. Keine
Vorhersage wird je zurückgeführt.

Stell das Beispiel auf **Direkt**. Im Modus **Du** wählst du die Features, die grüne Linie ist deine rekursive Prognose
damit. Im Modus **Algorithmus** werden die 28 direkten Modelle Horizont für Horizont angepasst, und die orange Linie
wächst Tag für Tag. Das untere Diagramm ist ein Backtest, der weniger von einem glücklichen Fenster abhängt: Beide
Strategien werden einmal auf 2023–2024 angepasst, prognostizieren dann aus jeder Woche von 2025 die nächsten 28 Tage,
und der Fehler wird pro Horizont gemittelt.

Mit **Lag 1** und **Wochenende** legt das Einschritt-Modell ein Gewicht von 0,88 auf gestern. 28-mal angewendet,
bleiben nur 0,88²⁸ ≈ 3 % des letzten bekannten Niveaus übrig. Die rekursive Prognose rutscht deshalb zum langfristigen
Mittel der Trainingsjahre, das unter dem aktuellen, höheren Niveau liegt. Das direkte Modell für 28 Tage im Voraus
lernt sein Gewicht auf den letzten bekannten Tag direkt aus den Daten (0,87) und bleibt nahe am aktuellen Niveau.
Test-MAE: 7,75 rekursiv, 4,68 direkt; im Backtest 24,5 gegen 8,7.

Direkt ist nicht immer besser. Jedes direkte Modell sieht die Features nur vom Ursprung aus, **Lag 7** hat den
Wochentag des Zieltags also nur für _h_ = 1, 8, 15 und 22. Mit Lag 1 und Lag 7 gewinnt die rekursive Prognose (Backtest
6,6 gegen 10,3). Mit einem guten Feature-Set (Lag 7, Mittel der letzten 7 Tage, Wochenende) sind beide praktisch gleich
(5,1 und 5,2): Wenn das Einschritt-Modell gut ist, gibt es wenig Fehler, der sich aufschaukeln kann.

<TryThis>

- Schalte **Mittel von heute und gestern** ein (lass Lag 1 an) und vergleiche den Einschritt-Check mit der ehrlichen Prognose. Warum ist der Check so gut, und warum gibt es keine Prognoselinie?
- Schalte die Features einzeln ab und nutze nur eines. Welches einzelne Feature liefert den niedrigsten Test-MAE? Ändert sich die Antwort mit dem Modell?
- Wähle für das lineare Modell und den Baum dieselben Features. Welches Modell kommt besser mit dem Trend zurecht, und woran siehst du es im Diagramm?
- Nutze nur **Lag 1** und sieh dir die 28-Tage-Prognose an. Warum entfernt sich die Linie immer weiter von den Daten?
- Nimm **Monat** zu deinen Features dazu. Hilft es? Vergleiche mit der Auswahl des Algorithmus.

- Beispiel **Direkt**: Behalte Lag 1 und Wochenende und geh den Modus Algorithmus Schritt für Schritt durch. Wie ändert sich das Gewicht auf Lag 1 von Modell 1 bis Modell 28, und warum verschwindet das Wochenend-Gewicht bei Modell 7 fast?
- Beispiel **Direkt**: Nutze nur **Lag 1** und **Lag 7**. Wo im Diagramm „Fehler nach Horizont“ sinkt der Fehler der direkten Prognose, und warum genau dort?
- Beispiel **Direkt**: Finde ein Feature-Set, mit dem beide Strategien im Backtest gleich gut sind. Was sagt das über das Einschritt-Modell?

</TryThis>

---

## Die Formeln

Ein Lag-Feature verschiebt die Reihe um k Tage:

<Formula tex={String.raw`x_{t}^{(k)} = y_{t-k}`} />

Ein gleitendes Mittel über die letzten w Tage nutzt nur Tage vor t:

<Formula tex={String.raw`m_t^{(w)} = \frac{1}{w}\sum_{j=1}^{w} y_{t-j}`} />

Die rekursive Prognose ersetzt unbekannte künftige Werte durch frühere Vorhersagen:

<Formula tex={String.raw`\hat y_{T+h} = f\bigl(\hat y_{T+h-1},\, \dots,\, \hat y_{T+h-7},\, \text{Wochentag}_{T+h}\bigr)`} />

Die direkte Prognose passt ein Modell pro Horizont h an, jedes mit dem Wissen seines Ursprungs T:

<Formula tex={String.raw`\hat y_{T+h} = f_h\bigl(y_{T},\, \dots,\, y_{T-6},\, \text{Wochentag}_{T+h}\bigr), \quad h = 1, \dots, 28`} />

Die Leck-Variante des gleitenden Mittels enthält das Ziel selbst, das du beim Prognostizieren nicht kennst:

<Formula tex={String.raw`\tilde m_t^{(w)} = \frac{1}{w}\sum_{j=0}^{w-1} y_{t-j}`} />

**Fazit:** Lags und gleitende Mittel machen aus einem Prognoseproblem eine gewöhnliche Regression, aber nur Features aus
der Vergangenheit sind erlaubt. Beurteile ein Modell an einer rekursiven Prognose auf einem Fenster, das es nie gesehen
hat. Ein Backtest, der die echten Vortage einspeist, oder ein Feature, das den heutigen Wert berührt, sieht weit besser
aus als die Wirklichkeit. Für viele Tage im Voraus kannst du ein Modell rekursiv wiederverwenden oder ein Modell pro
Horizont anpassen: Der direkte Weg kann keine Fehler aufschaukeln, der rekursive behält die Wochenstruktur seiner Lags.
