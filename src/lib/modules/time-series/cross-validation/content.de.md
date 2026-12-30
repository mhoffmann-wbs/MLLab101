<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Wie gut wird ein Prognosemodell im nächsten Jahr sein? Das findest du nur auf Monaten heraus, die das Modell nicht
gesehen hat. Ein einzelner Split liefert eine Zahl, und die hängt davon ab, welches Jahr du zufällig getestet hast: ein
gutes Jahr, ein Ausreißerjahr, ein Jahr mit Hitzewelle. Die **Kreuzvalidierung** wiederholt den Split mehrmals und
mittelt die Fehler.

Bei einer Zeitreihe gilt eine zusätzliche Regel. Die Folds müssen die Zeit respektieren: Du **trainierst immer auf der
Vergangenheit und testest auf den Monaten danach**, nie umgekehrt. Ein Modell, das den nächsten Sommer schon gesehen
hat, sagt ihn natürlich brillant voraus.

Hier siehst du 96 Monate Fahrradausleihen und zwei Modelle: _saisonal naiv_ (derselbe Monat des Vorjahrs wird
wiederholt) und _Holt-Winters_ (Niveau, Trend und Saison, auf jedem Trainingsfenster neu angepasst). Im Modus **Du**
schneidest du die Reihe selbst: Der linke Griff beendet das Trainingsfenster, der rechte das Testfenster. Beide Modelle
prognostizieren deine Testmonate, und du siehst ihre Fehler (MAE, die mittlere Abweichung in Tausend Ausleihen).

<Simulation />

Wechsle dann zu **Algorithmus**. `TimeSeriesSplit` erzeugt die Folds für dich: Die Testfenster sind die letzten Monate
der Reihe, und jeder Fold trainiert auf allem, was vor seinem Testfenster liegt. Bei einem **wachsenden** Fenster
wächst das Training von Fold zu Fold. Bei einem **gleitenden** Fenster zählen nur die jüngsten Monate, das Modell
vergisst also die ferne Vergangenheit. Eine **Lücke** lässt die Monate zwischen Training und Test aus. Jeder Fold
passt beide Modelle an, bewertet sie und ergänzt eine Zeile der Tabelle. Am Ende stehen Mittelwert und Streuung der
Fehler und ein Gewinner da. Der Schalter oben zeigt, was stattdessen _gemischte_ Folds tun würden.

<TryThis>

- Verschiebe im Modus **Du** das Ende des Testfensters an fünf verschiedene Stellen. Wie weit wandert der MAE von Holt-Winters, und wie liegt er zum Mittel der Kreuzvalidierung?
- Wechsle zwischen **Wachsend** und **Gleitend**. Welches Fenster liefert hier stabilere Fehler über die Folds, und warum? Denk daran, was die Reihe im Lauf der Zeit tut und wie viel die alten Daten noch helfen.
- Stell eine Lücke von 3 oder 6 Monaten ein. Wovor schützt sie dich, wenn deine Features ein paar Schritte vorausschauen, etwa ein gleitender Mittelwert, der den aktuellen Monat enthält? Wird der Prognosefehler besser oder schlechter?
- Wie viele Folds kannst du dir bei 96 Monaten und einem Horizont von 12 Monaten leisten? Erhöhe die Folds auf 6 und sieh dir das erste Trainingsfenster an.
- Schalte die gemischte k-fache Aufteilung ein. Zähl die roten Zellen in einem Fold: Warum sind diese Monate ein Problem, und warum ist der Fehler eines solchen Splits keine ehrliche Schätzung für das nächste Jahr?
- Wechsle zu **Summe der nächsten Woche (Lücke)** und erhöhe die Lücke Schritt für Schritt von 0 auf 6. Wie viele rote Zellen bleiben rund um den Schnitt, und wie verändern sich die beiden MAE deines Splits?
- Bleib bei Lücke 0 und verschiebe den Schnitt an andere Stellen im Jahr. Schmeichelt das Leck dem jüngsten Mittel immer? Wann ist der Unterschied am größten? Denk daran, wohin sich das Niveau der Reihe gerade bewegt.
- Stell im Modus **Algorithmus** eine Lücke von 10 ein. Welches Modell wählt die Kreuzvalidierung jetzt, und warum ist ihre Schätzung für das jüngste Mittel zu pessimistisch?

</TryThis>

---

## Die Folds und der Fehler

Die Reihe habe n Monate, h sei die Testgröße und g die Lücke. Für Fold i, dessen Testfenster im Monat s<sub>i</sub>
beginnt, gilt:

<Formula tex={String.raw`\text{Train}_i = [0,\; s_i - g), \qquad \text{Test}_i = [s_i,\; s_i + h)`} />

Bei einem gleitenden Fenster der Länge w schrumpft das Training auf die letzten w Monate vor s<sub>i</sub> − g. Die
Testfenster überlappen sich nicht und liegen am Ende der Reihe. Der Fehler der Kreuzvalidierung ist der Mittelwert der
Fold-Fehler:

<Formula tex={String.raw`\text{MAE}_i = \frac{1}{h}\sum_{t \in \text{Test}_i} \lvert y_t - \hat y_t \rvert, \qquad \text{CV} = \frac{1}{K}\sum_{i=1}^{K} \text{MAE}_i`} />

Die Prognose ŷ für einen Testmonat wird vom Ende des Trainingsfensters aus gemacht. Ein Monat, der j Schritte nach den
Trainingsdaten liegt, ist also eine j-Schritt-Prognose (plus die Lücke).

---

## Warum eine Lücke: Ziele, die mehrere Tage umfassen

Stell das Beispiel auf **Summe der nächsten Woche (Lücke)**. Ein Hofladen sagt jeden Tag voraus, wie viele Gemüsekisten
er in den nächsten 7 Tagen verkauft. Jeder Tag ist eine Zeile: Die Features sind die verkauften Kisten der letzten 7
Tage und der 7 Tage davor, das Ziel ist die Summe der nächsten 7 Tage. Zwei Modelle treten an. Das _jüngste Mittel_
sagt den Mittelwert der letzten 5 Trainingsziele voraus; das _lineare Modell_ lernt für jedes der beiden Features ein
Gewicht.

Der Haken steckt im Ziel. Die Zeile eines Montags summiert Dienstag bis zum nächsten Montag, die Zeile des Dienstags
Mittwoch bis zum nächsten Dienstag: Benachbarte Zeilen teilen sich 6 ihrer 7 Tage. Enden die Trainingszeilen an einem
Montag und beginnen die Testzeilen am Dienstag, enthalten die letzten sechs Trainingszeilen Tage, die nach der ersten
Testprognose liegen. Das Diagramm rund um den Schnitt markiert sie rot. Ohne Lücke sind das 6 + 5 + … + 1 = 21
Tageswerte, die der Laden an diesem Tag noch nicht kennen konnte. Eine Lücke von h − 1 = 6 Zeilen entfernt sie alle:

<Formula tex={String.raw`t + h \le s \text{ für jede Trainingszeile } t \quad\Longleftrightarrow\quad \text{Lücke} \ge h - 1`} />

Dabei ist s die erste Testzeile und h = 7 die Zahl der Tage in einem Ziel.

Im Modus **Du** vergleicht die Anzeigetafel deinen Split mit dem echten Einsatz: Jede Woche passt der Laden die Modelle
auf den Zeilen neu an, deren 7 Tage vollständig sind, und sagt die kommende Woche voraus. Beim Startschnitt mit Lücke 0
erreicht das jüngste Mittel auf deinem Split einen MAE von 14,1 Kisten, im echten Einsatz aber 56,2. Das lineare Modell
merkt davon kaum etwas (22,3 gegen 21,7). Es liest seine Eingaben aus der Zeile selbst, und ein paar zusätzliche
Trainingszeilen verschieben seine zwei Gewichte kaum. Das jüngste Mittel stützt sich genau auf die letzten
Trainingsziele, also auf die, die lecken.

Im Modus **Algorithmus** gibt es 8 Folds zu je einer Woche. Ohne Lücke wählt die Kreuzvalidierung das jüngste Mittel
(mittlerer MAE 43,8 gegen 54,2). Mit einer Lücke von 6 wählt sie das lineare Modell (88,0 gegen 55,3), und das ist die
ehrliche Antwort: Mit Lücke 6 sind die Folds genau das wöchentliche Neuanpassen im echten Einsatz. Das Diagramm unter
den Folds zeigt das Mittel der Kreuzvalidierung für jede Lücke. Das jüngste Mittel steigt über Lücke 6 hinaus weiter,
weil die Trainingsdaten dann früher enden als nötig. Die richtige Lücke ist also nicht „so groß wie möglich“, sondern
genau die Wartezeit des echten Einsatzes: h − 1 Zeilen für ein Ziel über h Schritte, in sklearn
`TimeSeriesSplit(test_size=7, gap=6)`.

**Fazit:** Ein einzelner Split ist ein Glücks- oder Pechtreffer. Die Kreuzvalidierung mittelt mehrere Treffer und zeigt
ihre Streuung. Bei Zeitreihen baust du die Folds in zeitlicher Reihenfolge, damit das Training immer älter ist als der
Test, und nutzt eine Lücke, wenn deine Eingaben vorausschauen oder deine Ziele mehrere Schritte umfassen: h − 1 Zeilen für eine Summe über h Schritte, nicht mehr. Gemischte Folds sind bequemer und liefern zu gute Werte.
