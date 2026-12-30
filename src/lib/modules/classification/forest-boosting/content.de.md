<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein einzelner Baum ist ein schwaches, sprunghaftes Modell: Eine kleine Änderung der Daten kann seine Fragen völlig
verändern. Das Gegenmittel sind **viele Bäume** statt eines einzigen. Es gibt zwei berühmte Wege dorthin, und sie sind fast
das Gegenteil voneinander.

Ein **Random Forest** lässt viele _tiefe_ Bäume gleichzeitig wachsen. Jeder Baum sieht seine eigene
**Bootstrap-Stichprobe**, mit Zurücklegen aus den Blättern gezogen: Manche Blätter kommen doppelt vor, etwa ein Drittel
fehlt. Die Bäume sind unabhängig, jeder überanpasst auf seine Weise, und der Wald **mittelt** sie. Das Mitteln gleicht das
Rauschen aus: Die Varianz sinkt.

**Boosting** geht den umgekehrten Weg. Es baut viele _winzige_ Bäume, hier **Stümpfe** mit nur einer Frage, nacheinander.
Jeder neue Stumpf wird auf das trainiert, was das bisherige Modell noch falsch macht: das **Residuum** y − p jedes Blatts.
Ein Stumpf allein ist ein schlechtes Modell, aber hundert davon, jeder korrigiert den vorigen, biegen die Grenze zurecht:
Der Bias sinkt.

Im Teil **Boosting** bist du im Modus **Du** der Booster. Das Modell startet als Konstante, dem Gesamtanteil von Sorte B.
Jedes Blatt trägt einen Ring: Je größer der Ring, desto größer das Residuum. Wähle ein Merkmal, zieh den runden Griff auf
einen Schwellenwert, der die großen von den kleinen Ringen trennt, und lies die beiden Schritte ab, die der Stumpf zu den
Log-Odds addieren würde. Mit **Stumpf hinzufügen** behältst du ihn. Die Lernrate η bestimmt, wie viel von jedem Schritt du
nimmst.

<Simulation />

Wechsle jetzt zu **Algorithmus**. Er macht dasselbe, probiert aber in jeder Stufe alle Merkmale und Schwellenwerte für den
besten Stumpf aus, 50-mal hintereinander. Starte die Wiedergabe und sieh zu, wie die Färbung schärfer wird und der Log-Loss
fällt. Die gestrichelte Linie ist der Log-Loss auf Testblättern, die kein Stumpf gesehen hat: Er hört auf, besser zu
werden, und kann bei vielen Stufen sogar wieder steigen. Kleine Lernraten brauchen mehr Stufen, überanpassen aber
langsamer.

Öffne dann den Teil **Wald**. Unter den großen Bildern siehst du die ersten sechs Bäume des Waldes, jeden mit seiner
eigenen Bootstrap-Stichprobe: Blätter, die nicht gezogen wurden, sind blass. Jeder einzelne Baum ist zerklüftet, aber das
Mittel ist glatt.

<TryThis>

- Füge in **Du** drei Stümpfe von Hand hinzu und ziele immer auf die größten Ringe. Drück dann **Besten Stumpf nehmen** und vergleiche seine Frage mit deiner. Wie nah ist dein Log-Loss an dem der Anzeige?
- Stell η auf 1 und füge ein paar Stümpfe hinzu. Setz es dann auf 0,1 und füge dieselben Stümpfe hinzu. Welcher Verlust ist nach fünf Stümpfen kleiner, und was braucht die kleine Rate, um aufzuholen?
- Frag fünf Stümpfe lang nach der **Länge**, dann nach der **Breite**. Können Stümpfe auf einem Merkmal eine diagonale Grenze zeichnen? Und Stümpfe auf beiden?
- Stell in **Algorithmus** η auf 1 und starte die Wiedergabe. Was passiert mit der Testkurve? Wiederhole das mit η = 0,1.
- Setz im **Wald** die Zahl der Bäume auf 1 und vergleiche mit dem einzelnen tiefen Baum. Erhöhe sie dann schrittweise. Ab wann wird die Testgenauigkeit nicht mehr besser?
- Begrenze die Tiefe des Waldes auf 1 oder 2. Hilft das Mitteln noch, wenn jeder Baum schon einfach ist?
- Drück ein paar Mal auf **Neuer Zufallslauf**. Wie stark ändern sich die einzelnen Bäume, wie stark der Wald?
- Wechsle zur **Temperaturkurve** und füge mit **Besten Stumpf nehmen** ein paar Stümpfe hinzu. Wo landet jede neue Stufe, und was passiert dort mit den Balken? Such in **Algorithmus** die Stufe mit dem kleinsten Testfehler, für η = 0,3 und für η = 0,5.
- Begrenze im **Wald** der Temperaturkurve die Tiefe auf 3. Steigt oder sinkt der Testfehler, und warum?

</TryThis>

---

## Eine Kurve boosten

Boosting gibt es nicht nur für Klassen. Stell das Beispiel auf **Temperaturkurve**: Beim quadratischen Fehler ist das
Residuum einfach y − ŷ, der senkrechte Abstand zwischen Messung und Linie, und du siehst es als Balken. Ein Stumpf teilt
den Tag an einer Uhrzeit und verschiebt die Linie auf jeder Seite um das mittlere Residuum dort, mal η. Jeder Stumpf fügt
eine Stufe hinzu, und die Linie wird zu einer Treppe, die sich den Messungen nähert.

<Formula tex={String.raw`r_i = y_i - F(x_i), \qquad h(x) = \frac{1}{n_\text{Blatt}} \sum_{i \in \text{Blatt}} r_i`} />

Das Modell startet bei der mittleren Temperatur (MSE 27,1 °C²). Mit η = 0,3 drücken fünfzig Stümpfe den Trainingsfehler
auf 0,84 °C², unter 1,44 °C², die Varianz des Rauschens in den Messungen: Die letzten Stümpfe folgen dem Rauschen. Der
Testfehler ist nach 36 Stümpfen am kleinsten (1,57) und steigt bis Stufe 50 auf 1,79. Im Teil **Wald** zieht ein tiefer
Baum eine Stufe durch jede Messung (Trainingsfehler 0, Test 3,01). Fünfundzwanzig gemittelte Bäume ergeben eine feinere,
ruhigere Treppe (Test 2,12), und Bäume, die bei Tiefe 3 aufhören, sind noch besser (1,49).

---

## Boosting und Mitteln

Boosting führt einen Wert F(x) mit, die Log-Odds von Sorte B, der beim Log-Odds des Klassenanteils startet. Jede Stufe
addiert einen kleinen Baum h<sub>m</sub>, skaliert mit der Lernrate η:

<Formula tex={String.raw`F_m(x) = F_{m-1}(x) + \eta\, h_m(x), \qquad p(x) = \frac{1}{1 + e^{-F_m(x)}}`} />

Der Stumpf wird an die Residuen des aktuellen Modells angepasst, und jedes Blatt bekommt einen Newton-Schritt für den
Log-Loss:

<Formula tex={String.raw`r_i = y_i - p_i, \qquad h(x) = \frac{\sum_{i \in \text{Blatt}} r_i}{\sum_{i \in \text{Blatt}} p_i (1 - p_i)}`} />

Das Residuum y − p ist der negative Gradient des Log-Loss, Boosting ist also ein Gradientenabstieg im Raum der Funktionen.
Ein Random Forest mittelt dagegen B Bäume, jeden auf seiner eigenen Bootstrap-Stichprobe:

<Formula tex={String.raw`p(x) = \frac{1}{B} \sum_{b=1}^{B} p_b(x)`} />

Das Mittel aus B unabhängigen Bäumen mit Varianz σ² hätte die Varianz σ²/B. Die Bäume sind aber korreliert, weil sie
dieselben Blätter sehen, der Gewinn ist also kleiner. Darum probiert ein Wald in jeder Teilung auch nur einige der
Merkmale aus.

**Fazit:** Ein Wald mittelt viele tiefe, unabhängige Bäume und senkt so die Varianz; Boosting addiert viele flache Bäume
nacheinander, jeder korrigiert die Residuen der anderen, und senkt so den Bias. Beide schlagen einen einzelnen Baum, und
keiner braucht skalierte Merkmale.
