<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Welche Wohnungen liegen „nah“ an der Wohnung, deren Miete du schätzen willst? Eine, die 5 m² größer ist, aber 6 km
weiter draußen liegt, oder eine, die 30 m² größer ist, aber genauso weit draußen? Manche Modelle müssen das mit einer
einzigen Zahl beantworten, und die Antwort hängt von den **Einheiten** ab, in denen du zufällig misst.

Das Modell hier ist die **5-Nächste-Nachbarn-Regression**: Die vorhergesagte Miete einer Wohnung ist die mittlere Miete
der fünf Wohnungen, die ihr am nächsten liegen. „Am nächsten“ heißt geradliniger Abstand über Fläche in m² und
Entfernung in km. Die Fläche erstreckt sich über etwa 100 Einheiten, die Entfernung nur über etwa 15, obwohl beide die
Miete ungefähr gleich stark bewegen (grob 900 € über ihren Bereich). Im Abstand wiegt ein Unterschied in der Fläche
also weit mehr als ein Unterschied in Kilometern, und die Fläche entscheidet fast allein. Misst du die Entfernung
stattdessen in Metern, ist es umgekehrt.

Im Modus **Du** wählst du zuerst die Einheit der Entfernungsspalte, **Kilometer** oder **Meter**. Das ändert die Zahlen
in den Daten: Aus 8,0 km werden 8000 m. Danach kannst du die Entfernung zusätzlich **mit s malnehmen**. Der Regler hat
eine logarithmische Skala und startet bei s = 1, der rohen Spalte. Eine Einheit Entfernung zählt dann wie s m². Die
senkrechte Achse zeigt s × Entfernung, die Zahl, mit der der Abstand zwischen Wohnungen tatsächlich rechnet. Die
gestrichelte Linie reicht bis zum fünften Nachbarn. Mit auf die Fläche gestreckten Achsen ist sie eine Ellipse: hoch
und schmal, wenn die Fläche dominiert, und breit und flach, wenn die Entfernung dominiert. Schalte die Achsen auf
maßstabsgetreu, und sie wird zum Kreis, so wie das Modell sie sieht, und die Wohnungen drängen sich in einem schmalen Streifen entlang des Merkmals, das weniger zählt. Klick auf eine Wohnung, um sie zur Anfrage zu machen und zu sehen, welche Nachbarn sie
wählt. Die Anzeige vergleicht den Leave-one-out-Fehler deiner Wahl (jede Wohnung wird aus den 39 anderen vorhergesagt)
mit dem des **StandardScalers**.

<Simulation />

Im Modus **Algorithmus** wählt der Scaler. Der **StandardScaler** zieht den Mittelwert ab und teilt jede Spalte durch
ihre Standardabweichung, sodass jedes Merkmal die Streuung 1 hat. Für den Abstand zwischen Wohnungen ist das dasselbe
wie ein bestimmtes s: das Verhältnis der Standardabweichungen, etwa 7. Der **MinMaxScaler** presst jede Spalte in [0, 1]
und entspricht einem anderen s, dem Verhältnis der Spannweiten. Die Kurve zeigt den Fehler für jedes s, mit deinem s und
beiden Scalern markiert. Beide landen nahe am Boden des Tals, dicht beim besten s auf dem Raster. Keiner von beiden
weiß etwas über die Miete. Sie machen die Spalten nur vergleichbar.

Das zweite Feld zeigt, dass Skalierung nicht nur bei Abständen zählt. Der **Gradientenabstieg** passt Miete ~ Fläche +
Entfernung an, einmal mit den rohen Spalten und einmal mit standardisierten, jeweils mit 95 % der größten Lernrate, die
noch konvergiert. Bei rohen Spalten bestimmt die große Flächenspalte diese Grenze, und sie ist winzig. Mit dieser Rate
bewegen sich das Entfernungsgewicht und der Achsenabschnitt in 100 Schritten kaum. Bei standardisierten Spalten ist die
Lernrate tausendfach größer, und der Abstieg ist nach wenigen Dutzend Schritten fertig.

<TryThis>

- Stell im Modus **Du** die Entfernung von Kilometern auf Meter um. Welches Merkmal entscheidet jeweils über die Nachbarn, und wie ändert sich das Bild mit maßstabsgetreuen Achsen?
- Such per Augenmaß ein s, das besser ist als die rohe Entfernung in km (s = 1). Vergleiche dann deinen Fehler mit dem des StandardScalers.
- Klick auf eine Wohnung am Rand des Diagramms. Ändern sich ihre Nachbarn, wenn s (in km) von 1 auf 7 geht? Welche liegt einer Wohnung näher, die in beiden Hinsichten ähnlich ist?
- Stell im Modus **Algorithmus** dein s auf den Wert des StandardScalers und auf den des MinMaxScalers. Warum sind die Fehler fast gleich?
- Drück auf „StandardScaler“ und wechsle dann die Einheit. Sein s ändert sich um den Faktor 1000. Warum bleiben die Nachbarn gleich?
- Starte beide Abstiege und beobachte die Tabelle. Welches Gewicht des rohen Laufs ist nach 100 Schritten noch weit von OLS entfernt, und warum kannst du die Lernrate nicht einfach erhöhen?

</TryThis>

## Die Formeln

Standardisieren macht aus einer Spalte x mit Mittelwert μ und Standardabweichung σ z-Werte, Min-Max-Skalierung bildet sie
auf [0, 1] ab:

<Formula tex={String.raw`z = \frac{x - \mu}{\sigma} \qquad\qquad x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}`} />

Ein Nächste-Nachbarn-Modell vergleicht Zeilen über ihren Abstand. Wird die Entfernungsspalte mit s multipliziert, ist
der Abstand zweier Wohnungen

<Formula tex={String.raw`d = \sqrt{(\Delta\text{Fläche})^2 + (s\,\Delta\text{Entfernung})^2}`} />

Standardisieren entspricht s = σ<sub>Fläche</sub> / σ<sub>Entfernung</sub> (der Mittelwert fällt in Differenzen heraus),
Min-Max-Skalierung s = Spannweite<sub>Fläche</sub> / Spannweite<sub>Entfernung</sub>. Beim Gradientenabstieg auf dem
MSE muss die Lernrate unter 2 / λ<sub>max</sub> bleiben, wobei λ<sub>max</sub> der größte Eigenwert der Matrix
(2/n) AᵀA mit A = [1, x₁, x₂] ist. Eine Spalte mit großen Werten macht λ<sub>max</sub> riesig, und die anderen Gewichte
lernen im Schneckentempo.

**Fazit:** Modelle, die auf Abständen (k-NN, k-Means, SVMs) oder auf Gradientenabstieg (lineare Modelle, neuronale
Netze) beruhen, hängen von den Einheiten ihrer Merkmale ab. Skaliere die Spalten und passe den Scaler nur an den
Trainingsdaten an. Bäume, die ein Merkmal nur mit einem Schwellenwert vergleichen, ist das egal.
