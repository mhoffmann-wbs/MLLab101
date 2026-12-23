<script>
	import Simulation from './Simulation.svelte';
	import Reconstruction from './Reconstruction.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Große Menschen haben meist auch eine große Armspannweite. Körpergröße und Armspannweite gehen zusammen, deshalb
unterscheiden sich zwei Menschen vor allem in einem: ihrer **Gesamtgröße**. Die **Hauptkomponentenanalyse** (PCA, von
_principal component analysis_) findet solche Richtungen automatisch. Sie sucht die Richtung, in der die Daten am
stärksten streuen, dann die nächste im rechten Winkel dazu und so weiter. Diese Richtungen heißen
**Hauptkomponenten**. Behältst du nur die ersten wenigen, komprimierst du die Daten und verlierst kaum etwas.

Beide Merkmale unten sind in Zentimetern angegeben, haben also denselben Maßstab, und es muss nichts standardisiert
werden. Bei Merkmalen in verschiedenen Einheiten (etwa Zentimeter und Kilogramm) würdest du sie zuerst umskalieren,
sonst folgt die PCA einfach dem Merkmal mit den größten Zahlen.

Im Modus **Du** läuft eine Gerade durch den Durchschnittsmenschen. Zieh an ihrem Griff, um sie zu drehen. Von jeder
Person führt eine gestrichelte Senkrechte auf die Achse, und der Punkt, an dem sie landet, ist die **Projektion** dieser
Person. Je weiter sich die Projektionen entlang der Achse verteilen, desto mehr von der Varianz der Daten behält deine
Achse. Beide Achsen des Diagramms haben denselben Maßstab, die rechten Winkel, die du siehst, sind also echte rechte
Winkel.

<Simulation />

Wechsle zu **Algorithmus** und drück den Knopf. Der Algorithmus macht dasselbe wie du, nur systematisch: Er dreht eine
Achse von 0° bis 180° und misst bei jedem Winkel die Varianz entlang der Achse. Die Kurve im kleinen Diagramm ist
diese Messung. Sie ist eine Sinuswelle mit dem Maximum bei der ersten Komponente (**PC1**) und dem Minimum bei der
zweiten (**PC2**), genau 90° weiter. Am Ende erscheinen die beiden Komponenten als Pfeile vom Mittelpunkt aus, jeweils
doppelt so lang wie ihre Standardabweichung. (Echte Implementierungen sparen sich das Durchdrehen und lesen beide
Richtungen in einem Schritt aus der Kovarianzmatrix ab.)

<TryThis>

- Finde im Modus **Du** den besten Winkel von Hand. Wie nah kommt dein Varianzanteil an den von PC1?
- Such den schlechtesten Winkel. Welchen Anteil der Varianz behält er, und warum ist es genau die Richtung von PC2?
- Lass den Durchlauf laufen und beobachte den Punkt auf der Kurve. Wo ändert sich die Kurve am langsamsten, und was heißt das dafür, wie genau du zielen musst?
- Wie viele Komponenten brauchst du im Ziffernbeispiel unten, um 90 % der Varianz zu behalten? Vergleiche das mit den 64 Pixeln.
- Sieh dir die ersten Komponenten als Bilder an. Was scheinen sie zu erkennen? Und überlege, warum die PCA zuerst den Mittelwert abzieht: Was würde die erste Komponente beschreiben, wenn sie es nicht täte?

</TryThis>

## Ziffern komprimieren

Jetzt dieselbe Idee in 64 Dimensionen. Jede handgeschriebene Ziffer ist ein 8×8-Bild, also eine Liste von 64
Pixelwerten. Die PCA findet in diesem Raum 64 Richtungen, wieder geordnet danach, wie viel Varianz sie erfassen. Wenn du
ein Bild nur durch seine Koordinaten auf den ersten **k** Komponenten beschreibst, speicherst du _k_ statt 64 Zahlen. Um
zu sehen, was dabei verloren geht, baust du das Bild aus diesen _k_ Zahlen wieder auf und vergleichst es mit dem
Original.

Zieh **k** von 1 aufwärts. Mit einer Komponente ist jede Ziffer eine verschwommene Variante derselben Durchschnittsform,
mal heller, mal dunkler. Mit einer Handvoll werden die Ziffern erkennbar. Das Diagramm zeigt, wie viel Varianz die ersten
k Komponenten behalten, und die kleinen Bilder zeigen die Komponenten selbst: Jede ist ein Pixelmuster, das zum
Durchschnittsbild addiert wird, blaue Pixel mit positivem und orange mit negativem Gewicht.

<Reconstruction />

## Die wichtigsten Formeln

Die PCA arbeitet mit der **Kovarianzmatrix** der zentrierten Daten (n Zeilen, p Merkmale, Mittelwert μ):

<Formula tex={String.raw`\Sigma = \frac{1}{n-1}\sum_{i=1}^{n} (x_i - \mu)(x_i - \mu)^{\top}`} />

Die erste Komponente ist die Richtung der Länge 1, in der die projizierten Daten die größte Varianz haben, und sie ist
ein Eigenvektor von Σ:

<Formula tex={String.raw`w_1 = \arg\max_{\lVert w\rVert = 1} \operatorname{Var}(Xw) = \arg\max_{\lVert w\rVert = 1} w^{\top}\Sigma\, w`} />

Alle Komponenten sind die Eigenvektoren von Σ, geordnet nach ihren Eigenwerten λ₁ ≥ λ₂ ≥ …, und ein Eigenwert ist die
Varianz entlang seiner Komponente. Der Varianzanteil der Komponente j ist

<Formula tex={String.raw`\text{erklärter Varianzanteil}_j = \frac{\lambda_j}{\sum_{m} \lambda_m}`} />

Mit den Koordinaten z_j = w_jᵀ(x − μ) ist ein aus den ersten k Komponenten rekonstruiertes Bild

<Formula tex={String.raw`\hat{x} = \mu + \sum_{j=1}^{k} z_j\, w_j`} />

**Fazit:** Die PCA dreht die Daten so, dass die ersten Achsen möglichst viel Varianz tragen. Die erste Achse findest du,
indem du eine Gerade drehst, bis die Projektionen am weitesten streuen; der Algorithmus findet alle auf einmal. Behältst
du die ersten k, bekommst du eine kompakte Beschreibung, die wenig verliert, solange die Merkmale zusammen variieren.
