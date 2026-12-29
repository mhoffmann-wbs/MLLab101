<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import AllDigits from './AllDigits.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine handgeschriebene Ziffer aus 14×14 Pixeln ist ein Punkt in einem Raum mit 196 Dimensionen. Zwei Bilder, die sich
ähneln, haben ähnliche Pixel, also liegen sie in diesem Raum nah beieinander. 196 Dimensionen kannst du dir nicht
ansehen, eine Karte schon. **t-SNE** (t-distributed stochastic neighbour embedding) zeichnet so eine Karte mit einem
einzigen Ziel: **Ziffern, die in den Pixeln Nachbarn sind, sollen auch auf der Karte Nachbarn sein**. Anders als die PCA
erhält t-SNE weder Richtungen noch große Abstände, nur, wer wem nahe ist.

Unten siehst du 24 Ziffern: acht Nullen, acht Einsen und acht Siebenen, zufällig verstreut. Im Modus **Du** bist du der
Algorithmus. Zieh die Ziffern, bis ähnliche nebeneinander liegen. Klick eine Ziffer an, um ihre Nachbarn zu sehen: Blaue
Linien führen zu den Ziffern, die ihr in den Pixeln nahe sind, dicker für nähere. Die Leiste rechts zeigt ihre fünf
nächsten Ziffern **in Pixeln** und ihre fünf nächsten Ziffern **auf deiner Karte**. Deine Aufgabe: Bring die beiden
Listen für jede Ziffer in Übereinstimmung.

Wie gut dir das gelingt, misst die Anzeige mit der **KL-Divergenz** zwischen den Nachbarschaften in den Pixeln (P) und auf
deiner Karte (Q). Sie ist nur dann 0, wenn jede Ziffer die anderen auf der Karte genau so „sieht“ wie in den Pixeln. Dazu
kommen zwei Regler:

- **Kartengröße** streckt deine ganze Karte, ohne dass sich auf dem Bildschirm etwas bewegt. Das ändert die Bewertung,
  denn t-SNE misst Nähe in Karteneinheiten. **Beste Größe für deine Anordnung** findet die beste Streckung für dich.
- **Kräfte** zeichnet an jede Ziffer einen Pfeil: in welche Richtung t-SNE sie gerade schieben würde und wie stark.

<Simulation />

Schalte auf **Algorithmus**. t-SNE behandelt jedes Ziffernpaar wie eine Feder. Paare, die sich in den Pixeln näher sind
als auf der Karte (p &gt; q), ziehen sich an, und Paare, die sich auf der Karte näher sind als in den Pixeln (p &lt; q),
stoßen sich ab. Jede Iteration bewegt jede Ziffer ein Stück entlang der Summe ihrer Federn, und das ist genau der Pfeil,
den du unter **Kräfte** gesehen hast.

Zwei Details sorgen dafür, dass das klappt. scikit-learn startet mit **winzigen zufälligen Koordinaten**, alle innerhalb
eines Zehntausendstels um die Mitte, damit noch nichts weit auseinanderliegt. Dann multipliziert es in den ersten 250
Iterationen jeden Zug mit 12. Diese **Early Exaggeration** (frühe Übertreibung) lässt die Gruppen entstehen, solange die
Ziffern noch aneinander vorbeikommen. Den Wechsel bei Iteration 250 siehst du in der KL-Kurve. Ein Start von deiner Karte
aus funktioniert auch, allerdings spüren sich Ziffern, die weit auseinander beginnen, anfangs kaum: Die Federn der
Student-t-Verteilung werden mit dem Abstand schwach.

Jeder zufällige Start landet auf einer anderen Karte: Die Gruppen liegen woanders, gedreht oder gespiegelt. Das ist egal,
denn die Bewertung hängt nur davon ab, wer wem nahe ist. Manche Läufe bleiben aber mit einer deutlich schlechteren
Bewertung hängen, zum Beispiel wenn eine Gruppe in zwei Teile zerfällt oder eine Ziffer weit von ihrer Gruppe
weggeschleudert wird und die schwachen langen Federn sie nicht mehr zurückholen. Deshalb nimmt die Anzeige den besten
von fünf Läufen.

Die **Perplexität** legt fest, wie viele Nachbarn für jede Ziffer zählen. Jede Ziffer legt eine Glockenkurve über die
anderen, schmal, wo die Nachbarn nah sind, und breit, wo sie weit weg sind. Die Perplexität stellt ihre Breite so ein,
dass sie ungefähr so viele Ziffern abdeckt. Bei Perplexität 2 zählen nur die zwei, drei nächsten Ziffern. Bei 15
interessiert sich eine Ziffer für den Großteil ihrer eigenen Gruppe und ein paar andere.

<TryThis>

- Sortier die Ziffern nach Augenmaß in drei Gruppen und drück dann **Beste Größe für deine Anordnung**. Wie viel vom
  Abstand zu t-SNE bleibt übrig? Klick jetzt ein paar Ziffern an und korrigier die Nachbarn innerhalb der Gruppen. Was
  hilft mehr?
- Schalte die **Kräfte** ein und folge eine Weile den längsten Pfeilen. Ist das, was t-SNE macht?
- Eine Sieben landet zwischen den Einsen. Finde sie und klick sie an. Welche Ziffern sind ihr in den Pixeln am nächsten,
  und was haben ihre Bilder mit ihr gemeinsam?
- Drück im Modus **Algorithmus** ein paarmal **Zufälliger Start**. Sehen die Karten gleich aus? Unterscheiden sich ihre
  Bewertungen?
- Stell die Perplexität auf 2 und drück mehrmals **Zufälliger Start**. Manche Läufe enden mit einer viel höheren KL. Wie
  sieht ihre Karte aus?
- Geh den Lauf bis Iteration 250 durch und beobachte die KL-Kurve. Was passiert mit der Bewertung, wenn die Übertreibung
  aufhört?

</TryThis>

## Alle 600 Ziffern

Derselbe Algorithmus auf allen 600 Ziffern, je 60 pro Ziffer, neben der PCA. Beide Karten beginnen am selben Ort:
scikit-learn startet t-SNE mit der PCA-Karte, auf winzige Koordinaten geschrumpft. Drück **t-SNE starten** und sieh zu,
wie sich die Gruppen trennen. Die Zahlen unter den Karten prüfen für jede Ziffer eines: Zeigt ihr nächster Nachbar
dieselbe Ziffer? In den 196 Pixeln stimmt das für 85,8 % der Ziffern. Auf der PCA-Karte nur für 32,8 %, denn zwei
Richtungen können zehn Ziffern nicht trennen. Auf der t-SNE-Karte ist es ungefähr so hoch wie in den Pixeln.

<AllDigits />

Was du aus einer t-SNE-Karte ablesen kannst und was nicht:

- **Die Nachbarschaften kannst du ablesen.** Ziffern, die auf der Karte nebeneinander liegen, sind sich in den Pixeln
  ähnlich. Gruppen, die erscheinen, sind echt: Die Karte kannte die Beschriftungen nicht, die Farben kamen erst danach
  dazu.
- **Die Größe der Gruppen kannst du nicht ablesen.** Jede Ziffer bekommt ungefähr gleich viele Nachbarn (die
  Perplexität), also werden eine enge und eine weit verstreute Gruppe auf der Karte ähnlich groß.
- **Die Abstände zwischen den Gruppen kannst du nicht ablesen.** Sobald zwei Gruppen getrennt sind, ist es t-SNE fast
  egal, wie weit. Lass es noch einmal mit zufälligem Start laufen und sieh, wie die Gruppen ihre Plätze tauschen.
- **Die Perplexität verändert das Bild.** Bei 5 zerfallen die Gruppen in kleine Inseln sehr ähnlicher Ziffern. Bei 100
  sieht jede Ziffer ein Sechstel aller Ziffern, die Karte erhält mehr von der groben Anordnung, und die Inseln
  verschmelzen.

Nutze t-SNE also, um dir Daten anzusehen und Fragen zu finden, nicht, um etwas zu messen. Die Positionen auf der Karte
sind keine Merkmale: scikit-learns TSNE hat kein `transform` für neue Daten, weil ein neuer Punkt eine neue Karte bräuchte.

## Die wichtigsten Formeln

Jede Ziffer i legt eine Gaußkurve über die anderen. Ihre Breite σ_i wird so gewählt, dass die **Perplexität**, die
effektive Zahl der Nachbarn, den eingestellten Wert hat:

<Formula tex={String.raw`p_{j\mid i} = \frac{\exp\!\left(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\!\left(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2\right)}, \qquad 2^{-\sum_j p_{j\mid i} \log_2 p_{j\mid i}} = \text{Perplexität}`} />

Die beiden Richtungen werden gemittelt, so bekommt jedes Paar eine Wahrscheinlichkeit, und über alle Paare ergibt das 1
(n Punkte):

<Formula tex={String.raw`p_{ij} = \frac{p_{j\mid i} + p_{i\mid j}}{2n}`} />

Auf der Karte macht eine Student-t-Verteilung mit einem Freiheitsgrad dasselbe für alle Paare auf einmal. Durch ihre
schweren Ränder können unähnliche Ziffern weit auseinanderliegen, ohne dass es viel kostet:

<Formula tex={String.raw`q_{ij} = \frac{\left(1 + \lVert y_i - y_j\rVert^2\right)^{-1}}{\sum_{k \neq l} \left(1 + \lVert y_k - y_l\rVert^2\right)^{-1}}`} />

t-SNE verschiebt die Kartenpunkte y so, dass die KL-Divergenz möglichst klein wird, und ihr Gradient ist die Summe der
Federn:

<Formula tex={String.raw`\mathrm{KL}(P \,\Vert\, Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}, \qquad \frac{\partial\, \mathrm{KL}}{\partial y_i} = 4 \sum_{j} \left(p_{ij} - q_{ij}\right) \frac{y_i - y_j}{1 + \lVert y_i - y_j\rVert^2}`} />

**Fazit:** t-SNE zeichnet eine Karte, auf der Nachbarn zusammenbleiben. Für 24 Ziffern schaffst du das von Hand, indem du
die nächsten Ziffern jeder Ziffer auf der Karte mit ihren nächsten Ziffern in den Pixeln in Übereinstimmung bringst;
t-SNE macht dasselbe mit Federn, für beliebig viele Punkte. Vertrau seinen Nachbarschaften und Gruppen, nicht den
Größen, den Abständen oder den Achsen.

<MnistCredit />
