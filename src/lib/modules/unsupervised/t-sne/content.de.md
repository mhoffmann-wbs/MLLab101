<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import AllDigits from './AllDigits.svelte';
	import MapHides from './MapHides.svelte';
	import UmapCompare from './UmapCompare.svelte';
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
  ähnlich. Die Gruppen der Ziffern sind echt: Die Karte kannte die Beschriftungen nicht, die Farben kamen erst danach dazu.
  Kleine Inseln bei kleiner Perplexität müssen es nicht sein (siehe unten).
- **Die Größe der Gruppen kannst du nicht ablesen.** Jede Ziffer bekommt ungefähr gleich viele Nachbarn (die
  Perplexität), also werden eine enge und eine weit verstreute Gruppe auf der Karte ähnlich groß.
- **Die Abstände zwischen den Gruppen kannst du nicht ablesen.** Sobald zwei Gruppen getrennt sind, ist es t-SNE fast
  egal, wie weit. Lass es noch einmal mit zufälligem Start laufen und sieh, wie die Gruppen ihre Plätze tauschen.
- **Die Perplexität verändert das Bild.** Bei 5 zerfallen die Gruppen in kleine Inseln sehr ähnlicher Ziffern. Bei 100
  sieht jede Ziffer ein Sechstel aller Ziffern, die Karte erhält mehr von der groben Anordnung, und die Inseln
  verschmelzen.

Nutze t-SNE also, um dir Daten anzusehen und Fragen zu finden, nicht, um etwas zu messen. Die Positionen auf der Karte
sind keine Merkmale: scikit-learns TSNE hat kein `transform` für neue Daten, weil ein neuer Punkt eine neue Karte bräuchte.

## Was die Karte verschweigt

Die Ziffern haben 196 Dimensionen, darum kannst du die Karte nicht mit dem Original vergleichen. Unten hat die Eingabe
nur zwei, und du siehst beide nebeneinander. Die ersten drei Beispiele prüfen je eine der Warnungen oben, und eine Zahl vergleicht die Eingabe mit
der Karte. Das vierte zeigt, was t-SNE besser kann als PCA. Die Farben zeigen die Gruppen, aus denen die Punkte gezogen wurden; t-SNE sieht sie nie.

<MapHides />

- **Gruppengrößen.** Die weite Gruppe ist etwa 8-mal so stark gestreut wie die dichte. Auf der Karte kommen bei
  Perplexität 30 beide etwa gleich groß heraus (Verhältnis etwa 1,0); selbst bei 100 ist das Verhältnis nur etwa 1,6.
  Jeder Punkt sucht ungefähr so viele Nachbarn, wie die Perplexität sagt, und findet sie in jedem Abstand.
- **Abstände.** Der große Abstand ist 4-mal so groß wie der kleine. Bei Perplexität 5 verteilt die Karte die drei
  Gruppen gleichmäßig (Verhältnis etwa 1,0), bei 30 sind es etwa 1,3. Erst bei 100, nahe an den 120 Punkten, sieht jeder
  Punkt weit genug, um den Abstand größtenteils zurückzuholen (etwa 3,5).
- **Reines Rauschen.** Eine runde Wolke hat keine Gruppen, und K-Means erreicht auf ihr eine beste Silhouette von etwa
  0,35. Auf der Karte erreicht es bei Perplexität 5 etwa 0,6: Zufällige Klumpen sind zu Inseln geworden, die wie
  Cluster aussehen. Bei 100 ist die Karte wieder eine einzige, leicht klumpige Wolke.
- **Biskuitrolle.** Eine flache Fläche, in 3-D aufgerollt. Diese Eingabe lässt sich nicht direkt zeichnen, darum zeigt
  das linke Diagramm ihre PCA, die beste flache Ansicht, die eine lineare Projektion liefern kann. Sie schaut entlang
  der Achse der Rolle: Die Spirale ist sichtbar, aber die Höhe fehlt, also landen Punkte vom unteren und oberen Rand der
  Fläche aufeinander: Von den 10 nächsten Nachbarn jedes Punkts auf der ausgerollten Fläche sind nur 49 % auch auf der
  PCA-Karte seine nächsten. Die t-SNE-Karte bei Perplexität 30 behält etwa 85 %. Sie folgt der Fläche, auch wenn sie sie
  in Streifen reißen kann; was sie bewahrt, sind die Nachbarschaften, nicht die Gesamtform.

Der Python-Code lässt scikit-learn auf denselben Punkten laufen. Seine Zahlen liegen nah an denen der App, sind aber
nicht identisch: Mit der Standard-Schrittweite ist jeder t-SNE-Lauf chaotisch, und winzige Rundungsunterschiede wachsen
über 1000 Iterationen.

<TryThis>

- Vergleiche in **Gruppengrößen** die beiden Diagramme bei Perplexität 30. Was würdest du über die beiden Gruppen vermuten, wenn du nur die Karte hättest?
- Wechsle auf Perplexität 100. Wie viel vom Größenunterschied kommt zurück?
- Lass in **Abstände** Perplexität 5, 30 und 100 laufen. Bei welcher könntest du an der Karte ablesen, welche Gruppe die ferne ist?
- Lass in **Reines Rauschen** Perplexität 5 laufen. Wie viele „Cluster“ siehst du? Dann 100. Was würdest du aus jeder Karte schließen?
- Folge in **Biskuitrolle** den Farben von Blau nach Orange in beiden Diagrammen. Wo legt PCA die beiden Enden der Rolle hin, und wo t-SNE?

</TryThis>

## UMAP zum Vergleich

**UMAP** (Uniform Manifold Approximation and Projection) zeichnet dieselbe Art Karte, aus derselben Idee: Nachbarn in
den Pixeln sollen Nachbarn auf der Karte sein. Es kommt auf einem anderen Weg dorthin:

- Statt einer Perplexität schaut jede Ziffer auf eine feste Zahl nächster Nachbarn, `n_neighbors`. Der nächste bekommt
  das Gewicht 1, die anderen weniger, sodass die Gewichte zusammen log2 von `n_neighbors` ergeben. Danach werden beide
  Richtungen vereint: Ein Paar gilt als verbunden, wenn eine der beiden Ziffern die andere unter ihren Nachbarn hat.
  Das Ergebnis ist ein **Graph** mit nur wenigen Kanten pro Ziffer, kein Gewicht für jedes Paar.
- Auf der Karte sind zwei Punkte im Abstand d ähnlich nach 1 / (1 + a·d^(2b)), einer Kurve wie die Student-t-Verteilung
  von t-SNE, deren Form aus `min_dist` kommt: wie nah sich Punkte kommen dürfen, bevor sie als gleich gelten.
- Das Layout zieht die beiden Enden jeder Kante zusammen und stößt jede Ziffer von ein paar **zufälligen** Ziffern ab,
  statt jedes Paar auseinanderzudrücken. Sein Aufwand wächst mit der Zahl der Kanten, nicht mit der Zahl der Paare.

Beide Karten unten starten von der PCA-Karte und laufen gleichzeitig. Wähle `n_neighbors` und `min_dist` und drück
**Beide starten**.

<UmapCompare />

- **Die Gruppen sind dieselben.** Beide Karten trennen die zehn Ziffern, und beide legen 4, 7 und 9 nah zusammen. UMAP
  packt jede Gruppe enger und lässt mehr leeren Raum zwischen ihnen.
- **Nächste Nachbarn:** Mit `n_neighbors` 15 zeigt der nächste Nachbar auf der UMAP-Karte für etwa 78 % der Ziffern
  dieselbe Ziffer, auf der t-SNE-Karte für 85 %, in den Pixeln für 85,8 %. Mit 5 Nachbarn erreicht UMAP etwa 82 %, mit 50
  nur etwa 73 %: Mehr Nachbarn machen die Karte gröber, wie eine höhere Perplexität. umap-learn landet bei denselben
  Werten; einzelne Läufe unterscheiden sich um ein, zwei Prozentpunkte.
- **`min_dist`** ändert, wie eng die Gruppen sind, nicht, welche entstehen. Mit 0 türmen sich die Ziffern zu dichten
  Klumpen, mit 0,5 verteilen sie sich, und die Übereinstimmung fällt auf etwa 70 %.
- **Tempo:** Mit 600 Ziffern ist die Optimierung von UMAP hier schon ein paarmal schneller, aber beide sind in
  Sekunden fertig. Der eigentliche Unterschied kommt bei großen Daten: Der Aufwand
  von UMAP pro Epoche wächst mit den Kanten seines Graphen, der von exaktem t-SNE mit allen Paaren. Mit genäherten
  Nachbarn bildet umap-learn Millionen von Punkten ab.
- **Neue Punkte:** umap-learn hat ein `transform`, das neue Daten auf eine bestehende Karte setzt; TSNE in scikit-learn
  hat keins.
- **Alles aus „Was die Karte verschweigt“ gilt auch für UMAP:** Gruppengrößen und Abstände zwischen Gruppen sind nicht
  verlässlich. Ein großer Teil der groben Anordnung kommt vom Start, und beide Karten starten hier von PCA.

<TryThis>

- Lass es mit `n_neighbors` 5, 15 und 50 laufen. Welche Ziffern verschmelzen zuerst, wenn die Zahl der Nachbarn wächst?
- Stell `min_dist` auf 0 und dann auf 0,5. Ändert sich die Übereinstimmung stark? Ändern sich die Gruppen oder nur ihre Größe?
- Vergleiche, wo die 3en, 5en und 8en auf beiden Karten liegen. Welche Ziffernpaare berühren sich auf beiden?

</TryThis>

Das Gewicht einer Kante von Ziffer i zu ihrem Nachbarn j (ρ_i ist der Abstand zum nächsten Nachbarn, σ_i ist so
gewählt, dass die Gewichte der k Nachbarn zusammen log2 k ergeben), die Vereinigung beider Richtungen und die Ähnlichkeit
auf der Karte:

<Formula tex={String.raw`w_{j\mid i} = \exp\!\left(-\frac{d_{ij} - \rho_i}{\sigma_i}\right), \qquad w_{ij} = w_{j\mid i} + w_{i\mid j} - w_{j\mid i}\, w_{i\mid j}, \qquad q_{ij} = \frac{1}{1 + a \lVert y_i - y_j\rVert^{2b}}`} />

UMAP minimiert die Kreuzentropie zwischen w und q. Der erste Term zieht verbundene Punkte zusammen, der zweite stößt
unverbundene ab:

<Formula tex={String.raw`\mathrm{CE} = \sum_{i \neq j} w_{ij} \log\frac{w_{ij}}{q_{ij}} + \left(1 - w_{ij}\right) \log\frac{1 - w_{ij}}{1 - q_{ij}}`} />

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
