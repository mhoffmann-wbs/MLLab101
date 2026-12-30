<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import UmapCompare from './UmapCompare.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

**UMAP** (Uniform Manifold Approximation and Projection) zeichnet dieselbe Art Karte wie t-SNE: Handgeschriebene
Ziffern, die unter ihren 196 Pixeln Nachbarn sind, sollen auch auf der Karte Nachbarn sein. Es kommt in zwei klaren
Schritten dorthin.

1. **Einen Graphen bauen.** Jede Ziffer schaut auf ihre `n_neighbors` nächsten Ziffern (sie selbst mitgezählt, wie
   umap-learn zählt) und verbindet sich mit ihnen. Die nächste bekommt das Gewicht 1, die anderen weniger, sodass die
   Gewichte zusammen log₂ von `n_neighbors` ergeben. Eine Ziffer in einer dichten Gegend und eine weit weg von allen
   bekommen dieselbe Summe, weil die Gewichte erst ab dem nächsten Nachbarn gemessen werden (ρ) und mit einer Breite (σ)
   verteilt werden, die für jede Ziffer eigens gewählt wird. Dann werden beide Richtungen verbunden: Hat eine Ziffer die
   andere gewählt, sind sie verbunden, und stärker, wenn beide sich gewählt haben.
2. **Den Graphen auslegen.** Die Ziffern so auf eine flache Karte setzen, dass verbundene Ziffern nah beieinander und
   unverbundene auseinander liegen.

Der Graph ist die ganze Eingabe für den zweiten Schritt. Sobald er gebaut ist, spielen die Pixel keine Rolle mehr.

Unten sind 24 Ziffern, acht Einsen, acht Vieren und acht Achten, mit ihrem Graphen für `n_neighbors` 5. Im Modus **Du**
ist Schritt 2 deine Aufgabe: Zieh die Ziffern, bis der Graph entwirrt ist. Klick eine Ziffer an, um zu sehen, wie ihre
Kanten entstanden sind: ihr Abstand zum nächsten Nachbarn (ρ), ihre Breite (σ), die Gewichte der vier Ziffern, die sie
gewählt hat, und ihre Gewichte nach dem Verbinden beider Richtungen.

Die Anzeigetafel misst deine Karte mit der **Kreuzentropie** von UMAP zwischen dem Graphen und der Karte. Auf der Karte
gelten zwei Ziffern im Abstand d als ähnlich nach q = 1 / (1 + a d^(2b)). Eine Kante kostet viel, wenn ihre beiden
Ziffern weit auseinander liegen (q klein, aber das Gewicht w hoch), und ein Paar ohne Kante kostet viel, wenn seine
Ziffern aufeinander liegen (q nahe 1, aber w = 0). Abstände auf der Karte haben keine eigene Einheit, deshalb wird jede
Karte in ihrer besten Größe bewertet: Die Punktzahl hängt von der Anordnung ab, nicht davon, wie weit du sie
auseinanderziehst. `min_dist` formt die Kurve q: wie nah sich zwei Ziffern kommen dürfen, bevor sie als völlig ähnlich
gelten.

<Simulation />

Der zufällige Start kommt auf etwa 102. Die Ziffern nach ihrem Label in drei Gruppen zu sortieren hilft weniger, als man
denkt, bis etwa 87: 17 der 63 Kanten verbinden verschiedene Ziffern, und sie ziehen die Gruppen an bestimmten Stellen
zueinander. Um UMAP nahe zu kommen, folge den Kanten, nicht den Labels.

Schalte auf **Algorithmus**. umap-learn streckt den Start auf beiden Achsen auf 0–10 und lässt dann 500 **Epochen**
stochastischen Gradientenabstieg laufen:

- Jede Kante zieht ihre beiden Ziffern zusammen, aber nicht in jeder Epoche: Die stärksten Kanten werden einmal pro
  Epoche gezogen, eine Kante mit halbem Gewicht einmal alle zwei Epochen und so weiter. Über den ganzen Lauf wird jede
  Kante im Verhältnis zu ihrem Gewicht gezogen.
- Zu jedem Zug kommen 5 **Stöße**, die die erste Ziffer von zufällig gezogenen Ziffern wegdrücken. So hält UMAP
  unverbundene Ziffern auseinander, ohne sich jedes Paar anzusehen: Paare ohne Kante werden nur ab und zu gestoßen, nach
  Zufall.
- Die Schrittweite fällt über den Lauf von 1 auf 0, sodass sich die Karte am Ende beruhigt.

Die Kurve der Kreuzentropie ist unruhig, weil die Stöße zufällig sind. Ein Lauf von deiner Karte lässt deine Gruppen
meist dort, wo du sie hingelegt hast; von einem zufälligen Start endet jeder Lauf mit den Gruppen an anderen Stellen. Die
Anzeigetafel nimmt den besten von 5 zufälligen Läufen, etwa 28 für die Einstellungen, mit denen du beginnst.

Die Gruppen von UMAP enden als enge Klumpen, weit auseinander. Zieh jede Gruppe auf die dreifache Breite, sodass sich
die Ziffern nicht mehr überlappen, und die Punktzahl steigt auf etwa 39: Die Kreuzentropie belohnt enges Packen, und
`min_dist` legt fest, wie eng.

**Kannst du UMAP schlagen?** Bei dieser Punktzahl ein wenig, wenn du lange genug nachbesserst. Eine Karte, die direkt
auf die Kreuzentropie getrimmt ist, erreicht etwa 21, und sie sieht fast genauso aus wie die Karte von UMAP: dieselben
Gruppen, dieselben Kanten, etwas bessere Abstände. UMAP berechnet diese Punktzahl gar nicht. Es zieht nur entlang der
Kanten und stößt von ein paar zufälligen Ziffern ab, und mit fallender Schrittweite und zufälligen Stößen landet es nahe
am Minimum, nicht darauf. Was es dafür gewinnt, ist Tempo: Sein Aufwand wächst mit der Zahl der Kanten, nicht mit der
Zahl der Paare.

<TryThis>

- Entwirr den Graphen von Hand. Fang mit den langen, dicken Kanten an: Welche Ziffern verbinden sie?
- Klick eine Ziffer in der Mitte einer Gruppe an und eine am Rand. Vergleiche ρ, σ und die Gewichte ihrer vier
  Nachbarn.
- Stell `n_neighbors` auf 3 und dann auf 10. Wie viele Kanten gibt es, und wie viele verbinden verschiedene Ziffern?
  Welche Einstellung lässt sich leichter entwirren?
- Such eine Ziffer mit mehr als vier Kanten. Welche Ziffern haben sie gewählt, obwohl sie diese nicht gewählt hat?
- Drück im Modus **Algorithmus** ein paarmal **Zufälliger Start**. Landen die Gruppen immer an denselben Stellen? Landen
  die Kanten zwischen den Gruppen immer an denselben Stellen?
- Ändere `min_dist` von 0 auf 0,5 und lass es noch einmal laufen. Was passiert mit den Gruppen?

</TryThis>

---

## Alle 600 Ziffern: UMAP neben t-SNE

Beide Karten unten starten von der PCA-Karte und laufen gleichzeitig: t-SNE mit Perplexität 30, UMAP mit den Werten für
`n_neighbors` und `min_dist`, die du wählst. Drück **Beide starten**.

<UmapCompare />

- **Die Gruppen sind dieselben.** Beide Karten trennen die zehn Ziffern, und beide legen 4, 7 und 9 nah zusammen. UMAP
  packt jede Gruppe enger und lässt mehr leeren Raum zwischen ihnen.
- **Nächste Nachbarn:** Mit `n_neighbors` 15 zeigt der nächste Nachbar auf der UMAP-Karte für etwa 78 % der Ziffern
  dieselbe Ziffer, auf der t-SNE-Karte für 85 %, in den Pixeln für 85,8 %. Mit 5 Nachbarn erreicht UMAP etwa 82 %, mit 50
  nur etwa 73 %: Mehr Nachbarn machen die Karte gröber, wie eine höhere Perplexität. umap-learn landet bei denselben
  Werten; einzelne Läufe unterscheiden sich um ein, zwei Prozentpunkte.
- **`min_dist`** ändert, wie eng die Gruppen sind, nicht, welche entstehen. Mit 0 türmen sich die Ziffern zu dichten
  Klumpen, mit 0,5 verteilen sie sich, und die Übereinstimmung fällt auf etwa 70 %.
- **Tempo:** Mit 600 Ziffern ist die Optimierung von UMAP hier schon ein paarmal schneller, aber beide sind in Sekunden
  fertig. Der eigentliche Unterschied kommt bei großen Daten: Der Aufwand von UMAP pro Epoche wächst mit den Kanten
  seines Graphen, der von exaktem t-SNE mit allen Paaren. Mit genäherten Nachbarn bildet umap-learn Millionen von
  Punkten ab.
- **Neue Punkte:** umap-learn hat ein `transform`, das neue Daten auf eine bestehende Karte setzt; TSNE in scikit-learn
  hat keins.
- **Die Warnungen zu t-SNE-Karten gelten auch für UMAP:** Gruppengrößen und Abstände zwischen Gruppen sind nicht
  verlässlich. Ein großer Teil der groben Anordnung kommt vom Start, und beide Karten starten hier von PCA.

<TryThis>

- Lass es mit `n_neighbors` 5, 15 und 50 laufen. Welche Ziffern verschmelzen zuerst, wenn die Zahl der Nachbarn wächst?
- Stell `min_dist` auf 0 und dann auf 0,5. Ändert sich die Übereinstimmung stark? Ändern sich die Gruppen oder nur ihre
  Größe?
- Vergleiche, wo die 3en, 5en und 8en auf beiden Karten liegen. Welche Ziffernpaare berühren sich auf beiden?

</TryThis>

---

## Die wichtigsten Formeln

Das Gewicht der Kante von Ziffer i zu ihrem Nachbarn j. ρ_i ist der Abstand zum nächsten Nachbarn, und σ_i ist so
gewählt, dass die Gewichte der k − 1 anderen Nachbarn zusammen log₂ k ergeben:

<Formula tex={String.raw`w_{j\mid i} = \exp\!\left(-\frac{d_{ij} - \rho_i}{\sigma_i}\right), \qquad \sum_{j} w_{j\mid i} = \log_2 k`} />

Das Verbinden beider Richtungen (die unscharfe Vereinigung) und die Ähnlichkeit zweier Punkte auf der Karte, deren a
und b aus `min_dist` kommen:

<Formula tex={String.raw`w_{ij} = w_{j\mid i} + w_{i\mid j} - w_{j\mid i}\, w_{i\mid j}, \qquad q_{ij} = \frac{1}{1 + a \lVert y_i - y_j\rVert^{2b}}`} />

Die Kreuzentropie zwischen dem Graphen und der Karte, über alle Paare. Der erste Term zieht verbundene Punkte zusammen,
der zweite stößt unverbundene ab:

<Formula tex={String.raw`\mathrm{CE} = \sum_{i < j} w_{ij} \log\frac{w_{ij}}{q_{ij}} + \left(1 - w_{ij}\right) \log\frac{1 - w_{ij}}{1 - q_{ij}}`} />

**Fazit:** UMAP macht aus den Daten einen Graphen der nächsten Nachbarn und legt dann den Graphen aus. Den zweiten
Schritt kannst du für 24 Ziffern von Hand machen, indem du die Kanten entwirrst; UMAP macht ihn mit Zügen entlang der
Kanten und Stößen von zufälligen Punkten, und deshalb reicht es auch für große Daten. Trau seinen Nachbarschaften und
Gruppen, nicht den Größen oder den Lücken zwischen ihnen.

<MnistCredit />
