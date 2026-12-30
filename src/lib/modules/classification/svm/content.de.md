<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Zwei Kaffeesorten, bewertet nach Süße und Bitterkeit: Die Morgenmischung ist süß und mild, die Espresso-Mischung ist
bitter. Eine Gerade kann sie trennen, und tatsächlich trennen _viele_ Geraden sie. Welcher vertraust du? Der, die von
beiden Sorten möglichst weit entfernt bleibt. Stell dir eine Straße zwischen den beiden Gruppen vor: Die **Support
Vector Machine** (SVM) wählt die Linie in der Mitte der **breitesten Straße**, auf der kein Kaffee liegt.

Die Breite dieser Straße ist der **Rand** (Margin). Nur die wenigen Punkte auf ihren Rändern, die **Stützvektoren**,
bestimmen, wo sie verläuft. Verschiebst du einen anderen Punkt, ändert sich nichts.

Im Modus **Du** steuerst du das Band. Die beiden Griffe setzen die Mittellinie, der Regler die Breite. Die gestrichelten
Linien sind die Ränder der Straße. Solange ein Punkt darin liegt, zählt das Band nicht. Ist die Straße frei, vergleicht
die Anzeige ihre Breite mit der größtmöglichen.

<Simulation />

Schalte jetzt den **Ausreißer** ein: eine Espresso-Probe, die wie die Morgenmischung schmeckt. Plötzlich gibt es keine
Straße mehr, die frei und zugleich korrekt ist. Die SVM braucht einen Kompromiss, den **weichen Rand** (Soft Margin):
Jeder Punkt im Band oder auf der falschen Seite zahlt eine Strafe, den **Hinge-Loss**. Der Parameter **C** legt fest,
wie teuer eine solche Verletzung ist. Die Anzeige zeigt nun die Zielfunktion, die die SVM minimiert: eine breite Straße
(kleines ‖w‖) plus C mal die Summe der Strafen.

Wechsle zu **Algorithmus**. Er passt die SVM an und läuft C von 0,01 bis 100 durch. Bei kleinem C sind Verletzungen
billig, die Straße ist breit, und viele Punkte liegen darin oder auf ihrem Rand. Mit wachsendem C wird die Straße schmaler und kippt, um die Strafen zu senken, aber den Ausreißer bekommt sie nie richtig: Er liegt mitten unter den Morgenmischungen. Die kleinen Diagramme zeigen für jedes C die
Randbreite und die Zahl der Stützvektoren.

Das zweite Beispiel, **Halbmonde (RBF-Kernel)**, zeigt zwei ineinandergreifende Halbmonde, zwischen die keine gerade
Straße passt. Hier tauscht die SVM die Gerade gegen einen **Kernel**. Jeder Stützvektor verteilt eine glockenförmige
Beule an Einfluss um sich herum, und die Grenze liegt dort, wo sich die Beulen der beiden Monde die Waage halten. Diese
Grenze kannst du nicht mehr von Hand legen, aber du wählst die beiden Einstellungen, die sie formen: **γ** legt fest, wie
schmal jede Beule ist, und C wieder, wie teuer eine Verletzung ist. Bei γ = 0,1 ist die Grenze fast gerade, bei γ = 100
bekommt jeder Punkt seine eigene kleine Insel. Die Anzeige vergleicht die Accuracy auf 100 neuen Testpunkten mit dem
besten γ für dein C. Im Modus **Algorithmus** läuft die SVM bei deinem C durch γ von 0,01 bis 100, und das kleine
Diagramm zeigt Trainings- und Test-Accuracy nebeneinander.

<TryThis>

- Verbreitere das Band ohne Ausreißer, bis der erste Punkt einen Rand berührt. Dreh dann die Linie, um noch etwas mehr zu gewinnen. Welche Punkte liegen am Ende auf den Rändern?
- Wechsle zum Algorithmus und merk dir, welche Punkte eingekreist sind. Nur diese wenigen Punkte bestimmen das Band: Alle anderen könnten verschwinden, und die Straße bliebe. Wie viele sind es, und wie viele musst du selbst an die Ränder bringen?
- Schalte den Ausreißer ein und lass C bei 1. Kannst du die Zielfunktion des Algorithmus schlagen? Senke dann C auf 0,01 und erhöhe es auf 100. Wie ändert sich das beste Band?
- Spiel im Algorithmus-Modus den C-Durchlauf ab. Wie ändert sich die Randbreite mit C, und wie viele Stützvektoren hat das Band bei 0,01 und bei 100?
- Warum macht ein großes C die Anpassung empfindlich für einen einzigen ungewöhnlichen Punkt?
- Wechsle zum Beispiel **Halbmonde**. Erhöhe bei C = 1 das γ von 0,1 auf 100. Die Trainings-Accuracy steigt auf 100 %. Was passiert mit der Test-Accuracy, und wie sehen die Bereiche am Ende aus?
- Spiel im Halbmond-Beispiel den γ-Durchlauf ab. Wo hat die Testkurve ihr Maximum, und wie viele Stützvektoren braucht das Modell dort im Vergleich zu γ = 100?

</TryThis>

---

## Der Rand und das Hard-Margin-Problem

Ein linearer Klassifikator berechnet den Wert f(x) = b + w·x und sagt Klasse 1 voraus, wo er positiv ist. Die Punkte mit
f = +1 und f = −1 bilden die Ränder des Bandes, und ihr Abstand ist die **Randbreite**:

<Formula tex={String.raw`\text{Breite} = \frac{2}{\lVert w \rVert}`} />

Dein Band wird so zu (w, b): Die Gerade durch deine beiden Griffe ist f = 0. Ihre Normale gibt die Richtung von w vor
und zeigt zur Espresso-Seite. Die eingestellte Breite legt die Länge fest, ‖w‖ = 2 / Breite. Mit den Labels y = −1 für
die Morgenmischung und y = +1 für Espresso bedeutet eine breite Straße ohne Punkt darin:

<Formula tex={String.raw`\min_{w,\,b}\ \tfrac12 \lVert w \rVert^2 \quad\text{unter der Bedingung}\quad y_i\,(b + w \cdot x_i) \ge 1 \ \text{ für alle } i`} />

‖w‖ zu minimieren heißt, die Breite 2/‖w‖ zu maximieren.

---

## Der weiche Rand

Lassen sich die Daten nicht trennen, bekommt jede Verletzung einen Hinge-Loss, also den Betrag, um den ein Punkt seine
Seite des Bandes verfehlt:

<Formula tex={String.raw`\min_{w,\,b}\ \tfrac12 \lVert w \rVert^2 + C \sum_{i=1}^{n} \max\bigl(0,\ 1 - y_i\,(b + w \cdot x_i)\bigr)`} />

Ein Punkt außerhalb des Bandes kostet nichts. Im Band liegt der Loss zwischen 0 und 1, auf der falschen Seite über 1.
Ein kleines C bevorzugt einen breiten Rand und duldet Verletzungen, ein großes C bevorzugt wenige Verletzungen und
nimmt einen schmalen Rand in Kauf.

---

## Der Kernel-Trick

Die angepasste SVM vergleicht Punkte immer nur paarweise, über das Skalarprodukt x_i · x. Ersetzt du dieses
Skalarprodukt durch einen **Kernel** K(x_i, x), ein Maß für Ähnlichkeit, wird die Entscheidungsfunktion zu einer
gewichteten Summe von Beulen um die Stützvektoren (α_i ist das Gewicht von Stützvektor i):

<Formula tex={String.raw`f(x) = b + \sum_{i \in \text{SV}} \alpha_i\, y_i\, K(x_i, x), \qquad K(x_i, x) = e^{-\gamma \lVert x_i - x \rVert^2}`} />

Dieser **RBF-Kernel** verhält sich wie eine lineare SVM in einem Raum mit unendlich vielen Features, ohne sie je
auszurechnen. Seine Breite ist 1/√γ in Einheiten der Daten. Auf den Halbmonden bei C = 1 ist γ = 0,1 fast eine Gerade
(88 % Trainings-, 81 % Test-Accuracy, 42 Stützvektoren). γ ≈ 1,5 folgt den Monden (94 % und 89 %, 34 Stützvektoren).
γ = 100 trifft jeden Trainingspunkt (100 %), aber die Test-Accuracy fällt auf 79 %, und 79 der 80 Punkte sind
Stützvektoren. Das ist Overfitting. γ und C wirken zusammen, deshalb sucht man sie meist als Paar, per Kreuzvalidierung
auf den Trainingsdaten, nicht mit Blick auf die Testdaten wie die Anzeige hier. Genau das macht das Modul zur
Hyperparameter-Suche, auf denselben Halbmonden.

**Fazit:** Eine SVM ist eine Gerade mit der breitestmöglichen Straße drumherum. Nur die Stützvektoren an den Rändern
zählen, und C bestimmt, wie stark Punkte, die nicht passen, die Straße verbiegen dürfen. Ein Kernel macht aus der Geraden
eine Kurve, und γ bestimmt, wie eng sich diese Kurve um einzelne Punkte legen darf.
