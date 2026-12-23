<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Netz zu trainieren heißt, jedes Gewicht ein Stück in die Richtung zu schieben, die den Loss senkt. Dafür brauchst
du für jedes Gewicht die **partielle Ableitung** ∂L/∂w: wie stark sich der Loss ändert, wenn das Gewicht um einen
winzigen Betrag wächst. Ein Netz mit Millionen Gewichten braucht Millionen dieser Zahlen, und zwar immer wieder, also
kommt es darauf an, wie du sie bekommst.

Der naheliegende Weg ist das **Anstoßen**: Du änderst ein Gewicht um ein kleines Δw, lässt das Netz noch einmal
vorwärts laufen und schaust, wie sich der Loss bewegt hat. Der Quotient ΔL/Δw ist eine Schätzung der Steigung. Das
funktioniert, kostet aber für jedes einzelne Gewicht einen zusätzlichen Vorwärtsdurchlauf. **Backpropagation** liefert
alle auf einmal. Sie lässt das Netz einmal vorwärts laufen und merkt sich jede Zwischenzahl. Dann geht sie rückwärts vom
Ausgang zum Eingang, wendet Schicht für Schicht die Kettenregel an und nutzt wieder, was die Schicht darüber schon
berechnet hat.

Das Beispiel ist klein genug, um es von Hand zu verfolgen: ein Trainingsbeispiel, ein 2-2-1-Netz mit
Sigmoid-Neuronen in der Mitte und Sigmoid am Ausgang, dazu der Log-Loss. Es hat neun Parameter: vier Gewichte und zwei
Biases in der ersten Schicht, zwei Gewichte und einen Bias in der Ausgabeschicht.

Im Modus **Du** bist du der Gradient. Such dir ein Gewicht aus, stoß es mit dem Regler an und schau auf den Loss vorher
und nachher. Die App zeigt die Steigungsschätzung ΔL/Δw, und das Diagramm zeigt, was du da tust: die Loss-Kurve, wenn
das Gewicht wandert, und die Sekante durch deinen Anstoß. Speichere für jedes Gewicht eine Schätzung. Ein kleiner
Anstoß schmiegt sich an die Tangente, ein großer lässt sich von der Krümmung täuschen. Die Anzeige zählt, wie viele
deiner Schätzungen innerhalb von 10 % des wahren Gradienten liegen, und der Hinweis darunter zählt die
Vorwärtsdurchläufe, die du verbraucht hast.

<Simulation />

Wechsle zu **Algorithmus** und geh Backpropagation Schritt für Schritt durch. Zuerst füllt der Vorwärtsdurchlauf z, h, ŷ
und den Loss. Dann berechnet der Rückwärtsdurchlauf das **δ** jedes Neurons, also die Empfindlichkeit des Loss
gegenüber der gewichteten Summe dieses Neurons, und macht aus jedem δ die Gradienten der Gewichte, die es speisen. Jeder
Schritt zeigt die Formel mit eingesetzten Zahlen, blendet die Teile des Netzes aus, die er nicht braucht, und füllt die
Gradiententabelle neben deinen Schätzungen. Der letzte Schritt ist ein Update des Gradientenabstiegs mit der Lernrate η.

<TryThis>

- Wähl ein Ausgabegewicht, zum Beispiel v₁. Schätze seinen Gradienten einmal mit einem winzigen Anstoß (0,01) und einmal mit einem großen (0,5). Welcher liegt näher am wahren Wert, und warum?
- Schätze, bevor du Backpropagation laufen lässt, alle neun Gradienten und sag, welches Gewicht den größten hat. Lass dann den Algorithmus laufen und prüf nach.
- Vergleiche in der Tabelle die Gradienten der Ausgabeschicht mit denen der ersten Schicht. Warum sind die der ersten Schicht so viel kleiner? Schau dir Schritt 5 an: Was passiert mit δₒ auf dem Rückweg?
- Betrachte σ′(z) = h(1 − h) für beide versteckten Neuronen. Ein Neuron, dessen h nahe 0 oder 1 liegt, gibt fast nichts zurück. Was würde das in einem Netz mit vielen Sigmoid-Schichten bewirken?
- Geh alle Schritte durch und schau dir das Update an. Hat sich jedes Gewicht in die Richtung bewegt, die den Loss senkt? Stell η auf 2: Sinkt der Loss nach einem Schritt immer noch?
- Zähl die Durchläufe: Wie viele Vorwärtsdurchläufe haben deine Anstöße für neun Gewichte gebraucht, und wie viele braucht Backpropagation?

</TryThis>

## Die wichtigsten Formeln

Ein Gewicht wirkt auf den Loss nur über die gewichtete Summe z des Neurons, das es speist. Deshalb zerlegt die
Kettenregel seinen Gradienten in zwei Faktoren:

<Formula tex={String.raw`\frac{\partial L}{\partial w} = \frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial w} = \delta \cdot \text{(Eingabe dieses Gewichts)}`} />

Am Ausgang macht ein Sigmoid zusammen mit dem Log-Loss den ersten Faktor ganz einfach:

<Formula tex={String.raw`\delta_o = \frac{\partial L}{\partial z_o} = \hat{y} - t`} />

Eine Schicht tiefer wird das δ der Schicht darüber über die Gewichte zurückgeschickt und mit der Steigung der
Aktivierung multipliziert (σ′ = h(1 − h) beim Sigmoid):

<Formula tex={String.raw`\delta_j = \Bigl(\sum_k v_{jk}\,\delta_k\Bigr)\cdot h_j\,(1 - h_j)`} />

Der Gradient eines Gewichts ist die Eingabe, die es trägt, mal das δ des Neurons, das es speist. Ein Bias ist wie ein
Gewicht mit der Eingabe 1:

<Formula tex={String.raw`\frac{\partial L}{\partial w_{ij}} = x_i\,\delta_j, \qquad \frac{\partial L}{\partial b_j} = \delta_j`} />

Der Gradientenabstieg macht dann mit der Lernrate η einen Schritt gegen den Gradienten:

<Formula tex={String.raw`w \leftarrow w - \eta\,\frac{\partial L}{\partial w}`} />

**Fazit:** Backpropagation ist die Kettenregel plus Wiederverwendung. Jedes δ wird einmal berechnet und für alle
Gewichte dahinter benutzt. Ein Rückwärtsdurchlauf kostet deshalb ungefähr so viel wie ein Vorwärtsdurchlauf, egal wie
viele Gewichte es gibt. Anstoßen braucht pro Gewicht einen Vorwärtsdurchlauf, und seine Schätzung ist nur so gut, wie
der Anstoß klein ist.
