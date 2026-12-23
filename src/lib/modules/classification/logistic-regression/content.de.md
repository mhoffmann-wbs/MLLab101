<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Zwei Pflanzensorten, A und B, haben ähnliche Blätter: B ist tendenziell etwas länger und breiter, aber die beiden
Punktwolken überlappen sich, sodass keine Gerade sie perfekt trennt. Ein guter Klassifikator sollte trotzdem mehr
sagen als nur „A“ oder „B“: Er sollte sagen, _wie sicher_ er ist. Das leistet die **logistische Regression**. Sie
berechnet aus den beiden Blattmaßen einen linearen Wert und drückt ihn durch die S-förmige **Sigmoid-Funktion** zu einer
Wahrscheinlichkeit zwischen 0 und 1: P(Sorte B).

Das Modell hat zwei Teile. Die Linie, auf der der Wert 0 ist, ist die **Entscheidungsgrenze**, dort gilt P = 50 %. Die
Größe der Gewichte, ‖w‖, ist die **Steilheit**: wie schnell die Wahrscheinlichkeit von „sicher A“ zu „sicher B“
ansteigt, wenn du die Grenze überquerst. Eine kleine Steilheit ergibt eine sanfte Rampe, eine große eine fast scharfe
Stufe.

Im Modus **Du** setzt du die Grenze mit den beiden Griffen und stellst die Steilheit mit dem Regler ein. Die Färbung
zeigt P(B), und Blätter auf der falschen Seite deiner Grenze bekommen einen Ring. Die Anzeige hat zwei Werte. Die
**Genauigkeit** zählt nur die Blätter auf der falschen Seite. Der **Log-Loss** fragt zusätzlich, wie sicher sich das
Modell war: Eine falsche Antwort mit 99 % Sicherheit kostet weit mehr als eine mit 55 %.

<Simulation />

Darum spielt die Steilheit für den Log-Loss eine Rolle, für die Genauigkeit aber nicht. Wenn du sie erhöhst, bleiben
Grenze und damit jede Vorhersage gleich. Das Modell wird aber überall sicherer, was sich bei den richtig
eingeordneten Blättern auszahlt und bei denen auf der falschen Seite teuer wird. Die beste Steilheit gleicht beides aus.

Wechsle zu **Algorithmus**. Er startet bei _deiner_ Grenze und Steilheit und führt einen **Gradientenabstieg** auf dem
Log-Loss aus: Die Grenze verschiebt und dreht sich, die Färbung wird schärfer oder weicher, und die Verlustkurve fällt,
bis sie das angepasste Modell erreicht.

<TryThis>

- Lege im Modus **Du** die Grenze so, dass die Genauigkeit möglichst hoch ist. Stell dann die Steilheit auf 0,2 und auf 8. Was passiert mit der Genauigkeit, was mit dem Log-Loss?
- Finde zu deiner Grenze die Steilheit mit dem kleinsten Log-Loss. Liegt sie näher an der des angepassten Modells als an 0,2 oder 8?
- Stell die Steilheit auf das Minimum. Der Log-Loss liegt dann nahe 0,69 (= ln 2), dem Wert eines Modells, das immer 50 % sagt. Warum?
- Starte den Algorithmus von einer schlechten und von einer guten Grenze. Wie viele Schritte braucht jeder, bis die Verlustkurve flach ist?
- Erhöhe die Lernrate Richtung 2. Was ändert sich an der Verlustkurve?

</TryThis>

## Vom Wert zur Wahrscheinlichkeit

Das Modell berechnet einen linearen Wert und macht daraus mit der Sigmoid-Funktion eine Wahrscheinlichkeit:

<Formula tex={String.raw`z = b + w_1 x_1 + w_2 x_2, \qquad P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}`} />

Die Grenze ist z = 0. Multiplizierst du alle Gewichte mit einem Faktor k, ändert sich die Steilheit, aber nicht die
Grenze. Beim Training wird der **Log-Loss** (auch Kreuzentropie) minimiert, der Mittelwert der Strafen −log der
Wahrscheinlichkeit, die das Modell der wahren Klasse gegeben hat:

<Formula tex={String.raw`\text{Log-Loss} = -\frac{1}{n}\sum_{i=1}^{n} \Bigl[\, y_i \log p_i + (1 - y_i) \log (1 - p_i) \Bigr], \qquad p_i = \sigma(z_i)`} />

Ein Minimum in geschlossener Form gibt es nicht. Der Gradient ist dafür schön einfach, nämlich Vorhersagefehler mal
Eingabe, und damit arbeiten der Gradientenabstieg (oder das Newton-Verfahren, das das angepasste Modell nutzt) weiter:

<Formula tex={String.raw`\frac{\partial\, \text{Log-Loss}}{\partial w_j} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)\, x_{ij}`} />

**Fazit:** Logistische Regression ist eine Gerade plus eine Wahrscheinlichkeit. Die Gerade entscheidet, welche Klasse
gewinnt, die Steilheit, wie sicher sich das Modell ist. Der Log-Loss belohnt ehrliche Unsicherheit, die Genauigkeit
nicht, und er ist die Größe, die der Algorithmus minimiert.
