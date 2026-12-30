<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Größere Wohnungen kosten mehr Miete, aber wie viel mehr? Ein **lineares Modell** antwortet mit zwei Zahlen: einer
_Steigung_ (Euro pro zusätzlichem m²) und einem _Achsenabschnitt_ (wo die Gerade beginnt). Das Modell zu trainieren
heißt, die beiden Zahlen zu finden, mit denen die Vorhersagen die Daten so wenig wie möglich verfehlen.

Bevor ein Algorithmus das erledigt, machst du es selbst. Im Modus **Du** ziehst du die beiden Griffe oder nutzt die
Regler. Jedes Quadrat zeigt den Fehler einer Wohnung, quadriert. Der **MSE** (mittlerer quadratischer Fehler) ist die
durchschnittliche Fläche dieser Quadrate, und die Anzeigetafel vergleicht ihn mit der besten Geraden, die es gibt.

<Simulation />

Wechsle dann zu **Algorithmus**. Er startet bei _deiner_ Geraden und verbessert sie mit dem **Gradientenabstieg**: Er
prüft, in welche Richtung der MSE am schnellsten fällt, und geht einen kleinen Schritt dorthin, immer wieder. Die
Lernrate bestimmt die Schrittweite.

<TryThis>

- Bring deinen MSE im Modus **Du** auf weniger als 1 % über das angepasste Modell. Was war schwieriger zu finden, die Steigung oder der Achsenabschnitt?
- Mach die Gerade flach (Steigung 0) und schieb sie auf und ab. Wo ist der MSE am kleinsten? Vergleiche diese Höhe mit der durchschnittlichen Miete.
- Beobachte die Quadrate, während du die Gerade kippst. Warum zählt eine weit entfernte Wohnung mehr als mehrere nahe?
- Wechsle zu **Algorithmus** und drück den Knopf. Nach wie vielen Schritten bewegt sich die Gerade sichtbar nicht mehr?
- Stell die Lernrate auf 0,5, dann auf 1,05. Was passiert mit der MSE-Kurve, und warum kommt ein zu großer Schritt nie an?
- Wechsle das Beispiel zu **Mit Ausreißer** und leg deine Gerade durch die 30 gewöhnlichen Wohnungen, ohne den Ausreißer zu beachten. Warum nennt die Anzeige die Gerade des Algorithmus trotzdem besser?
- Lass den Ausreißer weg und nimm ihn wieder dazu. Wie weit wandert die angepasste Steigung, und warum zieht eine Wohnung am Rand des Flächenbereichs stärker als eine in der Mitte?

</TryThis>

---

## Der Verlust und sein Minimum

Das Modell sagt ŷ = b₀ + b₁x voraus. Der Verlust, den du minimiert hast, ist der mittlere quadratische Fehler:

<Formula tex={String.raw`\text{MSE}(b_0, b_1) = \frac{1}{n}\sum_{i=1}^{n} \bigl(y_i - (b_0 + b_1 x_i)\bigr)^2`} />

Für genau dieses Modell gibt es eine geschlossene Lösung (kleinste Quadrate):

<Formula tex={String.raw`b_1 = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2}, \qquad b_0 = \bar y - b_1 \bar x`} />

Die meisten Modelle haben keine solche Formel. Sie werden trainiert wie der Algorithmus oben: irgendwo starten und
immer wieder gegen den Gradienten gehen, mit der Lernrate η:

<Formula tex={String.raw`b \leftarrow b - \eta \, \frac{\partial\, \text{MSE}}{\partial b}`} />

Der Algorithmus hier skaliert die Fläche zuerst auf Mittelwert 0 und Standardabweichung 1, damit eine Lernrate für
beide Parameter passt. Das ist der erste Hinweis darauf, warum _Feature-Skalierung_ wichtig ist.

Das Quadrieren der Fehler hat einen Preis: Eine Wohnung, die um 1.000 € daneben liegt, zählt so viel wie hundert, die
um 100 € daneben liegen. Ein Punkt weit außen am Rand des x-Bereichs, wie die 128-m²-Wohnung im zweiten Beispiel, hat
außerdem _Hebelwirkung_: Die Gerade kann sich um die Mitte der Daten drehen, also kippt sie zu diesem Punkt hin, statt
sich als Ganzes zu verschieben. Prüf solche Punkte, bevor du einer Steigung traust.

**Fazit:** Ein Modell ist eine Formel mit einstellbaren Zahlen, und Trainieren heißt, diese Zahlen so lange zu drehen,
bis der Verlust so klein wie möglich ist. Du kannst das nach Augenmaß; der Gradientenabstieg folgt dem Gefälle des
Verlusts, Schritt für Schritt.
