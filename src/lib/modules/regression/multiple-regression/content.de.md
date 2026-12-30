<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Die Miete hängt von mehr als der Größe ab. Auch die Entfernung zum Stadtzentrum zählt, und eine **multiple
Regression** nutzt beides: ein Gewicht pro Merkmal plus einen Achsenabschnitt. Bei zwei Merkmalen ist das Modell
keine Gerade mehr, sondern eine _Ebene_ durch die Punktwolke der Wohnungen.

Dabei gibt es einen Haken. Größere Wohnungen liegen eher weiter draußen. Schaust du nur auf die Größe, bedeutet jeder
zusätzliche m² auch "weiter vom Zentrum weg", und die Steigung der Größe nimmt einen Teil des Entfernungsabschlags
auf. Das zweite Merkmal trennt die beiden Effekte.

Im Modus **Du** startest du mit der Geraden, die du schon kennst (Gewicht der Entfernung 0). Hol das Gewicht der
Entfernung dazu und stimme die beiden anderen Gewichte neu ab. Die Punkte sind nach Entfernung schattiert, und die
drei parallelen Geraden sind das Modell für 2, 8 und 14 km, so sieht eine Ebene von der Seite aus. Das kleine
Diagramm trägt die vorhergesagte gegen die tatsächliche Miete auf: Je näher die Punkte an der Diagonale liegen, desto
besser das Modell.

<Simulation />

Wechsle dann zu **Algorithmus**. Er startet bei _deinen_ Gewichten und führt den Gradientenabstieg für alle drei
gleichzeitig aus. Achte auf das Gewicht der Größe: Es steigt von etwa 7,5 auf etwa 11, sobald die Entfernung ihren
Anteil an der Erklärung übernimmt.

Das zweite Beispiel, **Mit Baujahr**, nimmt ein drittes Feature dazu. Drei Gewichte passen nicht mehr in ein Bild,
deshalb bekommt jedes Feature ein eigenes Feld: Die Gerade ist die _partielle Abhängigkeit_ des Modells von diesem
Feature, mit den anderen beiden auf ihrem Mittelwert, und jeder Punkt ist die Miete einer Wohnung minus das, was die
anderen beiden Features erklären. Alte Häuser stehen meist nahe am Zentrum, also hängen Alter und Entfernung genauso
zusammen wie vorher Größe und Entfernung.

<TryThis>

- Starte mit Gewicht 0 für die Entfernung und bring den MSE nur mit der Größe so tief wie möglich. Senke dann das Gewicht der Entfernung schrittweise. Was musst du bei Gewicht der Größe und Achsenabschnitt ändern, um weiter besser zu werden?
- Finde nach Augenmaß eine Kombination, die die Gerade nur mit Größe schlägt. Wie weit bist du von den angepassten Gewichten entfernt?
- Die Steigung nur mit Größe beträgt etwa 7,5 € pro m², die angepasste etwa 11,3. Warum ist die Zahl ohne Entfernung zu klein? Überlege, welche Wohnungen groß sind und wo sie liegen.
- Setz das Gewicht der Entfernung auf einen positiven Wert, etwa +20. Was sagt die Ebene voraus, und welche Punkte bestrafen dich?
- Wechsle zu **Algorithmus** und drück den Knopf. In welcher Reihenfolge kommen die drei Gewichte zur Ruhe? Probiere eine Lernrate von 0,5.
- Wechsle das Beispiel zu **Mit Baujahr**. Du startest ohne Alter (Gewicht 0). Senke das Gewicht des Alters: Was passiert mit dem Gewicht der Entfernung, das du brauchst, und warum?
- Lass im Beispiel mit Baujahr den Algorithmus laufen. Welche zwei Gewichte brauchen am längsten, bis sie zur Ruhe kommen? Probiere dann eine Lernrate von 0,5 und beobachte die MSE-Kurve.

</TryThis>

---

## Das Modell auf zwei Arten

Mit zwei Merkmalen ist die Vorhersage eine gewichtete Summe:

<Formula tex={String.raw`\hat{y} = b_0 + b_1 x_1 + b_2 x_2`} />

Dabei ist x₁ die Größe, x₂ die Entfernung, und jedes Gewicht ist die Änderung der Miete pro Einheit seines Merkmals,
_während das andere Merkmal festgehalten wird_. Bei vielen Wohnungen und Merkmalen stapelt man sie in eine Matrix X
(eine Zeile pro Wohnung) und einen Gewichtsvektor w:

<Formula tex={String.raw`\hat{\mathbf y} = X\mathbf{w} + b`} />

Der Verlust ist derselbe wie zuvor, der mittlere quadratische Fehler über alle n Wohnungen:

<Formula tex={String.raw`\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} \bigl(y_i - \hat y_i\bigr)^2`} />

Auch hier gibt es eine geschlossene Lösung der kleinsten Quadrate, und der Gradientenabstieg findet sie, indem er
gegen den Gradienten geht. Wie zuvor skaliert der Algorithmus zuerst jedes Merkmal, damit eine Lernrate für alle
Gewichte passt.

**Fazit:** Jedes Gewicht einer multiplen Regression ist ein Effekt bei festgehaltenen anderen Merkmalen, daher kann
ein zusätzliches Merkmal die übrigen Gewichte verändern. Eine Steigung, die nur ein Merkmal betrachtet, kann den
Einfluss eines weggelassenen Merkmals verstecken.
