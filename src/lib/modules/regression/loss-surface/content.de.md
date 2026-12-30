<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Gerade durch die Wohnungen ist durch zwei Zahlen festgelegt, eine Steigung und einen Achsenabschnitt. Jede
mögliche Gerade ist also ein **Punkt auf einer Karte**: die Steigung nach rechts, der Achsenabschnitt nach oben. Gibst
du jedem Punkt eine Höhe, nämlich den MSE seiner Geraden, wird aus der Karte eine Landschaft. Höhenlinien verbinden
Punkte mit gleichem Fehler, wie auf einer Wanderkarte, und dunklere Bänder bedeuten weniger Fehler. Ein Modell zu
trainieren heißt, in dieser Landschaft bergab zu gehen, bis du den tiefsten Punkt erreichst.

Such dir zuerst selbst einen Punkt aus. Im Modus **Du** klickst du auf die Karte oder fokussierst den grünen Punkt und
nutzt die Pfeiltasten. Rechts siehst du die Gerade, die zu deinem Punkt gehört. Der tiefste Punkt ist nicht markiert,
du musst ihn aus den Höhenlinien herauslesen.

<Simulation />

Wechsle dann zu **Algorithmus**. Jetzt erscheint der tiefste Punkt, und der Gradientenabstieg startet bei _deinem_
Punkt: In jedem Schritt prüft er, wie sich der Fehler rund um seinen Standort ändert, und geht ein Stück bergab. Die
Lernrate bestimmt die Länge dieses Schritts, der orange Pfad zeigt seinen Weg.

Beachte, dass die Höhenlinien lange, schmale Ellipsen sind und keine Kreise. Änderst du die Steigung um 1 € pro m²,
verschiebt sich die Gerade bei großen Wohnungen um viele Euro, der MSE reagiert also stark. Änderst du den
Achsenabschnitt um 1 €, spielt das kaum eine Rolle. In Richtung der Steigung ist die Landschaft ein steiles, enges Tal,
in Richtung des Achsenabschnitts fast flach. Eine Schrittweite, die für die eine Richtung passt, ist für die andere viel
zu groß oder zu klein, und einfacher Gradientenabstieg pendelt in so einem Tal hin und her. Deshalb skaliert der
Algorithmus hier die Fläche zuerst auf Mittelwert 0 und Standardabweichung 1. Das macht das Tal rund, und eine Lernrate
passt für beide Zahlen. Das ist der Grund für das _Skalieren von Merkmalen_. Wegen dieser Skalierung kreuzt der Pfad die
Höhenlinien auf dieser Karte nicht im rechten Winkel. Wechsle das Beispiel zu **Fläche in m² (roh)**, um den
Abstieg ohne diese Skalierung zu sehen.

<TryThis>

- Such im Modus **Du** den tiefsten Punkt nach Augenmaß. Wie nah kommst du an den besten MSE heran? Welche Richtung lässt sich schwerer beurteilen, die der Steigung oder die des Achsenabschnitts?
- Wähle einen Punkt weit oben in einer Ecke, wechsle zu **Algorithmus** und starte. Läuft der Pfad geradewegs zum Minimum oder knickt er zuerst ab?
- Verschiebe den Start in verschiedene Ecken. Endet der Abstieg immer am selben Punkt?
- Stell die Lernrate auf 0,9, dann auf 1,05. Wie sieht der Pfad auf der Karte aus, und was zeigt die MSE-Kurve?
- Stell eine sehr kleine Lernrate wie 0,02 ein. Wie weit kommt der Pfad nach 40 Schritten, und was müsstest du ändern, um anzukommen?
- Wechsle zu **Fläche in m² (roh)** und starte den Algorithmus vom selben Punkt. Wohin läuft der Pfad zuerst, und wie weit kommt er in 200 Schritten durch das Tal?
- Stell im rohen Beispiel die Lernrate auf 13,7, dann auf 13,9. Was ändert sich auf der Karte? Warum kannst du nicht einfach größere Schritte machen, um das flache Tal schneller zu durchqueren?

</TryThis>

---

## Der Fehler als Landschaft

Für die Gerade ŷ = b₀ + b₁x ist die Höhe der Landschaft am Punkt (b₀, b₁)

<Formula tex={String.raw`\text{MSE}(b_0, b_1) = \frac{1}{n}\sum_{i=1}^{n} \bigl(y_i - b_0 - b_1 x_i\bigr)^2`} />

Der Gradient ist der Vektor der Steigungen in den beiden Richtungen. Er zeigt bergauf, der Algorithmus geht also in die
Gegenrichtung:

<Formula tex={String.raw`\nabla\,\text{MSE} = \begin{pmatrix} -\frac{2}{n}\sum_i (y_i - \hat y_i) \\[4pt] -\frac{2}{n}\sum_i (y_i - \hat y_i)\,x_i \end{pmatrix}`} />

Jeder Schritt zieht einen Bruchteil η, die Lernrate, des Gradienten ab:

<Formula tex={String.raw`\begin{pmatrix} b_0 \\ b_1 \end{pmatrix} \leftarrow \begin{pmatrix} b_0 \\ b_1 \end{pmatrix} - \eta\,\nabla\,\text{MSE}(b_0, b_1)`} />

Das Tal ist langgezogen, weil die zweite Ableitung nach b₁ gleich 2 · Mittelwert(x²) ist und damit tausendmal größer
als die nach b₀, die nur 2 beträgt. Standardisiert man x, werden beide ungefähr gleich groß.

**Fazit:** Jede Wahl der Parameter ist ein Punkt in einer Landschaft aus Fehlern, und Training ist ein Weg bergab. Wie
schnell du ankommst, hängt von der Form der Landschaft ab, und das Skalieren der Merkmale macht sie rund genug zum
Gehen.
