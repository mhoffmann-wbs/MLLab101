<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine handgeschriebene Ziffer ist ein Gitter aus 64 Grauwerten. Ein voll verbundenes Netz würde jedes Pixel als
unabhängige Eingabe behandeln und müsste "einen senkrechten Strich" für jede Stelle im Bild neu lernen. Eine
**Faltungsschicht** nutzt stattdessen ein kleines Muster für das ganze Bild. Dieses Muster ist der **Kernel**, hier
3×3 Gewichte. Schieb ihn über das Bild: An jeder Position multiplizierst du die neun Pixel darunter mit den neun
Gewichten und addierst alles. Die Summe landet in der **Merkmalskarte**, und sie ist groß, wo das Bild unter dem Fenster
dem Kernel ähnelt: einer senkrechten Kante, einer Ecke, einem hellen Fleck.

Zwei weitere Schritte verkleinern die Merkmalskarte. **ReLU** behält die positiven Antworten und setzt den Rest auf
null. **Max-Pooling** teilt die Karte in 2×2-Blöcke und behält in jedem nur die stärkste Antwort. So wird die Karte
kleiner, und ein Strich, der um ein Pixel wandert, lässt weiterhin denselben Block aufleuchten. Ein CNN wählt seine
Kernel nicht von Hand. Es **lernt** sie aus Daten, genauso wie ein MLP seine Gewichte lernt.

Im Modus **Du** arbeitest du selbst am Kernel. Wähle eine Ziffer und tippe die neun Gewichte ein oder starte von einer
Vorlage. Fahre über eine Zelle der Merkmalskarte (oder spring mit Tab hin), um das Fenster im Bild und die neun Produkte
dahinter zu sehen, oder drück den Schiebe-Knopf, damit das Fenster über das Bild wandert. Dann kommt die Aufgabe: Ein
**versteckter Kernel** hat die Zielkarte erzeugt, und du änderst deinen Kernel, bis deine Merkmalskarte ihr gleicht. Der
Score ist der mittlere quadratische Fehler zu den Zielkarten aller sechs Ziffern (kleiner ist besser).

<Simulation />

Wechsle zu **Algorithmus**. Adam startet bei _deinem_ Kernel und ändert die neun Gewichte Schritt für Schritt, um
denselben Fehler zu verkleinern, mit dem Gradienten des MSE. Kernel, Merkmalskarten und Verlustkurve (logarithmisch,
weil der Fehler um viele Größenordnungen fällt) folgen jedem Schritt. Am Ende zeigt das Panel den Kernel der **kleinsten
Quadrate**. Weil das Ziel genau eine Faltung ist, ist dieser Kernel der versteckte, und der Fehler sinkt auf null.
Auch ein CNN lernt per Gradientenabstieg: Sobald die Schichten gestapelt sind, gibt es keine geschlossene Lösung mehr.

<TryThis>

- Wähle die Vorlage **Senkrechte Kante (Sobel x)** bei der Ziffer 1. Wo leuchten die Striche in der Merkmalskarte auf, und wo wird sie blau?
- Stell das Padding von **valid** auf **same**. Die Merkmalskarte wächst von 6×6 auf 8×8. Was passiert im äußeren Ring, und warum sind die Zahlen dort anders?
- Drück mehrmals **Ziffer um ein Pixel nach rechts schieben** und vergleiche die Änderungen von ReLU-Karte und gepoolter Karte. Macht Pooling das Bild stabiler?
- Wähle **Rätsel B** und versuch, es von Hand zu finden, bevor du den Algorithmus laufen lässt. Such in der Zielkarte nach einer Kantenrichtung und prüfe dann deinen MSE.
- Wähle **Senkrechte Kante** und dreh dann von Hand alle Vorzeichen um. Warum reagiert ein einzelner Kernel mit ReLU auf eine Kante von dunkel nach hell, aber nicht auf eine von hell nach dunkel, und was bräuchte ein CNN, um beide zu erkennen?
- Erhöhe im Modus **Algorithmus** die Lernrate, bis die Verlustkurve springt. Wie ändert sich mit einer kleineren Rate die Zahl der nötigen Schritte?

</TryThis>

## Die wichtigsten Formeln

Mit dem Kernel K und dem Bild X ist der Wert der Merkmalskarte in Zeile r und Spalte c die Summe über das Fenster:

<Formula tex={String.raw`\text{Karte}(r, c) = \sum_{u=0}^{2} \sum_{v=0}^{2} K[u][v] \cdot X[r+u][c+v]`} />

ReLU und 2×2-Max-Pooling wirken dann auf die Karte M:

<Formula tex={String.raw`\mathrm{ReLU}(z) = \max(0, z), \qquad \text{Pool}(r, c) = \max_{u, v \in \{0, 1\}} M[2r+u][2c+v]`} />

Der Kernel wird angepasst, indem der mittlere quadratische Fehler zwischen den Merkmalskarten und den Zielkarten T über
alle Bilder und Positionen (N Stück) minimiert wird:

<Formula tex={String.raw`\mathrm{MSE}(K) = \frac{1}{N} \sum_{\text{Bilder}} \sum_{r, c} \bigl(\text{Karte}(r, c) - T(r, c)\bigr)^2`} />

**Fazit:** Ein Kernel ist ein winziger, geteilter Mustererkenner. Dieselben neun Gewichte werden an jeder Position
ausprobiert, also wird ein Muster gefunden, wo immer es auftaucht. Ein CNN lernt viele solche Kernel aus Daten und
stapelt Schichten davon, sodass die ersten Schichten Kanten finden und spätere sie zu Formen zusammensetzen.
