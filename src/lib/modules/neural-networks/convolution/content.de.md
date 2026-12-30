<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine handgeschriebene Ziffer ist ein Gitter aus 196 Grauwerten (14×14). Ein voll verbundenes Netz würde jedes Pixel als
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
- Stell das Padding von **valid** auf **same**. Die Merkmalskarte wächst von 12×12 auf 14×14. Was passiert im äußeren Ring, und warum sind die Zahlen dort anders?
- Drück mehrmals **Ziffer um ein Pixel nach rechts schieben** und vergleiche die Änderungen von ReLU-Karte und gepoolter Karte, erst bei der 7 oder der 3, dann bei der 1. Macht Pooling das Bild stabiler? (Bei den meisten Ziffern ändert sich die gepoolte Karte deutlich weniger. Die aufrechte 1 ist eine Ausnahme: Ihre schmalen Kanten liegen über den Grenzen der 2×2-Blöcke, deshalb ändert schon ein Pixel die gepoolte Karte so stark wie die volle.)
- Wähle **Rätsel B** und versuch, es von Hand zu finden, bevor du den Algorithmus laufen lässt. Such in der Zielkarte nach einer Kantenrichtung und prüfe dann deinen MSE.
- Wähle **Senkrechte Kante** und dreh dann von Hand alle Vorzeichen um. Warum reagiert ein einzelner Kernel mit ReLU auf eine Kante von dunkel nach hell, aber nicht auf eine von hell nach dunkel, und was bräuchte ein CNN, um beide zu erkennen? (Das Beispiel **Beide Kanten (zwei Kernel)** beantwortet es.)
- Erhöhe im Modus **Algorithmus** die Lernrate, bis die Verlustkurve springt. Wie ändert sich mit einer kleineren Rate die Zahl der nötigen Schritte?
- Wechsle zu **Beide Kanten (zwei Kernel)**. Kernel 1 ist schon die senkrechte Kante. Bring den MSE auf 0, indem du nur Kernel 2 änderst.
- Setz im selben Beispiel beide Kernel auf **Senkrechte Kante** und lass den Algorithmus laufen. Warum werden die beiden Kernel nie verschieden?
- Setz Kernel 2 auf **Waagerechte Kante** und lass den Algorithmus laufen. Welcher der beiden Kernel ändert sich, und was wird aus ihm?

</TryThis>

---

## Zwei Kernel: beide Kanten

Wechsle zum Beispiel **Beide Kanten (zwei Kernel)**. Das Ziel ist jetzt die Stärke senkrechter Kanten in beide
Richtungen, |Sobel x ⋆ Bild|: Die linke und die rechte Seite eines Strichs sollen beide aufleuchten. Ein Kernel mit ReLU
schafft das nicht, denn ReLU behält nur ein Vorzeichen der Antwort. Der Kernel für senkrechte Kanten allein kommt auf
einen MSE von 0,85, etwa die Hälfte des mittleren Quadrats des Ziels (1,69), weil er nur eine Seite jedes Strichs aufleuchten
lässt. Der beste lineare Kernel (kleinste Quadrate) kommt auf 0,47, und ein einzelner Kernel mit ReLU kommt auch nicht
weiter als etwa 0,46.

Also bekommt das Netz einen zweiten Kernel. Die Karte jedes Kernels läuft durch ihre eigene ReLU, und eine zweite Schicht
addiert die beiden Karten. Du bearbeitest beide Kernel. Kernel 1 startet als senkrechte Kante, Kernel 2 als Identität
(MSE 0,74). Dreh die Vorzeichen der senkrechten Kante um und setz sie in Kernel 2, dann ist die Ausgabe genau das Ziel:
Ein Kernel fängt die Kanten von dunkel nach hell, der andere die von hell nach dunkel.

<Formula tex={String.raw`\text{Ausgabe}(r, c) = \mathrm{ReLU}\bigl((K_1 \star X)(r, c)\bigr) + \mathrm{ReLU}\bigl((K_2 \star X)(r, c)\bigr)`} />

Eine geschlossene Lösung gibt es nicht mehr: Die ReLU schaltet Teile des Gradienten jedes Kernels ab. **Algorithmus**
lässt Adam auf allen 18 Gewichten laufen, ab deinen beiden Kerneln. Vom Standardstart aus bewegt sich Kernel 1 kaum, und
Kernel 2 wird von selbst zur umgedrehten Kante. Nach 200 Schritten mit Lernrate 0,05 liegt der MSE bei 7·10⁻⁶. Startet
er mit zwei gleichen Kerneln, bleibt er hängen: Beide bekommen in jedem Schritt denselben Gradienten und bleiben
Zwillinge und kommen nie unter das, was ein einzelner Kernel schafft: 0,85 für zwei senkrechte Kanten und 0,46 für zwei Identitäten. Echte Netze starten jeden Kernel
deshalb mit anderen Zufallswerten.

---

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
stapelt Schichten davon, sodass die ersten Schichten Kanten finden und spätere sie zu Formen zusammensetzen. Mehrere
Kernel nebeneinander decken außerdem ab, was einer nicht kann: Ein Muster und sein Gegenteil brauchen nach ReLU je einen
eigenen Kernel.

<MnistCredit />
