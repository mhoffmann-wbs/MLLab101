<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Lieferdienst beliefert Stopps in der ganzen Stadt und will ein paar Depots eröffnen. Welche Stopps zusammengehören,
hat ihm niemand gesagt; die Gruppen muss er selbst finden. Das nennt man **Clustering**, und **K-Means** ist der
klassische Weg dafür: Du wählst die Anzahl der Depots k, setzt sie irgendwohin und lässt jeden Stopp zu seinem nächsten
Depot gehören. Die beste Aufstellung ist die, bei der die Stopps insgesamt möglichst nah an ihren Depots liegen.

Zieh im Modus **Du** die Depots. Jeder Stopp bekommt die Farbe seines nächsten Depots, die feinen Linien zeigen die
Abstände. Die **Inertia** ist die Summe der quadrierten Längen dieser Linien. Die Anzeige vergleicht deinen Wert mit der
besten gefundenen Aufstellung. Das zweite Beispiel, **Zwei lange Straßen**, legt die Stopps entlang zweier Straßen
statt in runde Viertel; das dritte, **Stadt und Dorf**, setzt eine große Stadt neben ein kleines Dorf.

<Simulation />

Wechsle jetzt zu **Algorithmus**. Er startet bei _deinen_ Depots, oder bei Depots auf zufällig gewählten Stopps, wenn
du **Zufälliger Start** drückst, und wiederholt zwei Schritte, zusammen **Lloyds Algorithmus**: Zuerst wird jeder Stopp
seinem nächsten Depot zugeordnet, dann rückt jedes Depot auf den Mittelwert der Stopps, die es gerade bekommen hat.
Geh die Schritte einzeln mit dem Knopf **Weiter** durch oder drück Play. Beide Schritte können die Inertia nur senken
oder gleich lassen; der Algorithmus hört auf, wenn kein Stopp mehr das Depot wechselt. Die gestrichelten Spuren zeigen,
wo jedes Depot vorher war. Du kannst ein Depot vor dem ersten Schritt oder mitten im Lauf ziehen, und der Algorithmus
macht dort weiter, wo du es hingesetzt hast.

Das heißt nicht, dass er die _beste_ Aufstellung findet. Er findet das nächstgelegene lokale Optimum, und welches das
ist, hängt vom Start ab. Darum lässt man K-Means mehrmals von zufälligen Startpunkten laufen (k-means++ streut sie
weit auseinander) und behält das beste Ergebnis. Probier es mit **Beste von 10 zufälligen k-means++-Starts** aus.

---

## Lange, schmale Gruppen

Im Beispiel **Zwei lange Straßen** liegen 50 Stopps entlang zweier paralleler Straßen, 8 km lang und 2,4 km
voneinander entfernt. Eine Route pro Straße wäre die naheliegende Aufteilung. Setz in die Mitte jeder Straße ein Depot:
Dann gehört jeder Stopp zu seiner eigenen Straße (die Übereinstimmung mit den Straßen, der Adjusted Rand Index, ist 1),
aber die Inertia beträgt mindestens 233 km². Stopps an den Enden einer Straße sind 4 km von ihrem Depot entfernt.

K-Means zählt nur quadrierte Abstände zu einem Zentrum und schneidet darum lieber beide Straßen in der Mitte durch, West
gegen Ost. Diese Inertia beträgt 133 km², viel weniger, und die Gruppierung hat mit den Straßen nichts zu tun (Adjusted
Rand Index etwa 0). Der Algorithmus hat keinen Fehler gemacht: Er hat gefunden, was er optimiert. Runde Gruppen
ähnlicher Größe stecken in der Zielfunktion, und lange oder ungleiche Gruppen passen nicht dazu.

Eine **Gaußsche Mischung** gibt jeder Gruppe ihre eigene Form, wenn nötig eine lange, schmale Ellipse. Im Modus
Algorithmus passt der Knopf für die Gaußsche Mischung eine von 10 zufälligen Starts aus an und findet die beiden Straßen. Vom K-Means-Split
aus gestartet, wie es scikit-learn standardmäßig tut, bleibt EM in diesem Split hängen; auch hier kommt es also auf die
Neustarts an.

---

## Gruppen unterschiedlicher Größe

Im Beispiel **Stadt und Dorf** sind 60 Stopps über eine Stadt von etwa 5 km Durchmesser verteilt, und 12 Stopps liegen
dicht beieinander in einem Dorf 3,7 km östlich der Stadtmitte. Zwei Depots, eines pro Ort, scheinen klar. Setz jedes
Depot in die Mitte seines Orts: Das Dorf wird vollständig versorgt, aber schon 6 Stopps am Ostrand der Stadt gehen zum
Depot des Dorfs (Adjusted Rand Index 0,65). Jeder Stopp geht zum _näheren_ Depot, also verläuft die Grenze zwischen zwei
Depots immer genau in der Mitte zwischen ihnen. Hier sind das etwa 1,9 km von jedem Zentrum: tief in der Stadt und weit
weg vom Dorf.

Lass den Algorithmus von dort aus laufen, und es wird schlimmer: Das Depot des Dorfs übernimmt diese Randstopps, sein
Mittelwert rückt nach Westen, und es übernimmt noch mehr. Die beste Lösung (153,5 km² statt 163) hat das Depot des Dorfs
bei 6,7 km Ost statt 7,4, und es versorgt 8 Stopps der Stadt (Adjusted Rand Index 0,56). Für die Inertia ist das die
richtige Antwort: Der ferne Rand der Stadt liegt näher am Depot des Dorfs als an der Stadtmitte. K-Means kennt keine
„große“ oder „dichte“ Gruppe, nur Zentren.

Eine Gaußsche Mischung lernt außerdem, wie breit jede Gruppe ist und wie viele Punkte sie hat (hier 83 % Stadt, 17 %
Dorf). Ein Stopp gehört dann zu der Gruppe, unter der er am wahrscheinlichsten ist, und diese Grenze liegt nah am
dichten Dorf. Der Knopf für die Gaußsche Mischung findet beide Orte genau, in diesem Fall sogar vom K-Means-Start von
scikit-learn aus.

<TryThis>

- Setz bei k = 3 zwei Depots ins südliche Viertel und eins in die Mitte zwischen die beiden nördlichen, und starte den Algorithmus. Landet er bei einem Depot pro Viertel? Vergleiche seine Inertia mit der besten Lösung.
- Drück „Beste von 10 zufälligen k-means++-Starts“ ein paarmal, auch mit anderem k. Ist das Ergebnis je schlechter als die beste Lösung in der Anzeige?
- Geh mit **Weiter** Schritt für Schritt durch und beobachte die Inertia nach jedem Schritt. Warum kann keiner der beiden Schritte sie vergrößern?
- Drück mehrmals **Zufälliger Start** und lass jeden Lauf bis zum Ende laufen. Wie oft endet er mit einem Depot pro Viertel? Zieh mitten in einem schlechten Lauf ein Depot ins leere Viertel: Behält der Algorithmus es dort?
- Schau auf die Ellbogenkurve, während du k von 2 auf 5 stellst. Ab wann lohnt sich ein weiteres Depot kaum noch, und was sagt die Silhouette dort?
- Stell k = 5 ein. Welche Depots teilen sich ein echtes Viertel, und ist das Ergebnis dadurch nützlicher?
- Setz in **Zwei lange Straßen** in die Mitte jeder Straße ein Depot. Vergleiche Inertia und Übereinstimmung mit den Straßen mit der besten Lösung. Starte dann den Algorithmus von dort: Bewegt er sich?
- Drück bei den Straßen „Beste von 10 zufälligen k-means++-Starts“ und danach die Gaußsche Mischung. Welche findet die Straßen, und warum schafft es die Mischung?
- Setz in **Stadt und Dorf** ein Depot in die Mitte der Stadt und eins in die Mitte des Dorfs. Wie viele Stopps der Stadt gehen schon zum Depot des Dorfs? Starte dann den Algorithmus von dort: In welche Richtung wandert das Depot des Dorfs?
- Kannst du bei Stadt und Dorf die zwei Depots so setzen, dass kein Stopp der Stadt zum Depot des Dorfs geht? Was kostet das an Inertia, und was macht die Gaußsche Mischung stattdessen?

</TryThis>

---

## Zielfunktion und die zwei Schritte

K-Means sucht k Zentren μ₁ … μₖ, die die Inertia minimieren, also die Summe der quadrierten Abstände innerhalb der
Cluster:

<Formula tex={String.raw`J = \sum_{i=1}^{n} \min_{j}\, \lVert x_i - \mu_j \rVert^2`} />

Lloyds Algorithmus wechselt zwei Schritte ab. Bei festen Zentren ist die beste Zuordnung das nächste Zentrum:

<Formula tex={String.raw`c_i = \arg\min_{j}\, \lVert x_i - \mu_j \rVert^2`} />

Bei fester Zuordnung ist das beste Zentrum jedes Clusters C_j der Mittelwert seiner Punkte:

<Formula tex={String.raw`\mu_j = \frac{1}{|C_j|} \sum_{i \in C_j} x_i`} />

Jeder Schritt minimiert J über eine Gruppe von Unbekannten, während die andere festgehalten wird, deshalb wächst J nie.
Da es nur endlich viele Zuordnungen gibt, endet die Schleife, allerdings nur in einem lokalen Minimum. Die Abstände sind
gewöhnlich euklidisch, deshalb bevorzugt K-Means runde Gruppen ähnlicher Größe, und k musst du selbst wählen: Der
Ellbogen der Inertia-Kurve und die Silhouette sind Hinweise, keine Antworten.

**Merksatz:** K-Means wechselt ab zwischen „jeden Punkt dem nächsten Zentrum zuordnen“ und „jedes Zentrum auf den
Mittelwert seiner Punkte schieben“, bis sich nichts mehr ändert. Es kommt immer zur Ruhe, aber nicht immer bei der
besten Lösung. Starte also mehrmals und behalte die kleinste Inertia.
