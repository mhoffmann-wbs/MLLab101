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
besten gefundenen Aufstellung.

<Simulation />

Wechsle jetzt zu **Algorithmus**. Er startet bei _deinen_ Depots und wiederholt zwei Schritte, zusammen **Lloyds
Algorithmus**: Zuerst wird jeder Stopp seinem nächsten Depot zugeordnet, dann rückt jedes Depot auf den Mittelwert der
Stopps, die es gerade bekommen hat. Beide Schritte können die Inertia nur senken oder gleich lassen; der Algorithmus
hört auf, wenn kein Stopp mehr das Depot wechselt. Die gestrichelten Spuren zeigen, wo jedes Depot vorher war.

Das heißt nicht, dass er die _beste_ Aufstellung findet. Er findet das nächstgelegene lokale Optimum, und welches das
ist, hängt vom Start ab. Darum lässt man K-Means mehrmals von zufälligen Startpunkten laufen (k-means++ streut sie
weit auseinander) und behält das beste Ergebnis. Probier es mit dem zweiten Knopf aus.

<TryThis>

- Setz bei k = 3 zwei Depots ins südliche Viertel und eins in die Mitte zwischen die beiden nördlichen, und starte den Algorithmus. Landet er bei einem Depot pro Viertel? Vergleiche seine Inertia mit der besten Lösung.
- Drück „Beste von 10 zufälligen k-means++-Starts“ ein paarmal, auch mit anderem k. Ist das Ergebnis je schlechter als die beste Lösung in der Anzeige?
- Geh langsam Schritt für Schritt durch und beobachte die Inertia. Warum kann keiner der beiden Schritte sie vergrößern?
- Schau auf die Ellbogenkurve, während du k von 2 auf 5 stellst. Ab wann lohnt sich ein weiteres Depot kaum noch, und was sagt die Silhouette dort?
- Stell k = 5 ein. Welche Depots teilen sich ein echtes Viertel, und ist das Ergebnis dadurch nützlicher?

</TryThis>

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
