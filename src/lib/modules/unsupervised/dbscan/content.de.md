<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Sieh dir eine Karte mit GPS-Punkten von Spaziergängern in einem Park an. Dein Auge erkennt sofort zwei gekrümmte Wege
und ein paar verirrte Punkte, die zu niemandem gehören. Woran liegt das? Du hast nicht gefragt: „Wo liegen zwei
Mittelpunkte?“ Du hast Bereiche gesehen, in denen die Punkte **dicht gedrängt** liegen, getrennt durch leereres
Gelände.

**DBSCAN** macht aus dieser Idee einen Algorithmus. Ein Cluster ist ein dichtes Gebiet. Du brauchst keine Clusterzahl
vorzugeben, das Verfahren folgt jeder Form (eine Sichel ist so gut wie ein Klecks), und Punkte im leeren Gelände werden
nicht in irgendein Cluster gezwungen: Sie gelten als **Rauschen**. K-Means dagegen schneidet die Ebene immer in kompakte
Stücke um Mittelpunkte und zerteilt damit eine Kurve in der Mitte.

Zwei Zahlen legen fest, was „dicht“ heißt: ein Radius **ε** und eine Mindestanzahl **minPts** (der Punkt selbst zählt
mit). Ein Punkt mit mindestens minPts Punkten innerhalb von ε ist ein **Kernpunkt**. Ein Punkt mit weniger, der aber
innerhalb von ε eines Kernpunkts liegt, ist ein **Randpunkt**: Er sitzt am Rand eines Clusters. Alles andere ist
Rauschen.

Im Modus **Du** bedienst du die beiden Regler des Algorithmus. Verändere Radius und Mindestanzahl, und die Karte färbt
sich sofort um: Gefüllte Formen sind Kernpunkte, Ringe sind Randpunkte, graue Kreuze sind Rauschen, und jedes Cluster
hat eine eigene Farbe und Form. Klick auf einen Punkt (oder wechsle mit den Pfeiltasten zwischen den Punkten), um seinen
ε-Kreis zu zeichnen und zu sehen, wie viele Punkte darin liegen. Die Anzeigetafel vergleicht dein Ergebnis mit der
wahren Gruppierung (Adjusted Rand Index) und mit K-Means. Das voreingestellte ε ist absichtlich zu klein. Das zweite Beispiel, **Unterschiedliche Dichte**, bringt dichte und dünne Gruppen in einen Park.

<Simulation />

Wechsle zu **Algorithmus** und drück auf Start. DBSCAN nimmt den ersten Kernpunkt, beginnt dort ein Cluster und lässt es
wachsen: Jeder Kernpunkt im Kreis zieht seine eigenen Nachbarn nach, und so weiter, bis kein Kernpunkt mehr unbesuchte
Nachbarn hat. Dann sucht es den nächsten unbesuchten Kernpunkt. Randpunkte schließen sich an, geben die Ausbreitung
aber nicht weiter. Was kein Cluster erreicht, bleibt Rauschen. Das **k-Distanz-Diagramm** hilft bei der Wahl von ε: Es
zeigt für jeden Punkt den Abstand zu seinem minPts-ten nächsten Punkt, sortiert. Punkte unter der ε-Linie sind
Kernpunkte; das Knie der Kurve ist ein guter erster Tipp.

## Gruppen unterschiedlicher Dichte

Im Beispiel **Unterschiedliche Dichte** liegt ein voller Spielplatz direkt neben einer Café-Terrasse, 320 m entfernt, mit
je 25 Punkten. Weiter weg liegt eine weite Wiese mit 40 Punkten, verteilt über mehrere hundert Meter, dazu 8 verirrte
Punkte. Ein einziges ε muss allen drei Gruppen zugleich dienen.

Bei Mindestanzahl 5 liegt das beste ε bei etwa 0,06 bis 0,11 km. Spielplatz und Café kommen als zwei Cluster heraus,
aber die Wiese ist für diesen Radius zu dünn besetzt: Sie wird komplett zu Rauschen, und der Adjusted Rand Index bleibt
bei 0,85 stehen. Erhöhst du ε, überbrückt der Radius ab etwa 0,17 km die kurze Lücke zwischen Spielplatz und Café, und
die beiden verschmelzen zu einem Cluster, lange bevor die Wiese zusammenhält (größtenteils ab 0,25 km, ganz ab 0,37 km,
Adjusted Rand Index 0,72). Dazwischen zerfällt die Wiese in Bruchstücke.
Das kleine Diagramm zeigt die Übereinstimmung für jedes ε: Keine Einstellung erreicht alle drei Gruppen.

Der Ausweg ist, nicht mehr ein einziges ε zu wählen. **HDBSCAN** baut die Cluster für alle ε zugleich auf, als Baum,
und behält die Cluster, die über den größten Bereich von Radien stabil bleiben. Eine dichte Gruppe kann bei kleinem
Radius stabil sein, eine dünne bei großem. `HDBSCAN(min_cluster_size=5)` aus scikit-learn findet hier alle drei Gruppen,
mit 9 Rauschpunkten und einem Adjusted Rand Index von 0,98 (siehe Python-Code). OPTICS folgt derselben Idee.

<TryThis>

- Finde den Bereich von ε, in dem beide Wege vollständig herauskommen und jeder verirrte Punkt Rauschen ist. Wie breit ist er, und wie hoch ist der Adjusted Rand Index darin?
- Wähle ε erst sehr klein, dann sehr groß. Was passiert in beiden Extremen mit der Clusterzahl und dem Rauschen?
- Wechsle zu **Algorithmus** und lies ε am Knie des k-Distanz-Diagramms ab. Stell es dann dort ein und prüf die Karte.
- Erhöhe die Mindestanzahl, während ε gleich bleibt. Welche Punkte werden zuerst vom Kern- zum Randpunkt oder zu Rauschen, und warum gerade diese?
- Vergleiche mit dem Balken von K-Means. Warum kann keine Wahl der Mittelpunkte einem gekrümmten Weg folgen?
- Finde in **Unterschiedliche Dichte** das ε, bei dem die Wiese zum ersten Mal als ein Cluster zusammenhält. Was ist bis dahin mit Spielplatz und Café passiert?
- Ändere dort die Mindestanzahl und beobachte das Diagramm der Übereinstimmung. Findet irgendeine Kombination aus ε und Mindestanzahl alle drei Gruppen?

</TryThis>

## Definitionen

Die **ε-Nachbarschaft** eines Punkts p enthält alle Punkte im Abstand höchstens ε, p selbst eingeschlossen:

<Formula tex={String.raw`N_\varepsilon(p) = \{\, q : \lVert p - q \rVert \le \varepsilon \,\}`} />

Ein Punkt ist ein **Kernpunkt**, wenn seine Nachbarschaft groß genug ist:

<Formula tex={String.raw`\lvert N_\varepsilon(p) \rvert \ge \text{minPts}`} />

Ein Punkt q ist von p aus **direkt dichte-erreichbar**, wenn p ein Kernpunkt ist und q in N<sub>ε</sub>(p) liegt. Er ist
**dichte-erreichbar**, wenn eine Kette solcher Schritte von p zu q führt. Ein Cluster ist eine maximale Menge von
Punkten, die von einem Kernpunkt aus dichte-erreichbar sind. Ein **Randpunkt** gehört zu einem Cluster, ist aber kein
Kernpunkt, und ein Punkt, den kein Kernpunkt erreicht, ist **Rauschen**. Weil die Kette nur über Kernpunkte läuft, kann
sich ein Cluster an einer Kurve entlangwinden.

**Fazit:** DBSCAN definiert Cluster über Dichte statt über Mittelpunkte. Du tauschst die Frage „Wie viele Cluster?“
gegen „Wie nah ist nah (ε) und wie viele sind eine Gruppe (minPts)?“. Dafür bekommst du beliebige Formen und eine
ehrliche Rauschmarkierung. Die Schwäche sind Cluster sehr unterschiedlicher Dichte, denen ein einziges ε nicht allen
gerecht wird.
