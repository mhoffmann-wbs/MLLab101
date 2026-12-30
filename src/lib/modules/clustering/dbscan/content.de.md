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

## HDBSCAN: jedes ε zugleich

Der Ausweg ist, nicht mehr ein einziges ε zu wählen. **HDBSCAN** baut die Cluster für alle ε zugleich auf, als Baum,
und behält die Cluster, die am längsten stabil bleiben. Eine dichte Gruppe kann bei kleinem Radius stabil sein, eine
dünne bei großem.

Wechsle zu **Algorithmus** und wähle **HDBSCAN (jedes ε)**. Deine Mindestanzahl hat jetzt zwei Aufgaben: Sie ist die
Mindestanzahl an Punkten und zugleich die kleinste Gruppe, die als Cluster zählt. HDBSCAN arbeitet in vier Schritten.

1. **Kerndistanz.** Für jeden Punkt der Abstand zu seinem minPts-ten nächsten Punkt: die k-Distanz von oben. Ein Punkt
   in einer dichten Gruppe hat eine kleine.
2. **Gegenseitige Erreichbarkeit.** Zwei Punkte gelten nur als nah, wenn beide in einer dichten Gruppe sitzen. Ihr
   Abstand wird der größte Wert aus den beiden Kerndistanzen und ihrem Abstand zueinander. Vereinzelte Punkte rücken
   so von allem weg.
3. **Jedes ε zugleich.** Drück auf Start, und ε wird von groß nach klein kleiner. Die grauen Linien sind die Kanten
   des minimalen Spannbaums über diese Abstände, die nicht länger als ε sind. Punkte, die durch sie verbunden sind,
   bilden eine Gruppe. Zerfällt eine Gruppe in zwei Teile mit je mindestens minPts Punkten, teilt sich der Cluster. Ein
   kleinerer Teil fällt einfach heraus, als Rauschen. Der **verdichtete Baum** rechts hält alles fest: Jeder Balken ist
   ein Cluster und wird schmaler, wenn Punkte herausfallen.
4. **Auswahl.** Der letzte Schritt wählt die Cluster. Die **Stabilität** eines Clusters zählt zusammen, wie lange jeder
   seiner Punkte bleibt, gemessen in 1/ε. Von unten nach oben bleibt ein Cluster, wenn er stabiler ist als seine
   Teilcluster zusammen. Hier schlägt die Wiese ihre Bruchstücke, und Spielplatz und Café zusammen verlieren gegen die
   beiden einzeln.

Bei Mindestanzahl 5 findet HDBSCAN alle drei Gruppen, mit 9 Rauschpunkten und einem Adjusted Rand Index von 0,98. Das
sind dieselben Labels, die `HDBSCAN(min_cluster_size=5)` aus scikit-learn im Python-Code liefert. Die gestrichelte Linie
im Baum ist dein ε. Grob gesagt schneidet DBSCAN den ganzen Baum auf dieser einen Höhe, HDBSCAN jeden Ast auf seiner
eigenen. OPTICS folgt einer verwandten Idee.

<TryThis>

- Finde den Bereich von ε, in dem beide Wege vollständig herauskommen und jeder verirrte Punkt Rauschen ist. Wie breit ist er, und wie hoch ist der Adjusted Rand Index darin?
- Wähle ε erst sehr klein, dann sehr groß. Was passiert in beiden Extremen mit der Clusterzahl und dem Rauschen?
- Wechsle zu **Algorithmus** und lies ε am Knie des k-Distanz-Diagramms ab. Stell es dann dort ein und prüf die Karte.
- Erhöhe die Mindestanzahl, während ε gleich bleibt. Welche Punkte werden zuerst vom Kern- zum Randpunkt oder zu Rauschen, und warum gerade diese?
- Vergleiche mit dem Balken von K-Means. Warum kann keine Wahl der Mittelpunkte einem gekrümmten Weg folgen?
- Finde in **Unterschiedliche Dichte** das ε, bei dem die Wiese zum ersten Mal als ein Cluster zusammenhält. Was ist bis dahin mit Spielplatz und Café passiert?
- Ändere dort die Mindestanzahl und beobachte das Diagramm der Übereinstimmung. Findet irgendeine Kombination aus ε und Mindestanzahl alle drei Gruppen?
- Wechsle zu **HDBSCAN** und geh den Durchlauf Schritt für Schritt durch. Bei welchem ε spaltet sich die Wiese vom Rest ab, und bei welchem zerfällt sie?
- Senke mit HDBSCAN die Mindestanzahl auf 3 und dann auf 2. Warum findet es plötzlich viele kleine Cluster, und was passiert mit dem Baum?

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

Für HDBSCAN ist die **Kerndistanz** core(p) der Abstand von p zu seinem minPts-ten nächsten Punkt, p selbst mitgezählt.
Die **gegenseitige Erreichbarkeitsdistanz** zweier Punkte ist

<Formula tex={String.raw`d_{\text{mreach}}(p, q) = \max\{\operatorname{core}(p),\ \operatorname{core}(q),\ \lVert p - q \rVert\}`} />

Mit λ = 1/ε hat ein Cluster C, der sich bei λ<sub>birth</sub> abspaltet, die **Stabilität**

<Formula tex={String.raw`S(C) = \sum_{p \in C} \bigl(\lambda_p - \lambda_{\text{birth}}(C)\bigr)`} />

Dabei ist λ<sub>p</sub> die Stufe, bei der p den Cluster C verlässt, entweder durch Herausfallen oder als Teil eines
Teilclusters.

**Fazit:** DBSCAN definiert Cluster über Dichte statt über Mittelpunkte. Du tauschst die Frage „Wie viele Cluster?“
gegen „Wie nah ist nah (ε) und wie viele sind eine Gruppe (minPts)?“. Dafür bekommst du beliebige Formen und eine
ehrliche Rauschmarkierung. Die Schwäche sind Cluster sehr unterschiedlicher Dichte, denen ein einziges ε nicht allen
gerecht wird. HDBSCAN behebt das: Es baut die Cluster für jedes ε und behält die stabilsten, jedes bei seinem eigenen ε.
