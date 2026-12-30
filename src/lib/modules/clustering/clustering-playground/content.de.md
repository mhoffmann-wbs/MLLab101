<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Jedes Clustering-Verfahren hat seine eigene Vorstellung davon, was eine Gruppe ist. K-Means sucht runde Gruppen um ein
Zentrum. DBSCAN sucht dichte Bereiche, getrennt durch leeres Gelände. Hierarchisches Clustering verbindet, was am
nächsten liegt, eine Gaußsche Mischung passt geneigte Glocken an, Mean Shift steigt zu Dichtegipfeln auf, spektrales
Clustering folgt Ketten von Nachbarn und BIRCH packt die Punkte erst in kleine runde Zusammenfassungen und gruppiert dann
diese. Bei drei runden Wolken sind sich alle einig. Bei einem Smiley, zwei Monden oder
einem Ring im Ring nicht, und genau daran verstehst du sie am schnellsten.

Wähle unten eine Form. Ihre Farben zeigen die Teile, aus denen sie gebaut ist: beim Smiley zum Beispiel das Gesicht, die
Augen und den Mund. Die Modelle sehen diese Farben nie. Wenn du willst, füge Rauschen hinzu: Zufallspunkte, verteilt
über das ganze Quadrat.

<Simulation />

**Alle vergleichen** lässt die sieben Modelle mit den gezeigten Einstellungen auf denselben Punkten laufen und färbt jedes
Bild nach den Clustern, die das Modell gefunden hat. Die Bewertung unter jedem Bild ist der **Adjusted Rand Index**
gegenüber den Teilen der Form: 1 heißt, das Modell hat genau die Teile gefunden, 0 heißt, seine Gruppierung stimmt nicht
besser überein als Zufall. Hinzugefügtes Rauschen zählt als ein weiterer Teil. Ein Modell, das Rauschen als Rauschen
beiseitelegt, wird also belohnt, und eines, das es in die Cluster zwingt, verliert Punkte. Gleichverteilte Punkte und
deine eigene Zeichnung haben keine Teile, dort ist die Bewertung die Silhouette.

Klick auf ein Bild, um dieses Modell zu öffnen. Im Modus **Du** übernimmst du seine Arbeit von Hand:

- **K-Means:** Klick, um Zentren zu setzen, und jeder Punkt gehört zum nächsten Zentrum.
- **DBSCAN:** Klick auf einen Punkt, um dort einen Cluster zu starten, und sieh zu, wie er sich durch die dichte
  Nachbarschaft ausbreitet.
- **Hierarchisch:** Zieh den Schnitt durch den Baum der Verschmelzungen.
- **Gaußsche Mischung:** Klick, um Glocken zu setzen.
- **Mean Shift:** Setz Fenster ab und sieh zu, wie sie aufsteigen.
- **Spektral:** Setz die Zentren in der Einbettung, dem zweiten Bild.
- **BIRCH:** Mach seinen globalen Schritt: Färbe die Zusammenfassungen in Gruppen ein.

Im Modus **Algorithmus** rechnet das Modell, Schritt für Schritt, wo es Schritte gibt, und startet bei deiner Wahl, wo
das sinnvoll ist. Die Anzeigetafel vergleicht dein Ergebnis mit dem des Algorithmus.

<TryThis>

- Beginne mit **Wolken** und erhöhe die Streuung Schritt für Schritt. Welche Modelle verlieren die drei Wolken zuerst, und welche erst, wenn sie sich wirklich überlappen?
- Welche Modelle finden beim **Smiley** Gesicht, Augen und Mund? Öffne K-Means und setz vier Zentren von Hand. Bekommen Gesicht, Augen und Mund bei irgendeiner Platzierung je einen eigenen Cluster, und warum nicht?
- Füge dem Smiley 20 % Rauschen hinzu. Welches Modell profitiert vom zusätzlichen Teil „Rauschen“, und was passiert mit den anderen?
- Vergleiche bei **Zwei Monde** und **Ringe** im hierarchischen Modell die Linkage Single mit Ward. Warum folgt Single der Kette der Punkte?
- Öffne **Spektral** bei den Ringen und sieh dir die Einbettung an. Wo landen die beiden Ringe? Verringere dann die Nachbarn pro Punkt, bis der Graph in mehr Stücke zerfällt.
- **Dichte-Balken:** Finde ein ε für DBSCAN, bei dem der dichte mittlere Balken und die beiden dünnen als Cluster erhalten bleiben. Gibt es eines?
- **Mean Shift** bei Wolken: Mach die Bandbreite klein, dann groß. Wie ändert sich die Zahl der Gipfel, und trifft sie jemals die Zahl der Wolken, ohne dass du sie vorgibst?
- **BIRCH** bei **Zwei Monde**: Mit T = 0,5 sind die Zusammenfassungen klein, trotzdem schneidet der globale Schritt mit Ward die Monde schlecht. Öffne BIRCH und färbe die Zusammenfassungen selbst ein. Bekommst du beide Monde? Erhöhe dann T, bis selbst deine Färbung sie nicht mehr trennen kann.
- **Gleichverteilte** Punkte haben überhaupt keine Gruppen. Was finden die Modelle trotzdem?
- **Selbst zeichnen:** Zeichne etwas, das K-Means richtig und DBSCAN falsch einteilt, und dann umgekehrt.

</TryThis>

---

## Zwei neue Modelle

**Mean Shift** setzt auf jeden Punkt ein Fenster mit Radius h (der **Bandbreite**). Jedes Fenster wandert zum
Mittelwert der Punkte darin:

<Formula tex={String.raw`m \leftarrow \frac{1}{|N(m)|} \sum_{x_i \in N(m)} x_i, \qquad N(m) = \{\, x_i : \lVert x_i - m \rVert \le h \,\}`} />

Der Mittelwert der Punkte in einem Fenster liegt zur dichteren Seite hin, also steigt jedes Fenster bergauf, bis es auf
einem Gipfel der Punktdichte stehen bleibt. Fenster, die auf demselben Gipfel enden, bilden einen Cluster. Die Zahl der
Cluster ist die Zahl der Gipfel. Statt k wählst du also die Bandbreite.

**Spektrales Clustering** baut zuerst einen Graphen: Jeder Punkt wird mit seinen nächsten Nachbarn verbunden, die
Gewichte stehen in der Matrix A, die Zahl der Verbindungen pro Punkt auf der Diagonale von D. Die Eigenvektoren der
normierten Laplace-Matrix des Graphen zu ihren kleinsten Eigenwerten geben jedem Punkt neue Koordinaten:

<Formula tex={String.raw`L = I - D^{-1/2} A\, D^{-1/2}`} />

In diesen Koordinaten liegen Punkte, die über den Graphen verbunden sind, dicht beieinander, auch wenn sie auf einem
Ring weit auseinanderliegen. K-Means in den neuen Koordinaten trennt dann, was mit Zentren in der ursprünglichen Ebene
unmöglich zu trennen war. Zerfällt der Graph in mehrere Stücke, hat L für jedes Stück einen Eigenwert 0.

**Fazit:** Es gibt kein bestes Clustering-Verfahren, nur eines, das zur Form deiner Gruppen passt. K-Means und Gaußsche
Mischungen wollen kompakte Gruppen. DBSCAN und Mean Shift wollen Dichte mit Lücken dazwischen. Single Linkage und
spektrales Clustering wollen zusammenhängende Ketten. Sieh dir zuerst die Daten an und wähle dann das Modell, dessen
Vorstellung von einer Gruppe passt.
