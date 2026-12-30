<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

„Am nächsten“ braucht ein Lineal. Per Luftlinie liegen zwei Wohnungen vielleicht nah beieinander, aber ein Taxi muss den
Straßen folgen, und einem Umzugswagen ist vielleicht nur der größte einzelne Unterschied wichtig. Nächste Nachbarn,
k-Means, DBSCAN und hierarchisches Clustering ordnen Punkte alle nach irgendeinem Abstand, und die Wahl dieses Abstands
entscheidet, welche Punkte als nah gelten.

Hier sind wieder die 40 Wohnungen, nach Fläche und Entfernung zum Zentrum, beide zuerst **standardisiert** (wie bei der
[Feature-Skalierung](../feature-scaling/)) und maßstabsgetreu gezeichnet, sodass eine Einheit auf beiden Achsen gleich
lang ist. Die Achsen zählen Standardabweichungen von der Durchschnittswohnung aus: 0 ist der Durchschnitt, 1 eine
Standardabweichung darüber. Fünf Arten zu messen, wie weit zwei Wohnungen auseinanderliegen:

- **Euklidisch**: die gerade Linie. Alle Punkte mit demselben Abstand bilden einen **Kreis**.
- **Manhattan**: die Summe der Unterschiede je Merkmal, wie zu Fuß durch Häuserblocks. Sein „Kreis“ ist eine **Raute**.
- **Tschebyschow**: Nur der größte Unterschied in einem einzelnen Merkmal zählt. Sein „Kreis“ ist ein **Quadrat**.
- **Minkowski**: eine ganze Familie mit einem Parameter p. p = 1 ist Manhattan, p = 2 ist euklidisch, und mit
  wachsendem p wird die Form zu Tschebyschows Quadrat.
- **Kosinus**: Nur die Richtung vom Ursprung aus zählt, nicht die Länge. Der Ursprung ist hier die Durchschnittswohnung.
  Alle Punkte innerhalb desselben Winkels bilden einen **Keil**.

Im Modus **Du** ist eine Wohnung die Anfrage, größer gezeichnet als die anderen. Wähle ein Maß und klick die fünf Wohnungen an, die deiner
Meinung nach am nächsten liegen. Die gestrichelte Linie läuft durch deine entfernteste Wahl, in der Form des Maßes:
Jede Wohnung darin ist mindestens so nah wie diese Wahl, also sollte sie genau deine fünf enthalten. Die Anzeige addiert
die Abstände zu deinen fünf und vergleicht die Summe mit der kleinstmöglichen, der der fünf wirklich nächsten. „Andere
Anfrage-Wohnung“ springt zur nächsten Wohnung, bei der sich die Maße uneinig sind.

<Simulation />

Im Modus **Algorithmus** wächst die Form um die Anfrage-Wohnung, bis sie fünf Wohnungen enthält. Unter dem euklidischen
Abstand wächst sie als Kreis, unter Manhattan als Raute, unter Tschebyschow als Quadrat. Die Wohnungen, die sie zuerst
berührt, sind nicht immer dieselben, und mit ihnen ändert sich die vorhergesagte Miete. Die Balken zeigen den
Leave-one-out-Fehler der 5-Nächste-Nachbarn-Regression unter jedem Maß: Jede Wohnung wird aus ihren fünf nächsten unter
den 39 anderen vorhergesagt. Euklidisch, Manhattan, Tschebyschow und Minkowski liegen wenige Euro auseinander. Der
Kosinus ist deutlich schlechter, denn eine Wohnung, die etwas größer und weiter draußen ist als der Durchschnitt, zeigt in
dieselbe Richtung wie eine, die viel größer und viel weiter draußen ist, und die beiden haben sehr verschiedene Mieten.

<TryThis>

- Wähle fünf Wohnungen unter dem euklidischen Abstand und schalte dann auf Manhattan und Tschebyschow, ohne deine Wahl zu ändern. Sind es noch die besten fünf? Welche Wohnung fällt zuerst heraus?
- Wähle Minkowski und schieb p langsam von 1 auf 10. Sieh zu, wie die Form von der Raute zum Kreis und dann zum Quadrat hin wird. Ab welchem p ändern sich die Nachbarn nicht mehr?
- Such unter Tschebyschow eine Wohnung, die in der Fläche nah, in der Entfernung aber weit weg ist, und eine, die in beidem weit weg ist. Welche zieht Tschebyschow vor, und warum?
- Schalte auf Kosinus und klick ein paarmal auf „Andere Anfrage-Wohnung“. Warum liegen die Nachbarn einer Wohnung nahe der Mitte (+) über das ganze Diagramm verstreut?
- Vergleiche im Modus **Algorithmus** die vorhergesagte Miete derselben Anfrage-Wohnung unter allen fünf Maßen.

</TryThis>

---

## Die Formeln

Für zwei Zeilen a und b mit den Merkmalen j = 1 … d ist der Minkowski-Abstand der Ordnung p ≥ 1

<Formula tex={String.raw`d_p(a, b) = \Big(\sum_{j=1}^{d} |a_j - b_j|^p\Big)^{1/p}`} />

p = 1 ergibt den Manhattan-Abstand, p = 2 den euklidischen Abstand und der Grenzwert p → ∞ den Tschebyschow-Abstand:

<Formula tex={String.raw`d_1 = \sum_j |a_j - b_j| \qquad d_2 = \sqrt{\textstyle\sum_j (a_j - b_j)^2} \qquad d_\infty = \max_j |a_j - b_j|`} />

Der Kosinus-Abstand vergleicht nur den Winkel zwischen den beiden Zeilen, vom Ursprung aus gesehen:

<Formula tex={String.raw`d_{\cos}(a, b) = 1 - \frac{a \cdot b}{\lVert a \rVert\, \lVert b \rVert}`} />

Er ist 0 für dieselbe Richtung und 2 für entgegengesetzte Richtungen, ganz gleich, wie lang die Zeilen sind. Derselbe
Kreis, dieselbe Raute und dasselbe Quadrat tauchen bei [Ridge & Lasso](../../regression/ridge-lasso/) als L2- und
L1-Budget für die Gewichte auf.

**Fazit:** Der euklidische Abstand ist der übliche Standard. Manhattan wird weniger von einem einzelnen großen
Unterschied beherrscht, Tschebyschow nur von diesem einen. Der Kosinus passt zu Daten, bei denen nur die Anteile zählen
und nicht die Länge, etwa Wortzählungen von Texten oder Embeddings. In scikit-learn nehmen `KNeighborsClassifier`,
`KNeighborsRegressor`, `DBSCAN` und `AgglomerativeClustering` ein Argument `metric=`, und du kannst es wie jeden anderen
Hyperparameter abstimmen. `KMeans` ist an den euklidischen Abstand gebunden, weil der Mittelwert der Mittelpunkt ist,
der die quadrierten euklidischen Abstände minimiert. Welches Maß auch immer: Skaliere die Merkmale zuerst.
