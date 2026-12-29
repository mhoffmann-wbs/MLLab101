<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Bei der Klassifikation kannst du zählen, wie viele Antworten stimmen. Beim Clustering gibt es keine Antworten zum
Vergleichen: Niemand hat dem Algorithmus gesagt, welche Punkte zusammengehören. Wie erkennst du dann eine gute
Gruppierung? Du bewertest sie allein mit den Punkten. Eine gute Gruppierung hat **enge** Gruppen (Punkte nah an der
eigenen Gruppe), die **gut getrennt** sind (weit weg von den anderen Gruppen). Jedes interne Maß misst diese beiden
Dinge, aber jedes auf seine Weise, und deshalb sind sie sich manchmal uneinig.

- Die **Inertia** ist die Summe der quadrierten Abstände jedes Punkts zur Mitte seiner Gruppe. Sie misst nur die
  Enge, in quadrierten Einheiten. K-Means macht sie so klein wie möglich.
- Die **Silhouette** fragt jeden Punkt: Wie weit bin ich im Mittel von den anderen Punkten meiner Gruppe entfernt (a),
  und wie weit von der nächsten anderen Gruppe (b)? Ihr Wert s = (b − a) / max(a, b) liegt nahe 1, wenn der Punkt tief
  in seiner Gruppe sitzt, bei 0, wenn er auf der Grenze liegt, und unter 0, wenn er näher an einer anderen Gruppe
  ist. Der Silhouettenkoeffizient ist der Mittelwert über alle Punkte.

Im Modus **Du** sind die Farben _deine_ Gruppierung: die Gruppen, aus denen die Punkte gezogen wurden. Zieh einzelne
Punkte, oder zieh die umringte Mitte einer Gruppe, um die ganze Gruppe auf einmal zu verschieben. Klick einen Punkt
an, um zu sehen, wie seine Silhouette entsteht: Die durchgezogenen Linien gehen zu seiner eigenen Gruppe (ihre
mittlere Länge ist a), die gestrichelten zur nächsten anderen Gruppe (b). Im Silhouettendiagramm unter der Karte ist
jeder Punkt ein Balken, innerhalb seiner Gruppe sortiert; die gestrichelte Linie ist der Mittelwert. Die Anzeigen
vergleichen deine Gruppierung mit K-Means bei gleich vielen Gruppen.

Über der Karte wählst du, welches **Maß** du sehen willst: alle vier oder eines davon. Jedes zeichnet, was es misst.
Die Inertia zieht eine Linie von jedem Punkt zu seiner Gruppenmitte. Die Silhouette zeigt die Linien des Punkts, den
du angeklickt hast. Calinski-Harabasz fügt das Gesamtmittel hinzu (schwarzes Quadrat) und eine Linie von jeder
Gruppenmitte dorthin, dicker für größere Gruppen. Davies-Bouldin zeichnet die Streuung σ jeder Gruppe als
gestrichelten Kreis und eine gestrichelte Linie zu der Gruppe, von der sie am schlechtesten getrennt ist. Unter der
Karte wird das gewählte Maß in seine Zahlen zerlegt.

<Simulation />

Wechsle zu **Algorithmus**, damit K-Means die Punkte gruppiert, mit so vielen Clustern, wie du mit k einstellst.
Unter dem Diagramm zeigen vier kleine Diagramme jedes Maß für die beste K-Means-Lösung bei k = 1 … 6, mit dem k, das
es bevorzugt. Zieh Punkte und beobachte, ob sich das bevorzugte k verschiebt.

## Wo sie sich einig sind und wo nicht

**Klare Gruppen.** Drei runde Gruppen, weit voneinander entfernt: Deine Gruppierung ist auch die, die K-Means findet,
die Silhouette ist 0,75, und alle vier Maße im Modus Algorithmus zeigen auf k = 3. Zieh jetzt einen Punkt aus der
nordwestlichen Gruppe mitten in die südliche. Sein Balken wird stark negativ (−0,84): Er ist viel näher an einer
anderen Gruppe als an seiner eigenen. Der Mittelwert sinkt nur von 0,75 auf 0,68, die Inertia verdoppelt sich aber
fast, von 30 auf 54 km², weil ein langer Abstand quadriert zählt. Klick ihn an und steck ihn in die südliche Gruppe:
Der Balken springt zurück auf einen hohen positiven Wert.

**Dicht beieinander.** Zwei Gruppen berühren sich. Zieh die Mitte der östlichen Gruppe 2 km weiter nach Osten. Die
Inertia ändert sich überhaupt nicht (27,3 km²), weil kein Punkt näher an _seine eigene_ Mitte oder weiter weg
gerückt ist. Die Silhouette steigt von 0,50 auf 0,72, Calinski-Harabasz verdreifacht sich und Davies-Bouldin sinkt.
Die Inertia misst nur die Enge, die anderen drei messen auch die Trennung.

**Ein ferner Punkt.** Ein Punkt im Nordosten gehört zur östlichen Gruppe. Allein verursacht er 54 % der Inertia (29
von 53 km²). Ohne ihn wäre die Inertia 22 km²; die Silhouette würde sich nur von 0,69 auf 0,74 ändern. Quadrierte
Abstände machen die Inertia sehr empfindlich für einzelne ferne Punkte; die Silhouette mittelt über alle Punkte und
merkt es kaum. Im Modus Algorithmus mit k = 3 gibt K-Means dem fernen Punkt einen eigenen Cluster, und jedes Maß
findet das gut: Ein „Cluster“ aus einem Punkt ist oft ein Ausreißer, keine Gruppe.

**Gruppen aus Gruppen.** Vier Gruppen in zwei Paaren. Deine Gruppierung (vier Gruppen) hat eine Silhouette von 0,60,
K-Means mit k = 2, ein Cluster pro Paar, kommt aber auf 0,72, und auch Davies-Bouldin bevorzugt zwei.
Calinski-Harabasz bevorzugt vier, und die Inertia-Kurve knickt zweimal ab, bei 2 und bei 4. Beide Antworten sind
vernünftig: Die Daten haben Struktur auf zwei Ebenen, und die Maße sind sich nur uneinig, welche Ebene die „richtige“
ist. Das entscheidest du, nicht sie.

**Zwei Monde.** Die beiden Monde sind die natürliche Gruppierung, aber jedes Maß bevorzugt den geraden Schnitt von
K-Means: Silhouette 0,48 statt 0,29, niedrigere Inertia, besseres Calinski-Harabasz und Davies-Bouldin. Alle vier
Maße belohnen runde, kompakte, gut getrennte Gruppen. Bei langen, gekrümmten oder verschachtelten Formen bevorzugen
sie die falsche Antwort; sie taugen also nur für die Art von Clustern, für die sie gebaut sind.

**Einheiten.** Stell die Einheit von km auf m um. Das Bild bleibt gleich, aber die Inertia wächst um den Faktor eine
Million. Silhouette, Calinski-Harabasz und Davies-Bouldin sind Verhältnisse von Abständen und ändern sich nicht. Die
Inertia kann nur Gruppierungen derselben Daten in derselben Einheit vergleichen, nie zwei Datensätze.

<TryThis>

- **Klare Gruppen:** Zieh einen Punkt in die leere Fläche zwischen zwei Gruppen. Welchem Wert nähert sich seine Silhouette?
- **Klare Gruppen:** Zieh einen Punkt in eine andere Gruppe und steck ihn dann mit den Gruppenknöpfen in diese Gruppe. Vergleiche die Inertia vorher und nachher.
- **Dicht beieinander:** Zieh die Gruppen auseinander und schieb sie ineinander, bis sie sich überlappen. Wann fällt die mittlere Silhouette unter 0,3? Ändert sich die Inertia dabei irgendwann?
- **Ein ferner Punkt:** Zieh den fernen Punkt zurück zu seiner Gruppe. Wie stark sinkt die Inertia, wie stark steigt die Silhouette?
- **Gruppen aus Gruppen:** Zieh im Modus Algorithmus die beiden Gruppen eines Paars auseinander, bis das Silhouetten-Diagramm ein anderes k bevorzugt.
- **Zwei Monde:** Steck ein paar Punkte eines Mondes in die andere Gruppe (anklicken, dann Gruppenknopf), um den Schnitt von K-Means nachzuahmen. Werden die Maße besser?
- Wechsle in irgendeinem Beispiel zu Algorithmus und stell k eins über die „wahre“ Anzahl. Welches Maß bestraft den zusätzlichen Cluster am deutlichsten?

</TryThis>

## Die vier Maße

Inertia, mit μ_c(i) der Mitte (dem Mittelwert) der Gruppe von Punkt i:

<Formula tex={String.raw`W = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2`} />

Silhouette von Punkt i, mit a(i) dem mittleren Abstand zu den anderen Punkten der eigenen Gruppe und b(i) dem
mittleren Abstand zu den Punkten der nächsten anderen Gruppe. Der Silhouettenkoeffizient ist der Mittelwert der s(i),
und ein Punkt allein in seiner Gruppe bekommt 0:

<Formula tex={String.raw`s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}`} />

Calinski-Harabasz vergleicht die Streuung zwischen den Gruppenmitten (B, jede Mitte gewichtet mit ihrer Gruppengröße
n_j und gemessen vom Gesamtmittel μ) mit der Streuung innerhalb der Gruppen (W, der Inertia), für k Gruppen und n
Punkte. Höher ist besser:

<Formula tex={String.raw`CH = \frac{B / (k - 1)}{W / (n - k)}, \qquad B = \sum_{j=1}^{k} n_j \lVert \mu_j - \mu \rVert^2`} />

Davies-Bouldin schaut für jede Gruppe auf ihren schlimmsten Nachbarn: σ_j ist der mittlere Abstand der Punkte von
Gruppe j zu ihrer Mitte. Niedriger ist besser, 0 ist das Minimum:

<Formula tex={String.raw`DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \frac{\sigma_i + \sigma_j}{\lVert \mu_i - \mu_j \rVert}`} />

Alle vier sind **interne** Maße: Sie verwenden nur die Punkte. Wenn du für manche Daten die wahren Gruppen kennst,
vergleicht ein **externes** Maß wie der Adjusted Rand Index die Gruppierung direkt mit ihnen (das K-Means-Modul nutzt
ihn für die zwei Straßen). In scikit-learn heißen die internen Maße `silhouette_score`, `silhouette_samples`,
`calinski_harabasz_score` und `davies_bouldin_score` in `sklearn.metrics`, und die Inertia ist
`KMeans(...).inertia_`.

**Fazit:** Die Inertia misst nur, wie eng die Gruppen sind, wächst mit quadrierten Abständen und der Einheit und sinkt
immer, wenn k wächst. Silhouette, Calinski-Harabasz und Davies-Bouldin messen auch die Trennung und hängen nicht von
der Einheit ab, sie können also ein k vorschlagen. Sie können sich aber uneinig sein, wenn die Daten Struktur auf
mehreren Ebenen haben, und alle bevorzugen runde, kompakte Gruppen. Nutze sie als Hinweise und schau dir immer die
Gruppen selbst an.
