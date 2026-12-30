<script>
	import Simulation from './Simulation.svelte';
	import Stream from './Stream.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Blitzortungsnetz zeichnet jeden Einschlag als Position auf der Karte auf, Tausende an einem einzigen Gewitterabend.
Du willst die Gewitterzellen finden, kannst aber nicht jeden Einschlag aufheben: Die Daten kommen einer nach dem anderen,
und der Speicher ist begrenzt. K-Means geht immer wieder über alle Punkte; hierarchisches Clustering braucht sogar den
Abstand zwischen allen Paaren von Punkten. **BIRCH** (Balanced Iterative Reducing and Clustering using Hierarchies) liest
jeden Einschlag nur einmal und behält nur kleine **Zusammenfassungen**.

Die Zusammenfassung einer Gruppe von Punkten ist ihr **Clustering-Feature**, drei Dinge: die Zahl der Punkte N, ihre
lineare Summe LS (die Koordinaten aufaddiert) und ihre Quadratsumme SS (die quadrierten Längen aufaddiert). Das genügt,
um das Zentrum der Gruppe zu kennen, LS / N, und ihren **Radius**, den typischen Abstand ihrer Punkte vom Zentrum. Und
zwei Zusammenfassungen lassen sich einfach durch Addieren verschmelzen, ohne noch einen einzigen Punkt anzusehen.

Im Modus **Du** kommen die ersten 40 Einschläge einer nach dem anderen; der eingekreiste ist der nächste. Lege ihn in
eine Zusammenfassung, indem du ihren Kreis anklickst, oder drück **Neue Zusammenfassung**. Eine Regel gilt: Der Radius
einer Zusammenfassung muss innerhalb der Schwelle **T** bleiben, die als gestrichelter Kreis in der Ecke der Karte zu
sehen ist. Während du auf eine Zusammenfassung zeigst, zeigt ein gestrichelter Kreis den Radius, den sie bekäme. Weniger
Zusammenfassungen heißt weniger Speicher, und die Anzeigetafel vergleicht deine Zahl nach denselben Einschlägen mit der
von BIRCH. **Wahl von BIRCH** macht einen Schritt nach BIRCHs Regel; **BIRCHs Regel für den Rest** arbeitet den Strom zu
Ende ab.

<Simulation />

BIRCHs Regel ist einfach: Lege den Einschlag in die **nächste** Zusammenfassung, wenn der Radius innerhalb von T bleibt,
sonst eröffne eine neue. Mit T = 0,8 km ergibt das 9 Zusammenfassungen für die 40 Einschläge. Du kannst es besser. Bei
Einschlag 30 würde die nächste Zusammenfassung auf einen Radius von 0,83 km wachsen, also eröffnet BIRCH eine neue; eine
andere Zusammenfassung in der Nähe nähme den Einschlag aber mit einem Radius von 0,71 km auf. Nimm sie, und du kommst mit
8 aus. BIRCH probiert immer nur die nächste Zusammenfassung: Es verschenkt etwas Speicher, um schnell zu bleiben.

Wenn alle Einschläge drin sind, sind die Zusammenfassungen immer noch nur kleine Stücke der Gewitterzellen. Der **globale
Schritt** macht Cluster daraus: Hier fasst Ward-Linkage, wie beim [hierarchischen Clustering](../hierarchical/), die
Zentren der Zusammenfassungen zu k Gruppen zusammen, und jeder Einschlag bekommt die Gruppe seines nächsten Zentrums. Auf
den 9 Zentren ergibt k = 3 genau die drei Gewitterzellen (Adjusted Rand Index 1). Ward muss nur 9 Zentren statt 40
Einschläge zusammenfassen, und bei großen Daten ist genau das der Sinn der Sache.

---

## Der CF-Baum

Wechsle zu **Algorithmus**. Bei Tausenden von Zusammenfassungen wäre es langsam, jeden neuen Einschlag mit allen zu
vergleichen. BIRCH hält seine Zusammenfassungen deshalb in einem Baum, dem **CF-Baum**. Jeder Knoten hat höchstens **B**
Einträge (den Verzweigungsgrad). In einem Blatt ist ein Eintrag eine Zusammenfassung. Weiter oben ist ein Eintrag die
Summe aller Zusammenfassungen darunter, also wieder ein Clustering-Feature, denn Zusammenfassungen lassen sich addieren.

Ein neuer Einschlag wandert von der Wurzel nach unten. In jedem Knoten nimmt er den Eintrag mit dem nächsten Zentrum, bis
er ein Blatt erreicht; dort gilt die Regel von oben. Hat ein Blatt danach mehr als B Einträge, **teilt** es sich: Seine
zwei am weitesten voneinander entfernten Einträge werden die Keime zweier neuer Blätter, und jeder andere Eintrag kommt
zum näheren Keim. Der Elternknoten bekommt einen Eintrag mehr und muss sich vielleicht ebenfalls teilen. Teilt sich die
Wurzel, wächst der Baum oben um eine Ebene, sodass alle Blätter immer gleich tief liegen: Der Baum bleibt _balanciert_,
das B in BIRCH.

Geh mit **Nächster Einschlag** durch die 40 Einschläge oder drück Play. Die Karte färbt die Zusammenfassungen nach ihrem
Blatt, und der Baum darunter zeigt jeden Knoten als Kasten mit dem N jedes Eintrags. Der Weg des Einschlags ist
umrandet. Mit B = 3 ist der Baum nach 40 Einschlägen drei Ebenen hoch, mit Teilungen bei den Einschlägen 4, 18 und 30.

Der Baum ist schnell, aber nicht genau. Bei Einschlag 11 biegt der Weg nach unten in den falschen Ast ab: Die nächste
Zusammenfassung im erreichten Blatt würde auf 1,82 km wachsen, also eröffnet der Einschlag eine neue Zusammenfassung,
obwohl die insgesamt nächste Zusammenfassung in einem anderen Blatt ihn mit einem Radius von 0,40 km aufgenommen hätte. Mit
B = 3 endet BIRCH bei 10 statt 9 Zusammenfassungen. Ein größeres B macht das seltener; scikit-learn nimmt standardmäßig
B = 50, und damit passen die 40 Einschläge in ein einziges Blatt.

<TryThis>

- Sortiere die 40 Einschläge selbst mit T = 0,8 km. Kommst du mit 8 Zusammenfassungen aus? Achte auf Einschlag 30.
- Drück am Anfang **BIRCHs Regel für den Rest**, dann ein paarmal **Rückgängig**, und entscheide anders. Ändert eine
  andere Wahl früh im Strom, wie viele Zusammenfassungen du am Ende brauchst?
- Stell T auf 0,5 km und dann auf 1,2 km. Wie ändert sich die Zahl der Zusammenfassungen, und was passiert mit der
  Streuung, die in ihnen versteckt ist?
- Stell im Modus **Algorithmus** B = 2 ein und geh Schritt für Schritt durch. Wie hoch wird der Baum, und bei welchen
  Einschlägen teilt er sich?
- Geh mit B = 3 zu Einschlag 11 und lies, was dort passiert. Stell dann B = 50 ein und sieh dir Einschlag 11 noch einmal an.
- Stell am Ende des Stroms die Gewitterzellen auf 2 und auf 4. Welche Zusammenfassungen legt Ward zusammen?

</TryThis>

---

## Zweitausend Einschläge in einem Durchgang

Jetzt der ganze Abend: 2.000 Einschläge, in einem Durchgang gelesen, mit dem Standard-Verzweigungsgrad 50 von
scikit-learn. Mit T = 0,8 km landen sie in **22 Zusammenfassungen**: 88 Zahlen im Speicher statt 4.000 Koordinaten. Die
Zusammenfassungen verstecken nur 4 % der gesamten Streuung, und der globale Schritt findet die drei Gewitterzellen fast
genau (Adjusted Rand Index 0,98).

Die Kurve rechts zeigt, wie die Zahl der Zusammenfassungen wächst, während die Einschläge gelesen werden. Nach 50
Einschlägen sind es 10, nach 200 sind es 16; die 22. und letzte Zusammenfassung entsteht bei Einschlag 663, und die
übrigen 1.337 Einschläge fallen alle in bestehende. Sobald die
Gewitterzellen abgedeckt sind, fällt fast jeder neue Einschlag in eine bestehende Zusammenfassung. Der Speicher wächst
nicht mehr mit den Daten, nur noch mit der Fläche, die sie abdecken. Drück Play, um dem Strom zuzusehen.

Die Schwelle bestimmt das Gleichgewicht zwischen Speicher und Detail. Mit T = 0,5 km bekommst du 61 Zusammenfassungen,
die 1,8 % der Streuung verstecken; mit T = 1,6 km nur 3, eine pro Gewitterzelle, die 16 % verstecken. Mehr
Zusammenfassungen geben aber nicht immer einen besseren globalen Schritt: Bei T = 1,0 km fällt die Übereinstimmung mit den
Gewitterzellen auf 0,86, weil Ward nur die 11 Zentren sieht und nicht weiß, für wie viele Einschläge jedes steht.

Das Ergebnis hängt auch von der **Reihenfolge** des Stroms ab. Umgekehrt ergeben dieselben Einschläge 21
Zusammenfassungen. Von West nach Ost sortiert, als zöge das Gewitter über die Karte, sind es nur 15, aber sie verstecken
1.114 km² Streuung statt 763: Jede Zusammenfassung wächst nach Osten weiter, solange der Radius es erlaubt, und ihr
Zentrum wandert mit. BIRCH nimmt keine Entscheidung zurück, also prägen die ersten Einschläge alles, was folgt.

<Stream />

<TryThis>

- Drück Play und beobachte den Zähler. Ab wann wächst die Zahl der Zusammenfassungen kaum noch?
- Schieb T von 0,3 km bis 2 km. Finde eine Schwelle, bei der die Zusammenfassungen genau den Gewitterzellen entsprechen.
  Gibt eine größere Schwelle immer weniger Zusammenfassungen?
- Vergleiche die drei Reihenfolgen bei T = 0,8 km. Welche gibt die wenigsten Zusammenfassungen, und was kostet das?
- Stell T = 1,0 km ein und sieh dir den globalen Schritt an. Welche Einschläge landen in der falschen Gewitterzelle, und
  warum kann Ward das nicht erkennen?

</TryThis>

---

## Die wichtigsten Formeln

Die Zusammenfassung der Punkte x₁ … x_N ist das Clustering-Feature

<Formula tex={String.raw`CF = (N,\ LS,\ SS) = \Big(N,\ \sum_{i=1}^{N} x_i,\ \sum_{i=1}^{N} \lVert x_i \rVert^2\Big)`} />

Zwei Zusammenfassungen verschmelzen durch Addieren, ohne die Punkte:

<Formula tex={String.raw`CF_1 + CF_2 = (N_1 + N_2,\ LS_1 + LS_2,\ SS_1 + SS_2)`} />

Zentrum und Radius (die Wurzel des mittleren quadrierten Abstands der Punkte vom Zentrum) folgen aus den drei Zahlen:

<Formula tex={String.raw`c = \frac{LS}{N}, \qquad R = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \lVert x_i - c \rVert^2} = \sqrt{\frac{SS}{N} - \lVert c \rVert^2}`} />

Ein neuer Punkt x kommt in die nächste Zusammenfassung, wenn der verschmolzene Radius innerhalb der Schwelle bleibt,
R(CF + CF(x)) ≤ T; sonst eröffnet er eine neue Zusammenfassung. Jeder Knoten des CF-Baums hat höchstens B Einträge.

**Fazit:** BIRCH liest die Daten einmal und behält nur Zusammenfassungen (N, LS, SS) in einem balancierten Baum; der
Speicher wächst mit der Fläche, die die Daten abdecken, nicht mit ihrer Zahl. Die Schwelle tauscht Speicher gegen
Detail, die Reihenfolge des Stroms ändert die Zusammenfassungen, und ein globaler Schritt wie Ward-Linkage macht aus den
Zusammenfassungen die endgültigen Cluster.
