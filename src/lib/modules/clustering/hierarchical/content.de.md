<script>
	import Simulation from './Simulation.svelte';
	import TopDown from './TopDown.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Zwölf Dörfer liegen verstreut auf einer Karte, und du willst sie zu Gruppen von Nachbarn zusammenfassen. Wie viele
Gruppen es gibt, weißt du nicht. **Hierarchisches Clustering** fragt gar nicht erst danach: Es beginnt damit, dass jedes
Dorf eine eigene Gruppe ist, und verschmilzt immer die zwei nächsten Gruppen, bis nur noch eine übrig ist. Die
Geschichte dieser Verschmelzungen ist ein Baum, das **Dendrogramm**. Schneidest du den Baum in einer bestimmten Höhe
durch, erhältst du Cluster.

Eine Frage bleibt: Wie weit sind zwei _Gruppen_ voneinander entfernt? Zwischen zwei Dörfern ist es der Abstand auf der
Karte, zwischen Gruppen brauchst du eine Regel, das **Linkage**. Beim Single-Linkage zählt das nächste Dörferpaar, beim
Complete-Linkage das am weitesten entfernte Paar, beim Average-Linkage der Mittelwert über alle Paare, und das
Ward-Linkage wählt die Verschmelzung, die die Streuung innerhalb der Gruppen am wenigsten vergrößert.

Im Modus **Du** klickst du ein Dorf an und dann ein weiteres, um ihre Gruppen zu verschmelzen. Nach jeder Verschmelzung
erfährst du, ob du beim aktuellen Linkage das nächste Paar genommen hast, und der Baum rechts hält deine
Verschmelzungen fest. Das zweite Beispiel, **Drei Siedlungen**, hat 40 Häuser: Dort baut der Algorithmus den Baum, und du
wählst das Linkage und den Schnitt.

<Simulation />

Wechsle dann zu **Algorithmus**. Er führt dasselbe Verfahren Verschmelzung für Verschmelzung aus und lässt das
Dendrogramm wachsen. Sind alle Dörfer verbunden, kannst du die gestrichelte Linie ziehen und den Baum schneiden: Die
Dörfer unter dem Schnitt werden nach ihrem Cluster eingefärbt. Ändere das Linkage und sieh zu, wie sich der Baum und mit
ihm die Cluster verändern.

---

## Vierzig Häuser, vier Linkages

Im Beispiel **Drei Siedlungen** liegen 40 Häuser in drei Siedlungen, die du auf einen Blick auseinanderhältst: ein Dorf
aus 14 Häusern, aufgereiht entlang eines Flusses im Norden und 8,5 km lang, eine runde Stadt aus 16 Häusern im Südwesten
und ein Weiler aus 8 Häusern im Südosten. Zwei einzelne Höfe gehören zur Stadt und zum Weiler. 39 Verschmelzungen sind zu
viele zum Klicken, deshalb wählst du im Modus **Du** das Linkage und ziehst den Schnitt, und die Anzeige sagt dir, wie gut
deine Cluster zu den Siedlungen passen (adjustierter Rand-Index, 1 = genau die Siedlungen). **Algorithmus** lässt alle
vier Bäume nebeneinander wachsen und schneidet jeden in gleich viele Cluster. Bei drei Clustern:

- **Single-Linkage** hält das Flussdorf zusammen, weil keine Lücke entlang des Flusses breiter als 0,92 km ist. Aber
  Stadt und Weiler sind an ihren nächsten Häusern nur 2,41 km voneinander entfernt, und die Höfe liegen 2,62 und 2,96 km
  von ihrem nächsten Nachbarn. Also verschmelzen Stadt und Weiler zuerst, und neben dem Fluss bleiben als letzte Cluster
  ein Hof und alles andere (Übereinstimmung 0,63). Kein Schnitt durch den Single-Linkage-Baum liefert die drei Siedlungen.
- **Complete-Linkage** beurteilt eine Gruppe nach ihrem entferntesten Paar, und das Flussdorf ist 8,5 km lang. Billiger
  ist es, die westliche Hälfte des Flusses an die Stadt und die östliche an den Weiler zu hängen (Übereinstimmung 0,68).
- **Average-Linkage** und **Ward-Linkage** finden die drei Siedlungen (Übereinstimmung 1). Auch Ward zahlt für den
  langen Fluss: Schneidest du eine Stufe tiefer, wird der Fluss als erster Cluster in zwei geteilt.

Das Linkage ist also eine Modellentscheidung: Single-Linkage folgt Ketten, lässt sie aber über schmale Lücken
hinwegwachsen, Complete und Ward bevorzugen kompakte, runde Gruppen und zerschneiden lange, Average liegt dazwischen. Sieh
dir die Formen in deinen Daten an, bevor du wählst.

<TryThis>

- Verschmilz im Modus **Du** alle zwölf Dörfer beim Average-Linkage ohne eine einzige falsche Wahl. Wechsle dann zum Single-Linkage: Zählen deine Verschmelzungen dort noch als nächste Paare?
- Vergleiche, wo Dorf L beim Single- und beim Complete-Linkage dazukommt. Warum kommt es beim Complete-Linkage so viel später hinzu?
- Finde im Modus **Algorithmus** eine Schnitthöhe, die genau drei Cluster ergibt, und dann eine für vier. Wie weit kannst du die Linie verschieben, bevor sich die Cluster ändern?
- Sieh dir die Cluster beim Single-Linkage an. Erkennst du eine Kette von Dörfern, die eines nach dem anderen angezogen werden? Warum erlaubt das nächste Paar das?
- Du hast die Zahl der Cluster nie vorher festgelegt. Wo im Baum würdest du nachsehen, um zu entscheiden, wie viele es sind?
- Probiere in **Drei Siedlungen** im Modus **Du** jedes Linkage aus. Mit welchen erreichst du eine Übereinstimmung von 1, und wie viel Spielraum hat der Schnitt dort?
- Schneide im Modus **Algorithmus** alle vier Bäume in vier und dann in fünf Cluster. Welches Linkage schneidet jetzt am besten ab, und was steckt in seinen zusätzlichen Clustern?

</TryThis>

---

## Von oben: teilen statt verschmelzen

Bisher wuchs der Baum von unten: Einzelne Häuser wurden zu immer größeren Gruppen verschmolzen (**agglomeratives**
Clustering). Du kannst ihn auch von oben wachsen lassen. Beginne mit allen 40 Häusern in einer Gruppe und teile immer
wieder eine Gruppe in zwei: Das ist **divisives** Clustering. Seine bekannteste Form ist **Bisecting K-Means**. Es
teilt immer die Gruppe mit der größten Streuung, und zwar mit 2-Means, sodass in den beiden Hälften so wenig Streuung
wie möglich bleibt. Die Streuung einer Gruppe ist die Summe der quadrierten Abstände ihrer Häuser zu ihrem Zentrum,
dieselbe Größe, die das Ward-Linkage klein hält.

Im Modus **Du** teilst du selbst: Zieh eine Schnittlinie in eine Gruppe und drück auf Teilen. Die Linie teilt die
Gruppe, in die sie reicht, entlang ihrer Verlängerung, sodass die beiden Hälften auf ihren beiden Seiten liegen. Die
Anzeige vergleicht die Streuung, die in deinen Gruppen bleibt, mit der Streuung, die Bisecting K-Means nach ebenso vielen Teilungen übrig
lässt. Im Baum ist jede noch nicht geteilte Gruppe ein Block, so hoch wie ihre Streuung und so breit wie ihre Zahl an
Häusern. Im Modus **Algorithmus** teilt Bisecting K-Means immer den höchsten Block. Wenn es durchgelaufen ist, wähle die
Zahl der Gruppen und vergleiche mit einem Linkage, dessen Baum in ebenso viele Gruppen geschnitten wird. Der Schalter
oben enthält ein zweites Beispiel, **Zwei Städte und eine Straße**.

<TopDown />

Die erste Teilung ist die Überraschung. Der naheliegende Schnitt trennt das Flussdorf vom Süden, senkt die Streuung aber
nur von 462,18 auf 268,95 km², weil der 8,5 km lange Fluss allein 101,27 km² behält. Teilst du die Karte in eine West-
und eine Osthälfte, sinkt sie auf 250,00 km², also schneidet Bisecting K-Means den Fluss in zwei. Diese Teilung bleibt:
Ein Baum, der von oben wächst, kann die beiden Hälften nie wieder zusammenfügen. Die nächsten zwei Teilungen trennen die
westliche Hälfte des Flusses von der Stadt und die östliche vom Weiler. Bei drei Gruppen bleiben Bisecting K-Means
151,45 km², und es stimmt nur zu 0,66 mit den Siedlungen überein. Bei vier hat es die beiden Hälften des Flusses, die
Stadt und den Weiler (Übereinstimmung 0,86).

Du kannst es besser. Trenn zuerst den Fluss ab und teile dann den Süden in Stadt und Weiler: Das sind genau die drei
Siedlungen, mit 138,83 km² Streuung. Das ist weniger, als Bisecting K-Means bei drei Gruppen übrig lässt, obwohl es
genau auf die kleinste Streuung zielt. Jede seiner Teilungen ist die beste Teilung einer Gruppe, aber die beste erste
Teilung ist nicht der beste Anfang für drei Gruppen. Beide Richtungen sind gierig: Von unten wird nie eine Verschmelzung
zurückgenommen, von oben nie eine Teilung. Gewöhnliches K-Means, das alle drei Zentren auf einmal setzt, findet die
138,83 km², und das Ward-Linkage auch.

Drei Gruppen sind die Zahl, auf die es auf dieser Karte ankommt, und genau dort scheitert das Teilen von oben, schon bei
seiner ersten Entscheidung. Ein Teil des Grundes ist die Streuung selbst: Sie bestraft lange Gruppen. Nach der Streuung
sind drei Gruppen hier nichts Besonderes (462,18 → 250,00 → 138,83 → 63,62 km² für die beste Lösung mit einer bis vier
Gruppen). Du siehst drei Siedlungen, weil ein Dorf entlang eines Flusses als ein Ort erscheint. Trotzdem ist das Teilen
von oben deshalb nicht allgemein schlechter. Bei zwei Gruppen findet Bisecting K-Means die beste Teilung, die es gibt
(250,00 km², Ward 268,95), und bei vier lässt es weniger Streuung übrig als Ward (65,40 gegenüber 69,40 km²). Beide
Richtungen treffen gierige Entscheidungen, die sie nie überdenken. Welche dafür bezahlt, hängt davon ab, wo ihr Fehler
liegt, und hier liegt er beim Teilen von oben ganz oben.

Das zweite Beispiel, **Zwei Städte und eine Straße**, dreht das Bild um. Zwei Städte mit je 16 Häusern liegen 5,6 km
auseinander, verbunden durch eine Straße mit 8 Häusern im Abstand von 0,4 km. Jedes Haus an der Straße gehört zur
näheren Stadt, hier ist die Kette also _keine_ Gruppe. Bisecting K-Means schneidet die Straße bei seiner ersten Teilung
in der Mitte durch: 20 Häuser auf jeder Seite, Streuung 46,41 km², genau die zwei Städte. Von unten sind die Häuser an
der Straße einander die nächsten Nachbarn, also fasst jedes Linkage die Straße zuerst zu einer Gruppe zusammen, bevor
sie eine der Städte erreicht. Ist die Straße erst eine Gruppe, kann sie sich nur als Ganzes einer Stadt anschließen.
Complete-, Average- und Ward-Linkage geben alle 8 Häuser an der Straße der östlichen Stadt (24 gegen 16 Häuser,
Streuung 63,58 km² bei Complete und Ward, 70,24 km² bei Average, Übereinstimmung 0,63). Single-Linkage folgt der Kette
von einer Stadt zur anderen und behält ein einzelnes Haus im Norden als zweite Gruppe (Übereinstimmung 0). Diesmal ist
der Fehler, der sich nicht zurücknehmen lässt, eine Verschmelzung. Bei drei Gruppen schneidet Ward wieder gut ab: die
zwei Städte und die Straße dazwischen, mit 27,04 km², weniger als die 32,21 km² von Bisecting K-Means.

Von oben zu teilen hat eigene Stärken: Schon die erste Entscheidung sieht alle Daten, und du kannst nach ein paar
Teilungen aufhören, ohne den Rest des Baums zu bauen. Von unten beginnt es mit den nächsten Paaren, sieht nur deren
Nachbarschaft und braucht alle 39 Verschmelzungen, bevor die Spitze des Baums feststeht.

`BisectingKMeans` in scikit-learn teilt jede Gruppe mit K-Means aus zufälligen Starts. Die App probiert stattdessen jede
gerade Linie durch die Gruppe aus und findet so die beste Teilung exakt: Die beiden Hälften der besten 2-Means-Teilung
liegen immer auf beiden Seiten einer geraden Linie. Mit 50 Starts pro Teilung (`n_init=50`) findet scikit-learn hier
dieselben Teilungen.

<TryThis>

- Finde die drei Siedlungen mit zwei Teilungen. Wie viel weniger Streuung lässt du übrig als Bisecting K-Means?
- Mach die erste Teilung jetzt so wie Bisecting K-Means, mitten durch den Fluss. Erreichst du mit späteren Teilungen trotzdem noch die drei Siedlungen?
- Achte im Modus **Algorithmus** darauf, welcher Block als Nächstes geteilt wird. Ist es immer die Gruppe mit den meisten Häusern?
- Wähle im Modus **Algorithmus** 2, 3 und 4 Gruppen und vergleiche Bisecting K-Means mit Ward. Wo gewinnt das Teilen von oben, und wo verliert es?
- Vergleiche in **Zwei Städte und eine Straße** Bisecting K-Means bei zwei Gruppen mit jedem Linkage. Welche geben die ganze Straße einer Stadt, und warum passiert das von unten, aber nicht von oben?

</TryThis>

---

## Die Linkage-Regeln

Für zwei Punktgruppen A und B, mit d(a, b) als Abstand zweier Punkte, sind die drei einfachsten Regeln:

<Formula tex={String.raw`d_{\text{single}}(A,B)=\min_{a\in A,\,b\in B} d(a,b)`} />

<Formula tex={String.raw`d_{\text{complete}}(A,B)=\max_{a\in A,\,b\in B} d(a,b)`} />

<Formula tex={String.raw`d_{\text{average}}(A,B)=\frac{1}{|A|\,|B|}\sum_{a\in A}\sum_{b\in B} d(a,b)`} />

Das Ward-Linkage verschmilzt die beiden Gruppen, deren Vereinigung die gesamte Quadratsumme innerhalb der Cluster (den
quadrierten Abstand jedes Punkts zum Zentrum seiner Gruppe) am wenigsten erhöht:

<Formula tex={String.raw`\Delta(A,B)=\frac{|A|\,|B|}{|A|+|B|}\,\lVert \bar a-\bar b\rVert^2`} />

Dabei sind ā und b̄ die Zentren von A und B. Die Höhe einer Verschmelzung im Dendrogramm ist der Abstand, bei dem sie
stattfand: Ein hoher Ast bedeutet, dass zwei weit entfernte Gruppen verbunden werden mussten.

Bisecting K-Means teilt eine Gruppe G in die Hälften A und B, bei denen die Streuung am stärksten sinkt. Der Rückgang
ist derselbe Ausdruck wie die Verschmelzungskosten beim Ward-Linkage:

<Formula tex={String.raw`\operatorname{SSE}(G)-\operatorname{SSE}(A)-\operatorname{SSE}(B)=\frac{|A|\,|B|}{|A|+|B|}\,\lVert \bar a-\bar b\rVert^2`} />

Ward verschmilzt das Paar, bei dem er am kleinsten ist, Bisecting K-Means teilt dort, wo er am größten ist. Im Baum von
oben ist die Höhe einer Teilung die Streuung der Gruppe, die sie geteilt hat.

**Fazit:** Hierarchisches Clustering baut auf einen Schlag die ganze Familie der Clusterings auf, von zwölf Gruppen bis
zu einer, und du wählst das passende, indem du den Baum schneidest. Das Linkage legt fest, was für Gruppen „nah“
bedeutet: Single-Linkage bildet Ketten, Complete- und Ward-Linkage bilden kompakte Gruppen, Average-Linkage liegt
dazwischen. Der Baum kann auch von oben wachsen, durch Teilen (divisives Clustering wie Bisecting K-Means); das ist
genauso gierig, nur in der anderen Richtung.
