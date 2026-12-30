<script>
	import Simulation from './Simulation.svelte';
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

**Fazit:** Hierarchisches Clustering baut auf einen Schlag die ganze Familie der Clusterings auf, von zwölf Gruppen bis
zu einer, und du wählst das passende, indem du den Baum schneidest. Das Linkage legt fest, was für Gruppen „nah“
bedeutet: Single-Linkage bildet Ketten, Complete- und Ward-Linkage bilden kompakte Gruppen, Average-Linkage liegt
dazwischen.
