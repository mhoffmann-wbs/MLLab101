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
Verschmelzungen fest.

<Simulation />

Wechsle dann zu **Algorithmus**. Er führt dasselbe Verfahren Verschmelzung für Verschmelzung aus und lässt das
Dendrogramm wachsen. Sind alle Dörfer verbunden, kannst du die gestrichelte Linie ziehen und den Baum schneiden: Die
Dörfer unter dem Schnitt werden nach ihrem Cluster eingefärbt. Ändere das Linkage und sieh zu, wie sich der Baum und mit
ihm die Cluster verändern.

<TryThis>

- Verschmilz im Modus **Du** alle zwölf Dörfer beim Average-Linkage ohne eine einzige falsche Wahl. Wechsle dann zum Single-Linkage: Zählen deine Verschmelzungen dort noch als nächste Paare?
- Vergleiche, wo Dorf L beim Single- und beim Complete-Linkage dazukommt. Warum kommt es beim Complete-Linkage so viel später hinzu?
- Finde im Modus **Algorithmus** eine Schnitthöhe, die genau drei Cluster ergibt, und dann eine für vier. Wie weit kannst du die Linie verschieben, bevor sich die Cluster ändern?
- Sieh dir die Cluster beim Single-Linkage an. Erkennst du eine Kette von Dörfern, die eines nach dem anderen angezogen werden? Warum erlaubt das nächste Paar das?
- Du hast die Zahl der Cluster nie vorher festgelegt. Wo im Baum würdest du nachsehen, um zu entscheiden, wie viele es sind?

</TryThis>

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
