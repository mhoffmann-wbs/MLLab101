<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Entscheidungsbaum klassifiziert mit einer Kette von Ja/Nein-Fragen, etwa „Ist der Samen länger als 8 mm?“. Jede Frage
schneidet die Ebene entlang einer Achse in zwei Rechtecke, und jedes Rechteck bekommt am Ende ein Etikett: die Sorte, die
darin am häufigsten vorkommt. Der Baum unten soll Mohn-, Sesam- und Leinsamen anhand von Länge und Breite
unterscheiden. Das zweite Beispiel, **Fotoabzüge**, zeigt, was achsenparallele Fragen schlecht können: eine Grenze, die
schräg verläuft.

Was macht eine Frage gut? Sie soll zwei Gruppen hinterlassen, die jeweils **reiner** sind als die, mit der du angefangen
hast. Reinheit misst man mit einer **Unreinheit** wie Gini: 0 für ein Knoten mit nur einer Sorte, größer, je stärker die
Sorten gemischt sind. Der **Gewinn** einer Frage ist die Unreinheit vor der Teilung minus die Unreinheit danach, wobei die
beiden Gruppen nach ihrer Größe gewichtet werden.

Im Modus **Du** stellst du die Fragen. Klick auf eine Fläche im Diagramm (oder einen Kasten im Baum), um das Blatt des Baums zu
wählen, das du teilen willst, wähle ein Merkmal und zieh den runden Griff auf den Schwellenwert. Gewinn und Klassenzahlen
auf beiden Seiten aktualisieren sich beim Ziehen. Mit **Hier teilen** behältst du die Frage. Dein Baum darf drei Fragen
hintereinander stellen.

<Simulation />

Wechsle nun zu **Algorithmus**. CART macht dasselbe wie du eben, probiert aber jedes Merkmal und jeden Schwellenwert
zwischen zwei benachbarten Samen aus und nimmt den mit dem größten Gewinn. Dann wiederholt es das in jedem der beiden
neuen Rechtecke. Mit **Baum wachsen lassen** siehst du, wie es Kasten für Kasten teilt. Der Tiefenregler begrenzt, wie
viele Fragen hintereinander erlaubt sind. Bei „voll“ teilt es weiter, bis jedes Blatt rein ist. Blende die
**Testsamen** ein: Sie wurden zurückgehalten und nie benutzt, um eine Frage auszuwählen.

<TryThis>

- Teile im Modus **Du** die Wurzel selbst. Welches Merkmal und welcher Schwellenwert geben den größten Gewinn? Mit **Frage von CART übernehmen** prüfst du es.
- Baue einen Baum mit zwei Fragen, der auf den Trainingssamen so genau ist wie CART mit drei Ebenen. Welche Frage kommt zuerst, und spielt das eine Rolle?
- Wechsle zwischen **Gini** und **Entropie**. Wandern die besten Teilungen? Ändern sich die Zahlen für den Gewinn?
- Lass den Baum im Modus **Algorithmus** bis Tiefe 2 und dann bis voller Tiefe wachsen. Was passiert mit der Trainingsgenauigkeit, was mit der Testgenauigkeit?
- Sieh dir die Genauigkeitskurve für jede Tiefe an. Welche Tiefe würdest du wählen, und warum nicht die tiefste?
- Mach eine Teilung, bei der eine Seite leer bleibt. Warum ist der Gewinn dann genau 0?
- Wechsle zu **Fotoabzüge** und setz deine drei Ebenen von Fragen so, dass sie sich an die Diagonale schmiegen. Welche
  Frage würde alle Abzüge auf einmal trennen, und warum kann der Baum sie nicht stellen?

</TryThis>

---

## Unreinheit und Gewinn

Für einen Knoten mit den Klassenanteilen p₁ … p_K sind die beiden üblichen Unreinheiten

<Formula tex={String.raw`\text{Gini} = 1 - \sum_{k} p_k^2 \qquad \text{Entropie} = -\sum_{k} p_k \log_2 p_k`} />

Eine Frage teilt die n Beispiele eines Knotens in n_L links (Antwort ja) und n_R rechts. Ihr Gewinn ist die Abnahme der
Unreinheit

<Formula tex={String.raw`\Delta I = I(\text{Knoten}) - \frac{n_L}{n}\, I(\text{links}) - \frac{n_R}{n}\, I(\text{rechts})`} />

CART wählt in jedem Knoten das Merkmal j und den Schwellenwert t mit dem größten ΔI und probiert nur Schwellenwerte
genau zwischen zwei benachbarten Werten aus. Dann geht es auf beiden Seiten rekursiv weiter. Ein Blatt sagt seine
häufigste Klasse voraus. Nur die Tiefengrenze oder ein reines Blatt hält den Baum auf, ohne Grenze kann er also Rauschen
auswendig lernen: perfekt auf den Trainingssamen, schlechter auf neuen.

---

## Wenn die Grenze schräg verläuft

Im Beispiel **Fotoabzüge** ist ein Abzug Hochformat, wenn seine Höhe größer ist als seine Breite. Die wahre Grenze ist die
Diagonale Höhe = Breite, eine einzige Gerade. Ein Baum kann sie nicht ziehen: Jede Frage vergleicht ein einzelnes Merkmal
mit einem Schwellenwert, also ist jeder Schnitt waagrecht oder senkrecht. CART nähert die Diagonale mit einer Treppe an.
Bei voller Tiefe braucht es 9 Blätter, um jeden Trainingsabzug richtig einzuordnen, und trotzdem landet etwa jeder neunte
Testabzug auf der falschen Stufe, weil die Stufen nur dort sitzen, wo zufällig Trainingsabzüge lagen.

Die Lösung ist ein Merkmal, kein tieferer Baum. Mit der zusätzlichen Spalte Höhe − Breite reicht eine einzige Frage:

<Formula tex={String.raw`\text{Höhe} - \text{Breite} > 0 \;\Rightarrow\; \text{Hochformat}`} />

Das Python-Snippet unter der Simulation zeigt es: Ein Stumpf (ein Baum der Tiefe 1) auf dieser Spalte ordnet jeden
Testabzug richtig ein. Ein lineares Modell wie die logistische Regression findet die Diagonale direkt, weil seine Grenze
in jedem Winkel liegen darf.

**Fazit:** Ein Baum ist eine Liste achsenparalleler Fragen, gierig gefunden über die größte Abnahme der Unreinheit. Er
ist leicht zu lesen und braucht keine Skalierung der Merkmale, überanpasst aber, wenn du seine Tiefe nicht begrenzt, und
eine schräge Grenze kostet ihn eine Treppe von Teilungen, wenn du ihm kein Merkmal gibst, das entlang der Diagonale zeigt.
