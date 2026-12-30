<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Qualitätsmodell prüft 100 Teile aus einer Produktionslinie und gibt jedem einen **Fehlerwert** zwischen 0 und 1. Ein
Wert ist noch keine Entscheidung. Um zu handeln, musst du einen **Schwellenwert** wählen: Teile mit einem Wert ab diesem
Schwellenwert werden als fehlerhaft markiert und aussortiert, alle anderen gehen durch. Wo du den Schwellenwert setzt,
bestimmt, welche Fehler du machst. Ein niedriger Schwellenwert fängt fast jeden Defekt, markiert aber viele gute Teile
(**Fehlalarme**). Ein hoher Schwellenwert löst selten Fehlalarm aus, lässt aber Defekte durch (**übersehene Fehler**).

Jede Entscheidung landet in einer von vier Zellen der **Konfusionsmatrix**: ein markierter Defekt (richtig positiv, TP),
ein markiertes gutes Teil (falsch positiv, FP), ein durchgelassenes gutes Teil (richtig negativ, TN) und ein
durchgelassener Defekt (falsch negativ, FN). Alle gängigen Kennzahlen sind Verhältnisse dieser vier Zahlen. Zwei davon
ziehen in entgegengesetzte Richtungen: der **Recall** (wie viele der Defekte du findest) und die **Präzision** (wie viele
deiner Markierungen echte Defekte sind).

Im Modus **Du** ziehst du die Schwellenlinie im Punktdiagramm oder nimmst den Regler. Matrix und alle Kennzahlen
aktualisieren sich sofort, Teile mit falscher Entscheidung bekommen einen Ring, und der Punkt auf der **ROC-Kurve**
wandert. Die ROC-Kurve zeigt für jeden möglichen Schwellenwert den Recall gegen die Falsch-positiv-Rate, die
**Precision-Recall-Kurve** daneben die Präzision gegen den Recall. Wähle ein **Ziel** (F1, Genauigkeit, Youden J oder
**Kosten**), und die Anzeige vergleicht deinen Schwellenwert mit dem besten für dieses Ziel. Beim Kostenziel legst du
fest, wie viele Fehlalarme ein übersehener Fehler wert ist.

<Simulation />

Wechsle zu **Algorithmus**. Er fährt den Schwellenwert von „nichts markieren“ bis „alles markieren“ durch. Jeder Schritt senkt den Schwellenwert auf den nächstniedrigeren Wert, sodass auch die Teile mit diesem Wert markiert werden, und die ROC- und die Precision-Recall-Kurve wachsen um einen Punkt. Die kleine Kurve rechts zeigt, wie sich dein Ziel dabei verändert. Am Ende des Durchlaufs ist der beste
Schwellenwert für das Ziel markiert.

<TryThis>

- Zieh den Schwellenwert über alle Werte (auf 1,00). Die Genauigkeit beträgt 80 %, was gut klingt, aber kein einziger Defekt wird gefunden. Warum erreicht ein Modell, das nie etwas markiert, genau 80 %?
- Stell den Schwellenwert auf 0,40 und dann auf 0,70. Welche der vier Zellen wächst oder schrumpft, und was passiert mit Präzision und Recall?
- Finde von Hand den Schwellenwert mit dem höchsten F1 und vergleiche ihn mit der Anzeige. Wie nah bist du gekommen?
- Wechsle das Ziel von F1 zu Youden J. Verschiebt sich der beste Schwellenwert, und in welche Richtung? Achte auf die Fehlalarme und übersehenen Fehler, die er gegeneinander abwägt.
- Die AUC bleibt gleich, egal wie du den Schwellenwert verschiebst. Was misst sie stattdessen?
- Wähle das Ziel **Kosten**: Ein übersehener Fehler kostet zehn Fehlalarme. Der Startwert 0,50 ist schon der günstigste. Schieb ihn nun auf 0,57, den besten Schwellenwert für F1. Wie viel mehr kosten die Fehler, und warum?
- Stell das Kostenverhältnis auf 1, dann auf 20. Wohin wandert der günstigste Schwellenwert, und wie viele Defekte rutschen jeweils durch?
- Vergleiche die beiden Kurven oben links. Der ROC-Punkt bewegt sich kaum, wenn du fünf gute Teile mehr markierst, die Präzision fällt sichtbar. Welche Kurve sagt dir mehr über deine Markierungen, wenn Defekte selten sind?

</TryThis>

---

## Die Kennzahlen

Jede Kennzahl beantwortet eine andere Frage zu den vier Zahlen:

<Formula tex={String.raw`\text{Präzision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad \text{FPR} = \frac{FP}{FP + TN}`} />

Die Präzision fragt: „Wie viele der markierten Teile sind wirklich fehlerhaft?“ Der Recall fragt: „Wie viele der
fehlerhaften Teile habe ich markiert?“ Und die Falsch-positiv-Rate fragt: „Wie viele der guten Teile habe ich
fälschlich markiert?“ Der **F1-Wert** ist das harmonische Mittel aus Präzision und Recall. Er ist nur hoch, wenn beide
hoch sind, und ignoriert die richtig negativen:

<Formula tex={String.raw`F_1 = \frac{2 \cdot \text{Präzision} \cdot \text{Recall}}{\text{Präzision} + \text{Recall}} = \frac{2\,TP}{2\,TP + FP + FN}, \qquad \text{Genauigkeit} = \frac{TP + TN}{TP + FP + TN + FN}`} />

**Youden J** ist der Recall minus die Falsch-positiv-Rate: die Höhe des ROC-Punkts über der Diagonale. Die **AUC**, die
Fläche unter der ROC-Kurve, fasst alle Schwellenwerte auf einmal zusammen. Sie ist die Wahrscheinlichkeit, dass ein
zufällig gewähltes fehlerhaftes Teil einen höheren Wert bekommt als ein zufällig gewähltes gutes: 1 ist eine perfekte
Rangfolge, 0,5 ist Raten.

---

## Ungleiche Kosten und die Precision-Recall-Kurve

Oft kosten die beiden Fehler nicht gleich viel. Ein übersehener Defekt kann beim Kunden landen, ein Fehlalarm kostet nur
einen zweiten Blick. Gib jedem Fehler seinen Preis, c<sub>FP</sub> und c<sub>FN</sub>, und wähle den Schwellenwert t mit
den geringsten Gesamtkosten. Die Precision-Recall-Kurve hat eine eigene Zusammenfassung, die **Average Precision** (AP),
ein gewichtetes Mittel der Präzisionen entlang der Kurve (R<sub>n</sub> und P<sub>n</sub> sind Recall und Präzision beim
n-ten Schwellenwert):

<Formula tex={String.raw`\text{Kosten}(t) = c_{FP}\cdot FP(t) + c_{FN}\cdot FN(t), \qquad \text{AP} = \sum_n (R_n - R_{n-1})\,P_n`} />

Ist ein übersehener Fehler zehn Fehlalarme wert, kostet „nichts markieren“ 200 (20 übersehene Fehler) und „alles
markieren“ 80 (80 Fehlalarme). Am günstigsten ist der Schwellenwert 0,50: 5 Fehlalarme und 1 übersehener Fehler, Kosten 15. Der Schwellenwert mit dem besten F1, 0,57, übersieht 3 Defekte und kostet 32, mehr als doppelt so viel. Beim
Verhältnis 1 ist wieder 0,57 am günstigsten; bei 20 sinkt der Schwellenwert auf 0,41 und fängt alle 20 Defekte für 15
Fehlalarme. Wären die Werte kalibrierte Wahrscheinlichkeiten, ergäbe die Theorie den Schwellenwert direkt:
c<sub>FP</sub> / (c<sub>FP</sub> + c<sub>FN</sub>), also 0,09 beim Verhältnis 10. Diese Werte sind nicht kalibriert,
daher findet die Suche über die Daten einen ganz anderen Wert.

Die ROC-Kurve teilt Fehlalarme durch die 80 guten Teile, ein paar zusätzliche Alarme bewegen sie daher kaum. Die
Precision-Recall-Kurve teilt sie durch die markierten Teile, dort fallen sie sofort auf. Ihre Grundlinie ist nicht die
Diagonale, sondern der Anteil der Defekte, 0,20. Je seltener die positive Klasse, desto mehr zeigt die
Precision-Recall-Kurve, was die ROC-Kurve verbirgt. Hier liegt die AUC bei 0,98 und die AP bei 0,92.

**Fazit:** Ein Modell liefert Werte, du triffst Entscheidungen. Der Schwellenwert führt dich entlang der ROC-Kurve und
tauscht übersehene Fehler gegen Fehlalarme. Welcher Tausch richtig ist, hängt davon ab, was jeder Fehler kostet. Die
Genauigkeit allein verschleiert das, wenn eine Klasse selten ist. Mit festen Kosten für jeden Fehler ist der beste
Schwellenwert der günstigste. Kennzahlen wie AUC und AP bewerten die Rangfolge, unabhängig von jedem Schwellenwert, und
die AP sagt mehr, wenn Positive selten sind.
