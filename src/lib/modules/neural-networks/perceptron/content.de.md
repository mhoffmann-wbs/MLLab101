<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Sortierband transportiert Limetten und Zitronen an einer Kamera vorbei, die für jede Frucht zwei Dinge misst: ihre
**Größe** und ihre **Gelbheit**. Zitronen sind tendenziell größer und gelber. Ein **Neuron**, der Baustein jedes
neuronalen Netzes, trifft diese Entscheidung in drei kleinen Schritten. Es multipliziert jede Eingabe mit einem
**Gewicht**, addiert die Ergebnisse und einen **Bias** und **feuert** dann: Es gibt 1 aus (Zitrone), wenn die Summe über
0 liegt, sonst 0 (Limette).

<Formula tex={String.raw`z = b + w_1 x_1 + w_2 x_2`} />

Die Punkte mit z = 0 bilden eine Gerade. Sie ist die **Entscheidungsgrenze** des Neurons: Auf der einen Seite gibt es 1
aus, auf der anderen 0. Der Gewichtsvektor (w₁, w₂) steht senkrecht auf der Geraden und zeigt auf die Seite der Einsen.
Der Bias b schiebt die Gerade hin und her.

Im Modus **Du** bist du das Neuron. Stell w₁, w₂ und b mit den Reglern ein oder zieh an den beiden Griffen, um die
Gerade zu bewegen. Auf der schattierten Seite sagt das Neuron „Zitrone“, und Früchte auf der falschen Seite bekommen
einen Ring. Fahr über eine Frucht oder klick sie an, um ihre Zahlen durch das Neuron-Diagramm zu schicken: jede Eingabe
mal Gewicht, mit dem Bias summiert, dann die Stufe.

<Simulation />

Wechsle jetzt zu **Algorithmus**. Er startet bei _deiner_ Geraden und wendet die **Perzeptron-Regel** an, eine Frucht
nach der anderen in der Reihenfolge des Bandes. Liegt die Frucht auf der richtigen Seite, passiert nichts. Liegt sie
auf der falschen, wird die Gerade zu ihr hin geschoben: Die Gewichte ändern sich um η·x in Richtung der Klasse der
Frucht, der Bias um η. Die alte Gerade ist blass gezeichnet, die neue kräftig, und die Tabelle zeigt die Zahlen. Ein
Durchgang über alle Früchte heißt **Epoche**. Der Algorithmus hört nach der ersten Epoche auf, in der sich nichts
geändert hat.

Jede Gerade, die alle Früchte auf die richtige Seite bringt, hat den Wert 0. „0 falsch eingeordnet“ ist also das ganze
Ziel. Der Algorithmus hält bei der _ersten_ solchen Geraden an, die er findet, und die kann dicht an einer Gruppe
liegen. Die Gerade mit dem größten Abstand zu beiden Gruppen sucht er nicht. Das ist die Aufgabe der
Support Vector Machine.

<TryThis>

- Trenne im Modus **Du** Limetten und Zitronen von Hand, bis das Scoreboard 0 falsch eingeordnete Früchte zeigt. Wie viele verschiedene Geraden funktionieren?
- Wähl eine schlechte Gerade, zum Beispiel mit **Seiten tauschen**, und lass den Algorithmus laufen. Wie viele Epochen und Updates braucht er?
- Ändere die Lernrate η und starte noch einmal vom selben Start. Ändert sich die Endgerade? (Ab allen Gewichten 0 würde sie nur skaliert. Ab deiner Geraden kann sie woanders landen.)
- Schalte die Früchte auf **Eine verirrte Limette**: Eine Limette liegt mitten unter den Zitronen. Kommst du unter 1 falsch eingeordnete Frucht? Lass dann den Algorithmus laufen und beobachte den Epochenzähler: Warum hört er nie von selbst auf?
- Vergleiche mit der verirrten Limette die Endgerade des Algorithmus mit der besten Geraden, die du von Hand legen kannst. Wer gewinnt?
- Schalte das Beispiel auf **Gewicht (g)** und lass den Algorithmus mit **rohen** Merkmalen laufen. Geh die erste Epoche Schritt für Schritt durch: Wohin springt die Gerade nach dem ersten Update, und warum bewegt sich b kaum?
- Schalte die Merkmale auf **standardisiert** und starte noch einmal von derselben Geraden. Wie viele Updates bleiben übrig? Setz dann η auf 1 und vergleiche beide noch einmal.
- Zurück bei rohen Merkmalen: Senk η auf 0,01. Jetzt ist die Regel nach 33 Epochen fertig. Warum hilft hier ein kleinerer Schritt? (Vergleiche ein Update mit dem b deiner Startgeraden.)

</TryThis>

---

## Gramm und eine Skala von 0 bis 10

Schalte das Beispiel auf **Gewicht (g)**. Statt der Größe misst jetzt eine Waage: das Gewicht jeder Frucht in Gramm,
zwischen 42 und 161, neben derselben Gelbheit von 0 bis 10. Das Gewicht streut etwa 21-mal so stark wie die Gelbheit
(Standardabweichung 40 g gegen 1,9) und liegt um 94 g, weit weg von 0. Die Aufgabe selbst ist nicht schwerer. Eine
Gerade trennt die beiden Sorten immer noch, und du legst sie so leicht wie vorher.

Die Perzeptron-Regel tut sich viel schwerer. Starte von der voreingestellten Geraden, der Senkrechten durch 94 g, und
spiel den Algorithmus mit **rohen** Merkmalen ab. Die erste Frucht auf der falschen Seite ist eine Zitrone mit 86 g.
Sie ändert w₁ um η × 86, von 0,025 auf 8,6, den Bias aber nur um η = 0,1. Die Gerade z = 0 liegt jetzt bei
−b/w₁ ≈ 0,3 g, weit links von allen Früchten. Tausende Epochen lang schwingt die Regel w₁ in großen Schritten hin und
her, während b um jeweils 0,1 nach unten kriecht. Das letzte Update kommt in Epoche 3.202, nach 10.249 Updates. Die
Wiedergabe zeigt die ersten beiden und die letzten beiden Epochen vollständig und springt über die Epochen dazwischen.

Schalte die Merkmale jetzt auf **standardisiert**. Jede Eingabe wird zu (Wert − Mittelwert) / Standardabweichung,
beide liegen also um 0 und streuen um etwa 1. Deine Gerade bleibt, wo sie ist; nur ihre Zahlen ändern sich. Dieselbe
Regel ist von derselben Geraden aus nach 2 Updates fertig, in Epoche 2. Das ist ein Grund, warum man die Eingaben eines
neuronalen Netzes meist zuerst standardisiert: Ein Lernschritt ändert jedes Gewicht nach derselben Regel, und das
funktioniert nur dann gut, wenn alle Eingaben auf einer ähnlichen Skala liegen.

---

## Das Neuron in Formeln

Das Neuron berechnet den Wert z und schickt ihn durch eine Stufenfunktion:

<Formula tex={String.raw`z = b + w_1 x_1 + w_2 x_2, \qquad \hat{y} = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}`} />

Für die Lernregel schreibt man die Klasse als s = +1 für eine Zitrone und s = −1 für eine Limette. Eine Frucht liegt auf
der falschen Seite, wenn s·z ≤ 0. Nur für eine solche Frucht verschiebt die Regel die Gerade:

<Formula tex={String.raw`\mathbf{w} \leftarrow \mathbf{w} + \eta\, s\, \mathbf{x}, \qquad b \leftarrow b + \eta\, s`} />

Nach einem Update ist der Wert der Frucht in Richtung des richtigen Vorzeichens gewandert, denn s·z wächst um
η·s²·(‖x‖² + 1) &gt; 0. Das ist stochastischer Gradientenabstieg auf dem **Perzeptron-Verlust** max(0, −s·z), der für
eine Frucht auf der richtigen Seite 0 ist. Lassen sich die beiden Klassen überhaupt durch eine Gerade trennen, findet
die Regel garantiert nach endlich vielen Updates eine. Wenn nicht, kommt sie nie zur Ruhe.

Wie viele Updates sie braucht, hängt von der Form der Daten ab. Angenommen, eine Gerade trennt die Klassen mit einem
Abstand γ, gemessen mit (w, b) auf Länge 1 skaliert, und kein Eingabevektor (x₁, x₂, 1) ist länger als R. Dann macht die
Regel, ausgehend von allen Gewichten 0, höchstens

<Formula tex={String.raw`\text{Updates} \le \left(\frac{R}{\gamma}\right)^2`} />
ight)^2`} />

Updates. Mit rohen Gramm ist R gleich 161, und der Bias, dessen Eingabe immer 1 ist, muss fast die ganze Arbeit beim
Platzieren der Geraden leisten. Standardisieren drückt R auf 2,2 und stellt den Bias den Gewichten gleich.

**Fazit:** Ein Neuron ist eine gerade Linie, und Lernen heißt, diese Linie zu verschieben, sobald eine Frucht auf der
falschen Seite liegt. Das ist auch seine Grenze: Was keine einzelne Gerade trennt, bleibt für es unerreichbar. Das
nächste Modul zeigt das klassische Beispiel und wie eine zweite Schicht von Neuronen es umgeht.
