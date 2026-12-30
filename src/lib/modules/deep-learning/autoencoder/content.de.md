<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine handgeschriebene Ziffer besteht aus 196 Zahlen, eine pro Pixel. Ein **Autoencoder** presst diese 196 Zahlen durch
einen Flaschenhals von nur **zwei** Zahlen und muss daraus das ganze Bild wieder aufbauen. Er wird nur auf eine
Aufgabe trainiert: Die Ausgabe soll der Eingabe gleichen.

- Der **Encoder** liest die 196 Pixel und antwortet mit zwei Zahlen, dem **Code**.
- Der **Decoder** liest die zwei Zahlen und zeichnet wieder 196 Pixel.
- Der Fehler ist der Abstand zwischen aufgebautem und ursprünglichem Bild: der mittlere quadratische Fehler über die
  196 Pixel.

Mit nur zwei Zahlen muss das Netz entscheiden, was sich zu behalten lohnt: welche Striche eine 1 von einer 7
unterscheiden, wie schräg die Ziffer steht. Labels kommen nicht vor; die Klasse der Ziffer sieht das Netz nie. Und die
beiden Zahlen sind Koordinaten, also wird jede Ziffer zu einem **Punkt auf einer Karte**. Auch die PCA presst Daten
durch wenige Richtungen, benutzt dafür aber nur gerade Linien. Die Schichten des Autoencoders haben ReLUs, deshalb
darf seine Karte sich krümmen.

Die Daten sind dieselben 600 Ziffern wie in den anderen Ziffern-Modulen. Die ersten 480 trainieren das Netz, die
letzten 120 sind der Testsatz; das Netz hier ist 196 → 32 → 2 → 32 → 196 und wird 150 Epochen mit Adam trainiert
(Lernrate 0,003, Batches zu 32). Es trainiert von selbst, sobald die Seite geladen ist; das dauert ein paar Sekunden
auf deinem Gerät.

Im Modus **Du** bist du der Encoder. Der Decoder ist schon trainiert und fest. Wähl eine Zielziffer und zieh den
Marker über die Karte, bis das Bild des Decoders dem Ziel so nahe kommt, wie du kannst. Die Anzeigetafel vergleicht
deinen Fehler mit dem des trainierten Encoders für diese Ziffer. Drück dann **Besten Code suchen** und lass den
Gradientenabstieg den Code verschieben statt dir.

<Simulation />

Im Modus **Algorithmus** trainiert sich das Netz selbst, und du spielst es ab: Am Anfang ist die Karte ein winziger
Klecks, in dem alle Ziffern übereinanderliegen, und jede Rekonstruktion ist ein Fleck. Nach etwa 10 Epochen haben
sich die Einsen vom Rest entfernt; am Ende bilden auch die Nullen eine lockere eigene Gruppe, während sich
die meisten anderen Klassen noch überlappen, weil zwei Zahlen nicht reichen, um alles zu trennen. Der Testfehler pendelt
sich bei etwa **0,04** ein.

---

## Was du ablesen kannst

Der Fehler des Autoencoders auf den 120 Testziffern beträgt nach 150 Epochen **0,0397**. Zwei Vergleichswerte: Ein
Modell, das immer die Durchschnittsziffer zeichnet, hat 0,0524, und die PCA mit zwei Komponenten, das Beste, was mit
zwei geraden Richtungen geht, kommt auf 0,0418. Die Krümmung zahlt sich also aus, aber nur um etwa 5 %. Der
Trainingsfehler fällt weiter bis 0,0334, doch der Testfehler ist um Epoche 70 am niedrigsten (0,0375) und steigt dann
wieder auf 0,0397, mit einem Ausschlag in Epoche 90: Von da an lernt das Netz vor allem die Trainingsziffern.

Beide Verfahren sind nicht bei jeder Ziffer gleich gut. Der Autoencoder baut Einsen sehr gut auf (0,010 gegenüber
0,021 bei der PCA, der halbe Fehler) und ist auch bei der 6 besser (0,041 gegenüber 0,049). Bei Nullen (0,045 gegenüber
0,044), 3, 5 und 8 ist er nicht besser als die PCA, bei der 8 sogar schlechter (0,040 gegenüber 0,038). Die schwersten
Klassen für den Autoencoder sind die 2 (0,054) und die 5 (0,053). Zwei Zahlen sind sehr wenig für eine Ziffer, die sich auf so viele Arten schreiben lässt.

**Der Encoder sein.** Bei der ersten Testziffer, einer 8, ergibt der Code des Encoders einen Fehler von 0,0546. Ein
Code, den der Gradientenabstieg von dort aus findet (200 Schritte der Größe 2), ergibt 0,0407. Über alle 120
Testziffern senken die besten Codes den mittleren Fehler von 0,0397 auf 0,0337, und jede einzelne Ziffer wird besser.
Der Decoder bleibt derselbe, nur der Code wird pro Ziffer gewählt. Der Encoder liefert also nicht den bestmöglichen
Code: Er ist eine einzige Funktion, die für alle Ziffern auf einmal eine gute Schätzung lernen musste, und eine
Schätzung, die im Schnitt gut ist, trifft für eine einzelne selten genau. Diesen Unterschied nennt man
**Amortisationslücke**. Sie ist auch der Preis der Geschwindigkeit: Der Encoder antwortet in einem Durchgang, die
Suche braucht 200.

<TryThis>

- Zieh den Marker in den Raum **zwischen zwei Clustern**. Was zeichnet der Decoder dort? Vergleiche es mit dem, was er auf einem Cluster zeichnet.
- Welche Testziffer ist von Hand am schwersten aufzubauen? Blättere mit den Pfeilen durch einige und vergleiche deinen Fehler mit dem des Encoders.
- Versuch bei Testziffer 1 (einer 8), den Encoder von Hand zu schlagen, und drück dann **Besten Code suchen**. Wie viel tiefer kommt die Suche?
- Drück **Besten Code suchen** für mehrere Ziffern. Geht der Pfad immer in dieselbe Richtung? Verlässt er manchmal die Cluster?
- Geh im Modus **Algorithmus** durch die ersten 25 Epochen. Wann erscheinen die ersten Cluster, und welche Klassen trennen sich zuerst?
- Welche Klasse baut der Autoencoder im Balkendiagramm am Ende am besten auf, und bei welchen Klassen ist die PCA genauso gut oder besser?
- Sieh dir die zehn aufgebauten Ziffern in Epoche 150 an. Welche sind eindeutig, und welche sind eher die beste Vermutung des Netzes?

</TryThis>

---

## Die Formeln

Der Encoder _f_<sub>enc</sub> macht aus den 196 Pixeln _x_ den Code _z_, und der Decoder _f_<sub>dec</sub> macht aus dem
Code ein aufgebautes Bild:

<Formula tex={String.raw`z = f_{\text{enc}}(x) \in \mathbb{R}^2, \qquad \hat{x} = f_{\text{dec}}(z) \in \mathbb{R}^{196}`} />

Beide sind kleine Netze (dichte Schicht, ReLU, dichte Schicht). Das Training minimiert den mittleren quadratischen
Fehler zwischen Bild und Rekonstruktion:

<Formula tex={String.raw`L = \frac{1}{196}\,\lVert x - \hat{x} \rVert^2 = \frac{1}{196}\sum_{j=1}^{196}\bigl(x_j - \hat{x}_j\bigr)^2`} />

gemittelt über die Trainingsziffern. Wären die Schichten **linear** (ohne ReLU), spannte der beste Autoencoder mit zwei
Zahlen dieselbe Ebene auf wie die ersten beiden Hauptkomponenten der PCA; erst die ReLUs lassen die Karte sich biegen.
Der beste Code für eine Ziffer ist bei festem Decoder

<Formula tex={String.raw`z^{*} = \arg\min_{z}\; \lVert x - f_{\text{dec}}(z) \rVert^{2}, \qquad z \leftarrow z - \eta\,\nabla_z L`} />

und wird per Gradientenabstieg auf _z_ selbst gefunden (hier mit Schrittweite η = 2 und 200 Schritten, ab dem Code des
Encoders). Der Gradient läuft durch den Decoder mit derselben Backpropagation, die auch die Gewichte trainiert, nur
hört sie jetzt bei _z_ auf.

**Fazit:** Ein Autoencoder lernt seine eigene Kompression: zwei Zahlen pro Ziffer, ganz ohne Labels gefunden und
besser als die besten geraden Linien. Der Encoder ist eine schnelle Durchschnittsschätzung; der beste Code für eine
einzelne Ziffer kann trotzdem besser sein. In der Praxis begegnet dir diese Idee als **Variational Autoencoder**, der
die leeren Bereiche der Karte sinnvoll macht, sodass du neue Ziffern zeichnen kannst, indem du einen Punkt wählst.

<MnistCredit />
