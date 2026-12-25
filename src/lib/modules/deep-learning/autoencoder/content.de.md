<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine handgeschriebene Ziffer besteht aus 64 Zahlen, eine pro Pixel. Ein **Autoencoder** presst diese 64 Zahlen durch
einen Flaschenhals von nur **zwei** Zahlen und muss daraus das ganze Bild wieder aufbauen. Er wird nur auf eine
Aufgabe trainiert: Die Ausgabe soll der Eingabe gleichen.

- Der **Encoder** liest die 64 Pixel und antwortet mit zwei Zahlen, dem **Code**.
- Der **Decoder** liest die zwei Zahlen und zeichnet wieder 64 Pixel.
- Der Fehler ist der Abstand zwischen aufgebautem und ursprünglichem Bild: der mittlere quadratische Fehler über die
  64 Pixel.

Mit nur zwei Zahlen muss das Netz entscheiden, was sich zu behalten lohnt: welche Striche eine 1 von einer 7
unterscheiden, wie schräg die Ziffer steht. Labels kommen nicht vor; die Klasse der Ziffer sieht das Netz nie. Und die
beiden Zahlen sind Koordinaten, also wird jede Ziffer zu einem **Punkt auf einer Karte**. Auch die PCA presst Daten
durch wenige Richtungen, benutzt dafür aber nur gerade Linien. Die Schichten des Autoencoders haben ReLUs, deshalb
darf seine Karte sich krümmen.

Die Daten sind dieselben 600 Ziffern wie in den anderen Ziffern-Modulen. Die ersten 480 trainieren das Netz, die
letzten 120 sind der Testsatz; das Netz hier ist 64 → 32 → 2 → 32 → 64 und wird 150 Epochen mit Adam trainiert
(Lernrate 0,003, Batches zu 32). Es trainiert von selbst, sobald die Seite geladen ist; das dauert ein paar Sekunden
auf deinem Gerät.

Im Modus **Du** bist du der Encoder. Der Decoder ist schon trainiert und fest. Wähl eine Zielziffer und zieh den
Marker über die Karte, bis das Bild des Decoders dem Ziel so nahe kommt, wie du kannst. Die Anzeigetafel vergleicht
deinen Fehler mit dem des trainierten Encoders für diese Ziffer. Drück dann **Besten Code suchen** und lass den
Gradientenabstieg den Code verschieben statt dir.

<Simulation />

Im Modus **Algorithmus** trainiert sich das Netz selbst, und du spielst es ab: Am Anfang ist die Karte ein winziger
Klecks, in dem alle Ziffern übereinanderliegen, und jede Rekonstruktion ist ein Fleck. Nach etwa 30 Epochen haben
sich die Sechsen und die Vieren vom Rest entfernt; am Ende bilden auch die Nullen eine eigene Gruppe, während sich
mehrere andere Klassen noch überlappen, weil zwei Zahlen nicht reichen, um alles zu trennen. Der Testfehler pendelt
sich bei etwa **0,045** ein.

## Was du ablesen kannst

Der Fehler des Autoencoders auf den 120 Testziffern beträgt nach 150 Epochen **0,0448**. Zwei Vergleichswerte: Ein
Modell, das immer die Durchschnittsziffer zeichnet, hat 0,0761, und die PCA mit zwei Komponenten, das Beste, was mit
zwei geraden Richtungen geht, kommt auf 0,0542. Die Krümmung zahlt sich also aus, um etwa 17 %. Der Trainingsfehler
fällt weiter bis 0,0350, doch der Testfehler wird ab etwa Epoche 80 nicht mehr besser (0,0456 in Epoche 80, 0,0448 in
Epoche 150): Von da an lernt das Netz vor allem die Trainingsziffern.

Beide Verfahren sind nicht bei jeder Ziffer gleich gut. Der Autoencoder baut Nullen sehr gut auf (0,026 gegenüber
0,037 bei der PCA) und ist bei der 2 (0,038 gegenüber 0,065) und der 7 (0,033 gegenüber 0,067) deutlich besser. Die
schwerste Klasse für den Autoencoder ist die 4 (0,061, nicht besser als die 0,061 der PCA), gefolgt von 5 (0,058) und
1 (0,056). Zwei Zahlen sind sehr wenig für eine Ziffer, die sich auf so viele Arten schreiben lässt.

**Der Encoder sein.** Bei der ersten Testziffer, einer 8, ergibt der Code des Encoders einen Fehler von 0,0795. Ein
Code, den der Gradientenabstieg von dort aus findet (200 Schritte der Größe 2), ergibt 0,0471. Über alle 120
Testziffern senken die besten Codes den mittleren Fehler von 0,0448 auf 0,0386, und jede einzelne Ziffer wird besser.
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
- Welche Klasse baut der Autoencoder im Balkendiagramm am Ende am besten auf, und wo gleicht er nur die PCA aus?
- Sieh dir die zehn aufgebauten Ziffern in Epoche 150 an. Welche sind eindeutig, und welche sind eher die beste Vermutung des Netzes?

</TryThis>

## Die Formeln

Der Encoder _f_<sub>enc</sub> macht aus den 64 Pixeln _x_ den Code _z_, und der Decoder _f_<sub>dec</sub> macht aus dem
Code ein aufgebautes Bild:

<Formula tex={String.raw`z = f_{\text{enc}}(x) \in \mathbb{R}^2, \qquad \hat{x} = f_{\text{dec}}(z) \in \mathbb{R}^{64}`} />

Beide sind kleine Netze (dichte Schicht, ReLU, dichte Schicht). Das Training minimiert den mittleren quadratischen
Fehler zwischen Bild und Rekonstruktion:

<Formula tex={String.raw`L = \frac{1}{64}\,\lVert x - \hat{x} \rVert^2 = \frac{1}{64}\sum_{j=1}^{64}\bigl(x_j - \hat{x}_j\bigr)^2`} />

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
