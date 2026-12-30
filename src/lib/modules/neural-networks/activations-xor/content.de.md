<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein Treppenhaus hat unten einen Lichtschalter und oben einen. Schaltest du einen davon um, wechselt das Licht, es ist
also an, wenn **genau ein** Schalter oben steht. Trägst du die vier Fälle auf, den unteren Schalter auf der x-Achse und
den oberen auf der y-Achse, liegen die beiden "An"-Punkte auf der einen Diagonalen und die beiden "Aus"-Punkte auf der
anderen. Keine einzelne Gerade trennt sie. Das ist das **XOR**-Problem, und es ist das kleinste Beispiel dafür, warum
ein Neuron nicht reicht.

Ein einzelnes Neuron bildet eine gewichtete Summe seiner Eingaben und macht daraus eine Wahrscheinlichkeit. Wo die Summe
null ist, zieht es eine gerade Linie. Eine **versteckte Schicht** gibt dem Netz mehr Linien: Zwei versteckte Neuronen
ziehen zwei, und das Ausgabeneuron kombiniert sie, zum Beispiel als "über der ersten Linie **und** unter der zweiten".
Das Bild des ganzen Netzes ist dann ein Streifen zwischen zwei Linien, genau die Form, die XOR braucht.

Dabei gibt es einen Haken: Die Ausgabe jedes Neurons läuft durch eine **Aktivierungsfunktion**, einen Knick auf seiner
gewichteten Summe, und dieser Knick macht die Kombination erst nützlich. Ohne ihn (die Identität) addiert die zweite
Schicht nur Summen von Summen, und ein Stapel linearer Schichten fällt zu einer einzigen linearen Schicht zusammen,
also wieder zu einer Geraden.

Im Modus **Du** stellst du alle neun Parameter eines 2-2-1-Netzes selbst ein: vier Gewichte und zwei Biases für die
versteckten Neuronen, zwei Gewichte und einen Bias für das Ausgabeneuron. Das linke Diagramm zeigt die Schalter mit der
Entscheidungsregion des ganzen Netzes und der Linie, an der jedes versteckte Neuron die Seite wechselt. Das rechte
Diagramm zeigt dieselben vier Punkte **nach** der versteckten Schicht, bei (h₁, h₂), zusammen mit der Linie des
Ausgabeneurons. Das ist die entscheidende Ansicht: Punkte, die im Schalterraum keine Linie trennt, können trennbar
werden, sobald die versteckte Schicht sie verschoben hat. Darunter verfolgt das Netzdiagramm eine Eingabe durch alle
Neuronen. Bewertet wird mit dem **Log-Loss** (kleiner ist besser) und der Zahl der Punkte auf der richtigen Seite.

<Simulation />

Wechsle zu **Algorithmus**. Er trainiert _dein_ Netz mit der gewählten Aktivierung: im Vollbatch, also mit allen vier
Punkten auf einmal, mit Adam oder mit einfachem Gradientenabstieg. Entscheidungsregion, beide Linien und der versteckte
Raum folgen jeder Epoche, und die Verlustkurve zeigt, wohin das Training läuft. Startest du mit Gewichten, die nicht
funktionieren können, siehst du, warum: Mit der Stufenfunktion kommt kein Gradient in der versteckten Schicht an. Ohne
Aktivierung schafft das Netz nicht mehr als konstant 50 %. Und sind beide versteckten Neuronen identisch, bleiben sie
es.

<TryThis>

- Wähle **Stufe** und finde von Hand Gewichte, die XOR lösen. Tipp: h₁ soll "mindestens ein Schalter oben" bedeuten (wie ODER), h₂ "beide oben" (wie UND), und die Ausgabe soll an sein, wenn h₁ an und h₂ aus ist. Die Werte dürfen groß sein: Eine Stufe ist am schärfsten, wenn es die Gewichte sind.
- Wähle **Keine**. Versuche, alle vier Punkte richtig zu bekommen, und sieh dir dann die Entscheidungsregion an. Welche Form hat sie immer, und wie niedrig kann der Log-Loss werden?
- Wähle **tanh**, wechsle zu **Algorithmus** und drück den Knopf. Sieh zu, wie sich die Linien im linken Diagramm bewegen und die vier Punkte im rechten verschieben, bis eine Linie sie trennt.
- Drück **Alle Gewichte auf 0** und lass den Algorithmus laufen. Der Loss bleibt bei ln 2 ≈ 0,693. Beide versteckten Neuronen sind identisch, und der Gradient ist genau null. Setze nun die beiden Eingangsgewichte von h₁ auf 0,5, die von h₂ auf −0,5 und beide Ausgangsgewichte auf 0,5 und starte erneut.
- Vergleiche **tanh** und **ReLU** vom selben Start aus, mit Adam. Welche Verlustkurve fällt zuerst, und bleibt eine davon hängen?
- Nimm statt Adam den **Gradientenabstieg** mit der Sigmoid-Aktivierung. Wie viele Epochen braucht er im Vergleich zu Adam mit der Standard-Lernrate?
- Wähle im Modus Algorithmus **Stufe** und beobachte das Netzdiagramm: Welche Gewichte bewegen sich, welche nicht?
- Wechsle das Beispiel zu **Rasensprenger (Kreis)** und stell 3 versteckte Neuronen ein. Zieh die drei Linien zu einem Dreieck um den Kreis. Wie viele Trainingssensoren bekommst du richtig, und wie viele neue?
- Probier 4, 5 und 6 Neuronen von Hand. Wechsle dann zu **Algorithmus** und vergleiche sein Ergebnis auf den Trainingssensoren und auf den neuen mit deinem.
- Geh mit 3 Neuronen die Zufallsstarts durch, erst mit **tanh**, dann mit **ReLU**. Welche Starts bleiben hängen, und welche Form bleibt dann im Rasen-Diagramm übrig?

</TryThis>

---

## Wie viele versteckte Neuronen? Ein Kreis auf dem Rasen

Wechsle das Beispiel zu **Rasensprenger (Kreis)**. Ein Rasensprenger in der Mitte eines Rasens von 10 × 10 m bewässert
einen Kreis mit 3,5 m Radius, und 100 Bodensensoren an zufälligen Stellen melden nass oder trocken. Jedes versteckte
Neuron zieht weiterhin eine Gerade, die Frage ist also, wie viele Geraden es braucht, um einen Kreis einzuzäunen.

Im Modus **Du** ist jedes versteckte Neuron eine Linie durch zwei Griffe. Der Pfeil zeigt auf die Seite, die das
Neuron nass nennt. Deine Neuronen sind steile Sigmoiden, und dein Ausgabeneuron ist ein UND: Es sagt nur dort nass, wo
alle Neuronen es tun.

<Formula tex={String.raw`h_j = \sigma\bigl(4\,\mathbf{n}_j^{\top}(\mathbf{x} - \mathbf{a}_j)\bigr), \qquad \hat{y} = \sigma\Bigl(8 \Bigl(\sum_{j=1}^{k} h_j - \bigl(k - \tfrac12\bigr)\Bigr)\Bigr)`} />

Dabei ist aⱼ der erste Griff und nⱼ der Einheitsvektor senkrecht zur Linie, der zur nassen Seite zeigt. Ein Neuron
kann nur eine Seite einer Linie nass nennen: bestenfalls 70 der 100 Sensoren. Zwei Neuronen ergeben ein Band, an beiden
Enden offen (84). Drei sind die wenigsten, die eine Region ringsum schließen, ein Dreieck mit runden Ecken (92). Mit
vier Linien passt ein Quadrat schon gut um den Kreis (98), und ein Sechseck um den Kreis bekommt alle 100 und 199 von
200 neuen Sensoren richtig.

Der Modus **Algorithmus** trainiert k versteckte Neuronen von einem Zufallsstart aus: im Vollbatch, mit Adam und
Lernrate 0,1, über 500 Epochen. Das rechte Diagramm sammelt die Genauigkeit für 1 bis 6 Neuronen und je sechs
Zufallsstarts. Es zeigt dieselben Stufen: 56–67 % mit einem Neuron, 82–85 % mit zwei und ab drei Neuronen fast jeden
Trainingssensor richtig. Zwei Dinge lohnen einen Blick. Manche Starts bleiben hängen: Mit 3 tanh-Neuronen endet Start 6
als Band bei 84 %, und ReLU-Neuronen können absterben, das heißt, sie sind für jeden Sensor aus, und nichts fließt mehr
durch sie hindurch. Und auf den neuen Sensoren bleibt der Algorithmus bei 82–94 %, unter deinem Sechseck. Er kennt
nur die 100 Sensoren und legt die Grenze zwischen ihnen dorthin, wo der Loss niedrig genug ist. Du weißt, dass der
Sprenger einen Kreis bewässert.

---

## Das Netz und seine Aktivierungen

Die versteckte Schicht wendet auf jeden Eingabevektor x eine gewichtete Summe und eine Aktivierung f an. Das
Ausgabeneuron tut dasselbe mit dem Sigmoid σ, sein Ergebnis ist also eine Wahrscheinlichkeit:

<Formula tex={String.raw`\mathbf{h} = f\!\left(W_1^{\top}\mathbf{x} + \mathbf{b}_1\right), \qquad \hat{y} = \sigma\!\left(\mathbf{w}_2^{\top}\mathbf{h} + b_2\right)`} />

Zur Wahl stehen diese Aktivierungen:

<Formula tex={String.raw`\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}, \qquad \mathrm{ReLU}(z) = \max(0, z), \qquad \mathrm{Stufe}(z) = \begin{cases} 1 & z > 0 \\ 0 & z \le 0 \end{cases}`} />

Das Sigmoid drückt Werte nach (0, 1), tanh nach (−1, 1), und ReLU kappt alles unter null. Die Stufe springt, ihre
Steigung ist also überall 0, außer am Sprung, und die Backpropagation, die mit der Steigung multipliziert, gibt nichts
zurück. Das Training minimiert den **Log-Loss** über die vier Punkte:

<Formula tex={String.raw`\text{Log-Loss} = -\frac{1}{4}\sum_{i=1}^{4} \Bigl[\, y_i \log \hat{y}_i + (1 - y_i) \log (1 - \hat{y}_i) \Bigr]`} />

**Fazit:** Versteckte Schichten und eine nichtlineare Aktivierung lassen ein Netz seine Entscheidungsgrenze biegen und
lösen, was keine einzelne Gerade kann. Die Stufenfunktion funktioniert von Hand, aber nicht für den Gradientenabstieg,
weil sie keine Steigung hat, der er folgen könnte. Deshalb nutzen Netze glatte Knicke wie Sigmoid und tanh oder ReLU,
das überall eine Steigung hat, wo es eingeschaltet ist.
