<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine handgeschriebene Ziffer, mit 14×14 Pixeln eingescannt, sind nur **196 Zahlen** zwischen 0 (weiß) und 16 (schwarz).
Ein Netz mit einer versteckten Schicht macht aus diesen 196 Zahlen ein paar **versteckte Merkmale** und daraus zehn
**Klassenwahrscheinlichkeiten**, eine pro Ziffer, die sich zu 1 addieren (ein Softmax). Jedes versteckte Neuron hat 196
Eingangsgewichte, eines pro Pixel. Zeichnest du sie als 14×14-Bild, siehst du, wonach das Neuron sucht: Pixel mit
positivem Gewicht regen es an, Pixel mit negativem Gewicht hemmen es.

Die Daten sind 600 Ziffern aus MNIST, der klassischen Sammlung handgeschriebener Ziffern, verkleinert von 28×28 auf
14×14 Pixel, je 60 pro Sorte. Die **ersten 480 sind der Trainingssatz**, von dem das Netz lernt; die
**letzten 120 sind der Testsatz**, den es beim Training nie zu sehen bekommt. Seine Genauigkeit dort verrät dir, wie gut
es wirklich lesen gelernt hat.

Im Modus **Du** entscheidest du, wie trainiert wird: wie viele versteckte Neuronen, welcher Optimierer, wie groß der
Schritt ist (Lernrate), wie viele Ziffern pro Update (Batchgröße), wie viele Durchläufe über die Daten (Epochen), wie
stark große Gewichte bestraft werden (α) und der Seed des zufälligen Starts. Drück **Trainieren** und sieh zu, wie es
live lernt, eine Epoche nach der anderen: Der Loss sinkt, die Genauigkeit auf den Trainingsziffern steigt, und die
Genauigkeit auf den Testziffern zeigt, ob sich das überträgt. Darunter sind die versteckten Neuronen als
Gewichtsbilder gezeichnet (am Anfang reines Rauschen), du kannst eine Ziffer aufs Feld malen und die zehn
Wahrscheinlichkeiten sehen, und ein Streifen zeigt die Testziffern, die das Netz falsch liest. Dein Ergebnis ist die
**Testgenauigkeit** (höher ist besser).

<Simulation />

Wechsle zu **Algorithmus** für das Referenz-Setup: 32 versteckte ReLU-Neuronen, Adam mit Lernrate 0,01, Batches zu 32, 40
Epochen und eine starke Strafe auf große Gewichte, α = 1. Es kommt auf 89,2 % bei den Testziffern. Das ist ein Seed;
von vier anderen Seeds landen drei bei denselben 89,2 % und einer vier Punkte tiefer, und diese Streuung gehört zur Lektion. Spiel den Lauf Epoche für Epoche ab und sieh zu, wie die
Gewichtsbilder aus Rauschen zu Strichen und Bögen werden. Alle Batches folgen einer festen Reihenfolge (die Ziffern
sind schon gemischt), deshalb reproduziert der Python-Code unten den Lauf exakt.

<TryThis>

- Trainiere mit **4 versteckten Neuronen**. Welche Ziffern zeigt der Streifen mit den falschen Testziffern am häufigsten? Vier Merkmale reichen kaum, um zehn Ziffern zu unterscheiden; such nach Paaren, die die meisten Striche teilen.
- Vergleiche die Batchgröße **480 (alle)** mit **32** bei gleich vielen Epochen. Beim vollen Batch gibt es ein Update pro Epoche, bei Batch 32 fünfzehn. Welche Loss-Kurve fällt pro Epoche schneller?
- Stell die Lernrate mit Adam auf **1**. Was machen die Kurven, und was sagt das Netz für jede Ziffer vorher?
- Zeichne eine **7** und radiere sie Stück für Stück weg, bis das Netz eine **1** liest. Wie viel von der Ziffer musstest du entfernen?
- Drück **Trainieren** und vergleiche die versteckten Neuronen vor und nach dem Training: Der Start ist zufälliges Rauschen, das Ende hat Struktur. Sieht jedes Neuron am Ende wie eine Ziffer aus?
- Trainiere mit α = **10⁻⁴** und dann mit α = **1** und vergleiche die Gewichtsbilder. Bei 196 Gewichten pro Neuron und nur 480 Trainingsziffern lässt eine schwache Strafe viel vom Startrauschen stehen: Welche Bilder sehen nach Strichen aus, und welches Netz liest die Testziffern besser?
- Vergleiche **16** und **32** versteckte Neuronen mit denselben Einstellungen. Die Trainingsgenauigkeit erreicht in beiden Fällen 100 %: Kümmert das die Testgenauigkeit?
- Stell den Optimierer auf **SGD** und trainiere mit Lernrate 0,1. Wie viele Epochen braucht er mehr als Adam?
- Wechsle zum Beispiel **Verschobene Testziffern** und lass den **Algorithmus** laufen. Lade ein paar falsch gelesene Testziffern aufs Zeichenfeld: Hättest du Mühe, sie zu lesen?
- Trainiere im verschobenen Beispiel dein eigenes Netz mit **+ verschobene Kopien (2400)**, erst mit 16 versteckten Neuronen, dann mit 32. Wie nah kommst du an die Genauigkeit auf den Ziffern wie gescannt?
- Stell im verschobenen Beispiel **4 versteckte Neuronen** ein, mit und ohne die verschobenen Kopien. Was gewinnen die Kopien bei den verschobenen Ziffern, und was kosten sie bei den Ziffern wie gescannt?

</TryThis>

---

## Verschobene Ziffern

Wechsle zum Beispiel **Verschobene Testziffern**. Das Netz ist dasselbe, ebenso seine 480 Trainingsziffern; nur die 120
Testziffern sind um einen Pixel gerutscht, abwechselnd nach rechts, links, unten und oben. Für dich sind es dieselben
Ziffern. Das Referenznetz liest 89,2 % davon wie gescannt, nach der Verschiebung aber nur noch **59,2 %**. Dein
Standard-Setup schlägt sich nicht besser: 84,2 % vorher, 55,8 % danach.

Der Grund steckt in den Gewichtsbildern. Jedes versteckte Neuron hat ein Gewicht pro Pixelposition. Rutscht ein Strich
um einen Pixel, landet er auf anderen Gewichten, von denen manche das Neuron hemmen statt es anzuregen. Nichts im Netz
weiß, dass benachbarte Pixel zusammengehören: Es würde genauso gut aus Pixeln in einer festen, durcheinandergewürfelten
Reihenfolge lernen.

Im Modus **Du** kannst du in diesem Beispiel etwas dagegen tun. Wähl **+ verschobene Kopien (2400)**, dann trainiert das
Netz mit jeder Trainingsziffer plus vier Kopien, die um einen Pixel nach rechts, links, unten und oben verschoben sind.
Eine Kopie trägt das Label des Originals. Das heißt **Datenaugmentation**: Du zeigst dem Modell die Änderungen, die keine
Rolle spielen sollen. Mit 16 versteckten Neuronen und 30 Epochen steigen die verschobenen Testziffern von 55,8 % auf
79,2 %, mit 32 Neuronen auf 82,5 %. Die Unempfindlichkeit gegen Verschiebungen hat ihren Preis: Das Netz muss jedes
Muster an fünf Stellen lernen, braucht also mehr Neuronen, und jede Epoche ist fünfmal so viel Arbeit. Das nächste
Modul, **Faltung von Hand**, baut dieselbe Idee stattdessen ins Netz ein: Ein kleiner Kern gleitet über das ganze Bild, und ein
Strich wird gefunden, wo auch immer er liegt.

---

## Das Netz

Die versteckte Schicht macht mit einer ReLU aus dem Pixelvektor **x** (Werte auf 0–1 skaliert) 16, 32 oder so viele
Merkmale. Die Ausgabeschicht macht daraus einen Wert pro Ziffer, und der Softmax macht aus den Werten
Wahrscheinlichkeiten:

<Formula tex={String.raw`\mathbf{h} = \mathrm{ReLU}\!\left(W_1^{\top}\mathbf{x} + \mathbf{b}_1\right), \qquad \mathbf{p} = \mathrm{softmax}\!\left(W_2^{\top}\mathbf{h} + \mathbf{b}_2\right)`} />

<Formula tex={String.raw`\mathrm{softmax}(\mathbf{z})_k = \frac{e^{z_k}}{\sum_{j=1}^{10} e^{z_j}}`} />

Das Training minimiert die **Kreuzentropie**: Schreibt man die richtige Ziffer als One-Hot-Vektor **t** (eine 1 für die
richtige Klasse, sonst 0), kostet jede Ziffer −log der Wahrscheinlichkeit, die der richtigen Klasse gegeben wurde,
gemittelt über den Trainingssatz. Die Strafe α · Σ w² hält die Gewichte klein.

<Formula tex={String.raw`\text{Loss} = -\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{10} t_{ik}\,\log p_{ik}`} />

**Fazit:** Eine versteckte Schicht lernt ihre Merkmale selbst aus rohen Pixeln, und die Gewichtsbilder zeigen sie. Was du
wählst (Größe, Lernrate, Batchgröße, Epochen), entscheidet, wie gut das klappt, und nur die Testziffern, mit denen das
Netz nie trainiert hat, sagen dir die Wahrheit. Diese Merkmale hängen an Pixelpositionen: Eine um einen Pixel
verschobene Ziffer kann das Netz täuschen, außer die Trainingsdaten zeigen ihm solche Verschiebungen.

<MnistCredit />
