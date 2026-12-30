<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Im Kapitel zur Faltung hast du eine Faltung von Hand gemacht: Ein 3×3-Kernel glitt über eine Ziffer und erzeugte eine
Karte, die dort aufleuchtet, wo die Ziffer einen bestimmten Strich hat. Hier sind zwei solche Schichten gestapelt,
und obendrauf sitzt eine kleine dichte Schicht.

- Die **erste Schicht** hat vier Kernel. Jeder schaut auf ein 3×3-Fenster und beantwortet eine Frage, zum Beispiel
  „Ist hier eine senkrechte Kante?“. Vier Kernel ergeben vier Karten mit je 14×14 Werten.
- **Max-Pooling** behält von jedem 2×2-Block den stärksten Wert. Das halbiert die Karten auf 7×7 und macht sie ein
  wenig unempfindlich gegen die Position: Wandert ein Strich um ein Pixel, bleibt der stärkste Wert seines Blocks oft
  derselbe.
- Die **zweite Schicht** hat acht Filter. Jeder schaut auf ein 3×3-Fenster aller vier gepoolten Karten zugleich und
  kann so Kanten zu Teilen von Ziffern verbinden: Eine Kante hier und eine dort ergeben eine Ecke oder einen Bogen.
  Nach dem nächsten Pooling bleiben acht Karten mit 3×3 Werten (7 ist ungerade, die letzte Zeile und Spalte fallen weg).
- Die **dichte Schicht** am Ende sieht nur diese 8 · 3 · 3 = 72 Zahlen und macht daraus zehn Klassenwahrscheinlichkeiten.

Die Daten sind dieselben 600 Ziffern wie vorher, jede ein 14×14-Bild (196 Pixel): Die ersten 480 trainieren das Netz, die letzten 120 sind der Testsatz.
Jeder Lauf besteht aus denselben 20 Epochen Adam (Lernrate 0,01, Batches zu 32) ab demselben zufälligen Start.

Im Modus **Du** entwirfst du die erste Schicht. Die vier Kernel beginnen als Kantendetektoren (senkrecht, waagerecht
und die beiden Diagonalen); ändere beliebige Zahlen, lade eine Vorlage oder mach absichtlich alles kaputt. Drück **Den
Rest trainieren**: Deine vier Kernel bleiben mit Bias 0 fest, während die zweite Faltung und die dichte Schicht um sie
herum lernen. Die Kurven füllen sich live, Epoche für Epoche. Darunter siehst du, was jede Stufe des Netzes aus der
Ziffer auf dem Zeichenfeld macht und welche Testziffern es falsch liest. Vor dem Training zeigt Schicht 1 schon deine
Kernel bei der Arbeit; Schicht 2 hat noch ihren zufälligen Start.

<Simulation />

Im Modus **Algorithmus** ist nichts festgelegt: Die Kernel der ersten Schicht werden wie alle anderen Gewichte gelernt.
Dieser Lauf startet von selbst im Hintergrund, kurz nachdem die Seite geladen ist (er dauert ein paar Sekunden), damit
die Wertung ein Ziel hat, sobald dein eigener Lauf fertig ist. Seine gelernten Kernel sind als kleine Heatmaps
gezeichnet, für die erste und die zweite Schicht, und alle Karten darunter gehören jetzt zum gelernten Netz.

---

## Was die beiden Läufe erreichen

Mit den vier Kantenkerneln erreicht das Netz nach 20 Epochen **89,2 %** auf den Testziffern und einen Test-Loss von
0,296. Das Netz, das alles lernt, erreicht **90,8 %** und einen Test-Loss von 0,394. Bei 120 Testziffern ist eine
Ziffer 0,8 Prozentpunkte, das gelernte Netz liegt also zwei Ziffern vorn: Von Hand gebaute Kantenkernel halten mit.
Aber sieh dir den Loss an, er erzählt etwas anderes. Das Kantennetz passt die Trainingsziffern besser an
(Trainings-Loss 0,033 gegenüber 0,077) und ist auch von den Testziffern weniger überrascht. Das gelernte Netz darf
seine Kernel selbst finden, und mit nur 480 Trainingsziffern nutzt es diese Freiheit, um sie zu genau anzupassen: Sein
Test-Loss ist um Epoche 9 am niedrigsten (0,30) und steigt dann wieder, während sein Trainings-Loss weiter fällt. Die
Genauigkeit zählt nur Treffer; der Loss bestraft auch, sich sicher und falsch zu sein.

Einige andere erste Schichten nach denselben 20 Epochen: vier Weichzeichner (alle Kernel gleich einem 3×3-Mittelwert)
87,5 %, vier Identitätskernel (das Netz sieht die rohen Pixel) 80,8 %, eine senkrechte Kante viermal wiederholt
84,2 %, eine senkrechte Kante, eine waagerechte Kante, ein Weichzeichner und ein Zentrum-Umfeld-Kernel 90,8 %. Vier
verschiedene Kernel schlagen einen viermal wiederholten (das ergibt vier identische Karten, ist also eigentlich nur
ein Filter). Und vier Nullkernel ergeben **6,7 %**, also Raten: Jede Karte ist 0, jede Schicht nach der ersten sieht
deshalb nichts, und der Loss bleibt bei 2,32, das ist ln 10, der Loss, wenn jede Ziffer dieselbe Wahrscheinlichkeit
bekommt.

Dein Netz startet außerdem schneller: Nach Epoche 4 liegt das Kantennetz bei 85,8 %, das gelernte bei 83,3 %, und nach
Epoche 2 sind es 79,2 % gegen 65,8 %. Das gelernte Netz braucht ein paar Epochen, um seine Kernel zu finden; bei
Epoche 5 überholt es (90,0 % gegen 87,5 %) und liegt bei der Genauigkeit meist vorn oder gleichauf, während sein
Test-Loss ab Epoche 10 der höhere ist.

Die erste Schicht sind nur 40 der 1066 Parameter, und sie bestimmt, was der Rest überhaupt je zu sehen bekommt.

<TryThis>

- Setz alle vier Kernel auf **Null** und trainiere. Wie sehen die Merkmalskarten aus, und warum kann der Rest des Netzes nichts lernen?
- Setz alle vier auf **Weichzeichnen** und trainiere, dann gib jedem Filter eine andere Kantenvorlage. Welcher Loss ist bei Epoche 20 niedriger?
- Entwirf einen eigenen Kernel, zum Beispiel „helle Mitte mit dunklem Ring“, und ersetze damit einen Filter. Bewegt sich die Wertung?
- Vergleiche im Modus **Algorithmus** die gelernten Kernel der Schicht 1 mit den Kantenvorlagen. Sieht einer wie eine Kante aus (eine Zeile oder Spalte mit gleichem Vorzeichen), oder sehen sie nach etwas anderem aus?
- Zeichne eine Ziffer und drück dann **Ein Pixel nach rechts schieben**. Welche Karten ändern sich stark, welche weniger? Die gepoolten Zeilen sollten sich weniger ändern als die in voller Größe. (Gemittelt über die 120 Testziffern ändert die Verschiebung die ReLU-Karten der ersten Schicht beim Kantennetz um 93 % ihrer Größe und die gepoolten Karten um 54 %; beim gelernten Netz sind es 51 % und 35 %.)
- Sieh dir die falsch gelesenen Testziffern des gelernten Netzes und deines Netzes an. Sind es dieselben Ziffern?
- Lies die Genauigkeitskurven beider Läufe ab. Welcher liegt nach 5 Epochen vorn, welcher nach 20?

</TryThis>

---

## Die Formeln

Eine Faltungsschicht mit Eingabekarten _a_<sub>c</sub> und je einem 3×3-Kernel _K_<sub>o,c</sub> für jedes Paar aus
Ausgabefilter _o_ und Eingabekarte _c_ berechnet für jede Position (_y_, _x_) (außerhalb des Bildes ist die Eingabe 0):

<Formula tex={String.raw`z_o(y,x) = b_o + \sum_{c}\sum_{u=0}^{2}\sum_{v=0}^{2} K_{o,c,u,v}\; a_c(y+u-1,\;x+v-1)`} />

danach folgt die ReLU, max(0, _z_). Das ist eine Kreuzkorrelation (der Kernel wird nicht gespiegelt), wie in jeder
CNN-Bibliothek. **Max-Pooling** behält pro Karte den größten Wert jedes 2×2-Blocks:

<Formula tex={String.raw`p_c(i,j) = \max_{u,v\in\{0,1\}} a_c(2i+u,\;2j+v)`} />

In der Backpropagation fließt der Gradient nur zu der Position, die das Maximum hatte; die anderen drei bekommen keinen.

**Parameter zählen.** Die Gewichte eines Kernels werden an allen Positionen geteilt, deshalb bleibt die Zahl klein:

<Formula tex={String.raw`\underbrace{4\cdot(1\cdot 9)+4}_{40}\;+\;\underbrace{8\cdot(4\cdot 9)+8}_{296}\;+\;\underbrace{72\cdot 10+10}_{730}\;=\;1066`} />

Das Netz mit einer versteckten Schicht aus dem vorigen Ziffern-Modul (32 versteckte Neuronen) hat
196 · 32 + 32 + 32 · 10 + 10 = 6634 Parameter, mehr als sechsmal so viele, und es liest jedes Pixel mit einem eigenen
Gewicht. Das CNN verwendet dieselben wenigen Gewichte überall wieder, deshalb kann es so viel kleiner sein.

**Fazit:** Eine Faltungsschicht stellt an jeder Position dieselbe Frage, das Pooling macht die Antworten ein wenig
unabhängig davon, wo genau sie gefunden wurden, und eine zweite Schicht verbindet sie zu größeren Teilen. Die erste
Schicht kannst du von Hand entwerfen, und es funktioniert: Vier Kantenkernel liegen höchstens zwei Testziffern hinter
einem Netz, das jede Schicht lernt, und bei wenig Daten generalisieren sie sogar etwas ruhiger.

<MnistCredit />
