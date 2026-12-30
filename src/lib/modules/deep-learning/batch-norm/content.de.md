<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Im Modul **Backpropagation** hast du gesehen, wie ein Gradient schrumpft, wenn er durch Sigmoid-Schichten zurückläuft.
Ein tiefes Sigmoid-Netz hat auf dem Weg nach vorn ein zweites, leiseres Problem. Jede Sigmoid-Funktion drückt ihre
Eingabe in den Bereich von 0 bis 1, also werden die Unterschiede zwischen den Zeilen eines Batches von Schicht zu
Schicht kleiner. Nach wenigen Schichten sieht eine Einheit für jede Zeile des Batches fast denselben Wert: Sie kann
die Zeilen nicht mehr unterscheiden, und die Schichten danach auch nicht. Der Gradient, der die ersten Schichten
erreicht, ist aus demselben Grund winzig.

Die **Batch-Normalisierung** (Batch Normalization) repariert das im Netz selbst. Für jede Einheit schaut sie auf die
Werte, die die Einheit über die Zeilen des aktuellen Batches annimmt, zieht deren Mittelwert ab und teilt durch ihre
Streuung. Danach haben die Werte der Einheit über den Batch wieder Mittelwert 0 und Streuung 1. Dann darf das Netz
wählen, wie viel davon es zurückhaben will: eine Skalierung γ und eine Verschiebung β, die wie alle anderen Gewichte
gelernt werden.

Das Beispiel ist die Wattkarte der letzten beiden Module, mit einem tieferen Netz: sechs versteckte Schichten mit je
16 Sigmoid-Einheiten, trainiert mit einfachem Gradientenabstieg auf Batches von 20 Stellen (drei Updates pro Epoche),
100 Epochen lang.

Im Modus **Du** normalisierst du eine Einheit von Hand. Nimm das Netz ohne Batch-Norm an seinem Start und den ersten
Batch mit 20 Stellen. Wähle eine versteckte Schicht und eine Einheit; in Schicht 3, Einheit 0, liegen die 20 Werte _z_
der Einheit zwischen −0,0136 und 0,0109, eine Streuung von 0,006 (die grauen Ringe sitzen als ein Klumpen auf der
Achse). Die Sigmoid-Funktion macht daraus 20 Ausgaben, die sich um etwa 0,0014 unterscheiden, praktisch eine einzige
Zahl. Wähle die Verschiebung μ̂ und die Streuung σ̂ so, dass x̂ = (z − μ̂) / σ̂ den Mittelwert 0 und die Streuung 1
hat, und sieh dann, was γ und β mit den Werten machen, die in die Sigmoid-Funktion gehen. Dein Ergebnis ist der
mittlere Abstand deines x̂ von der exakten Standardisierung, 0 ist also perfekt. **Exakte Werte zeigen** deckt auf,
was die Batch-Norm rechnet, einschließlich ε. Unter den Diagrammen zeigt der Streifen, wie stark die Werte einer
Einheit über den Batch schwanken, in jeder der sechs Schichten, mit und ohne Batch-Norm.

<Simulation />

Im Modus **Algorithmus** trainieren beide Netze Epoche für Epoche, vom selben Start aus und auf denselben Batches. Nur
eines standardisiert. Neben den Verlustkurven siehst du, wie groß der Gradient in jeder der sieben Dense-Schichten auf
dem ersten Batch ist, in der Epoche, die du gerade ansiehst. Mit dem Epochen-Regler kannst du jede frühere Epoche
ansehen.

<TryThis>

- Bewege im Modus **Du** μ̂ und σ̂, bis die Anzeige für x̂ den Mittelwert 0,000 und eine Streuung von 0,891 zeigt. Warum ist die Streuung nicht 1? Öffne **Exakte Werte zeigen** und sieh dir ε an.
- Setze bei fertigem x̂ γ = 3 und β = 2. Wohin wandert die Wolke der Ausgaben σ(y) auf der Sigmoid-Kurve, und wie vergleicht sich ihre Streuung mit der unnormierten?
- Wechsle zu Schicht 1 und dann zu Schicht 6 und normalisiere wieder eine Einheit. In welcher Schicht ist σ̂ am kleinsten, und warum passt ein Regler, der für Schicht 1 funktioniert, nicht für Schicht 6?
- Vergleiche im Streifen die beiden Linien bei Schicht 6. Wie viel von der ursprünglichen Streuung bleibt ohne Batch-Norm übrig, und wie viel mit?
- Trainiere im Modus **Algorithmus** mit Lernrate 0,3. Wie verändert sich der Verlust ohne Batch-Norm über 100 Epochen, und wie sieht seine Karte bei Epoche 100 aus?
- Schiebe die Epoche zurück auf 0 und dann vorwärts. Welche Schichten des einfachen Netzes bekommen im Gradienten-Diagramm einen Gradienten von weniger als einem Millionstel?
- Trainiere mit den Lernraten 0,1, 0,3 und 1. Wie viele Epochen braucht das Netz mit Batch-Norm, um auf den Trainingsstellen unter einen Verlust von 0,5 zu kommen? Bewegt sich das einfache Netz überhaupt?
- Sieh dir in der Anzeige das gleitende Mittel und die gleitende Varianz bei Epoche 0 und bei Epoche 100 an und vergleiche sie mit den Werten des Batches.

</TryThis>

---

## Was die Zahlen zeigen

In Schicht 3, Einheit 0, macht die Standardisierung der 20 Werte aus einem Klumpen der Breite 0,006 eine Wolke, die den
steilen mittleren Teil der Sigmoid-Kurve ausfüllt: Die Streuung der Ausgaben steigt von 0,0014 auf 0,19, um den Faktor 140. Tust du das für jede Einheit und jede Schicht, bleiben die Zeilen des Batches bis zum Ende unterscheidbar. Der
Streifen zeigt das für alle 16 Einheiten jeder Schicht am Start. Ohne Batch-Norm beträgt die Streuung des Wertes einer
Einheit über den Batch 0,148 in Schicht 1, 0,021 in Schicht 2, 0,004 in Schicht 3, 0,0005 in Schicht 4, 0,00007 in
Schicht 5 und 0,000009 in Schicht 6. Mit Batch-Norm bleibt sie in allen sechs zwischen 0,11 und 0,15. (In der ersten
Schicht sehen beide Netze dieselben Eingaben, daher haben beide dort die Streuung 0,148.)

Der Gradient folgt. Auf dem ersten Batch ist die mittlere Größe von |∂L/∂W| pro Dense-Schicht, von der ersten Schicht bis
zur Ausgabeschicht,

- ohne Batch-Norm: 3,2·10⁻⁷, 1,2·10⁻⁷, 7,5·10⁻⁷, 4,8·10⁻⁶, 3,2·10⁻⁵, 2,8·10⁻⁴ und 5,9·10⁻³;
- mit Batch-Norm: 0,41, 0,050, 0,019, 0,014, 0,011, 0,013 und 0,068.

Der Gradient der ersten Schicht ist mit Batch-Norm rund eine Million Mal größer. Der einfache Gradientenabstieg
multipliziert ihn mit der Lernrate, und ein Millionstel Schritt bringt nichts: Ohne Batch-Norm bleibt der
Trainingsverlust bei Lernrate 0,3 über 100 Epochen bei 0,691 (bei Lernrate 1 bei 0,692), das ist Raten im Verhältnis
50 : 50, und die Karte hat eine einzige Farbe. Nur die letzten Schichten bekommen einen Gradienten nennenswerter
Größe, und sie haben nichts Brauchbares, womit sie arbeiten können: Ihre Eingaben sind für jede Stelle fast gleich.
Dasselbe passiert bei den Lernraten 0,1 und 1 (der Validierungsverlust endet bei 0,703 und 0,714). Mit Batch-Norm
erreicht Lernrate 0,3 nach 10 Epochen einen Trainingsverlust von 0,627, nach 30 von 0,396 und nach 60 von 0,388 und
endet bei einem Validierungsverlust von 0,450, gegen 0,704 ohne. Lernrate 1 ist noch schneller (0,463 nach 10
Epochen), Lernrate 0,1 langsamer (0,674).

Ein zweiter Blick auf das Gradienten-Diagramm zeigt, dass die Wirkung der Batch-Norm nicht nur am Start besteht. Nach
dem Training mit Lernrate 0,3 sind die Gradienten mit Batch-Norm 3,5·10⁻³ in Schicht 1 und 1,6·10⁻² am Ausgang: Sie sind
kleiner, weil der Verlust kleiner ist, aber die erste Schicht liegt nicht mehr um das Millionenfache zurück.

---

## Training und Auswertung sind verschieden

Beim Training nutzt die Batch-Norm Mittelwert und Streuung des Batches selbst, die Ausgabe für eine Stelle hängt also
von den anderen 19 Stellen im selben Batch ab. Das ist eine Stärke (die Statistik ist immer frisch) und zugleich die
Schwachstelle. Wenn du das Netz nach einer einzelnen neuen Stelle fragst, gibt es keinen Batch. Darum führt die
Batch-Norm beim Training für jede Einheit ein **gleitendes Mittel** von Batch-Mittelwert und Batch-Varianz und nimmt
bei der Auswertung stattdessen diese, ganz ohne Abhängigkeit von anderen Zeilen. Die Verlustkurven und die Karten in
diesem Modul nutzen alle den Auswertungsmodus. In der Anzeige des Modus **Algorithmus** kannst du für die gewählte
Einheit die Werte des Batches mit den gleitenden Mitteln vergleichen, die das Netz benutzen wird: Für Schicht 3,
Einheit 0 sind es bei Epoche 100 −0,096 und 0,0217 auf dem Batch und −0,097 und 0,0223 als gleitende Mittel. Ein
gleitendes Mittel hinkt einer Einheit hinterher, die sich noch verändert, ein Grund dafür, dass mit Batch-Norm die
Validierung vom Training abweichen kann.

---

## Die Formeln

Für eine Einheit, mit _z_<sub>i</sub> ihrem Wert in Zeile _i_ eines Batches mit _n_ Zeilen, rechnet die Batch-Norm

<Formula tex={String.raw`\mu_B = \frac{1}{n}\sum_{i=1}^{n} z_i, \qquad \sigma_B^2 = \frac{1}{n}\sum_{i=1}^{n}(z_i - \mu_B)^2`} />

<Formula tex={String.raw`\hat{x}_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}}, \qquad y_i = \gamma\,\hat{x}_i + \beta`} />

wobei ε = 10⁻⁵ die Division absichert (und hier eine Rolle spielt: σ²<sub>B</sub> beträgt im Beispiel 3,9·10⁻⁵, deshalb
endet x̂ mit der Streuung 0,89) und _y_<sub>i</sub> das ist, was in die Sigmoid-Funktion geht. γ und β werden gelernt
und starten bei 1 und 0. Mit γ = √(σ²<sub>B</sub> + ε) und β = μ<sub>B</sub> könnte das Netz die Normalisierung
rückgängig machen, es verliert also keine Freiheit, sondern bekommt nur einen besser erzogenen Startpunkt.

Bei der Auswertung ersetzen gleitende Mittel die Statistik des Batches. Sie werden nach jedem Batch mit dem Momentum
_m_ = 0,1 aktualisiert:

<Formula tex={String.raw`r_\mu \leftarrow (1-m)\,r_\mu + m\,\mu_B, \qquad r_{\sigma^2} \leftarrow (1-m)\,r_{\sigma^2} + m\,\tfrac{n}{n-1}\,\sigma_B^2`} />

(Der Faktor n / (n − 1) macht aus der Varianz des Batches die erwartungstreue Schätzung, so wie PyTorch es tut. Keras nimmt die
Varianz des Batches unverändert, und in Keras ist das `momentum` das Gewicht des alten Wertes, 0,9 statt 0,1; deshalb
weichen die Zahlen der Auswertung leicht ab.)

Die **Feature-Skalierung** macht dasselbe mit den Eingaben, einmal vor dem Training: Mittelwert abziehen, durch die
Streuung teilen. Die Batch-Norm ist diese Idee im Netz, für jede Einheit und jeden Batch neu gerechnet, weil sich
verändert, wie die Eingaben einer Schicht aussehen, während die Schichten davor lernen. Zum verschwindenden Gradienten
schau noch einmal ins Modul **Backpropagation**: Die Batch-Norm ist eines der Gegenmittel, neben anderen
Aktivierungsfunktionen (ReLU) und sorgfältig gewählten Startgewichten.

**Fazit:** In einem tiefen Sigmoid-Netz verschwimmen die Zeilen eines Batches von Schicht zu Schicht, und der Gradient,
der die frühen Schichten erreicht, verschwindet mit ihnen. Die Batch-Norm standardisiert jede Einheit über den Batch
und lässt γ und β zurückgeben, was das Netz braucht; ein Netz, das gar nicht lernte, trainiert dann in wenigen
Epochen. Der Preis: Beim Training hängt die Ausgabe einer Zeile vom Rest ihres Batches ab, und die Auswertung muss
stattdessen gleitende Mittel benutzen.
