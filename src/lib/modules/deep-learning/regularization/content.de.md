<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Das letzte Modul hat ein überanpassendes Netz gestoppt, indem es den Validierungsverlust beobachtet hat. Das
funktioniert, wirft aber alles weg, was das Netz nach dem Stopp noch lernt. Die Alternative ist, das Auswendiglernen
zu erschweren, sodass du die volle Zahl der Epochen trainieren kannst und trotzdem ein Netz bekommst, das
verallgemeinert.

Das Netz ist hier etwas größer (zwei versteckte Schichten mit je 32 Einheiten) und lernt etwas schneller. Nach 300
Epochen auf den 60 Wattstellen, ganz ohne Hilfe, erreicht es einen Trainingsverlust von 0,20. Sein Validierungsverlust,
der in Epoche 17 noch bei 0,449 lag, ist aber auf 1,02 gestiegen. Es hat das Rauschen gelernt: eine Grenze, die sich um
jede einzelne Stelle windet, und Logits, die so groß sind, dass jeder falsche Tipp mit großer Sicherheit abgegeben
wird.

Zwei Ideen machen das schwerer:

- **Weight Decay** (Gewichtsabnahme) bestraft große Gewichte. Eine Grenze, die um einzelne Stellen ausschert, braucht
  große Gewichte, also zieht die Strafe das Netz zu glatteren, kleineren Lösungen.
- **Dropout** schaltet in jedem Trainingsschritt einen zufälligen Anteil _p_ der versteckten Einheiten ab. Keine
  Einheit kann sich darauf verlassen, dass eine bestimmte andere da ist, also muss das Netz sein Wissen auf viele
  Einheiten verteilen, statt eine empfindliche Kette zu bauen, die das Rauschen trifft.

Wähle im Modus **Du** einen Weight Decay λ und eine Dropout-Rate _p_ (insgesamt 20 Kombinationen) und drück
**Trainieren**. Nichts stoppt den Lauf: Er geht immer über 300 Epochen, und deine Punktzahl ist der Validierungsverlust
am Ende. Unter den Diagrammen zeigt **Wer ist abgeschaltet**, welche der 32 + 32 versteckten Einheiten das Dropout im
letzten Update entfernt hat (hohle Punkte), und die Anzeige verrät, wie groß die Gewichte sind. Zieh am Schieberegler,
um dir eine frühere Epoche anzusehen, auch auf der Karte.

<Simulation />

Im Modus **Algorithmus** probiert eine Rastersuche alle 20 Paare aus λ und _p_ aus, trainiert jedes 300 Epochen lang
und wählt das Paar mit dem niedrigsten Validierungsverlust am Ende. Sie läuft in einem Hintergrund-Thread, du kannst
also zusehen, wie sich die Heatmap füllt, während die Seite bedienbar bleibt. Drück auf eine Zelle, um Kurven und Karte
dieses Laufs anzusehen.

<TryThis>

- Trainiere mit λ = 0 und _p_ = 0. Wo ist der Validierungsverlust am niedrigsten, und wie hoch ist er in Epoche 300? Sieh dir die Karte bei beiden Epochen an.
- Lass λ = 0 und erhöhe _p_ auf 0,6. Wohin wandert der niedrigste Validierungsverlust, und endet er trotzdem hoch?
- Lass _p_ = 0 und probiere jedes λ. Was passiert mit dem Abstand zwischen der gestrichelten und der durchgezogenen Kurve, und mit Σ W² in der Anzeige?
- Stelle λ = 0,1 ein. Welche Kurven liegen jetzt zu hoch, und wie sieht die Karte aus? Probiere dazu _p_ = 0,6.
- Vergleiche λ = 0,03 mit _p_ = 0 und mit _p_ = 0,2. Siehst du einen Unterschied im Endergebnis oder nur in der Form der Kurven?
- Zieh bei _p_ größer als 0 durch die Epochen. Wie viele Einheiten sind abgeschaltet, und wechselt die Auswahl von Epoche zu Epoche?
- Lies im Modus **Algorithmus** die Heatmap entlang einer Zeile und einer Spalte. Welcher der beiden Regler ändert den Validierungsverlust am Ende stärker?

</TryThis>

---

## Was das Raster zeigt

Die Heatmap im Modus **Algorithmus** enthält alle 20 Ergebnisse: den Validierungsverlust nach Epoche 300, darunter den Trainingsverlust.

Lies es Zeile für Zeile. **Ohne Weight Decay** bringt Dropout allein für den Verlust am Ende wenig. Es verzögert die
Überanpassung: Der niedrigste Validierungsverlust wandert von Epoche 17 (ohne Dropout) zu Epoche 47 (mit _p_ = 0,6).
Aber nichts hindert die Gewichte daran zu wachsen, also steigt der Validierungsverlust trotzdem und endet bei 0,87
oder schlechter. (Mit _p_ = 0,2 endet er sogar höher als ohne Dropout, bei 1,34: Dropout ist auch Rauschen, und bei
wenigen Stellen ist es nicht immer freundlich.)

**Weight Decay** leistet die Hauptarbeit. Σ W², die Summe der quadrierten Gewichte, fällt von 155 ohne auf 7,8 bei
λ = 0,03, und der Validierungsverlust fällt mit, von 1,02 auf 0,45. Der Trainingsverlust steigt von 0,20 auf 0,36: Das
Netz kann die Trainingsstellen nicht mehr auswendig lernen, und genau das ist der Sinn. Der Abstand zwischen beiden
schrumpft von 0,82 auf 0,09.

Zu viel ist so schlecht wie zu wenig. Bei λ = 0,1 bleibt schon der Trainingsverlust bei 0,46: Das Netz **unterpasst**.
Kommt Dropout 0,6 dazu, werden die Gewichte ganz auf null gezogen, der Verlust liegt bei 0,693 (Raten 50 : 50) und die
Validierungsgenauigkeit bei 44 %.

**Zusammen** liefern λ = 0,03 und _p_ = 0,2 den niedrigsten Validierungsverlust am Ende, 0,439, und die Gewichte sind so
klein, dass es kaum eine Rolle spielt, wann du stoppst: Der niedrigste Wert aller Epochen ist 0,435, in Epoche 254. Das
ist ungefähr das, was frühes Stoppen im letzten Modul erreicht hat (0,445, mit einem etwas kleineren Netz), nur ohne
dass jemand die Kurve beobachten muss. Nimm kleine Unterschiede zwischen den Zellen mit Vorsicht: 200
Validierungsstellen sind wenig, und du hast die beste von 20 Zellen auf ihnen gewählt, deshalb ist 0,439 als Schätzung
für neue Daten etwas zu optimistisch.

---

## Die Formeln

**Weight Decay** fügt dem Verlust eine Strafe hinzu. Mit _L_ als Verlust auf den Trainingsdaten und λ als Stärke:

<Formula tex={String.raw`L_{\text{pen}}(w) = L(w) + \tfrac{1}{2}\,\lambda \sum_j w_j^{2}`} />

Ihr Gradient ist λ _w_, also wird ein Gradientenschritt mit Lernrate η zu

<Formula tex={String.raw`w \leftarrow w - \eta\left(\frac{\partial L}{\partial w} + \lambda w\right) = (1-\eta\lambda)\,w - \eta\,\frac{\partial L}{\partial w}`} />

In jedem Schritt wird jedes Gewicht zuerst um den Faktor 1 − ηλ verkleinert („gedämpft“) und dann der übliche Schritt
gemacht. Ein Gewicht bleibt nur groß, wenn die Daten es dauernd dorthin schieben. (Adam skaliert den Gradienten, bevor
es ihn benutzt, deshalb ist die Verkleinerung dort nicht genau dieser Faktor, die Strafe aber dieselbe.) Die App
bestraft die Gewichte der Dense-Schichten, nicht die Biases.

**Dropout** multipliziert die Ausgabe _h_ einer versteckten Schicht in jedem Trainingsschritt mit einer zufälligen Maske:

<Formula tex={String.raw`\tilde h = \frac{m \odot h}{1-p}, \qquad m_i \sim \text{Bernoulli}(1-p)`} />

Jedes _m_<sub>i</sub> ist mit Wahrscheinlichkeit 1 − _p_ gleich 1 (Einheit bleibt) und sonst 0 (Einheit ist aus). Die
Division durch 1 − _p_ hält die mittlere Größe des Signals gleich („Inverted Dropout“). Bei der Auswertung gibt es keine
Maske: Das volle Netz wird benutzt, deshalb sind die Kurven in der App und die Punktzahlen ohne Dropout berechnet.

Weight Decay ist die Strafe, der du bei der **Ridge-Regression** begegnet bist, hier auf den Gewichten eines Netzes statt
auf den Koeffizienten einer Geraden, und an beiden Stellen tauscht sie ein wenig Anpassung an die Trainingsdaten gegen
kleinere Gewichte und ein ruhigeres Modell. Sie erreicht auch, was frühes Stoppen auf anderem Weg erreicht: Frühes
Stoppen hält die Gewichte davon ab, sich weit von ihrem kleinen Start zu entfernen, indem es anhält, Weight Decay, indem
es sie zurückzieht. Beides lässt sich gut kombinieren.

**Fazit:** Ein Netz, das auswendig lernen kann, lernt auswendig. Weight Decay hält seine Gewichte und damit seine Grenze
klein und glatt; Dropout hindert Einheiten daran, sich aufeinander zu verlassen. Zusammen eingesetzt und an einer
Validierungsmenge eingestellt, erlauben sie dir, eine feste Zahl von Epochen zu trainieren, ohne die Validierungskurve zu
beobachten.
