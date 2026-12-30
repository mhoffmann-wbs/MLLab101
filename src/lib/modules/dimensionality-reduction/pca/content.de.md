<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import Reconstruction from './Reconstruction.svelte';
	import Pca3D from './Pca3D.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Große Menschen haben meist auch eine große Armspannweite. Körpergröße und Armspannweite gehen zusammen, deshalb
unterscheiden sich zwei Menschen vor allem in einem: ihrer **Gesamtgröße**. Die **Hauptkomponentenanalyse** (PCA, von
_principal component analysis_) findet solche Richtungen automatisch. Sie sucht die Richtung, in der die Daten am
stärksten streuen, dann die nächste im rechten Winkel dazu und so weiter. Diese Richtungen heißen
**Hauptkomponenten**. Behältst du nur die ersten wenigen, komprimierst du die Daten und verlierst kaum etwas.

Beide Merkmale unten sind in Zentimetern angegeben, haben also denselben Maßstab, und es muss nichts standardisiert
werden. Bei Merkmalen in verschiedenen Einheiten (etwa Zentimeter und Kilogramm) würdest du sie zuerst umskalieren,
sonst folgt die PCA einfach dem Merkmal mit den größten Zahlen. Das zweite Beispiel, **Verschiedene Einheiten**,
zeigt, was dabei schiefgeht. Im dritten, **Eigene Wolke**, stellst du die Korrelation selbst ein.

Im Modus **Du** läuft eine Gerade durch den Durchschnittsmenschen. Zieh an ihrem Griff, um sie zu drehen. Die Punkte
auf der Geraden sind die **Projektionen** der Personen: Dort landet jede Person, wenn du von ihr das Lot auf die Achse
fällst. Fahr mit der Maus über die Achse oder zieh an ihr, dann siehst du die Lote als gestrichelte Linien. Je weiter sich die Projektionen entlang der Achse verteilen, desto mehr von der Varianz der Daten behält deine
Achse. Beide Achsen des Diagramms haben denselben Maßstab, die rechten Winkel, die du siehst, sind also echte rechte
Winkel.

Die Achse beginnt waagerecht, bei 0°. Das ist noch gar keine PCA: Jede Projektion ist einfach die Körpergröße der Person,
und die Varianz entlang der Achse ist die Varianz der Körpergröße. Die graue Gerade im rechten Winkel ist die zweite
Achse des gedrehten Bildes, mit ihren eigenen Projektionen in Grau, und bei 0° ist sie die Armspannweite. Die beiden Streifen unter dem Diagramm zeigen die
Projektionen auf jede Achse nebeneinander. Fahr mit der Maus über die graue Achse oder ihren Streifen, um die Personen
stattdessen auf sie zu loten. Wie du das Paar auch drehst, die beiden Varianzen ergeben zusammen immer dieselbe
Gesamtvarianz; Drehen verschiebt nur Streuung von einer Achse auf die andere. PCA dreht sie so, dass die erste so viel
wie möglich bekommt.

<Simulation />

Wechsle zu **Algorithmus** und drück den Knopf. Der Algorithmus macht dasselbe wie du, nur systematisch: Er dreht eine
Achse von 0° bis 180° und misst bei jedem Winkel die Varianz entlang der Achse. Die Kurve im kleinen Diagramm ist
diese Messung. Sie ist eine Sinuswelle mit dem Maximum bei der ersten Komponente (**PC1**) und dem Minimum bei der
zweiten (**PC2**), genau 90° weiter. Am Ende erscheinen die beiden Komponenten als Pfeile vom Mittelpunkt aus, jeweils
doppelt so lang wie ihre Standardabweichung. (Echte Implementierungen sparen sich das Durchdrehen und lesen beide
Richtungen in einem Schritt aus der Kovarianzmatrix ab.)

---

## Verschiedene Einheiten

Im Beispiel **Verschiedene Einheiten** kommen die 40 Personen mit Körpergröße und Gewicht. Auch die beiden hängen
zusammen (die Korrelation ist 0,66), aber sie haben verschiedene Einheiten, und die PCA weiß nicht, was eine Einheit
ist. Sie sieht nur Zahlen, und die Varianz von Zahlen hängt davon ab, in welcher Einheit du sie aufschreibst.

Wechsle die Einheiten und sieh dir das Diagramm an. Es behält auf beiden Achsen denselben Maßstab, denn so misst die
PCA Abstände:

- **m, kg:** Die Größen schwanken nur um etwa 0,08, die Gewichte um etwa 10 (Standardabweichungen). Die Wolke ist ein senkrechter
  Streifen, und PC1 zeigt fast genau nach oben (89,7°). PC1 ist schlicht das Gewicht. Es behält 100,0 % der Varianz,
  was perfekt klingt, aber von der Körpergröße behält es nur den Teil, den das Gewicht zufällig vorhersagt (43 %).
- **mm, kg:** Jetzt schwanken die Größen um etwa 77, und PC1 liegt fast flach (4,8°). PC1 ist die Körpergröße, und
  verloren geht das Gewicht.
- **cm, kg:** irgendetwas dazwischen (54,5°), aus keinem besseren Grund, als dass Zentimeter und Kilogramm zufällig
  ähnlich große Zahlen ergeben.

Die Personen haben sich nicht verändert, nur die Schreibweise ihrer Größe. Eine Methode, deren Antwort davon abhängt,
beantwortet eine Frage über die Einheiten, nicht über die Personen. **Standardisieren** behebt das. Nachdem du von
jedem Merkmal den Mittelwert abziehst und durch die Standardabweichung teilst, haben beide die Varianz 1, und PC1 liegt
bei 45°. Es behält von jedem Merkmal 83 %. (Bei zwei standardisierten Merkmalen liegt PC1 immer bei 45° oder 135°; erst
mit mehr Merkmalen sagen die Richtungen etwas aus.)

Also: Haben die Merkmale verschiedene Einheiten, standardisiere vor der PCA. In scikit-learn ist das
`make_pipeline(StandardScaler(), PCA())`. Nur wenn alle Merkmale dieselbe Einheit haben und ihre Streuung etwas
bedeutet, wie bei den Pixeln unten, ist die PCA auf den Rohwerten die richtige Wahl.

---

## Eigene Wolke

Wie viel die PCA gewinnt, hängt von der Form der Wolke ab. Im Beispiel **Eigene Wolke** stellst du sie mit einem
Regler ein: der Korrelation ρ zwischen x₁ und x₂. Beide Merkmale haben dieselbe Einheit und die Standardabweichung 1,
die Gesamtvarianz ist also immer 2. Es bleiben immer dieselben 40 Punkte; der Regler dehnt und schert sie nur, so
kannst du Einstellungen direkt vergleichen.

- **ρ = 0,8** (der Start): PC1 liegt bei 45° und erhält 90 %. Bei gleicher Streuung liegt PC1 immer bei 45° (bei
  negativem ρ bei 135°) und erhält (1 + |ρ|)/2: 65 % bei ρ = 0,3, 97,5 % bei ρ = 0,95.
- **ρ = 0**: Jede Achse erhält 50 %. Die Kurve im Modus Algorithmus ist flach, und beide Streifen
  sind bei jedem Winkel gleich breit. Es gibt keine Richtung zu finden, und die PCA kann nichts komprimieren.
- **ρ = ±1**: Alle Punkte liegen auf einer Linie. PC1 liegt auf ihr und erhält 100 %, PC2 nichts. Die beiden Merkmale
  sind in Wahrheit eines, und PCA ersetzt sie ohne Verlust durch eine einzige Zahl.

Bei gleicher Streuung entscheidet also die Korrelation, wie viel die PCA gewinnt. Verschieden große Streuungen ziehen
PC1 zum Merkmal, das stärker schwankt, auch ganz ohne Korrelation, wie **Verschiedene Einheiten** zeigt. Schwanken die
Merkmale weder gemeinsam noch verschieden stark, hat die PCA nichts, womit sie arbeiten kann.

<TryThis>

- Bei 0° sind beide Streifen etwa gleich breit. Dreh die Achse und beobachte sie: Welcher wächst, welcher schrumpft, und was bleibt gleich?
- Finde im Modus **Du** den besten Winkel von Hand. Wie nah kommt dein Varianzanteil an den von PC1?
- Such den schlechtesten Winkel. Welchen Anteil der Varianz behält er, und warum ist es genau die Richtung von PC2?
- Lass den Durchlauf laufen und beobachte den Punkt auf der Kurve. Wo ändert sich die Kurve am langsamsten, und was heißt das dafür, wie genau du zielen musst?
- Stell in **Verschiedene Einheiten** die Einheiten auf m, kg und dreh deine Achse von Hand. Wie weit kannst du sie aus der Senkrechten kippen, bevor du viel verlierst? Was sagt das über die Rolle der Körpergröße?
- Lass den Durchlauf einmal laufen und vergleiche die Tabelle für alle vier Einheiten. Welche Wahl behandelt beide Merkmale fair, und was behält PC1 von jedem?
- Stell in **Eigene Wolke** ρ = 0 ein. Dreh deine Achse: Warum ändern sich die beiden Streifen nie? Erhöhe dann ρ schrittweise und sieh zu, wie sich der Abstand zwischen den Streifen öffnet.
- Bei welchem ρ erhält PC1 dort 75 %? Prüf deine Antwort mit (1 + |ρ|)/2, und finde das zweite ρ, das dasselbe tut.
- Wie viele Komponenten brauchst du im Ziffernbeispiel unten, um 90 % der Varianz zu behalten? Vergleiche das mit den 196 Pixeln.
- Sieh dir die ersten Komponenten als Bilder an. Was scheinen sie zu erkennen? Und überlege, warum die PCA zuerst den Mittelwert abzieht: Was würde die erste Komponente beschreiben, wenn sie es nicht täte?

</TryThis>

---

## PCA in 3-D

Mit drei Merkmalen ist die Wolke keine Ellipse mehr, sondern ein **Ellipsoid**, geformt wie ein Rugbyball, der auch
noch plattgedrückt sein kann. Ein Ellipsoid hat drei Achsen im rechten Winkel zueinander, und die PCA findet sie, die
längste zuerst. Die ersten beiden spannen eine **Ebene** auf: Flacht man die Wolke auf diese Ebene ab, bleibt so viel
Varianz erhalten, wie es mit einer Ebene überhaupt geht, und verloren geht nur die Streuung entlang der dritten Achse.

Die 60 Punkte unten haben eine gemeinsame Einheit, also muss wieder nichts standardisiert werden. Zieh die 3-D-Ansicht,
um sie zu drehen, oder fokussiere sie und nutze die Pfeiltasten; das Drehen der Ansicht ändert weder die Daten noch
deine Achsen, nur deinen Blickwinkel. Im Modus **Du** baust du deine Ebene in zwei Schritten:

1. Richte deine **erste Achse** mit **Drehen** (um die senkrechte Achse x₃) und **Neigen** (nach oben oder unten) aus.
   Such die Richtung, in der die Wolke am längsten ist: Der erste Streifen unter den Diagrammen wird breiter.
2. Dreh deine **zweite Achse** in der Ebene im rechten Winkel zur ersten. Dort kann sie sich nur im Kreis bewegen, also
   reicht ein Regler. Zusammen spannen die beiden Achsen deine Ebene auf, als durchscheinende Fläche gezeichnet.

Die gepunkteten Linien verbinden jeden Punkt mit seinem Lotfußpunkt auf deiner Ebene: Sie sind das, was beim Abflachen
verloren geht. Das rechte Diagramm zeigt die abgeflachten Punkte im selben Maßstab wie die Wolke. Die drei Streifen darunter zeigen
die Projektionen auf deine Achse 1, deine Achse 2 und die Richtung im rechten Winkel zu beiden, wie im 2-D-Fall. Der
letzte ist das, was du verlierst. Egal wohin du zielst, die drei Varianzen ergeben zusammen die Gesamtvarianz; Zielen
verschiebt nur Streuung zwischen den Streifen. Fahr mit der Maus über einen Streifen, um seine Achse in der 3-D-Ansicht
zu sehen.

<Pca3D />

Im Modus **Algorithmus** zeigt die PCA ihre drei Achsen nacheinander: PC1, dann PC2 mit ihrer Ebene, dann PC3. Beim
Ellipsoid erhalten sie 78,3 %, 19,6 % und 2,2 % der Varianz (die Standardabweichungen entlang der drei Achsen sind 3,
1,5 und 0,5, die Varianzen also 9, 2,25 und 0,25). Die Ebene aus PC1 und PC2 erhält 97,8 %.

Die Wolke **Fast flach** ist dieselbe, aber mit einer Standardabweichung von nur 0,1 entlang der kürzesten Achse. PC3
erhält 0,1 % der Varianz, die Ebene der PCA 99,9 %. Schau entlang der Ebene: Die Wolke wird zu einer dünnen Linie. Drei
Merkmale beschreiben Punkte, die eigentlich auf einer zweidimensionalen Fläche liegen, und zwei Koordinaten reichen,
um sie zu beschreiben. Genau dafür setzt man die PCA in der Praxis ein, mit Hunderten von Merkmalen statt drei: Oft
füllen die Daten nur wenige Richtungen aus, und die PCA findet sie.

<TryThis>

- Bevor du die Regler anfasst, dreh die 3-D-Ansicht, bis die Wolke so lang wie möglich aussieht. Richte dann deine
  erste Achse in diese Richtung aus. Wie nah kommst du an die 78,3 % von PC1?
- Warum ist Achse 2 viel leichter zu finden als Achse 1, sobald Achse 1 steht? Wie viele Regler hat jeder Schritt?
- Lass Achse 1 stehen und fahr mit dem Winkel von Achse 2 durch 180°. Die verlorene Varianz und die Varianz entlang
  Achse 2 ändern sich gemeinsam. Warum muss ihre Summe gleich bleiben?
- Stell eine gute Ebene ein und drück dann **Von vorn auf die Ebene schauen** und **Entlang der Ebene schauen**. Was
  zeigt dir jede Ansicht über die erhaltene und die verlorene Varianz?
- Wechsle zu **Fast flach** und lass den Algorithmus laufen. Wie viel trägt PC3 bei? Was sagt das darüber, wie viele
  Zahlen du pro Punkt brauchst?

</TryThis>

---

## Ziffern komprimieren

Jetzt dieselbe Idee in 196 Dimensionen. Jede handgeschriebene Ziffer ist ein 14×14-Bild, also eine Liste von 196
Pixelwerten. Die PCA findet in diesem Raum 196 Richtungen, wieder geordnet danach, wie viel Varianz sie erfassen. Wenn du
ein Bild nur durch seine Koordinaten auf den ersten **k** Komponenten beschreibst, speicherst du _k_ statt 196 Zahlen. Um
zu sehen, was dabei verloren geht, baust du das Bild aus diesen _k_ Zahlen wieder auf und vergleichst es mit dem
Original.

Zieh **k** von 1 aufwärts. Mit einer Komponente ist jede Ziffer eine verschwommene Variante derselben Durchschnittsform,
mal heller, mal dunkler. Mit einigen Dutzend werden die Ziffern erkennbar. Das Diagramm zeigt, wie viel Varianz die ersten
k Komponenten behalten, und die kleinen Bilder zeigen die Komponenten selbst: Jede ist ein Pixelmuster, das zum
Durchschnittsbild addiert wird, blaue Pixel mit positivem und orange mit negativem Gewicht.

<Reconstruction />

---

## Die wichtigsten Formeln

Die PCA arbeitet mit der **Kovarianzmatrix** der zentrierten Daten (n Zeilen, p Merkmale, Mittelwert μ):

<Formula tex={String.raw`\Sigma = \frac{1}{n-1}\sum_{i=1}^{n} (x_i - \mu)(x_i - \mu)^{\top}`} />

Die erste Komponente ist die Richtung der Länge 1, in der die projizierten Daten die größte Varianz haben, und sie ist
ein Eigenvektor von Σ:

<Formula tex={String.raw`w_1 = \arg\max_{\lVert w\rVert = 1} \operatorname{Var}(Xw) = \arg\max_{\lVert w\rVert = 1} w^{\top}\Sigma\, w`} />

Alle Komponenten sind die Eigenvektoren von Σ, geordnet nach ihren Eigenwerten λ₁ ≥ λ₂ ≥ …, und ein Eigenwert ist die
Varianz entlang seiner Komponente:

<Formula tex={String.raw`\Sigma\, w_j = \lambda_j\, w_j, \qquad \lVert w_j \rVert = 1`} />

Bei p Merkmalen ist Σ eine p × p-Matrix (3 × 3 beim Ellipsoid, 196 × 196 bei den Ziffern), es gibt also p Komponenten,
alle im rechten Winkel zueinander.

Der Varianzanteil der Komponente j ist

<Formula tex={String.raw`\text{erklärter Varianzanteil}_j = \frac{\lambda_j}{\sum_{m} \lambda_m}`} />

Mit den Koordinaten z_j = w_jᵀ(x − μ) ist ein aus den ersten k Komponenten rekonstruiertes Bild

<Formula tex={String.raw`\hat{x} = \mu + \sum_{j=1}^{k} z_j\, w_j`} />

**Fazit:** Die PCA dreht die Daten so, dass die ersten Achsen möglichst viel Varianz tragen. Die erste Achse findest du,
indem du eine Gerade drehst, bis die Projektionen am weitesten streuen; der Algorithmus findet alle auf einmal. Behältst
du die ersten k, bekommst du eine kompakte Beschreibung, die wenig verliert, solange die Merkmale zusammen variieren.

<MnistCredit />
