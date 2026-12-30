<script>
	import MnistCredit from '#lib/ui/MnistCredit.svelte';
	import Simulation from './Simulation.svelte';
	import AllDigits from './AllDigits.svelte';
	import MapHides from './MapHides.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Farbe auf dem Bildschirm sind drei Zahlen: wie viel Rot, Grün und Blau sie enthält, jeweils von 0 bis 255. Jede
Farbe ist also ein Punkt in einem Raum mit drei Dimensionen, und zwei Farben, die sich ähneln, haben ähnliche Zahlen,
liegen in diesem Raum also nah beieinander. Eine Karte hat nur zwei Dimensionen, also muss von dieser Nähe etwas
verloren gehen. **t-SNE** (t-distributed stochastic neighbour embedding) zeichnet so eine Karte mit einem einzigen Ziel:
**Punkte, die im ursprünglichen Raum Nachbarn sind, sollen auch auf der Karte Nachbarn sein**. Anders als die PCA erhält
t-SNE weder Richtungen noch große Abstände, nur, wer wem nahe ist.

Unten siehst du 24 Farbfelder, zufällig verstreut: Rot-, Gelb-, Grün- und Blautöne in je ein paar Abstufungen und ein
Lila. Im Modus **Du** bist du der Algorithmus. Zieh die Farbfelder, bis ähnliche Farben nebeneinander liegen. Klick ein
Farbfeld an, um seine Nachbarn zu sehen: Graue Linien führen zu den Farbfeldern, die ihm in RGB nahe sind, dicker für
nähere. Die Leiste rechts zeigt seine fünf nächsten Farbfelder **in RGB** und seine fünf nächsten Farbfelder **auf
deiner Karte**. Deine Aufgabe: Bring die beiden Listen für jedes Farbfeld in Übereinstimmung. Die Leiste zeigt auch die drei
RGB-Werte des gewählten Farbfelds.

Wie gut dir das gelingt, misst die Anzeige mit der **KL-Divergenz** zwischen den Nachbarschaften in RGB (P) und auf
deiner Karte (Q). Sie ist nur dann 0, wenn jedes Farbfeld die anderen auf der Karte genau so „sieht“ wie in RGB. Dazu
kommen zwei Regler:

- **Kartengröße** streckt deine ganze Karte, ohne dass sich auf dem Bildschirm etwas bewegt. Das ändert die Bewertung,
  denn t-SNE misst Nähe in Karteneinheiten. **Beste Größe für deine Anordnung** findet die beste Streckung für dich.
- **Kräfte** zeichnet an jedes Farbfeld einen Pfeil: in welche Richtung t-SNE es gerade schieben würde und wie stark.

<Simulation />

Schalte auf **Algorithmus**. t-SNE behandelt jedes Punktpaar wie eine Feder. Paare, die sich im ursprünglichen Raum
näher sind als auf der Karte (p &gt; q), ziehen sich an, und Paare, die sich auf der Karte näher sind (p &lt; q), stoßen
sich ab. Jede Iteration bewegt jeden Punkt ein Stück entlang der Summe seiner Federn, und das ist genau der Pfeil, den du
unter **Kräfte** gesehen hast.

Zwei Details sorgen dafür, dass das klappt. scikit-learn startet mit **winzigen zufälligen Koordinaten**, alle innerhalb
eines Zehntausendstels um die Mitte, damit noch nichts weit auseinanderliegt. Dann multipliziert es in den ersten 250
Iterationen jeden Zug mit 12. Diese **Early Exaggeration** (frühe Übertreibung) lässt die Gruppen entstehen, solange die
Punkte noch aneinander vorbeikommen. Den Wechsel bei Iteration 250 siehst du in der KL-Kurve. Ein Start von deiner Karte
aus funktioniert auch, allerdings spüren sich Punkte, die weit auseinander beginnen, anfangs kaum: Die Federn der
Student-t-Verteilung werden mit dem Abstand schwach.

Jeder zufällige Start landet auf einer anderen Karte: Die Gruppen liegen woanders, gedreht oder gespiegelt. Das ist egal,
denn die Bewertung hängt nur davon ab, wer wem nahe ist. Manche Läufe bleiben aber mit einer deutlich schlechteren
Bewertung hängen, zum Beispiel wenn eine Gruppe in zwei Teile zerfällt oder ein Punkt weit von seiner Gruppe
weggeschleudert wird und die schwachen langen Federn ihn nicht mehr zurückholen. Deshalb nimmt die Anzeige den besten
von fünf Läufen. Bei sehr kleiner Perplexität kann ein Lauf nach der Übertreibung sogar auseinanderfallen: Die
Schrittweiten wachsen immer weiter, die Punkte schießen übers Ziel hinaus, die Karte fliegt auseinander, und
scikit-learn bricht früh mit einer viel schlechteren Bewertung ab. Seine eigenen Läufe auf diesen Farben tun das auch,
etwa 2 von 5 bei Perplexität 2.

Ein Lauf endet auch, wenn er seine Grenze an Iterationen erreicht, `max_iter`, in scikit-learn 1000. Das ist keine
Konvergenz: Manche Läufe werden noch besser, andere verharren Hunderte Iterationen auf einem Plateau und finden dann eine
viel bessere Karte. Bei Perplexität 15 zum Beispiel stehen viele Läufe nach 1000 Iterationen bei einer KL von etwa 0,15
und fallen später auf 0,03. **Max. Iterationen** lässt einen Lauf bis 2000 oder 5000 weiterlaufen, und die fünf Läufe der
Anzeige nutzen dieselbe Grenze.

Die **Perplexität** legt fest, wie viele Nachbarn für jeden Punkt zählen. Jeder Punkt legt eine Glockenkurve über die
anderen, schmal, wo die Nachbarn nah sind, und breit, wo sie weit weg sind. Die Perplexität stellt ihre Breite so ein,
dass sie ungefähr so viele Punkte abdeckt. Bei Perplexität 2 zählen nur die zwei, drei nächsten Punkte. Bei 15
interessiert sich ein Punkt für den Großteil seiner eigenen Gruppe und ein paar andere.

Der Regler **Gruppierung** verändert die Farben selbst. Bei 1 bilden sie die vier Gruppen. Bei 0 laufen die 24 Farben
gleichmäßig um den Farbkreis, alle gleich hell und gleich gesättigt, und jede hat in RGB denselben Abstand zu ihren
beiden Nachbarn im Farbton. Jetzt gibt es keine Gruppen mehr, nur eine geschlossene Schleife, und t-SNE zeichnet sie als
Ring: Bei Perplexität 2 sieht jede Farbe kaum mehr als ihre beiden Nachbarn, und eine Kette ohne Enden schließt sich auf
der Karte. Erhöh die Gruppierung ein wenig, und der Ring reißt in Bögen, dann in Gruppen. Eine höhere Perplexität hält
die Schleife länger zusammen: Bei 15 liegen die Gruppen noch auf einem Kreis.

Der Farbkreis über der Karte zeigt jede Farbe bei ihrem Farbton (dem Winkel) und ihrer Helligkeit (dem Abstand von der
Mitte). Du kannst die Farbfelder darauf auch ziehen: um den Kreis herum, um den Farbton zu ändern, nach innen oder außen
für die Helligkeit. So baust du eigene Farbsätze, zum Beispiel zwei Gruppen, einen Halbkreis oder einen Ring mit einer
Lücke.

Farben sind ein leichter Einstieg, weil du Nähe mit bloßem Auge beurteilen kannst. Stell das Beispiel auf **Ziffern** für
den eigentlichen Einsatz von t-SNE: 24 handgeschriebene Ziffern aus 14×14 Pixeln (je acht Nullen, Einsen und Siebenen).
Jede ist ein Punkt mit 196 Dimensionen, eine pro Pixel. Zwei Bilder, die sich ähneln, haben ähnliche Pixel, aber den
Raum siehst du nicht mehr, nur noch die Karte. Aufgabe, Bewertung und Algorithmus bleiben dieselben.

<TryThis>

- Sortier die Farbfelder nach Augenmaß in vier Gruppen und drück dann **Beste Größe für deine Anordnung**. Wie viel vom
  Abstand zu t-SNE bleibt übrig? Ordne jetzt jede Gruppe von dunkel nach hell. Was hilft mehr?
- Schalte die **Kräfte** ein und folge eine Weile den längsten Pfeilen. Ist das, was t-SNE macht?
- Wohin gehört das Lila? Klick es an. Sind ihm in RGB Rot- oder Blautöne am nächsten? Vergleich seine drei Zahlen mit
  ihren: Welche davon teilt es?
- Stell die **Gruppierung** auf 0 und die Perplexität auf 2. Schaffst du den Ring von Hand? Lass dann t-SNE von einem
  zufälligen Start aus laufen.
- Erhöh die Gruppierung in Schritten von 0,1, einmal bei Perplexität 2 und einmal bei 15. Wann bricht der Ring auf?
- Stell die **Gruppierung** auf 0 und zieh drei benachbarte Farben auf dem Kreis auf die andere Seite, sodass der Ring
  eine Lücke hat. Was zeichnet t-SNE jetzt?
- Drück im Modus **Algorithmus** ein paarmal **Zufälliger Start**. Sehen die Karten gleich aus? Unterscheiden sich ihre
  Bewertungen?
- Stell die Perplexität auf 2 und drück mehrmals **Zufälliger Start**. Manche Läufe brechen früh mit einer viel höheren KL
  ab. Wie sehen ihre Karte und ihre KL-Kurve aus?
- Geh den Lauf bis Iteration 250 durch und beobachte die KL-Kurve. Was passiert mit der Bewertung, wenn die Übertreibung
  aufhört?
- Stell auf **Ziffern** um. Eine Sieben landet zwischen den Einsen. Finde sie und klick sie an. Welche Ziffern sind ihr
  in den Pixeln am nächsten, und was haben ihre Bilder mit ihr gemeinsam?

</TryThis>

---

## Alle 600 Ziffern

Zurück zu den Ziffern: derselbe Algorithmus auf allen 600, je 60 pro Ziffer, neben der PCA. Beide Karten beginnen am
selben Ort: scikit-learn startet t-SNE mit der PCA-Karte, auf winzige Koordinaten geschrumpft. Drück **t-SNE starten**
und sieh zu, wie sich die Gruppen trennen. Die Zahlen unter den Karten prüfen für jede Ziffer eines: Zeigt ihr nächster
Nachbar dieselbe Ziffer? In den 196 Pixeln stimmt das für 85,8 % der Ziffern. Auf der PCA-Karte nur für 32,8 %, denn
zwei Richtungen können zehn Ziffern nicht trennen. Auf der t-SNE-Karte ist es ungefähr so hoch wie in den Pixeln. Bei
Perplexität 5 und 30 konvergiert ein Lauf nach den Regeln von scikit-learn nie und würde bis zum Limit von 100.000
Iterationen laufen, mehrere Minuten. Sichtbar gewinnt er dabei nichts: Nach 5.000 Iterationen ändert sich die KL noch in
der zweiten Nachkommastelle, die Übereinstimmung höchstens um ein Zehntelprozent. Drück auf **Pause**, sobald die Karte
ruhig aussieht.

<AllDigits />

Was du aus einer t-SNE-Karte ablesen kannst und was nicht:

- **Die Nachbarschaften kannst du ablesen.** Ziffern, die auf der Karte nebeneinander liegen, sind sich in den Pixeln
  ähnlich. Die Gruppen der Ziffern sind echt: Die Karte kannte die Beschriftungen nicht, die Farben kamen erst danach dazu.
  Kleine Inseln bei kleiner Perplexität müssen es nicht sein (siehe unten).
- **Die Größe der Gruppen kannst du nicht ablesen.** Jede Ziffer bekommt ungefähr gleich viele Nachbarn (die
  Perplexität), also werden eine enge und eine weit verstreute Gruppe auf der Karte ähnlich groß.
- **Die Abstände zwischen den Gruppen kannst du nicht ablesen.** Sobald zwei Gruppen getrennt sind, ist es t-SNE fast
  egal, wie weit. Lass es noch einmal mit zufälligem Start laufen und sieh, wie die Gruppen ihre Plätze tauschen.
- **Die Perplexität verändert das Bild.** Bei 5 zerfallen die Gruppen in kleine Inseln sehr ähnlicher Ziffern. Bei 100
  sieht jede Ziffer ein Sechstel aller Ziffern, die Karte erhält mehr von der groben Anordnung, und die Inseln
  verschmelzen.

Nutze t-SNE also, um dir Daten anzusehen und Fragen zu finden, nicht, um etwas zu messen. Die Positionen auf der Karte
sind keine Merkmale: scikit-learns TSNE hat kein `transform` für neue Daten, weil ein neuer Punkt eine neue Karte bräuchte.

---

## Was die Karte verschweigt

Die Ziffern haben 196 Dimensionen, darum kannst du die Karte nicht mit dem Original vergleichen. Die Eingaben unten sind
so einfach, dass du weißt, was in ihnen steckt, und du siehst sie neben der Karte. Die ersten drei Beispiele prüfen je
eine der Warnungen oben, das vierte fügt eine über Formen hinzu, und eine Zahl vergleicht die Eingabe mit der Karte. Die
Biskuitrolle zeigt, was t-SNE besser kann als PCA, und der Knoten, dass zwei Läufe sich widersprechen können. Die Farben
zeigen die Gruppen, aus denen die Punkte gezogen wurden; t-SNE sieht sie nie.

<MapHides />

- **Gruppengrößen.** Die weite Gruppe ist etwa 8-mal so stark gestreut wie die dichte. Auf der Karte kommen bei
  Perplexität 30 beide etwa gleich groß heraus (Verhältnis etwa 1,0); selbst bei 100 ist das Verhältnis nur etwa 1,6.
  Jeder Punkt sucht ungefähr so viele Nachbarn, wie die Perplexität sagt, und findet sie in jedem Abstand.
- **Abstände.** Der große Abstand ist 4-mal so groß wie der kleine. Bei Perplexität 5 verteilt die Karte die drei
  Gruppen gleichmäßig (Verhältnis etwa 1,0). Bei 50 konvergiert der Lauf bei etwa 2,1, der Hälfte des wahren
  Verhältnisses, und bei 100, nahe an den 120 Punkten, bei etwa 3,5. Bei 30 konvergiert er nie: Die ferne Gruppe driftet
  immer weiter weg, und das Verhältnis hängt nur davon ab, wie lange der Lauf geht, etwa 1,3 nach 1.000 Iterationen, 2,1
  nach 5.000 und 4,6 nach 100.000, mehr als die wahren 4. Wechsle auf **200** Punkte je Gruppe: Jetzt ist selbst 100 nur
  eine halbe Gruppe, und die Karte verteilt die Gruppen bei jeder Perplexität gleichmäßig (etwa 1,0). Die Perplexität,
  die eine Karte braucht, wächst mit der Größe ihrer Gruppen, und sind die Gruppen verschieden groß, passt vielleicht
  kein einzelner Wert zu allen.
- **Reines Rauschen.** Eine runde Wolke hat keine Gruppen, und K-Means erreicht auf ihr eine beste Silhouette von etwa
  0,35. Auf der Karte erreicht es bei Perplexität 5 etwa 0,6: Zufällige Klumpen sind zu Inseln geworden, die wie
  Cluster aussehen. Bei 100 ist die Karte wieder eine einzige, leicht klumpige Wolke. Wechsle auf **100** Dimensionen;
  das linke Diagramm zeigt die ersten beiden davon. In 100 Dimensionen liegen fast alle Punkte etwa gleich weit
  auseinander, also gibt es keine zufälligen Klumpen, die sich aufblähen ließen: Bei 5 ist die Karte eine gleichmäßige
  Wolke (etwa 0,36, nicht klumpiger als die Eingabe), und erst bei 2 klumpt sie ein wenig.
- **Gruppe in Gruppe.** Zwei Gruppen um dieselbe Mitte in 50 Dimensionen, die innere 50-mal dichter: In der Eingabe ist
  die äußere Gruppe etwa 50-mal so stark gestreut. Auf der Karte sitzt bei 30 die dichte Gruppe in der Mitte, aber mit
  einem Drittel bis der Hälfte der Größe der weiten (Verhältnis etwa 2,4). Bei 50 wird die weite Gruppe zu einem Ring um
  sie. Die Eingabe hat keinen Ring: Ein Ring auf einer Karte kann eine Wolke um einen dichteren Kern sein. Bei 100 fällt
  die innere Gruppe zu einem Punkt zusammen.
- **Biskuitrolle.** Eine flache Fläche, in 3-D aufgerollt. Das linke Diagramm zeigt sie in 3-D: Zieh daran (oder nimm
  die Pfeiltasten), um sie zu drehen. Stell **Linkes Diagramm** auf **PCA** für die beste flache Ansicht, die eine
  lineare Projektion liefern kann. Sie schaut entlang der Achse der Rolle: Die Spirale ist sichtbar, aber die Höhe
  fehlt, also landen Punkte vom unteren und oberen Rand der Fläche aufeinander: Von den 10 nächsten Nachbarn jedes
  Punkts auf der ausgerollten Fläche sind nur 49 % auch auf der PCA-Karte seine nächsten. Die t-SNE-Karte bei
  Perplexität 30 behält etwa 85 %. Sie folgt der Fläche, auch wenn sie sie in Streifen reißen kann; was sie bewahrt,
  sind die Nachbarschaften, nicht die Gesamtform.
- **Knoten.** Ein Kleeblattknoten ist eine geschlossene Schleife in 3-D, die sich um sich selbst windet; dreh ihn links,
  um zu sehen, wie. Bei Perplexität 2 sieht jeder Punkt kaum mehr als seine beiden Nachbarn entlang der Schleife, und
  die Karte reißt sie auf (die Zahl zählt die Risse). Drück ein paarmal auf **Zufälliger Start**: Jeder Lauf reißt sie
  an anderen Stellen. Läufe, die lange genug weiterlaufen, schließen die Schleife oft wieder, aber nicht alle, also
  können sich zwei Läufe widersprechen. Ab 30 kommt jeder Lauf bald bei derselben geschlossenen Schleife an. Wenn Läufe
  sich widersprechen, trau keinem einzelnen davon.

Jede Karte oben braucht ihre Iterationen. Ein Lauf geht hier weiter, bis er nach den Regeln von scikit-learn
konvergiert, bis du **Pause** drückst oder bis zu einem Limit von 100.000 Iterationen (dem Hundertfachen des
Standardwerts von `max_iter`). Ab Perplexität 30 konvergieren die meisten Läufe innerhalb weniger Tausend. Bei 2 und 5
nie: Die Karte wächst weiter, und die KL sinkt immer noch ein wenig, also laufen diese Läufe, bis du sie anhältst. Eine
Pause bewertet auch die Karte, wie sie gerade ist. Die Python-Codes halten bei 5000 Iterationen an, damit sie in
vertretbarer Zeit fertig werden. Drück während der ersten 250, der Early Exaggeration, auf **Pause**: Die Gruppen sind
noch zusammengedrückt, und die Karte sieht der fertigen kaum ähnlich. scikit-learn läuft immer mindestens 250
Iterationen (`max_iter` darf nicht kleiner sein), aber auch ein Lauf, der bald danach endet, kann noch gestaucht
aussehen. Wenn eine Karte seltsam aussieht, lass sie länger laufen, bevor du sie liest.

Der Python-Code lässt scikit-learn auf denselben Punkten laufen. Seine Zahlen liegen nah an denen der App, sind aber
nicht identisch: Mit der Standard-Schrittweite ist jeder t-SNE-Lauf chaotisch, und winzige Rundungsunterschiede wachsen
über Tausende Iterationen.

<TryThis>

- Vergleiche in **Gruppengrößen** die beiden Diagramme bei Perplexität 30. Was würdest du über die beiden Gruppen vermuten, wenn du nur die Karte hättest?
- Wechsle auf Perplexität 100. Wie viel vom Größenunterschied kommt zurück?
- Lass in **Abstände** Perplexität 5, 30 und 100 laufen. Bei welcher könntest du an der Karte ablesen, welche Gruppe die ferne ist?
- Wechsle in **Abstände** auf 200 Punkte je Gruppe und lass Perplexität 100 laufen. Erkennst du noch, welche Gruppe die ferne ist?
- Lass in **Reines Rauschen** Perplexität 5 laufen. Wie viele „Cluster“ siehst du? Dann 100. Was würdest du aus jeder Karte schließen?
- Wechsle in **Reines Rauschen** auf 100 Dimensionen und lass Perplexität 2 und 5 laufen. Sieht das Rauschen noch nach Clustern aus?
- Lass in **Gruppe in Gruppe** Perplexität 5, 30 und 50 laufen. Wenn du nur die Karte bei 50 hättest, wie sähe die weite
  Gruppe deiner Vermutung nach aus?
- Folge in **Biskuitrolle** den Farben von Blau nach Orange in beiden Diagrammen. Wo legt PCA die beiden Enden der Rolle hin, und wo t-SNE?
- Dreh in **Knoten** das 3-D-Diagramm, bis sich die Schleife auf dem Bildschirm nicht mehr kreuzt. Gelingt dir das?
  Vergleiche dann die Karte bei 30 mit **Von oben**.
- Stell in **Knoten** die Perplexität auf 2 und drück fünfmal auf **Zufälliger Start**. Wie viele verschiedene Karten
  bekommst du? Mach dasselbe bei 30.
- Drück in **Abstände** bei Perplexität 30 bei etwa 1.000, 5.000 und 20.000 Iterationen auf **Pause**. Was sagt das
  Verhältnis jedes Mal? Welches der drei würdest du berichten?
- Drück in irgendeinem Beispiel bei etwa Iteration 100 auf **Pause**, dann bei 300. Wie weit ist jede von der fertigen Karte entfernt?

</TryThis>

---

## UMAP zum Vergleich

**UMAP** zeichnet dieselbe Art Karte auf einem anderen Weg: Es verbindet jede Ziffer mit einer festen Zahl nächster
Nachbarn, was einen dünnen Graphen statt eines Gewichts für jedes Paar ergibt, und legt den Graphen dann mit Zügen
entlang seiner Kanten und Stößen von ein paar zufälligen Punkten aus. Sein Aufwand wächst mit der Zahl der Kanten, nicht
mit der Zahl der Paare. Im [Modul UMAP](../umap/) entwirrst du so einen Graphen von Hand und lässt UMAP auf allen 600
Ziffern gegen t-SNE antreten.

---

## Die wichtigsten Formeln

Jeder Punkt i legt eine Gaußkurve über die anderen. Ihre Breite σ_i wird so gewählt, dass die **Perplexität**, die
effektive Zahl der Nachbarn, den eingestellten Wert hat:

<Formula tex={String.raw`p_{j\mid i} = \frac{\exp\!\left(-\lVert x_i - x_j\rVert^2 / 2\sigma_i^2\right)}{\sum_{k \neq i} \exp\!\left(-\lVert x_i - x_k\rVert^2 / 2\sigma_i^2\right)}, \qquad 2^{-\sum_j p_{j\mid i} \log_2 p_{j\mid i}} = \text{Perplexität}`} />

Die beiden Richtungen werden gemittelt, so bekommt jedes Paar eine Wahrscheinlichkeit, und über alle Paare ergibt das 1
(n Punkte):

<Formula tex={String.raw`p_{ij} = \frac{p_{j\mid i} + p_{i\mid j}}{2n}`} />

Auf der Karte macht eine Student-t-Verteilung mit einem Freiheitsgrad dasselbe für alle Paare auf einmal. Durch ihre
schweren Ränder können unähnliche Punkte weit auseinanderliegen, ohne dass es viel kostet:

<Formula tex={String.raw`q_{ij} = \frac{\left(1 + \lVert y_i - y_j\rVert^2\right)^{-1}}{\sum_{k \neq l} \left(1 + \lVert y_k - y_l\rVert^2\right)^{-1}}`} />

t-SNE verschiebt die Kartenpunkte y so, dass die KL-Divergenz möglichst klein wird, und ihr Gradient ist die Summe der
Federn:

<Formula tex={String.raw`\mathrm{KL}(P \,\Vert\, Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}, \qquad \frac{\partial\, \mathrm{KL}}{\partial y_i} = 4 \sum_{j} \left(p_{ij} - q_{ij}\right) \frac{y_i - y_j}{1 + \lVert y_i - y_j\rVert^2}`} />

**Fazit:** t-SNE zeichnet eine Karte, auf der Nachbarn zusammenbleiben. Für 24 Farben oder Ziffern schaffst du das von Hand,
indem du die nächsten Punkte jedes Punkts auf der Karte mit seinen nächsten Punkten im ursprünglichen Raum in
Übereinstimmung bringst;
t-SNE macht dasselbe mit Federn, für beliebig viele Punkte. Vertrau seinen Nachbarschaften und Gruppen, nicht den
Größen, den Abständen oder den Achsen.

<MnistCredit />
