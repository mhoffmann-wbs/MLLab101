<script>
	import Simulation from './Simulation.svelte';
	import ExternalScores from './ExternalScores.svelte';
	import GapStatistic from './GapStatistic.svelte';
	import ScoresAcross from './ScoresAcross.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Bei der Klassifikation kannst du zählen, wie viele Antworten stimmen. Beim Clustering gibt es keine Antworten zum
Vergleichen: Niemand hat dem Algorithmus gesagt, welche Punkte zusammengehören. Wie erkennst du dann eine gute
Gruppierung? Du bewertest sie allein mit den Punkten. Eine gute Gruppierung hat **enge** Gruppen (Punkte nah an der
eigenen Gruppe), die **gut getrennt** sind (weit weg von den anderen Gruppen). Jedes interne Maß misst diese beiden
Dinge, aber jedes auf seine Weise, und deshalb sind sie sich manchmal uneinig.

- Die **Inertia** ist die Summe der quadrierten Abstände jedes Punkts zur Mitte seiner Gruppe. Sie misst nur die
  Enge, in quadrierten Einheiten. K-Means macht sie so klein wie möglich.
- Die **Silhouette** fragt jeden Punkt: Wie weit bin ich im Mittel von den anderen Punkten meiner Gruppe entfernt (a),
  und wie weit von der nächsten anderen Gruppe (b)? Ihr Wert s = (b − a) / max(a, b) liegt nahe 1, wenn der Punkt tief
  in seiner Gruppe sitzt, bei 0, wenn er auf der Grenze liegt, und unter 0, wenn er näher an einer anderen Gruppe
  ist. Der Silhouettenkoeffizient ist der Mittelwert über alle Punkte.

Im Modus **Du** sind die Farben _deine_ Gruppierung. Sie beginnt mit den Gruppen, aus denen die Punkte gezogen
wurden, aber du entscheidest. Mit **Gruppen malen** wählst du eine Farbe und klickst Punkte an oder fährst mit
gedrückter Maustaste über sie, um sie in diese Gruppe zu stecken. **Cluster** (1 bis 10) legt fest, wie viele Farben es
gibt; nimmst du eine weg, gehen ihre Punkte zur nächsten verbleibenden Gruppe. Mit **Punkte verschieben** änderst du
stattdessen die Daten: Zieh einzelne Punkte, oder zieh die umringte Mitte einer Gruppe, um die ganze Gruppe auf
einmal zu verschieben. Klick einen Punkt an, um zu sehen, wie seine Silhouette entsteht: Die durchgezogenen Linien
gehen zu seiner eigenen Gruppe (ihre mittlere Länge ist a), die gestrichelten zur nächsten anderen Gruppe (b). Im
Silhouettendiagramm unter der Karte ist jeder Punkt ein Balken, innerhalb seiner Gruppe sortiert; die gestrichelte
Linie ist der Mittelwert. Die Anzeigen vergleichen deine Gruppierung mit K-Means bei gleich vielen Clustern. Die
kleinen Diagramme ganz unten zeigen jedes Maß für K-Means bei k = 1 … 10 und deine Gruppierung als grüne Raute bei der
Zahl der Gruppen, die sie wirklich nutzt (eine leere Farbe zählt nicht).

Über der Karte wählst du, welches **Maß** du sehen willst: alle vier oder eines davon. Jedes zeichnet, was es misst.
Die Inertia zieht eine Linie von jedem Punkt zu seiner Gruppenmitte. Die Silhouette zeigt die Linien des Punkts, den
du angeklickt hast. Calinski-Harabasz fügt das Gesamtmittel hinzu (schwarzes Quadrat) und eine Linie von jeder
Gruppenmitte dorthin, dicker für größere Gruppen. Davies-Bouldin zeichnet die Streuung σ jeder Gruppe als
gestrichelten Kreis und eine gestrichelte Linie zu der Gruppe, von der sie am schlechtesten getrennt ist. Unter der
Karte wird das gewählte Maß in seine Zahlen zerlegt.

<Simulation />

Wechsle zu **Algorithmus**, damit K-Means die Punkte gruppiert, mit so vielen Clustern, wie **Cluster** angibt;
derselbe Regler legt im Modus Du deine Farben fest. Die kleinen Diagramme markieren das k, das jedes Maß bevorzugt. Zieh Punkte
und beobachte, ob sich das bevorzugte k verschiebt.

---

## Wo sie sich einig sind und wo nicht

**Klare Gruppen.** Drei runde Gruppen, weit voneinander entfernt: Deine Gruppierung ist auch die, die K-Means findet,
die Silhouette ist 0,75, und alle vier Maße im Modus Algorithmus zeigen auf k = 3. Wähl jetzt **Punkte verschieben** und
zieh einen Punkt aus der nordwestlichen Gruppe mitten in die südliche. Sein Balken wird stark negativ (−0,84): Er ist viel näher an einer
anderen Gruppe als an seiner eigenen. Der Mittelwert sinkt nur von 0,75 auf 0,68, die Inertia verdoppelt sich aber
fast, von 30 auf 54 km², weil ein langer Abstand quadriert zählt. Wechsle zu **Gruppen malen** und mal ihn in der
Farbe der südlichen Gruppe: Der Balken springt zurück auf einen hohen positiven Wert.

**Dicht beieinander.** Zwei Gruppen berühren sich. Zieh mit **Punkte verschieben** die Mitte der östlichen Gruppe 2 km
weiter nach Osten. Die
Inertia ändert sich überhaupt nicht (27,3 km²), weil kein Punkt näher an _seine eigene_ Mitte oder weiter weg
gerückt ist. Die Silhouette steigt von 0,50 auf 0,72, Calinski-Harabasz verdreifacht sich und Davies-Bouldin sinkt.
Die Inertia misst nur die Enge, die anderen drei messen auch die Trennung.

**Ein ferner Punkt.** Ein Punkt im Nordosten gehört zur östlichen Gruppe. Allein verursacht er 54 % der Inertia (29
von 53 km²). Ohne ihn wäre die Inertia 22 km²; die Silhouette würde sich nur von 0,69 auf 0,74 ändern. Quadrierte
Abstände machen die Inertia sehr empfindlich für einzelne ferne Punkte; die Silhouette mittelt über alle Punkte und
merkt es kaum. Im Modus Algorithmus mit k = 3 gibt K-Means dem fernen Punkt einen eigenen Cluster, und jedes Maß
findet das gut: Ein „Cluster“ aus einem Punkt ist oft ein Ausreißer, keine Gruppe.

**Gruppen aus Gruppen.** Vier Gruppen in zwei Paaren. Deine Gruppierung (vier Gruppen) hat eine Silhouette von 0,60,
K-Means mit k = 2, ein Cluster pro Paar, kommt aber auf 0,72, und auch Davies-Bouldin bevorzugt zwei.
Calinski-Harabasz bevorzugt vier, und die Inertia-Kurve knickt zweimal ab, bei 2 und bei 4. Stell **Cluster** auf 2 und mal jedes Paar in einer Farbe:
Du bekommst dieselbe Gruppierung wie K-Means mit k = 2, und deine grünen Rauten landen bei k = 2 auf seinen Kurven. Beide Antworten sind
vernünftig: Die Daten haben Struktur auf zwei Ebenen, und die Maße sind sich nur uneinig, welche Ebene die „richtige“
ist. Das entscheidest du, nicht sie.

**Zwei Monde.** Die beiden Monde sind die natürliche Gruppierung, aber jedes Maß bevorzugt den geraden Schnitt von
K-Means: Silhouette 0,48 statt 0,29, niedrigere Inertia, besseres Calinski-Harabasz und Davies-Bouldin. Alle vier
Maße belohnen runde, kompakte, gut getrennte Gruppen. Bei langen, gekrümmten oder verschachtelten Formen bevorzugen
sie die falsche Antwort; sie taugen also nur für die Art von Clustern, für die sie gebaut sind.

**Einheiten.** Stell die Einheit von km auf m um. Das Bild bleibt gleich, aber die Inertia wächst um den Faktor eine
Million. Silhouette, Calinski-Harabasz und Davies-Bouldin sind Verhältnisse von Abständen und ändern sich nicht. Die
Inertia kann nur Gruppierungen derselben Daten in derselben Einheit vergleichen, nie zwei Datensätze.

---

## Kannst du K-Means schlagen?

K-Means sucht die Gruppierung mit der kleinsten Inertia, und sonst nichts. Bei der Inertia kannst du also höchstens
gleichziehen, nie gewinnen. Dasselbe gilt für Calinski-Harabasz: B + W ist die gesamte Streuung der Daten, die keine
Gruppierung ändert, und so ist CH bei fester Gruppenzahl genau dann hoch, wenn die Inertia niedrig ist. Silhouette und
Davies-Bouldin messen etwas anderes, und bei ihnen kannst du K-Means manchmal von Hand schlagen.

- **Klare Gruppen, 4 Gruppen:** K-Means schneidet 4 Punkte von der nordöstlichen Gruppe ab. Stell **Cluster** auf 4
  und mal nur den obersten Punkt dieser Gruppe (bei 10 km Nord) in der neuen Farbe. Deine Inertia ist fast gleich
  (23,7 gegen 23,6 km²), aber deine Silhouette ist 0,69 gegen 0,62, und dein Davies-Bouldin ist 0,30 gegen 0,61,
  sogar besser als die 0,33 der drei wahren Gruppen.
- **Zwei Monde, 2 Gruppen:** Mal die 6 Punkte östlich von 8 km in einer Farbe und alle anderen in der anderen.
  Davies-Bouldin sinkt auf 0,60, unter die 0,78 von K-Means, obwohl die Gruppierung klar schlechter ist: Silhouette
  0,33 statt 0,48, Inertia 194 statt 108 km².

Beide Siege nutzen eine winzige Gruppe. Der vierte Cluster von K-Means schneidet eine runde Gruppe in zwei Hälften,
die dicht beieinander liegen, also bekommen beide Hälften niedrige Silhouetten; ein einzelner Punkt kostet nur diesen
Punkt (seine Silhouette ist 0) und lässt den Rest heil. Davies-Bouldin bewertet jede Gruppe nach ihrer Streuung σ,
und eine kleine, enge Gruppe hat fast keine. Wer einen Algorithmus bei einem Maß schlägt, zeigt, dass Maß und
Algorithmus Verschiedenes wollen, nicht, dass die eigene Gruppierung besser ist.

<TryThis>

- **Klare Gruppen:** Zieh mit **Punkte verschieben** einen Punkt in die leere Fläche zwischen zwei Gruppen. Welchem Wert nähert sich seine Silhouette?
- **Klare Gruppen:** Zieh einen Punkt in eine andere Gruppe und mal ihn dann in der Farbe dieser Gruppe. Vergleiche die Inertia vorher und nachher.
- **Dicht beieinander:** Zieh die Gruppen auseinander und schieb sie ineinander, bis sie sich überlappen. Wann fällt die mittlere Silhouette unter 0,3? Ändert sich die Inertia dabei irgendwann?
- **Ein ferner Punkt:** Zieh den fernen Punkt zurück zu seiner Gruppe. Wie stark sinkt die Inertia, wie stark steigt die Silhouette?
- **Gruppen aus Gruppen:** Zieh im Modus Algorithmus die beiden Gruppen eines Paars auseinander, bis das Silhouetten-Diagramm ein anderes k bevorzugt.
- **Zwei Monde:** Mal die Monde zu einem geraden Schnitt wie dem von K-Means um. Werden die Maße besser?
- **Klare Gruppen:** Stell **Cluster** auf 4 und finde eine Gruppierung, die K-Means bei der Silhouette schlägt. Versuch dasselbe dann bei **Ein ferner Punkt** mit 3 Gruppen.
- Stell **Cluster** auf 1. Welche Maße bleiben übrig, und wo ist deine Raute?
- Wechsle in irgendeinem Beispiel zu Algorithmus und stell k eins über die „wahre“ Anzahl. Welches Maß bestraft den zusätzlichen Cluster am deutlichsten?

</TryThis>

---

## Wie viele Cluster? Die Gap-Statistik

Silhouette, Calinski-Harabasz und Davies-Bouldin brauchen mindestens zwei Cluster. Sie können also nie antworten:
„Hier gibt es keine Gruppen.“ Die Inertia gibt es auch für k = 1, aber sie fällt mit wachsendem k immer, auch bei
Daten ganz ohne Gruppen. Die **Gap-Statistik** macht daraus einen Vergleich: Wie viel schneller fällt die Inertia bei
_deinen_ Daten als bei zufälligen Daten an derselben Stelle?

- Zieh **Referenzdatensätze**: so viele Punkte wie die Daten, gleichverteilt in dem Kasten, der die Daten umfasst.
  Sie haben von vornherein keine Gruppen.
- Lass K-Means für k = 1 … 6 auf den Daten und auf jedem Referenzdatensatz laufen und nimm den Logarithmus der
  Inertia, log W.
- Die **Lücke** (gap) bei k ist das mittlere log W der Referenzdatensätze minus log W der Daten. Eine große Lücke
  heißt: Deine Cluster sind viel enger, als zufällige Daten es erlauben würden.
- Wähle das **kleinste** k, dessen Lücke vom nächsten k nicht deutlich übertroffen wird: Gap(k) ≥ Gap(k + 1) −
  s(k + 1), wobei s die Streuung von log W über die Referenzdatensätze ist.

Links siehst du die Daten, rechts einen der 20 Referenzdatensätze, beide mit demselben k geclustert. Im Modus **Du**
ziehst du Punkte und wählst k; im gestrichelten Kasten werden die Referenzpunkte gezogen. Im Modus **Algorithmus**
wird die Regel Schritt für Schritt geprüft, von k = 1 aufwärts, bis sie stoppt.

<GapStatistic />

- **Eine Wolke:** Es gibt keine Gruppen, und die Lücke fällt schon ab k = 1 (0,25, 0,16, 0,14, …). Die Regel stoppt
  sofort: k = 1. Die Silhouette kennt kein k = 1; ihr bester Wert ist 0,40 bei k = 3, eine Zahl, die nach schwachen
  Gruppen aussieht, die es nicht gibt.
- **Klare Gruppen:** Die Lücke springt von −0,02 bei k = 2 auf 1,26 bei k = 3, und k = 3 ist klar die größte.
  Trotzdem wählt die Regel k = 1: Bei drei Gruppen im Dreieck hilft eine Teilung in zwei nicht mehr als bei
  zufälligen Punkten, also gilt Gap(1) ≥ Gap(2) − s(2), und die Regel stoppt, bevor sie k = 3 überhaupt sieht. Das
  kleinste k zu nehmen macht die Gap-Statistik vorsichtig, manchmal zu vorsichtig.
- **Gruppen aus Gruppen:** Die Regel wählt die zwei Paare (k = 2), die größte Lücke liegt bei k = 4. Wie die anderen
  Maße sieht sie beide Ebenen; die Regel bevorzugt nur die gröbere.
- **Ein ferner Punkt:** k = 3. Der ferne Punkt bekommt einen eigenen Cluster, wie bei allen anderen Maßen.
- **Zwei Monde:** Alle Lücken bleiben klein (unter 0,3), und die Regel sagt k = 1. Gleichverteilte Referenzdaten in
  einem Kasten sind ein schlechtes Modell für zwei gebogene Bänder: Für die Gap-Statistik sind sie nicht deutlich
  enger als zufällige Punkte.

<TryThis>

- **Eine Wolke:** Zieh ein Dutzend Punkte zu einer engen Gruppe in einer Ecke zusammen. Ab wann verlässt die Regel k = 1?
- **Klare Gruppen:** Sieh dir das Diagramm von log W an. Wo ist der Abstand zwischen der durchgezogenen und der gestrichelten Linie am größten, und warum ist der Schritt von k = 1 zu 2 so klein?
- **Dicht beieinander:** Zieh die beiden Gruppen ineinander, bis die Regel k = 1 wählt.
- **Beliebiges Beispiel:** Klick dich durch die Referenzdatensätze. Wie stark schwankt log W zwischen ihnen, und wie zeigt sich diese Streuung als Fehlerbalken?

</TryThis>

Mit W_k der Inertia der besten K-Means-Lösung mit k Clustern, W*_kb der von Referenzdatensatz b und B
Referenzdatensätzen:

<Formula tex={String.raw`\text{Gap}(k) = \frac{1}{B}\sum_{b=1}^{B} \log W^*_{kb} - \log W_k, \qquad s_k = \text{sd}_b\!\left(\log W^*_{kb}\right)\sqrt{1 + 1/B}`} />

<Formula tex={String.raw`\hat k = \min\{\,k : \text{Gap}(k) \ge \text{Gap}(k+1) - s_{k+1}\,\}`} />

scikit-learn hat keine Funktion für die Gap-Statistik, aber mit `KMeans` sind es nur wenige Zeilen (siehe den
Python-Code). Der Referenzkasten lässt sich auch an den Hauptkomponenten der Daten ausrichten; das hilft bei schräg
liegenden, länglichen Clustern.

---

## Bewerten mit bekannten Gruppen

Manchmal kennst du die wahren Gruppen doch, zumindest für einen Teil der Daten: eine beschriftete Stichprobe, ein
Benchmark oder Daten, die du selbst gebaut hast. Dann kann ein **externes** Maß eine Gruppierung direkt mit ihnen
vergleichen. „Richtige Antworten“ zu zählen geht nicht, denn Clusternummern bedeuten nichts: Ob die Cluster 1, 2, 3 oder
3, 1, 2 heißen, ist dieselbe Gruppierung. Externe Maße schauen deshalb darauf, was beide Gruppierungen über dieselben
Punkte sagen.

- Der **Rand-Index** betrachtet jedes Punktpaar: Sind sich beide Gruppierungen einig, ob die zwei zusammengehören? Er
  ist der Anteil der Paare, bei denen sie übereinstimmen.
- Der **Adjusted Rand Index** (ARI) zieht ab, was zufällige Labels erreichen würden, und skaliert neu: 1 für dieselbe
  Gruppierung, etwa 0 für Zufall, negativ für schlechter als Zufall.
- Die **normalisierte Transinformation** (NMI) fragt, wie viel der Cluster eines Punkts über seine wahre Gruppe verrät,
  von 0 (nichts) bis 1 (alles). Sie ist der Mittelwert zweier Hälften: **Homogenität** (jeder Cluster enthält nur eine
  wahre Gruppe) und **Vollständigkeit** (jede wahre Gruppe liegt in einem einzigen Cluster).
- Die **adjustierte Transinformation** (AMI) macht für die NMI, was der ARI für den Rand-Index macht: Sie zieht die
  Transinformation ab, die zufällige Labels mit denselben Clustergrößen mit den wahren Gruppen teilen würden. Zufall
  ergibt also etwa 0.

Unten stammen 36 Punkte aus drei Gruppen A, B und C; A und B berühren sich. Die Form eines Punkts ist seine wahre Gruppe,
die Farbe sein Cluster. Klick im Modus **Du** Punkte an, um sie in einen anderen Cluster zu schieben, oder starte mit
einer Vorgabe. Im Modus **Algorithmus** gruppiert K-Means sie für k = 2 bis 5. Die Tabelle zeigt, wie sich die wahren
Gruppen auf die Cluster verteilen.

<ExternalScores />

- **Wahre Gruppen:** Jedes Maß ist 1.
- **K-Means, k = 3:** Drei Punkte von B landen bei A. ARI 0,77, NMI 0,82, AMI 0,81. Eine gute Gruppierung, aber nicht die wahre,
  und das kann dir nur ein externes Maß sagen.
- **A und B verschmelzen:** Die Vollständigkeit bleibt 1 (keine Gruppe wird zerschnitten), die Homogenität fällt auf
  0,58 (ein Cluster enthält zwei Gruppen). ARI 0,56, NMI 0,73.
- **C teilen:** das Gegenteil. Die Homogenität bleibt 1, die Vollständigkeit fällt auf 0,83. ARI 0,86, NMI 0,90. Eine
  Gruppe zu teilen kostet weniger, als zwei zu verschmelzen, weil weniger Paare betroffen sind.
- **Zufällige Labels** mit drei Clustern erreichen einen Rand-Index von etwa 0,56 und eine NMI von etwa 0,06, obwohl sie
  nichts über die Gruppen wissen. Das Diagramm zeigt, dass beide mit der Zahl zufälliger Cluster wachsen (bei 12: 0,65
  und 0,21). Nur ARI und AMI (gestrichelt) bleiben bei 0. Nimm die bereinigten Maße, wenn du Gruppierungen mit
  unterschiedlich vielen Clustern vergleichst.

<TryThis>

- Drück **A und B verschmelzen** und dann **C teilen**. Welches von Homogenität und Vollständigkeit fällt jeweils, und warum?
- Klick ausgehend von den wahren Gruppen einen Punkt von A so lange an, bis er eine eigene Farbe hat (ein Cluster mit einem Punkt). Welches Maß merkt das kaum, welches schon?
- Drück ein paarmal **Zufällige Labels**. Wie weit bleiben Rand-Index und NMI von 0 entfernt, und ARI und AMI?
- Geh im Modus **Algorithmus** von k = 3 auf k = 5. Wie ändern sich Homogenität und Vollständigkeit?
- Versuch, den ARI von K-Means (0,77) von Hand zu schlagen, ohne einfach die wahren Gruppen zu kopieren: Korrigiere nur die Punkte, wo sich A und B berühren.

</TryThis>

Mit n_ij Punkten in wahrer Gruppe i und Cluster j, Zeilensummen a_i, Spaltensummen b_j und n Punkten insgesamt
vergleicht der ARI die Paare, die beide Gruppierungen zusammenlegen, mit dem, was Zufall ergäbe:

<Formula tex={String.raw`\text{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - E}{\tfrac12\left[\sum_i\binom{a_i}{2} + \sum_j\binom{b_j}{2}\right] - E}, \qquad E = \frac{\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}}{\binom{n}{2}}`} />

Die NMI teilt die Transinformation I(Y; C) der wahren Gruppen Y und der Cluster C durch den Mittelwert ihrer Entropien:

<Formula tex={String.raw`\text{NMI} = \frac{I(Y; C)}{\tfrac12\left[H(Y) + H(C)\right]}, \qquad h = \frac{I(Y; C)}{H(Y)}, \quad c = \frac{I(Y; C)}{H(C)}`} />

Die AMI zieht E[I] ab, die Transinformation, die zufällige Gruppierungen mit denselben Gruppen- und Clustergrößen im
Mittel haben:

<Formula tex={String.raw`\text{AMI} = \frac{I(Y; C) - E[I]}{\tfrac12\left[H(Y) + H(C)\right] - E[I]}`} />

---

## Andere Verfahren, dieselben Maße

Bisher kam jede Gruppierung von K-Means oder von dir. Die internen Maße nehmen aber beliebige Labels. Du kannst mit
ihnen also auch Verfahren vergleichen: Ward und Single Linkage aus dem hierarchischen Clustern (in k Cluster
geschnitten) und DBSCAN. DBSCAN bringt ein eigenes Problem mit: Seine **Rauschpunkte** (Label −1) gehören zu keinem
Cluster. Es gibt drei Wege, sie zu bewerten, und jeder ergibt eine andere Zahl:

- **Weglassen:** Bewerte nur die Punkte, die DBSCAN behalten hat. Die schwierigsten Punkte sind weg, also steigt der
  Wert.
- **Als ein Cluster:** Behalte −1 als einen weiteren Cluster. Das passiert, wenn du die Labels von DBSCAN unverändert
  an `silhouette_score` übergibst. Verstreute Rauschpunkte ergeben einen sehr lockeren „Cluster“, also fällt der
  Wert.
- **Jeder allein:** Jeder Rauschpunkt ist ein eigener Cluster, mit Silhouette 0.

Im Modus **Du** wählst du ein Verfahren und seine Einstellungen; Rauschpunkte sind graue Kreuze. Die Anzeigetafel
vergleicht die Silhouette mit der der wahren Gruppen, und die letzte Zeile zeigt den Adjusted Rand Index gegen sie,
den die internen Maße nie sehen. Im Modus **Algorithmus** wird jedes Verfahren über ein Raster von Einstellungen auf
die beste Silhouette eingestellt.

<ScoresAcross />

- **Klare Gruppen:** K-Means, Ward und Single Linkage finden alle die drei Gruppen (Silhouette 0,75, ARI 1). DBSCAN
  mit eps 0,7 und `min_samples` 5 erklärt 14 der 36 Punkte zu Rauschen. Lässt du sie weg, ist die Silhouette 0,85,
  _besser_ als die der wahren Gruppen; zählst du sie als Cluster, ist sie 0,25. Dieselbe Clusterung, drei sehr
  verschiedene Werte.
- **Auf die Silhouette eingestellt, Rauschen weggelassen,** nimmt DBSCAN immer das kleinste eps: zwei winzige, dichte
  Cluster, mehr als 80 % Rauschen, Silhouette über 0,9, ARI nahe 0. Rauschen wegzulassen belohnt es, Punkte
  wegzuwerfen. Begrenze das Rauschen (hier auf 10 %) oder nenne den Rauschanteil neben dem Wert.
- **Zwei Monde:** Single Linkage und DBSCAN mit eps 0,9 finden die beiden Monde genau (ARI 1). Ihre Silhouette ist
  nur 0,29, während der gerade Schnitt von K-Means 0,48 erreicht, mit einem ARI von 0,26. Auf die Silhouette
  eingestellt, entfernt sich jedes Verfahren von den Monden. Die internen Maße können Verfahren nicht beurteilen, die
  für Formen gemacht sind, die sie nicht belohnen.

<TryThis>

- **Klare Gruppen, DBSCAN:** Stell eps auf 0,7 und `min_samples` auf 5 und wechsle zwischen den drei Wegen, das Rauschen zu bewerten. Welchen würdest du berichten?
- **Ein ferner Punkt, DBSCAN:** Mit eps 0,9 und `min_samples` 3 ist der ferne Punkt der einzige Rauschpunkt. Welcher Umgang mit dem Rauschen ändert den Wert am stärksten, und warum so wenig?
- **Zwei Monde:** Vergleiche Single Linkage und Ward mit k = 2. Welches findet die Monde, und welches hat die höhere Silhouette?
- Vergleiche im Modus **Algorithmus** die Zeilen „Rauschen weggelassen“ und „≤ 10 % Rauschen“ in jedem Beispiel.

</TryThis>

---

## Die vier Maße

Inertia, mit μ_c(i) der Mitte (dem Mittelwert) der Gruppe von Punkt i:

<Formula tex={String.raw`W = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2`} />

Silhouette von Punkt i, mit a(i) dem mittleren Abstand zu den anderen Punkten der eigenen Gruppe und b(i) dem
mittleren Abstand zu den Punkten der nächsten anderen Gruppe. Der Silhouettenkoeffizient ist der Mittelwert der s(i),
und ein Punkt allein in seiner Gruppe bekommt 0:

<Formula tex={String.raw`s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}}`} />

Calinski-Harabasz vergleicht die Streuung zwischen den Gruppenmitten (B, jede Mitte gewichtet mit ihrer Gruppengröße
n_j und gemessen vom Gesamtmittel μ) mit der Streuung innerhalb der Gruppen (W, der Inertia), für k Gruppen und n
Punkte. Höher ist besser:

<Formula tex={String.raw`CH = \frac{B / (k - 1)}{W / (n - k)}, \qquad B = \sum_{j=1}^{k} n_j \lVert \mu_j - \mu \rVert^2`} />

Davies-Bouldin schaut für jede Gruppe auf ihren schlimmsten Nachbarn: σ_j ist der mittlere Abstand der Punkte von
Gruppe j zu ihrer Mitte. Niedriger ist besser, 0 ist das Minimum:

<Formula tex={String.raw`DB = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \frac{\sigma_i + \sigma_j}{\lVert \mu_i - \mu_j \rVert}`} />

Alle vier sind **interne** Maße: Sie verwenden nur die Punkte. Wenn du die wahren Gruppen kennst, nimm stattdessen
ein **externes** Maß (siehe den Abschnitt oben). In scikit-learn heißen die internen Maße `silhouette_score`, `silhouette_samples`,
`calinski_harabasz_score` und `davies_bouldin_score` in `sklearn.metrics`, und die Inertia ist
`KMeans(...).inertia_`.

**Fazit:** Die Inertia misst nur, wie eng die Gruppen sind, wächst mit quadrierten Abständen und der Einheit und sinkt
immer, wenn k wächst. K-Means minimiert nur die Inertia (und damit Calinski-Harabasz), also kann eine Gruppierung von
Hand es bei der Silhouette oder Davies-Bouldin schlagen, oft mit einer winzigen Gruppe. Silhouette, Calinski-Harabasz und Davies-Bouldin messen auch die Trennung und hängen nicht von
der Einheit ab, sie können also ein k vorschlagen. Sie können sich aber uneinig sein, wenn die Daten Struktur auf
mehreren Ebenen haben, und alle bevorzugen runde, kompakte Gruppen. Die Gap-Statistik vergleicht die Inertia mit
zufälligen Daten und kann als einzige „keine Gruppen“ (k = 1) antworten, aber ihre Regel stoppt womöglich vor der
größten Lücke. Nutze sie als Hinweise und schau dir immer die Gruppen selbst an.
