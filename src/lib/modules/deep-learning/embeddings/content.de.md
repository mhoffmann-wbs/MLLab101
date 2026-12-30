<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Kategorie wie eine Zutat, ein Produkt, ein Wort oder ein Nutzer ist für den Computer nur eine Id. Machst du daraus
One-Hot-Codes (siehe **Kategorien kodieren**), unterscheiden sich je zwei Kategorien genau gleich stark: Mehl ist von
Butter so weit entfernt wie von Salat. Damit geht verloren, was du am liebsten wüsstest, nämlich welche Kategorien sich
ähnlich verhalten.

Ein **Embedding** gibt stattdessen jeder Kategorie einen Punkt, und zwar so, dass Kategorien, die ähnlich gebraucht
werden, nah beieinander liegen. Die Punkte entwirft niemand von Hand, sie werden aus Daten gelernt. Hier sind die Daten
Rezepte: zwölf Zutaten und 114 Gerichte (Backen, Frühstück und Salat; einige Zutaten wie Ei, Milch und Zucker gehören
zu mehr als einer Art). Zwei Zutaten, die im selben Gericht waren, bilden ein Paar, insgesamt sind es 1070 geordnete
Paare. Dieselbe Idee gibt Wörtern, Produkten oder Nutzern ihre Vektoren, meist mit viel mehr als zwei Dimensionen; hier
halten zwei das Bild zeichenbar.

Das Modell hinter der Karte ist ein Ratespiel. Zu einer Zutat _a_ sagt es voraus, welche andere Zutat ihr Partner ist,
und zwar allein aus Abständen: Je näher eine Zutat an _a_ liegt, desto wahrscheinlicher wird sie genannt. Der Wert, der
**Verlust**, ist der Mittelwert von −log P(Partner | _a_) über alle beobachteten Paare. Eine Karte ist gut, wenn die
Partner, die wirklich vorkamen, hohe Wahrscheinlichkeiten bekommen.

Im Modus **Du** platzierst du die Zutaten selbst. Zieh die Punkte, oder wähle einen aus und bewege ihn mit den
Pfeiltasten. Wählst du eine Zutat aus, zeigt die rechte Seite das, was der Verlust vergleicht: wie oft jede andere Zutat
in den Rezepten ihr Partner war (blau) gegen das, was deine Karte vorhersagt (grün). Der Zoom-Regler skaliert deine ganze
Karte um ihre Mitte, du kannst also erst die Gruppen anordnen und danach den richtigen Maßstab finden. Der Start ist ein
Kreis mit Radius 1,5, auf dem sich Back-, Frühstücks- und Salatzutaten abwechseln, er ist also nicht schon gelöst: Sein
Verlust ist 5,55, viel schlechter als Raten.

<Simulation />

Im Modus **Algorithmus** beginnen die Punkte in einem kleinen Haufen nahe der Mitte, der fast genau den Wert des
gleichverteilten Ratens hat. Dann bewegt Adam Schritt für Schritt alle zwölf Punkte, um denselben Verlust zu senken. Ist
Schritt 200 erreicht, wird die gelernte Karte über deine gelegt, damit du sie vergleichen kannst.

<TryThis>

- Drück im Modus **Du** auf **Alle auf einen Punkt**. Der Verlust ist 2,398 (= log 11): Die Karte sagt nichts, sie rät gleichverteilt unter den 11 anderen Zutaten.
- Drück auf **Zurück zum Kreis** und bring die drei Gruppen zusammen: Mehl, Zucker und Butter; Haferflocken, Honig und Milch; Salat, Tomate, Gurke, Olivenöl und Käse. Wenn du die Gruppen 3 oder 4 Einheiten auseinander lässt, ist der Verlust besser oder schlechter als bei allen auf einem Punkt? Verkleinere dann mit dem Zoom-Regler die Karte und such den kleinsten Verlust.
- Warum ist eine Karte mit den richtigen Gruppen, aber großen Abständen so schlecht? Wähle Butter und sieh dir die grünen Balken an: Was sagt deine Karte für den Salat voraus?
- Wohin setzt du das Ei? Es kommt in Back-, Frühstücks- und Salatgerichten vor. Probier es in der Backgruppe, dann in der Mitte zwischen den Gruppen, und vergleiche den Verlust.
- Wähle Käse. Er kommt nur in Salaten vor, aber mit fünf verschiedenen Partnern. Welche Balken sind auf der gelernten Karte am längsten, und wie gut passen die nächsten Nachbarn des Käses zu den Rezepten?
- Sieh im Modus **Algorithmus** auf den Verlust: Wie viele Schritte braucht er, um von 2,39 unter 2,0 zu fallen, und wie viel gewinnt er in den letzten 100 Schritten noch?
- Vergleiche bei Schritt 200 den Verlust deiner Karte mit dem der gelernten. Wie nah kommt deine beste Handkarte an 1,787, und welche Paare machen den Unterschied?
- Die gelernte Karte wird gedreht und verschoben auf deine gelegt. Ändert das ihren Verlust? Versuch, es mit der Formel für P(b | a) zu begründen.

</TryThis>

---

## Was die Zahlen zeigen

Eine Karte mit allen Punkten auf einer Stelle hat den Verlust log 11 = 2,398, und dort beginnt auch der Algorithmus
(2,393, die Punkte liegen ein wenig auseinander). Nach 10 Schritten ist der Verlust 1,954, nach 25 Schritten 1,924, nach
50 Schritten 1,798, nach 100 Schritten 1,787 und nach 200 Schritten 1,787 (1,7869). Den größten Teil der Arbeit, die
Gruppen auseinanderzubringen, erledigen die ersten Schritte; die übrigen stimmen die Abstände fein ab.

Der Verlust reagiert auf den Maßstab. Auf dieser Karte **ist Abstand Wahrscheinlichkeit**: Das Modell macht aus einem
Abstand einen Anteil, ein weit von _a_ entfernter Punkt bekommt also eine winzige Wahrscheinlichkeit. Liegen zwei
Gruppen weit auseinander, ist jedes Paar, das doch zwischen ihnen liegt (Ei, Milch und Zucker verbinden Backen,
Frühstück und Salat), für die Karte fast unmöglich, und −log einer winzigen Zahl ist groß. Eine Handkarte mit den
richtigen drei Gruppen erreicht 2,38 in einer Größe, 3,9, wenn jeder Abstand 1,5-mal so groß ist, und 1,90 bei 0,6-facher
Größe: von „schlechter als Raten“ zu gut allein durch Zoomen. Die gelernte Karte hat dieselbe Form im richtigen Maßstab:
auf doppelte Größe gestreckt steigt sie von 1,787 auf 2,615, auf die Hälfte geschrumpft auf 2,06.

Die nächsten Nachbarn auf der gelernten Karte lesen sich wie die Rezepte. Mehl liegt am nächsten bei Butter, Zucker und
Milch; Haferflocken bei Honig, Milch und Zucker; Salat bei Tomate, Olivenöl und Gurke; Käse bei Olivenöl, Tomate und
Salat. Das Ei liegt in der Mitte, mit Milch, Zucker und Olivenöl als Nachbarn: Es ist eine Brücke zwischen den Arten von
Gerichten, und die Karte muss es zwischen die Gruppen setzen. Eine sorgfältige Handkarte, mit dem Ei zwischen den
Gruppen, bleibt bei etwa 1,90 (die gelernte Karte bei 1,787), weil der Algorithmus auch die kleinen Abstände innerhalb
einer Gruppe nachstellt, die sich nach Augenmaß schwer beurteilen lassen.

Schließlich hängt der Verlust nur von Abständen ab, Drehen, Spiegeln oder Verschieben einer Karte ändert ihn also nicht.
Deshalb wird die gelernte Karte auf deine gelegt, bevor beide verglichen werden: Es ist dieselbe Karte in anderer Lage.

---

## Die Formeln

Mit _e_<sub>i</sub> als Punkt der Zutat _i_ sagt das Modell, dass die Zutat _b_ der Partner von _a_ ist, mit der
Wahrscheinlichkeit

<Formula tex={String.raw`P(b \mid a) = \frac{\exp\left(-\lVert e_a - e_b\rVert^2\right)}{\sum_{j \neq a} \exp\left(-\lVert e_a - e_j\rVert^2\right)}`} />

(ein Softmax über die negativen quadrierten Abstände; eine Zutat ist nie ihr eigener Partner). Der Verlust ist der
Mittelwert über die _N_ beobachteten geordneten Paare (_a_, _b_):

<Formula tex={String.raw`L = -\frac{1}{N}\sum_{(a,b)} \log P(b \mid a)`} />

Mit _d_<sub>aj</sub> = ‖_e_<sub>a</sub> − _e_<sub>j</sub>‖², _c_<sub>aj</sub> als Anzahl der Paare (_a_, _j_) und
_n_<sub>a</sub> = Σ<sub>j</sub> _c_<sub>aj</sub> lautet der Gradient

<Formula tex={String.raw`\frac{\partial L}{\partial d_{aj}} = \frac{c_{aj} - n_a\,P(j \mid a)}{N}, \qquad \frac{\partial d_{aj}}{\partial e_a} = 2\,(e_a - e_j)`} />

Lies den ersten Teil als Zug und Druck: Wurde _j_ öfter mit _a_ gesehen, als die Karte vorhersagt (_c_<sub>aj</sub>
größer als _n_<sub>a</sub>·P(_j_ | _a_)), ist die Ableitung negativ, der Gradientenabstieg verkleinert also den Abstand
und zieht _j_ zu _a_. Sagt die Karte _j_ öfter voraus, als es vorkam, wächst der Abstand, und _j_ wird weggeschoben. Die
Karte ist in Ruhe, wenn für jede Zutat die vorhergesagten Anteile den beobachteten entsprechen, was die beiden
Balkenreihen zeigen.

Das ist die Idee des **Stochastic Neighbour Embedding** (SNE, der Vorläufer von t-SNE), hier mit den Punkten als
Gewichten einer Embedding-Schicht. **word2vec** spielt für Wörter ein ähnliches Ratespiel, ersetzt aber den Abstand durch
ein Skalarprodukt: P(_b_ | _a_) ist ein Softmax über die Werte _u_<sub>b</sub>·_v_<sub>a</sub> zweier Vektortabellen.
Das ändert die Geometrie. Bei Abständen zählt nur die Nähe, und eine Karte lässt sich frei drehen. Bei Skalarprodukten
zählt auch die Länge eines Vektors (sie kann ein Wort mehr oder weniger vorhersagbar machen), und frei sind nur
Drehungen, die die beiden Tabellen zueinander passend halten. In beiden Fällen sind die gelernten Punkte ein
Nebenprodukt einer Vorhersageaufgabe; die **Hauptkomponentenanalyse** (siehe **PCA**) ist der lineare Verwandte, der
ganz ohne Vorhersageaufgabe auskommt.

**Fazit:** Ein Embedding ersetzt die Id einer Kategorie durch einen Punkt, der so gelernt wird, dass ähnlich gebrauchte
Kategorien nah beieinander liegen. Sein Verlust vergleicht, was die Karte für die Partner jeder Kategorie vorhersagt, mit
dem, was die Daten zeigen; auf der Karte ist Abstand also Wahrscheinlichkeit, und zu weit auseinander ist genauso falsch
wie zu nah. Die Karte ist nur bis auf Drehen, Spiegeln und Verschieben bestimmt, und dasselbe Rezept mit mehr Dimensionen
liefert die Vektoren hinter Wörtern, Produkten und Nutzern.
