<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Eine Bank hat ein Modell, das vorhersagt, ob ein Kredit zurückgezahlt wird. Es sieht sechs Dinge pro Antrag: Einkommen,
Schuldenquote, Jahre im Job, Alter, Bezirk und die Antragsnummer. Auf welche davon stützt sich das Modell wirklich?

Ein Weg, das herauszufinden, braucht nur die Vorhersagen des Modells. Nimm die Test-Anträge und **mische eine
Spalte**: Alle Antragstellenden behalten ihre übrigen Werte, bekommen aber zum Beispiel das Einkommen einer zufälligen
anderen Person. Die Werte der Spalte sind alle noch da, nur ihre Verbindung zum Ergebnis ist gekappt. Hat sich das
Modell auf das Einkommen gestützt, sinkt jetzt seine Genauigkeit. Hat es das Einkommen ignoriert, passiert nichts. Der
Rückgang der Genauigkeit ist die **Permutation Importance** dieses Merkmals.

Im Modus **Du** ordnest du zuerst die sechs Merkmale danach, wie stark du glaubst, dass sich das Modell auf sie stützt.
Dann drückst du neben einem Merkmal auf **Mischen**. Jeder Klick zieht eine neue zufällige Mischung dieser Spalte und
zeigt die Genauigkeit auf den Testzeilen mit gemischter Spalte, neben der Basis-Genauigkeit. Die kleine Tabelle zeigt
die ersten sechs Testzeilen davor und danach, damit du siehst, welche Werte gewandert und welche Entscheidungen
gekippt sind. Das Scoreboard vergleicht dein Ranking mit dem des Algorithmus.

<Simulation />

Wechsle zu **Algorithmus**. Er mischt jede Spalte zehnmal, jedes Mal mit denselben zehn Mischungen, und zeigt den
mittleren Rückgang als Balken, die Streuung der zehn Wiederholungen als Punkte und Whisker. Darunter steht die
**eingebaute Impurity-Wichtigkeit** des Modells: wie stark die Splits eines Merkmals die Bäume beim Training
verbessert haben.

Die beiden Diagramme widersprechen sich, und das ist der Punkt. Die Antragsnummer vergibt die Bank selbst, sie ist reines
Rauschen. Das Modell teilt trotzdem an ihr, denn mit 240 Trainingszeilen findet es Splits, die zufällig passen. Die
eingebaute Wichtigkeit gibt ihr deshalb 0,170, Platz drei, knapp vor den Jahren im Job (0,167). Auf den
Testzeilen ändert das Mischen die Genauigkeit um weniger als einen Punkt, in beide Richtungen. Das Modell hat im
Training Rauschen auswendig gelernt, und die Testzeilen zeigen, dass dieses Rauschen nichts nützt.

Der Schalter **Berechnet auf** zeigt die andere Hälfte der Lektion. Auf den **Trainingszeilen** bekommt die
Antragsnummer eine Permutation Importance von 7 Punkten, mehr als Alter oder Bezirk. Die Genauigkeit liegt dort bei
90 %, auf den Testzeilen bei 72,5 %, und das Mischen der Nummer zerstört genau den auswendig gelernten Teil. Auf Daten,
die das Modell schon gesehen hat, bekommt alles Anerkennung, was es auswendig gelernt hat. Berechne die Permutation
Importance deshalb auf zurückgehaltenen Daten.

Zwei Grenzen solltest du kennen. Die Testmenge hat nur 120 Zeilen, die Zahlen schwanken also mit der Mischung: Die
Whisker zeigen, wie stark, und ein Rückgang unterhalb des Whiskers ist kein Rückgang. Und **korrelierte Merkmale teilen
sich ihre Wichtigkeit**. Alter und Jahre im Job laufen zusammen (Korrelation 0,79). Mischst du eines, kann das Modell
sich auf das andere stützen. Beide können dadurch weniger wichtig aussehen, als sie sind, und ein Merkmal mit echtem
Effekt kann nahe null landen, weil ein Zwilling einspringt.

---

## Die Spalte stattdessen weglassen

Stelle **Beispiel** auf **Weglassen & neu trainieren**. Statt eine Spalte des einen trainierten Modells zu mischen,
**trainierst du das Modell ohne diese Spalte neu** und bewertest es auf denselben Testzeilen. Der Unterschied zum vollen
Modell ist die **Drop-Column-Wichtigkeit** des Merkmals. Beide Diagramme dieses Beispiels messen den **Log Loss**, nicht
die Genauigkeit: Ein Neutraining verschiebt viele knappe Wahrscheinlichkeiten ein wenig, die Genauigkeit zählt aber nur
die, die 0,5 überqueren, und springt deshalb auf 120 Zeilen um ganze Entscheidungen. Der Log Loss reagiert auf jede
Wahrscheinlichkeit.

Die beiden Methoden beantworten verschiedene Fragen. Die Permutation Importance fragt, wie sehr **dieses trainierte
Modell** eine Spalte **nutzt**. Die Drop-Column-Wichtigkeit fragt, wie sehr **das Modell** sie **braucht**: ob ein ohne sie
trainiertes Modell genauso gut sein kann. Einkommen (0,109) und Schuldenquote (0,071) werden so oder so gebraucht. Beim
Rest gehen die Antworten auseinander:

- Die Jahre im Job bekommen eine Permutation Importance von 0,060, aber eine Drop-Column-Wichtigkeit von nur 0,006, das
  Alter 0,027 gegenüber 0,002. Das trainierte Modell stützt sich auf sie, doch ein Modell, das ohne eines von beiden
  trainiert wird, nutzt das andere oder die übrigen Spalten und verliert fast nichts. Selbst beide zusammen wegzulassen
  schadet hier nicht (−0,005): Mit 240 Trainingszeilen ist der kleine echte Effekt der Jahre im Job sein Rauschen nicht
  wert.
- Die Antragsnummer bekommt beim Mischen 0,026, weil die Vorhersagen des Modells von ihr abhängen und das Mischen
  Rauschen hinzufügt. Weggelassen landet sie **negativ** (−0,011): Das Modell ist ohne sie besser. Die
  Drop-Column-Wichtigkeit zeigt das auswendig gelernte Rauschen am direktesten.

Die Drop-Column-Wichtigkeit hat ihren Preis: ein komplettes Neutraining pro Merkmal, hier sieben Boosting-Modelle statt
einem. Bei vielen Merkmalen oder einem langsamen Modell summiert sich das, deshalb ist die Permutation Importance das
Werkzeug für den Alltag.

<TryThis>

- Ordne die sechs Merkmale, bevor du etwas mischst. Mische dann jedes einige Male. Reicht eine Mischung, oder springen die Ergebnisse?
- Mische das Einkommen mehrmals und sieh dir die Tabelle an. Welche Zeilen ändern ihre Entscheidung, und was haben sie gemeinsam?
- Mische Bezirk und Antragsnummer. Liegt die Genauigkeit manchmal _über_ der Basis? Was bedeutet ein negativer Rückgang?
- Wechsle zu Algorithmus. Welches Merkmal steht im Permutations-Diagramm vorn, welches im eingebauten? Wo landet die Antragsnummer jeweils?
- Stelle **Berechnet auf** auf Trainingszeilen. Welche Balken wachsen am stärksten, und was sagt das darüber, was das Modell auswendig gelernt hat?
- Das Alter hat in diesen Daten keinen eigenen Effekt, nur die Jahre im Job. Warum bekommt das Alter trotzdem eine kleine Permutation Importance?
- Sieh dir die Whisker auf den Testzeilen an: Welche Nachbarn im Ranking sind zu knapp, um sie zu unterscheiden?
- Wechsle zu **Weglassen & neu trainieren** und ordne die Merkmale neu, diesmal danach, wie sehr das Modell sie _braucht_. Lass dann jedes weg. Welches Merkmal kostet weniger als erwartet?
- Vergleiche die beiden Diagramme im Modus Algorithmus. Welche Merkmale nutzt das trainierte Modell stärker, als es sie braucht?
- Warum kann die Antragsnummer weggelassen negativ ausfallen, gemischt aber positiv?

</TryThis>

---

## Die Formel

Sei _s_ der Score des Modells (hier die Genauigkeit) auf den Daten und _s<sub>k,j</sub>_ der Score, nachdem Spalte _j_ in
Wiederholung _k_ von _K_ gemischt wurde:

<Formula tex={String.raw`\text{Wichtigkeit}_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}`} />

Die Drop-Column-Wichtigkeit ersetzt den gemischten Score durch den Score _s<sub>−j</sub>_ eines Modells, das ohne Spalte
_j_ neu trainiert wurde (mit dem Log Loss als Score dreht sich das Vorzeichen um, damit ein größerer Verlust eine größere
Wichtigkeit bedeutet):

<Formula tex={String.raw`\text{Wichtigkeit}_j^{\text{drop}} = s - s_{-j}`} />

---

## Fazit

Die Permutation Importance stellt dem Modell eine faire Frage: Wie viel schlechter bist du ohne die Information dieser
Spalte? Sie braucht keinen Blick ins Innere des Modells, funktioniert mit jedem Score und belohnt, auf zurückgehaltenen
Daten berechnet, kein auswendig gelerntes Rauschen wie die eingebaute Wichtigkeit. Lies sie zusammen mit ihrer Streuung
und denk daran, dass korrelierte Merkmale sich die Anerkennung teilen. Willst du wissen, ob das Modell ohne ein Merkmal auskommt, lass es weg und trainiere neu:
Das kostet ein Training pro Merkmal, trennt aber Nutzen von Brauchen.
