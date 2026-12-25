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

<TryThis>

- Ordne die sechs Merkmale, bevor du etwas mischst. Mische dann jedes einige Male. Reicht eine Mischung, oder springen die Ergebnisse?
- Mische das Einkommen mehrmals und sieh dir die Tabelle an. Welche Zeilen ändern ihre Entscheidung, und was haben sie gemeinsam?
- Mische Bezirk und Antragsnummer. Liegt die Genauigkeit manchmal _über_ der Basis? Was bedeutet ein negativer Rückgang?
- Wechsle zu Algorithmus. Welches Merkmal steht im Permutations-Diagramm vorn, welches im eingebauten? Wo landet die Antragsnummer jeweils?
- Stelle **Berechnet auf** auf Trainingszeilen. Welche Balken wachsen am stärksten, und was sagt das darüber, was das Modell auswendig gelernt hat?
- Das Alter hat in diesen Daten keinen eigenen Effekt, nur die Jahre im Job. Warum bekommt das Alter trotzdem eine kleine Permutation Importance?
- Sieh dir die Whisker auf den Testzeilen an: Welche Nachbarn im Ranking sind zu knapp, um sie zu unterscheiden?

</TryThis>

## Die Formel

Sei _s_ der Score des Modells (hier die Genauigkeit) auf den Daten und _s<sub>k,j</sub>_ der Score, nachdem Spalte _j_ in
Wiederholung _k_ von _K_ gemischt wurde:

<Formula tex={String.raw`\text{Wichtigkeit}_j = s - \frac{1}{K}\sum_{k=1}^{K} s_{k,j}`} />

## Fazit

Die Permutation Importance stellt dem Modell eine faire Frage: Wie viel schlechter bist du ohne die Information dieser
Spalte? Sie braucht keinen Blick ins Innere des Modells, funktioniert mit jedem Score und belohnt, auf zurückgehaltenen
Daten berechnet, kein auswendig gelerntes Rauschen wie die eingebaute Wichtigkeit. Lies sie zusammen mit ihrer Streuung
und denk daran, dass korrelierte Merkmale sich die Anerkennung teilen.
