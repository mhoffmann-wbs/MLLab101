<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Mehr Spalten sehen auf den Daten, mit denen du anpasst, immer besser aus. Ein lineares Modell mit einer Spalte mehr kann
seinen Trainingsfehler nur senken, selbst wenn die Spalte Rauschen ist, denn mit dem zusätzlichen Gewicht kann es sich an
alles anschmiegen, was die Zeilen zufällig enthalten. Der Trainingsfehler sagt dir also nicht, welche Spalten du behalten
sollst. Du musst das Modell auf Zeilen bewerten, die es nicht gesehen hat.

Genau das macht die **Kreuzvalidierung**. Sie teilt die Trainingszeilen in fünf Folds, passt auf vier an, bewertet auf
dem fünften und mittelt. Eine Spalte mit echtem Signal senkt diese Zahl. Eine Spalte, mit der das Modell nur Rauschen
auswendig lernt, tut es nicht.

Die Daten sind 50 Wohnungsinserate mit der Miete als Ziel und neun Kandidaten-Spalten: Wohnfläche, Entfernung zum
Zentrum, Alter des Gebäudes, Balkon, Stockwerk, Zimmerzahl, Fotos im Inserat, Länge des Straßennamens und der Tag im
Monat, an dem das Inserat erschien. Die ersten 30 Inserate sind das Trainingsset. Die letzten 20 sind ein **gesperrtes
Testset**: Du schaust sie dir einmal an, wenn du mit dem Auswählen fertig bist.

Im Modus **Du** schaltest du Spalten an und aus. Jede Menge, die du ausprobierst, wird ein Punkt im Diagramm: eine Raute
für ihren Trainings-RMSE, ein Punkt für ihren kreuzvalidierten RMSE. Das Scoreboard vergleicht den CV-RMSE deiner
aktuellen Menge mit dem besten, den der Algorithmus findet. Entsperre danach das Testset und sieh, wie deine Wahl und die
des Algorithmus bei Inseraten abschneiden, die keiner von beiden berührt hat. Du kannst es wieder sperren und weiter
probieren, aber überleg, was das mit dem Testset macht.

<Simulation />

Im Modus **Algorithmus** startet die **gierige Vorwärtsauswahl** ohne Spalten. In jedem Schritt probiert sie jede übrige
Spalte aus, bewertet das Modell mit dieser Spalte per 5-facher Kreuzvalidierung und behält die beste. Drück auf Abspielen
und sieh dir die Balken an: Sie zeigen den CV-RMSE jedes Kandidaten im Schritt, der gewählte ist hervorgehoben. Das
Diagramm verfolgt die beiden Fehler nach jedem Schritt. Der Trainingsfehler (gestrichelt) fällt mit jeder Spalte, der
CV-Fehler fällt, erreicht ein Minimum und steigt wieder, sobald Rauschspalten dazukommen. Die hellen Punkte sind der
CV-RMSE aller 512 möglichen Mengen, so siehst du, wie nah die gierige Suche an die beste herankommt. Der Algorithmus wählt
den Schritt mit dem niedrigsten CV-RMSE.

Einige Spalten lohnen einen genaueren Blick. Die Zimmerzahl folgt der Wohnfläche eng und bringt kaum etwas, sobald die
Fläche dabei ist. Und Fotos, Länge des Straßennamens und Inseratstag haben nichts mit der Miete zu tun, trotzdem mag
der Trainingsfehler sie.

<TryThis>

- Starte mit allen neun Spalten an. Schalte sie dann einzeln aus. Welche Spalten senken den CV-RMSE, und was passiert mit dem Trainings-RMSE?
- Baue die Menge, die du für richtig hältst (Wohnfläche, Entfernung, Alter, Balkon, Stockwerk). Wie nah liegt ihr CV-RMSE am besten Wert des Algorithmus? Füge eine der drei Rauschspalten hinzu und vergleiche beide Fehler.
- Probiere die Zimmerzahl statt der Wohnfläche und dann beide zusammen. Warum bringt die zweite Spalte so wenig?
- Geh im Modus Algorithmus langsam Schritt für Schritt durch. Bei welchem Schritt hört der CV-RMSE auf zu fallen, und welche Spalten hat der Algorithmus danach noch hinzugefügt?
- Entsperre das Testset für eine Menge mit vielen Spalten und für die Wahl des Algorithmus. Welcher der beiden Trainings-RMSE hätte dir die Wahrheit gesagt?

</TryThis>

---

## Die Formeln

Der Kreuzvalidierungsfehler ist der Mittelwert der K Fold-Fehler, jeweils auf Zeilen berechnet, die der Fit nicht gesehen
hat:

<Formula tex={String.raw`\mathrm{CV}(S) = \frac{1}{K}\sum_{k=1}^{K} \mathrm{MSE}_k(S)`} />

Die Tabellen zeigen seine Wurzel, in Euro:

<Formula tex={String.raw`\mathrm{RMSE}_{\mathrm{CV}}(S) = \sqrt{\mathrm{CV}(S)}`} />

In jedem Schritt der Vorwärtsauswahl kommt die Spalte mit dem niedrigsten CV-Fehler in die Menge S:

<Formula tex={String.raw`j^{*} = \underset{j \notin S}{\arg\min}\ \mathrm{CV}\bigl(S \cup \{j\}\bigr), \qquad S \leftarrow S \cup \{j^{*}\}`} />

Bei p Spalten gibt es 2^p Mengen. Die Vorwärtsauswahl passt nur etwa p(p+1)/2 Modelle an (hier 45 statt 512) und kann daher die beste Menge verpassen.

**Fazit:** Der Trainingsfehler fällt mit jeder zusätzlichen Spalte und kann sie deshalb nicht auswählen. Wähle per Kreuzvalidierung auf den Trainingszeilen, füge Spalten einzeln hinzu, wenn du nicht alle Mengen probieren kannst, und schau das Testset einmal ganz am Ende an. Jede Entscheidung, die du anhand eines Scores triffst, verbraucht diesen Score ein bisschen.
