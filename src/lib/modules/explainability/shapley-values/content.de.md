<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Das Kreditmodell dieses Kapitels gibt einem Antrag eine Rückzahlungswahrscheinlichkeit, zum Beispiel 0,988. Im
Mittel über die Trainingsanträge sagt das Modell 0,671 voraus: den **Basiswert**. Die Antwort des Modells liegt also
0,318 über dem Durchschnitt. Welches der sechs Merkmale ist dafür verantwortlich, und wie viel von diesen 0,318 gehört
jedem?

Es gibt einen naheliegenden Weg: Starte beim durchschnittlichen Antrag und **füge die Merkmale nacheinander hinzu**.
Am Anfang ist über den Antrag nichts bekannt, die Vorhersage ist der Basiswert. Kommt das Einkommen dazu, bewegt sich
die Vorhersage, kommt die Schuldenquote dazu, bewegt sie sich wieder. Jede Änderung wird dem Merkmal gutgeschrieben,
das du gerade hinzugefügt hast. Nach dem sechsten Merkmal stehst du bei der Vorhersage des Modells, und die sechs
Änderungen ergeben zusammen genau den Unterschied.

Der Haken: **Die Reihenfolge spielt eine Rolle.** Steht das Einkommen vorn, bekommt es alles gutgeschrieben, was es
allein bewirken kann. Steht es hinten, haben die anderen Merkmale die Vorhersage schon bewegt, und dem Einkommen bleibt
nur der Rest, der größer oder kleiner sein kann, denn ein Modell kann Merkmale kombinieren. Ein fairer Anteil muss alle
Reihenfolgen berücksichtigen: Der **Shapley-Wert** eines Merkmals ist sein mittlerer Beitrag über alle Reihenfolgen
(bei sechs Merkmalen sind das 6! = 720).

Ein Schritt braucht eine Erklärung. „Ein Merkmal hinzufügen“ heißt: Setze es auf den Wert des Antrags und lass die noch
nicht hinzugefügten Merkmale die Werte der Hintergrundzeilen annehmen (hier die 240 Trainingsanträge); dann mittelst du
die Vorhersagen des Modells über diese Zeilen. Das ist die **interventionelle** Variante. Die Alternative, „nur Anträge
betrachten, die diesem ähneln“, würde einem Merkmal, das bloß mit dem hinzugefügten korreliert, einen Teil von dessen
Anteil zuschieben.

Wähle im Modus **Du** einen Antrag und klicke die Merkmale in beliebiger Reihenfolge an. Jeder Klick fügt dem
Wasserfall einen Balken hinzu, vom Basiswert in Richtung Vorhersage. Schließe ein paar Reihenfolgen ab (oder drück den
Zufallsknopf), dann zeigt die Tabelle den Durchschnitt deiner Reihenfolgen. Die Anzeige misst, wie weit er von den
exakten Shapley-Werten entfernt ist; jede weitere Reihenfolge bringt dich näher heran.

<Simulation />

Wechsle zu **Algorithmus**. Die exakten Shapley-Werte erscheinen als nach Größe sortierter Wasserfall, mit markiertem
Basiswert und markierter Vorhersage. Der Knopf mittelt über alle 720 Reihenfolgen in gemischter Abfolge, und du siehst,
wie sich der Durchschnitt auf die exakten Werte einpendelt. Es gibt nur 2<sup>6</sup> = 64 verschiedene Mengen
festgesetzter Merkmale, jede Reihenfolge ist also ein billiges Nachschlagen. Bei 20 Merkmalen wären es eine Million
Mengen, deshalb nähern Bibliotheken die Werte an.

<TryThis>

- Nimm **Klar genehmigt**. Klicke zuerst das Einkommen an, dann den Rest beliebig. Klicke es dann zuletzt an. Das Einkommen bekommt in der ersten Reihenfolge +0,217 und in der zweiten +0,028. Warum verdient dasselbe Merkmal so unterschiedlich? Vergleiche beides mit seinem Shapley-Wert von +0,124.
- Bei **Klar abgelehnt** ist das Einkommen −0,313 wert, wenn es zuerst kommt, und −0,479, wenn es zuletzt kommt. Wechselt es je das Vorzeichen? Das letzte Wort hat der Modus Algorithmus.
- Drück **Zufällige Reihenfolge** einmal, dann immer wieder. Wie viele Reihenfolgen brauchst du beim **Knapp**-Antrag, bis der Abstand in der Anzeige unter 0,05 fällt? Wird der Durchschnitt mit jeder Reihenfolge besser?
- Wähle **Nummer zählt**. Die Antragsnummer ist Rauschen, nimmt aber −0,279 mit, mehr als die Schuldenquote. Das Modell hat sich etwas in den Trainingsdaten gemerkt. Würde ein gutes Modell ihr 0 geben?
- Wähle **Knapp**. Jahre im Job bekommt −0,278, das Alter nur −0,029, obwohl beide fast dieselbe Information tragen (Alter und Jahre im Job steigen gemeinsam). Klicke das Alter vor den Jahren im Job an, dann danach. Was macht die Reihenfolge mit den beiden?
- Sieh dir in der Animation des Algorithmus die ersten Reihenfolgen an. Nach wie vielen Reihenfolgen hören die Balken auf, sichtbar zu springen?
- Sieh dir in jedem Modus die Summenzeile der Tabelle an. Wem ist sie immer gleich, für jede Reihenfolge und jeden Antrag?

</TryThis>

---

## Was fair heißt

Vier Eigenschaften zeichnen den Shapley-Wert als die einzige Art aus, den Unterschied in diesem Sinn fair zu verteilen:

- **Effizienz:** Die Werte ergeben zusammen den Unterschied zwischen Vorhersage und Basiswert. Es geht nichts verloren und nichts kommt dazu, egal in welcher Reihenfolge.
- **Symmetrie:** Zwei Merkmale, die zu jeder Menge anderer Merkmale genau gleich viel beitragen, bekommen denselben Wert.
- **Dummy:** Ein Merkmal, das die Vorhersage nie ändert, egal welche Merkmale schon dabei sind, bekommt 0.
- **Additivität:** Ist ein Modell die Summe zweier Modelle, sind seine Werte die Summe der Werte beider Modelle.

---

## Die Formel

N sei die Menge aller p Merkmale und v(S) der Wert einer Menge S festgesetzter Merkmale: die mittlere Vorhersage über den Hintergrund, wobei die Merkmale in S auf die Werte des Antrags gesetzt sind. v(∅) ist also der Basiswert und v(N) die Vorhersage.

<Formula tex={String.raw`\varphi_j = \sum_{S \subseteq N \setminus \{j\}} \frac{|S|!\,(p-|S|-1)!}{p!}\,\bigl(v(S \cup \{j\}) - v(S)\bigr), \qquad v(S) = \frac{1}{n}\sum_{i=1}^{n} f\bigl(x_S,\, b_{i,\text{rest}}\bigr)`} />

Das Gewicht ist der Anteil der Reihenfolgen, in denen genau die Merkmale aus S vor j stehen. Es ist also dasselbe
Mittel über alle Reihenfolgen, geschrieben als Summe über die 64 Mengen. Das Python-Fenster rechnet beides und prüft,
dass es übereinstimmt. Die Bibliothek [SHAP](https://shap.readthedocs.io) (`shap.Explainer`) nimmt dir die Rechnung ab
und nähert sie bei großen Modellen an; für diesen kleinen Fall liefern die auskommentierten Zeilen im Snippet dieselben
Zahlen. Im Browser läuft sie nicht.

Eine Warnung: Die Werte schreiben der **Ausgabe des Modells** etwas gut, nicht dem, was in der Welt passiert. Ein hoher
Wert für das Einkommen sagt, dass sich das Modell hier auf das Einkommen stützt, nicht dass ein höheres Einkommen dieses
Antragstellers die Rückzahlung verursachen würde. Und ein Merkmal wie die Antragsnummer kann Anteile bekommen, wenn das
Modell Rauschen auswendig gelernt hat.

**Fazit:** Ein Shapley-Wert ist der mittlere Beitrag eines Merkmals, wenn die Merkmale in jeder möglichen Reihenfolge
hinzukommen, sodass nicht die Reihenfolge über den Anteil entscheidet. Die Werte eines Antrags ergeben zusammen den
Unterschied zwischen Vorhersage und durchschnittlicher Vorhersage, sie erklären eine einzelne Vorhersage, und sie
beschreiben das Modell, nicht die Welt.
