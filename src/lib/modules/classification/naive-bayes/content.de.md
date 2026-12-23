<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ist diese Nachricht Spam? Du überfliegst die Wörter: „gratis“, „gewinnen“, „Preis“. Diese Wörter kommen in Spam viel
häufiger vor als in normalen Nachrichten, also wirst du misstrauisch. Ein Wort wie „Treffen“ zieht in die andere
Richtung. **Naive Bayes** macht aus diesem Bauchgefühl Rechnung. Zähle für jedes Wort, wie oft es in Spam vorkommt und
wie oft in normalen Nachrichten. Um eine neue Nachricht zu beurteilen, startest du bei der allgemeinen Spam-Häufigkeit
und **multiplizierst dann einen Faktor pro Wort** ein: um wie viel wahrscheinlicher (oder unwahrscheinlicher) das Wort in
Spam ist als in normalen Nachrichten.

Die Methode heißt _naiv_, weil sie so tut, als wären die Wörter einer Nachricht voneinander unabhängig, sobald die
Klasse feststeht. Das stimmt nicht („gratis“ und „Preis“ treten gemeinsam auf), aber die Abkürzung macht das Modell
winzig: eine Tabelle mit einer Wahrscheinlichkeit je Wort und Klasse. Das Training ist ein einziger Zähldurchlauf, und
die Ergebnisse sind oft erstaunlich gut.

Im Modus **Du** bist du der Klassifikator. Wähle eine Testnachricht und multipliziere ihre Wörter nacheinander ein. Jedes
Wort bringt seine zwei Wahrscheinlichkeiten aus der Tabelle rechts mit, ihr Verhältnis zeigt, welche Klasse es
begünstigt, und die Balken zeigen die laufende Waage zwischen Spam und kein Spam. Tipp, sobald du dir sicher bist, auch
vor dem letzten Wort. Die Anzeigetafel vergleicht deine Trefferquote mit der des Klassifikators. Die letzten beiden
Nachrichten sind Fallen. Unter **Eigene bauen** setzt du eine Nachricht aus dem Vokabular zusammen: Ein Wort, das mehrfach
vorkommt, wird mehrfach eingerechnet, und genau hier kann die naive Annahme in die Irre führen.

<Simulation />

Im Modus **Algorithmus** wird die Tabelle aus den 27 Trainingsnachrichten gelernt. Zuerst **zählt** der Algorithmus, wie
oft jedes Wort in Spam und in normalen Nachrichten vorkommt (geh mit den Abspielknöpfen durch die Nachrichten und sieh
die Zählungen wachsen). Eine rohe Zählung wäre ein Problem: Ein Wort, das nie in Spam vorkam, bekäme dort die
Wahrscheinlichkeit 0, und weil Wahrscheinlichkeiten multipliziert werden, würde ein einziges solches Wort die ganze Klasse
ausschließen. Die **Laplace-Glättung** addiert zu jedem Wort in jeder Klasse eine Pseudo-Zählung α, damit nichts
unmöglich wird. Schieb α gegen 0 und sieh, wie die Wahrscheinlichkeiten der ungesehenen Wörter einbrechen und mit ihnen
die Urteile über die Testnachrichten darunter.

<TryThis>

- Geh im Modus **Du** alle sechs Nachrichten durch. Tippe, bevor du multiplizierst. Welche Nachricht klassifiziert der Klassifikator falsch, und welches Wort ist schuld?
- Bau „gratis“ dreimal und sonst nichts. Wie sicher ist der Klassifikator? Ist eine Nachricht mit dreimal „gratis“ dreimal so verdächtig wie eine mit einmal „gratis“?
- Bau „gewinnen“ und „Freitag“. Welches Wort gewinnt? Ändere nun α und sieh nach, ob das so bleibt.
- Setze im Modus **Algorithmus** α = 0,01 und sieh dir die Nachricht an, die je ein Wort aus den „Nie in“-Listen beider Klassen enthält. Was passiert mit beiden Klassen?
- Setze α = 3. Welche Wahrscheinlichkeiten rücken zusammen, und was macht das mit den A-posteriori-Werten?

</TryThis>

## Bayes-Regel und das naive Produkt

Die Bayes-Regel macht aus „wie wahrscheinlich sind diese Wörter in Spam“ die Frage „wie wahrscheinlich ist Spam bei
diesen Wörtern“. Schreibe c für die Klasse und x für die Nachricht:

<Formula tex={String.raw`P(c \mid \mathbf{x}) = \frac{P(c)\,P(\mathbf{x} \mid c)}{P(\mathbf{x})}`} />

Die naive Annahme zerlegt die Wahrscheinlichkeit der Nachricht in einen Faktor je Wortvorkommen w<sub>1</sub>, …,
w<sub>m</sub>:

<Formula tex={String.raw`P(\mathbf{x} \mid c) = \prod_{i=1}^{m} P(w_i \mid c) \quad\Rightarrow\quad P(c \mid \mathbf{x}) \propto P(c) \prod_{i=1}^{m} P(w_i \mid c)`} />

Der Nenner ist für beide Klassen gleich und fällt beim Vergleich weg. Danach werden die Wahrscheinlichkeiten der beiden
Klassen auf Summe 1 normiert.

## Die geglättete Schätzung

Sei n<sub>cw</sub> die Anzahl, wie oft Wort w in den Trainingsnachrichten der Klasse c vorkommt, N<sub>c</sub> die
Gesamtzahl der Wortvorkommen in Klasse c und |V| die Größe des Vokabulars:

<Formula tex={String.raw`P(w \mid c) = \frac{n_{cw} + \alpha}{N_c + \alpha\,|V|}`} />

Mit α = 1 ist das die klassische Laplace-Glättung. Die A-priori-Wahrscheinlichkeit P(c) ist der Anteil der
Trainingsnachrichten der Klasse c.

## Log-Raum

Das Multiplizieren vieler kleiner Zahlen läuft schnell in den Unterlauf, deshalb addieren Implementierungen
Logarithmen. Aus den Faktoren werden Summanden, und ein Wort, das zweimal vorkommt, zählt einfach zweimal:

<Formula tex={String.raw`\log P(c \mid \mathbf{x}) = \log P(c) + \sum_{j} n_j \log P(w_j \mid c) + \text{const.}`} />

**Fazit:** Naive Bayes klassifiziert, indem es Wörter je Klasse zählt und pro Wort eine Wahrscheinlichkeit
multipliziert. Die Unabhängigkeitsannahme ist falsch, aber billig, und die entstehende Tabelle lässt sich direkt lesen.
Die Glättung verhindert, dass ungesehene Wörter eine Klasse ausschließen, und α bestimmt, wie sehr du den Zählungen
traust.
