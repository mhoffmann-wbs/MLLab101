<script>
	import Simulation from './Simulation.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein lineares Modell multipliziert Zahlen mit Gewichten, aber „Stadtteil“ ist ein Name: Hafen, Am Hang, Markt,
Bahnhof. Bevor das Modell damit arbeiten kann, musst du den Namen in Zahlen übersetzen. Das ist das **Kodieren**,
und wie du es machst, bestimmt, was das Modell lernen kann.

Der schnelle Weg ist ein **ordinaler Code**: eine Zahl pro Stadtteil, etwa 0, 1, 2, 3 in alphabetischer
Reihenfolge. Das Modell bekommt eine einzige neue Spalte und ein einziges Gewicht w₂, ein Stadtteil wird also um
w₂ × Code verschoben. Das hat zwei Folgen. Gleiche Abstände zwischen den Codes erzwingen gleiche Abstände bei der
Miete, und die _Reihenfolge_ der Codes zählt, obwohl die Namen gar keine natürliche Ordnung haben.

Im Modus **Du** bist du der Kodierer. Jeder Stadtteil hat einen Punkt auf einer Zahlengeraden von −3 bis 3: Zieh
ihn, um den Code dieses Stadtteils zu ändern. Bei jeder Bewegung wird das Modell neu angepasst, mit Fläche und
Code als zwei Merkmalen, und du siehst die vier parallelen Geraden, eine pro Stadtteil, dazu R² und RMSE. Dein
Ziel ist, die alphabetische Reihenfolge zu schlagen. Hilft es, einen Stadtteil nach oben oder unten zu setzen?
Und was passiert, wenn du auch die Abstände dehnst?

<Simulation />

Wechsle zu **Algorithmus**, um die **One-Hot-Kodierung** zu sehen. Statt einer Spalte mit Codes bekommt jeder
Stadtteil eine eigene Spalte mit einer 1 für Wohnungen in diesem Stadtteil und sonst einer 0. Das Modell lernt
jetzt eine Verschiebung pro Stadtteil, ohne vorgegebene Reihenfolge und ohne vorgegebene Abstände. Die Tabelle
zeigt die kodierten Zeilen, die Balken die gelernten Verschiebungen, und mit dem Schalter „Wahre Aufschläge
zeigen“ siehst du zum Vergleich, womit die Mieten erzeugt wurden.

Lässt du die erste Spalte weg, wird Hafen zur Basis: Der Achsenabschnitt beschreibt jetzt Hafen, und jeder andere
Koeffizient ist ein Unterschied zu Hafen. Behältst du alle vier Spalten, ergeben sie immer zusammen 1, dieselbe
Information wie der Achsenabschnitt (die _Dummy-Variablen-Falle_). Die Anpassung bleibt in beiden Fällen gleich,
nur die Aufteilung der Verschiebung auf Achsenabschnitt und Spalten ändert sich.

<TryThis>

- Schau dir die alphabetischen Codes 0, 1, 2, 3 und das R² der Fläche allein an. Wie viel bringt der ordinale Code, und wie viel fehlt noch zu One-Hot?
- Tausche die Codes zweier Stadtteile und beobachte das R². Welche Reihenfolge ist die beste, und was sagt sie über die wahren Mieten der Stadtteile?
- Setze die Codes in die Reihenfolge und mit den Abständen der wahren Aufschläge. Hinweis: Der Bahnhof ist am günstigsten und Am Hang am teuersten; die Abstände sind nicht gleich. Erreichst du den Wert des Algorithmus und siehst den Hinweis „gleichgezogen“?
- Verschiebe alle Codes um denselben Betrag oder multipliziere sie alle mit 2. Ändert sich die Anpassung? Was ändert sich in der Gleichung?
- Wechsle im Modus **Algorithmus** zwischen „keine“ und „die erste“ Spalte weglassen. Welche Zahlen ändern sich, welche bleiben gleich? Zeig die wahren Aufschläge und vergleiche sie mit der Spalte „zu Markt“.

</TryThis>

## Die Formeln

Mit einem ordinalen Code liefert ein Stadtteil eine einzige Zahl, immer dasselbe Gewicht mal ein anderer Code:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{Fläche} + w_2\,\text{Code}(\text{Stadtteil})`} />

Bei One-Hot hat das Modell für jeden Stadtteil ein eigenes Gewicht β, und der Indikator [Stadtteil = k] ist 1 für
diesen Stadtteil und sonst 0:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{Fläche} + \sum_{k} \beta_k\,[\text{Stadtteil} = k]`} />

Beide sind lineare Modelle, und beide ergeben vier parallele Geraden mit der Steigung w₁. Der ordinale Code kann
die Geraden nur bei w₂ × Code platzieren, die Abstände zwischen den Geraden sind also an die Abstände der Codes
gebunden. One-Hot kann jede Gerade frei setzen. Mit allen vier Spalten ergeben die Indikatoren zusammen 1, daher
lassen sich b und die β_k gegeneinander verschieben, ohne dass sich eine Vorhersage ändert. Fällt eine Spalte weg,
ist diese Redundanz verschwunden.

**Fazit:** Eine Zahl, die du einem Namen gibst, ist eine Annahme über Reihenfolge und Abstände. Nimm Codes nur, wenn
die Kategorien wirklich geordnet sind und die Abstände etwas bedeuten, und nimm One-Hot, wenn nicht.
