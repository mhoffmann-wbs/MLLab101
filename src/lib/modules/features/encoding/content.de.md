<script>
	import Simulation from './Simulation.svelte';
	import OneHot from './OneHot.svelte';
	import TargetEncoding from './TargetEncoding.svelte';
	import TryThis from '#lib/ui/TryThis.svelte';
	import Formula from '#lib/ui/Formula.svelte';
</script>

Ein lineares Modell multipliziert Zahlen mit Gewichten, aber „Stadtteil“ ist ein Name: Hafen, Am Hang, Markt,
Bahnhof. Bevor das Modell damit arbeiten kann, musst du den Namen in Zahlen übersetzen. Das ist das **Kodieren**,
und wie du es machst, bestimmt, was das Modell lernen kann. Diese Seite zeigt drei Kodierer, jeden mit eigener
Simulation: **ordinal** (eine Zahl pro Kategorie), **One-Hot** (eine 0/1-Spalte pro Kategorie) und **Target
Encoding** (jede Kategorie wird durch den mittleren Zielwert ihrer Zeilen ersetzt).

Die ersten beiden nutzen dieselben 40 Wohnungen in vier Stadtteilen. Die Miete wächst mit der Fläche, und jeder
Stadtteil hat seinen eigenen Aufschlag.

---

## Ordinale Kodierung

Ein ordinaler Kodierer gibt jeder Kategorie eine ganze Zahl: 0, 1, 2, 3. Das Modell bekommt eine neue Spalte und
ein Gewicht w₂, ein Stadtteil wird also um w₂ × Code verschoben. Weil die Codes feststehen, wählst du nur die
**Reihenfolge**: welcher Stadtteil die 0 bekommt, welcher die 1 und so weiter. scikit-learns `OrdinalEncoder`
sortiert die Namen alphabetisch, außer du gibst mit `categories=[...]` deine eigene Reihenfolge vor.

Im Modus **Du** bist du der Kodierer. Zieh die Stadtteile zwischen die Codes. Bei jeder Änderung der Reihenfolge
wird das Modell Miete ~ Fläche + Code neu angepasst, und du siehst seine vier parallelen Geraden, eine pro
Stadtteil. Gleiche Schritte zwischen den Codes bedeuten gleiche Schritte zwischen den Geraden, also entscheidet die
Reihenfolge, ob die Geraden den Punkten folgen können.

<Simulation />

Wechsle zu **Algorithmus** und drück auf Play: Der Algorithmus probiert alle 4! = 24 Reihenfolgen aus und behält die
beste. Er beginnt mit der alphabetischen Reihenfolge, die R² = 0,735 erreicht, und endet bei Bahnhof &lt; Markt
&lt; Hafen &lt; Am Hang mit R² = 0,953. Selbst diese Reihenfolge bleibt unter der One-Hot-Kodierung (0,968), denn
keine Reihenfolge kann die drei Schritte zwischen benachbarten Stadtteilen ungleich machen.

Beachte, dass die Suche die Mieten brauchte, um die beste Reihenfolge zu finden. Ein ordinaler Code ist eine
Annahme, die du mitbringst, und hier mussten erst die Daten verraten, welche. Target Encoding, weiter unten, treibt
diese Idee weiter.

Schalte das Beispiel auf **Energieklasse** für eine Kategorie, die wirklich eine Reihenfolge hat. Die Klassen reichen
von A (beste) bis G, und jede Stufe nach unten kostet ungefähr gleich viel Miete. Sie beginnen in einer zufälligen
Reihenfolge: Bring sie in die Reihenfolge, die du kennst. Eine Suche ist hier nicht nötig, denn die Reihenfolge ergibt
sich aus der Bedeutung der Namen, nicht aus den Mieten, und du gibst sie `OrdinalEncoder(categories=[["A", …, "G"]])`
mit. A und G haben nur je eine Trainingswohnung, deshalb zählt der RMSE auf 36 Testwohnungen. Im Modus **Algorithmus**
vergleichst du den ordinalen Code mit One-Hot:

- **ordinal A–G**: eine Spalte, und jede Stufe nach unten kostet gleich viel (etwa 66 €). A und G folgen dem Trend
  aller Klassen: 61 € auf den Testwohnungen.
- **One-Hot**: sieben Spalten. Es passt die Trainingswohnungen am besten an (44 €), aber A und G folgen je ihrer
  einzigen Wohnung, und auf den Testwohnungen steigt der Fehler auf 80 €.

Mit einer echten Reihenfolge braucht ein ordinaler Code weniger Gewichte, und er hilft genau dort, wo One-Hot am
schwächsten ist: bei den seltenen Ausprägungen.

<TryThis>

- Beginne mit der alphabetischen Reihenfolge. Wie viel bringt der Code gegenüber der Fläche allein (R² = 0,515)?
- Vertausche zwei benachbarte Stadtteile und beobachte R². Welcher Tausch hilft am meisten?
- Finde eine Reihenfolge mit 0,953. Dreh sie dann komplett um. Warum ist der Wert genau gleich, und was passiert mit dem Vorzeichen des Code-Gewichts?
- Such im Modus **Algorithmus** nach Paaren gleich hoher Balken. Wie viele verschiedene Werte gibt es unter den 24 Reihenfolgen?
- Schalte auf **Energieklasse** und bring die Klassen in Reihenfolge. Erreichst du den Test-RMSE von `OrdinalEncoder`? Spielt es eine Rolle, ob du von A nach G oder von G nach A gehst?
- Beginne mit A bis G und vertausche nur A und G. Warum schadet das Verschieben zweier seltener Klassen dem Testfehler so sehr (von 61 € auf 134 €)?
- Zeig im Modus **Algorithmus** die wahren Aufschläge und vergleiche die Verschiebungen von A und G bei beiden Kodierern.

</TryThis>

Mit den Codes 0, 1, …, K−1 lautet das Modell

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{Fläche} + w_2\,\text{Code}(\text{Stadtteil}),\qquad \text{Code} \in \{0, 1, \dots, K-1\}`} />

benachbarte Kategorien liegen also immer w₂ auseinander. Die ordinale Kodierung ist die richtige Wahl, wenn die
Kategorien wirklich eine Reihenfolge mit ungefähr gleichen Schritten haben, etwa Energieklasse A–G (das zweite Beispiel oben), Schulnoten
oder „klein / mittel / groß“. Sie passt auch für **Baummodelle**: Ein Baum teilt bei „Code ≤ 1,5“ und kümmert sich
nicht um die Abstände, und mit genug Teilungen kann er jede Kategorie abtrennen, egal in welcher Reihenfolge.

---

## One-Hot-Kodierung

Die One-Hot-Kodierung gibt jedem Stadtteil eine eigene Spalte: 1 für Wohnungen in diesem Stadtteil, sonst 0. Jede
Spalte hat ihr eigenes Gewicht, das Modell lernt also eine freie Verschiebung pro Stadtteil, ohne vorgegebene
Reihenfolge und ohne vorgegebene Abstände.

Im Modus **Du** bist du das Modell. Die Gerade jedes Stadtteils hat einen Punkt: Zieh ihn nach oben oder unten, um
das Niveau dieses Stadtteils festzulegen. Der Schieberegler stellt die Steigung ein, die alle vier Geraden teilen.
Die Anzeige vergleicht deinen RMSE mit der Methode der kleinsten Quadrate. Am Anfang liegen alle vier Geraden
übereinander: Das ist das Modell mit der Fläche allein.

<OneHot />

Im Modus **Algorithmus** passt die Methode der kleinsten Quadrate die Steigung und die vier Verschiebungen auf
einmal an. Die Tabelle zeigt die kodierten Zeilen, die Balken die gelernten Verschiebungen, und mit dem Schalter
„Wahre Aufschläge zeigen“ siehst du zum Vergleich, womit die Mieten erzeugt wurden.

Lässt du die erste Spalte weg, wird Hafen zur Basis: Der Achsenabschnitt beschreibt jetzt Hafen, und jeder andere
Koeffizient ist ein Unterschied zu Hafen. Behältst du alle vier Spalten, ergeben sie immer zusammen 1, dieselbe
Information wie der Achsenabschnitt (die _Dummy-Variablen-Falle_). Die Anpassung bleibt in beiden Fällen gleich,
nur die Aufteilung der Verschiebung auf Achsenabschnitt und Spalten ändert sich.

Schalte das Beispiel auf **Seltene & neue Stadtteile** für die zwei Probleme, auf die One-Hot in der Praxis stößt.
Drei der acht Stadtteile haben nur ein oder zwei Trainingswohnungen, ihre Gewichte folgen also diesen wenigen
Wohnungen. Und Neufeld kommt im Training gar nicht vor: Wenn die erste Wohnung von dort kommt, hat der Kodierer keine
Spalte dafür. Bewertet wird der RMSE auf 29 Testwohnungen.

Im Modus **Du** bist du der Kodierer: Klick auf einen Stadtteil, um ihm eine eigene Spalte zu geben oder ihn in eine
gemeinsame Spalte „Sonstige“ zu stecken. Ein unbekannter Stadtteil wie Neufeld landet ebenfalls in „Sonstige“, oder
bekommt lauter Nullen, wenn du keine Spalte „Sonstige“ angelegt hast. Im Modus **Algorithmus** macht `OneHotEncoder`
dasselbe mit zwei Einstellungen:

- `min_frequency=k` steckt jeden Stadtteil mit weniger als k Trainingswohnungen in eine gemeinsame Spalte
  „infrequent“.
- `handle_unknown` entscheidet, was mit einem nie gesehenen Stadtteil passiert: `"error"` (der Standard) verweigert
  ihn, das Modell stürzt also bei der ersten Wohnung in Neufeld ab; `"ignore"` gibt ihm eine Zeile aus Nullen, und das
  Modell sagt allein mit dem Achsenabschnitt vorher; `"infrequent_if_exist"` steckt ihn in die Spalte „infrequent“,
  zu den seltenen Stadtteilen.

Mit einer Spalte pro Stadtteil und Nullen für Neufeld liegt der Test-RMSE bei 92 €. Die seltenen Stadtteile
zusammenzulegen bringt ihn auf 85 €, und Neufeld ebenfalls in die Spalte „infrequent“ zu schicken auf 61 €. Das klappt
hier, weil die seltenen Stadtteile und der neue einander ähneln: kleine Stadtteile am Stadtrand. Auch Zusammenlegen
ist eine Annahme. Im Energieklassen-Beispiel oben hätte das Zusammenlegen der seltenen Klassen A und G die beste und
die schlechteste Klasse in eine Spalte gesteckt.

<TryThis>

- Trenne die vier Geraden nach Augenmaß, bis der RMSE unter 60 € fällt. Welchen Stadtteil hast du am weitesten verschoben, und in welche Richtung?
- Komm bis auf 1 € an den RMSE des Algorithmus heran. Musst du dafür auch die Steigung ändern oder nur die Niveaus?
- Schalte im Modus **Algorithmus** zwischen „keine“ und „die erste“ Spalte weglassen um. Welche Zahlen ändern sich, welche bleiben gleich? Zeig die wahren Aufschläge und vergleiche sie mit der Spalte „zu Markt“.
- Schalte auf **Seltene & neue Stadtteile**. Welche Stadtteile würdest du in „Sonstige“ stecken? Versuch, `min_frequency=3` zu schlagen.
- Steck nur Bachufer, den Stadtteil mit einer einzigen Wohnung, in „Sonstige“. Was passiert mit der Verschiebung von Neufeld, und warum?
- Stell im Modus **Algorithmus** `handle_unknown` auf `"error"`, dann auf `"ignore"`. Wohin wandert der Punkt von Neufeld mit Nullen, und für welche Miete steht das?

</TryThis>

Mit One-Hot-Kodierung hat das Modell ein Gewicht β_k für jeden Stadtteil, und der Indikator [Stadtteil = k] ist 1
für diesen Stadtteil und sonst 0:

<Formula tex={String.raw`\hat{y} = b + w_1\,\text{Fläche} + \sum_{k} \beta_k\,[\text{Stadtteil} = k]`} />

Mit allen K Spalten ergeben die Indikatoren zusammen 1, also lassen sich b und die β_k gegeneinander verschieben,
ohne dass sich eine Vorhersage ändert. Mit einer weggelassenen Spalte verschwindet diese Redundanz. One-Hot ist der
Standard für Kategorien ohne Reihenfolge, solange es nicht zu viele sind: Jede Kategorie kostet eine Spalte, und eine
Kategorie mit nur wenigen Zeilen bekommt ein Gewicht, das an genau diese wenigen Zeilen angepasst ist.

---

## Target Encoding

Manche Kategorien haben Hunderte Ausprägungen: Straßen, Postleitzahlen, Produktnummern. One-Hot liefert dann
Hunderte Spalten, viele davon für Ausprägungen mit nur einer oder zwei Zeilen. **Target Encoding** liefert
stattdessen eine einzige Spalte: Jede Ausprägung wird durch den mittleren Zielwert ihrer Zeilen ersetzt, hier die
mittlere Miete in dieser Straße.

Die neuen Daten sind 200 Wohnungen in 100 Straßen, und einige Straßen kommen viel häufiger vor als der Rest. Die
ersten 120 Wohnungen sind das Trainingsset und verteilen sich auf 61 Straßen, mehr als die Hälfte davon (34) mit
nur einer Wohnung. Die übrigen 80 Wohnungen sind das Testset. Das Modell ist wieder Miete ~ Fläche + eine kodierte
Spalte, und es zählt das R² auf den Testwohnungen.

Ein roher Mittelwert aus ein oder zwei Wohnungen ist vor allem Rauschen, deshalb **glättet** der Kodierer ihn: Er
fügt m Pseudo-Wohnungen mit der mittleren Gesamtmiete hinzu. Eine Straße mit vielen Wohnungen behält ihren eigenen
Mittelwert, eine Straße mit einer Wohnung rückt fast ganz zum Gesamtmittel. Die zweite Wahl ist, aus welchen Zeilen
die Kodierung berechnet wird. **In-sample** heißt, jede Trainingswohnung wird mit einem Mittelwert kodiert, in dem
ihre eigene Miete steckt. **5 Folds** heißt, die Trainingswohnungen werden in fünf Blöcke geteilt, und jeder Block
wird mit Mittelwerten aus den anderen vier kodiert.

Im Modus **Du** wählst du beides. Das Streudiagramm zeigt für jede Trainingsstraße den rohen Mittelwert gegen den
kodierten Wert: Auf der Diagonalen ist nichts geglättet, auf der Waagerechten alles. Die Balken zeigen das R² auf den
Trainings- und auf den Testwohnungen, neben der Fläche allein und One-Hot mit 61 Spalten.

<TargetEncoding />

Beginne in-sample mit m = 0. Das Trainings-R² springt von 0,55 auf 0,77, aber das Test-R² fällt auf 0,43, unter die
Fläche allein (0,59). Die Tabelle zeigt, warum: Eine Straße mit einer Wohnung wird genau mit der Miete dieser Wohnung
kodiert, im Training scheint die Spalte also die Antwort zu kennen. Das ist **Target Leakage**, dieselbe Falle wie im
Modul _Data Leakage_, nur direkt im Merkmal eingebaut. Glättung mildert das, aber in-sample kommt das Test-R² nie über
die Fläche allein hinaus.

Schalte auf 5 Folds, und das Trainings-R² fällt auf ehrliche 0,57, während das Test-R² auf 0,62 steigt. Jetzt ist die
Kodierung ein echtes Merkmal: Sie trägt, was die anderen Wohnungen der Straße sagen, nicht die eigene Miete.

Im Modus **Algorithmus** erledigt `TargetEncoder` beides selbst. `fit_transform` kodiert die Trainingszeilen mit
Cross-Fitting (5 Folds), und mit `smooth="auto"` wählt er die Stärke der Glättung für jede Straße aus den Daten. Neue
Wohnungen kodiert `transform` mit den Mittelwerten aller Trainingswohnungen; eine Straße, die im Training nie vorkam,
bekommt das Gesamtmittel. Test-R²: 0,611, besser als One-Hot (0,563) und die Fläche allein, mit einer Spalte statt 61.

<TryThis>

- Bewege in-sample m von 0 auf 100. Was passiert mit Trainings- und Test-R², und warum rücken sie zusammen?
- Schalte auf 5 Folds und such das m mit dem besten Test-R². Schlägst du die automatische Wahl von `TargetEncoder`?
- Sieh dir die Tabelle bei m = 0 an. Finde eine Straße mit nur einer Wohnung und vergleiche ihre Kodierung in-sample und mit 5 Folds.
- Welche Straßen bewegen sich im Streudiagramm am stärksten, wenn du m erhöhst: die mit großen oder die mit kleinen Kreisen?
- One-Hot passt die Trainingswohnungen am besten an. Warum schneidet es auf den Testwohnungen von den drei Kodierungen am schlechtesten ab?

</TryThis>

Mit m Pseudo-Wohnungen wird eine Straße k mit n_k Wohnungen und mittlerer Miete ȳ_k kodiert als

<Formula tex={String.raw`\text{enc}(k) = \frac{n_k\,\bar{y}_k + m\,\bar{y}}{n_k + m}`} />

wobei ȳ das Gesamtmittel ist. Mit `smooth="auto"` ergibt sich das Gewicht des eigenen Mittelwerts aus der Streuung
des Zielwerts insgesamt (σ²) und innerhalb der Straße (s_k², die Summe der quadrierten Abweichungen von ȳ_k):

<Formula tex={String.raw`\text{enc}(k) = \lambda_k\,\bar{y}_k + (1 - \lambda_k)\,\bar{y},\qquad \lambda_k = \frac{n_k\,\sigma^2}{n_k\,\sigma^2 + s_k^2 / n_k}`} />

Eine Straße mit vielen Wohnungen, die sich einig sind, bekommt λ nahe 1. Eine Straße mit nur einer Wohnung hat
s_k² = 0 und bekommt ebenfalls λ = 1. Deshalb ist das Cross-Fitting auch mit automatischer Glättung nötig.

---

## Welcher Kodierer wann?

- **Ordinal**: Die Kategorien haben eine echte Reihenfolge mit ungefähr gleichen Schritten, oder das Modell ist ein
  Baum.
- **One-Hot**: keine Reihenfolge und eine überschaubare Zahl von Kategorien. Der sichere Standard für lineare
  Modelle, neuronale Netze und abstandsbasierte Modelle.
- **Seltene und neue Kategorien**: Leg die seltenen zusammen (`min_frequency`, `max_categories`), was nur für
  Kategorien Sinn ergibt, die einander ähneln, und stell `handle_unknown` so ein, dass eine neue Kategorie das Modell
  nicht abstürzen lässt. Bei geordneten Kategorien ist ein ordinaler Code meist die bessere Lösung.
- **Target Encoding**: viele Kategorien, viele davon selten. Kodiere die Trainingszeilen immer mit Cross-Fitting
  (`fit_transform`), nie mit `fit` und danach `transform` auf denselben Zeilen.

**Fazit:** Eine Kodierung ist eine Annahme. Ein ordinaler Code nimmt eine Reihenfolge und gleiche Schritte an,
One-Hot nimmt nichts an, kostet aber eine Spalte pro Kategorie, und Target Encoding leiht sich etwas vom Zielwert.
Das ist stark, solange keine Zeile ihre eigene Antwort sieht.
